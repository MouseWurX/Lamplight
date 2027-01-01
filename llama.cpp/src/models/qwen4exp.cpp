#include "models.h"
#include "llama-impl.h"
#include "llama-table-keep.h" // Lamplight 0305
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <cstdlib>
#include <cstring>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    // Lamplight 0192: the router renormalises its top-k weights, as upstream does. LLAMA_QWEN4_NORM_TOPK=0 turns that
    // off, for a Qwen 4 brain whose config has norm_topk_prob unset (a leak says Qwen 4 does). Not read from the file:
    // the model saver writes expert_weights_norm=false into every file it makes, so that key can't be trusted here
    hparams.expert_weights_norm = !getenv("LLAMA_QWEN4_NORM_TOPK") || atoi(getenv("LLAMA_QWEN4_NORM_TOPK")) != 0;
    if (!hparams.expert_weights_norm) {
        LLAMA_LOG_INFO("%s: LLAMA_QWEN4_NORM_TOPK=0: the router's top-k weights are not renormalised\n", __func__);
    }
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);

    // Lamplight 0658 (Edge0): the trunk's experts at a narrower width behind several down/up pairs. The pair count turns it on
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH, hparams.n_expert_latent,        false);
    ml.get_key(LLM_KV_EXPERT_LATENT_GROUPS, hparams.n_expert_latent_groups, false);
    if (hparams.n_expert_latent_groups > 0 && hparams.n_expert_latent == 0) {
        throw std::runtime_error(format("%s is %u, but %s is missing", ml.llm_kv(LLM_KV_EXPERT_LATENT_GROUPS).c_str(),
                                        hparams.n_expert_latent_groups, ml.llm_kv(LLM_KV_EXPERT_LATENT_LENGTH).c_str()));
    }
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // Lamplight 0459 (upstream #34916): each head owns its own rows; overlap means corrupt metadata (e.g. values
        // rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }

        // Lamplight 0331 (word-table model 1b): an optional second hash head into freed rows of the same table
        ml.get_key(LLM_KV_PLE2_N_HEADS, hparams.ple2_n_heads, false);
        if (hparams.ple2_n_heads > 0) {
            ml.get_key(LLM_KV_PLE2_NGRAM_SIZE, hparams.ple2_ngram_size, false); // default 3, as Models asked
            if (hparams.ple2_ngram_size < 1 || hparams.ple2_ngram_size > hparams.ple_ngram_size) {
                throw std::runtime_error(format("PLE2 n-gram size %u is out of range (1 to the PLE n-gram size, %u)", hparams.ple2_ngram_size, hparams.ple_ngram_size));
            }
            if (hparams.ple2_n_heads > LLAMA_MAX_PLE_HEADS) {
                throw std::runtime_error(format("PLE2 head count %u is out of range", hparams.ple2_n_heads));
            }
            qwen4exp_require_arr_len(ml, LLM_KV_PLE2_LAYER_MULTIPLIERS, hparams.ple2_ngram_size);
            qwen4exp_require_arr_len(ml, LLM_KV_PLE2_HEAD_SLOTS,        hparams.ple2_n_heads);
            ml.get_arr(LLM_KV_PLE2_LAYER_MULTIPLIERS, hparams.ple2_layer_multipliers);
            std::array<uint64_t, LLAMA_MAX_PLE_HEADS> slots = {};
            ml.get_arr(LLM_KV_PLE2_HEAD_SLOTS, slots);
            uint64_t off = 0;
            for (uint32_t h = 0; h < hparams.ple2_n_heads; ++h) {
                if (slots[h] == 0 || off + slots[h] > INT32_MAX) {
                    throw std::runtime_error(format("PLE2 head %u has a bad slot count", h));
                }
                hparams.ple2_head_offsets[h] = (uint32_t) off;
                hparams.ple2_head_slots[h]   = (uint32_t) slots[h];
                off += slots[h];
            }
            // Lamplight 0333: the layers it adds at; left out = the PLE layer(s). Never an MTP layer
            hparams.ple2_layers.reset();
            uint32_t n_l2 = 0;
            ml.get_arr_n(LLM_KV_PLE2_LAYERS, n_l2, false);
            if (n_l2 > 0) {
                std::vector<uint32_t> l2;
                ml.get_arr(LLM_KV_PLE2_LAYERS, l2);
                for (uint32_t il : l2) {
                    if (il >= hparams.n_layer()) {
                        throw std::runtime_error(format("ple2 layer %u is out of range (0 to %u, no MTP layer)", il, hparams.n_layer() - 1));
                    }
                    hparams.ple2_layers.set(il);
                }
            } else {
                for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                    if (hparams.is_ple(il)) {
                        hparams.ple2_layers.set(il);
                    }
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // Lamplight 0223: a converter run with a transformers that knows Qwen4-Exp reads layer_types as
    // "indexed_attention" and wrote compress ratio 0 for every trunk attention layer, with only the MTP block's
    // set. Such a file has QSA nowhere in the trunk (and stopped at the first decode on the unused k-pool input).
    // Every attention layer of the Qwen4-Exp family is a QSA layer, so give the trunk ones the MTP block's ratio
    if (hparams.indexer_kpool > 0) {
        uint32_t n_attn = 0, n_qsa = 0;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (!hparams.is_recr(il)) {
                n_attn++;
                n_qsa += hparams.dsv4_compress_ratios[il] > 0;
            }
        }
        if (n_attn > 0 && n_qsa == 0) {
            LLAMA_LOG_WARN("%s: this file sets no QSA compress ratio on its %u trunk attention layers (a converter "
                           "that read layer_types as indexed_attention); using the MTP block's ratio %u for them\n",
                           __func__, n_attn, hparams.indexer_kpool);
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                if (!hparams.is_recr(il)) {
                    hparams.dsv4_compress_ratios[il] = hparams.indexer_kpool;
                }
            }
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
        // Lamplight 0331: the second hash head's slot -> row map and the tokens it covers (read to the host after load)
        if (hparams.ple2_n_heads > 0) {
            const int64_t n_slots = hparams.ple2_head_offsets[hparams.ple2_n_heads - 1] + hparams.ple2_head_slots[hparams.ple2_n_heads - 1];
            // Lamplight 0334: with its own table the slots index it directly and ple2_rows is not needed (nor read)
            ple2_table      = create_tensor(tn(LLM_TENSOR_PLE2_TABLE,      "weight"), { (int64_t) hparams.ple_head_dim, n_slots }, TENSOR_NOT_REQUIRED);
            if (!ple2_table) {
                ple2_rows   = create_tensor(tn(LLM_TENSOR_PLE2_ROWS,       "weight"), { n_slots }, 0);
            }
            ple2_token_mask = create_tensor(tn(LLM_TENSOR_PLE2_TOKEN_MASK, "weight"), { n_vocab }, 0);
            if ((ple2_rows && ple2_rows->type != GGML_TYPE_I32) || ple2_token_mask->type != GGML_TYPE_I8) {
                throw std::runtime_error("ple2_rows must be I32 and ple2_token_mask I8");
            }
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : (n_expert_used > 0 ? n_ff / n_expert_used : 0);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }
        // Lamplight 0331 / 0333: the second head's projection and gate on every layer it adds at
        if (hparams.ple2_n_heads > 0 && (uint32_t) il < hparams.n_layer() && hparams.ple2_layers[il]) {
            layer.ple2_proj = create_tensor(tn(LLM_TENSOR_PLE2_PROJ, "weight", il), { (int64_t) hparams.ple_head_dim * hparams.ple2_n_heads, n_embd }, flags);
            layer.ple2_gate = create_tensor(tn(LLM_TENSOR_PLE2_GATE, "weight", il), { n_embd }, flags);
        }

        if (n_expert == 0) {
            // Lamplight 0192: a dense block (a leaked Qwen 4 27B shape: hyper-connections, QSA and the n-gram tables
            // around a plain SwiGLU feed-forward). Only files with no experts take this path
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        // Lamplight 0658: the MTP block keeps full-width experts
        const int64_t n_group      = il < n_layer ? hparams.n_expert_latent_groups : 0;
        const int64_t n_embd_exp   = n_group > 0 ? hparams.n_expert_latent : n_embd;
        if (n_group > 0) {
            layer.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", il), { n_embd, n_embd_exp*n_group }, flags);
            layer.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", il), { n_embd_exp*n_group, n_embd }, flags);
            layer.ffn_latent_group = create_tensor(tn(LLM_TENSOR_FFN_LATENT_GROUP, "weight", il), { n_group, n_expert }, flags);
            if (layer.ffn_latent_group != nullptr && layer.ffn_latent_group->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("%s must be F32", layer.ffn_latent_group->name));
            }
        }
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd_exp, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd_exp, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // Lamplight 0459 (upstream #34461): "norm" keeps the first op of the layer on the layer's device, so only the
    // residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    inpL = build_cvec(inpL, -1); // Lamplight 0329: the refusal dial's place after the word lookup (off: nothing added)
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }
        res_hc = build_ple2_add(res_hc, il); // Lamplight 0331 / 0333: after the PLE block, before the layer's mixer

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // Lamplight 0329: a control vector and the refusal dial after each layer, on every copy of the wide residual
        res_hc = build_cvec(res_hc, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    tok_embd = build_cvec(tok_embd, -1); // Lamplight 0329: refusal dial after the MTP's word lookup
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
    res_hc = build_cvec(res_hc, il); // Lamplight 0329: the refusal dial's MTP place

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_idxs->ne[2]  == mctx->get_n_kpool_slots(); // Lamplight 0420
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == sel_group(params.cparams, params.ubatch);

        return res;
    }

    // Lamplight 0444: length of the cell lists in whole flash attention tiles. n_group times one token's selection bounds
    // the union of the group's picked blocks plus each token's own tail, and so does every block plus the tails: a
    // chat shorter than the first bound does not carry its padding. Both grow with the chat, so the full-size reserve
    // graph covers every step
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group, uint32_t n_cells, uint32_t n_tail) {
        return std::min(n_group*GGML_PAD(n_sel, 256), GGML_PAD(n_cells + n_group*n_tail, 256));
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.qsa_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, P, S]    member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [P, n_tokens]    (0420: S slot tables of P pools; S = 1, P = n_pool without it)
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    // Lamplight 0420: S slot tables of P pools each (S = 1, P = n_pool: one table for every sequence)
    const uint32_t n_slot = mctx_hyb->get_n_kpool_slots();
    const uint32_t P      = n_pool / n_slot;

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, kpool, P, n_slot);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, P, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(P, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// Lamplight 0444, upstream #33007: internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask (blocks: one table, or one per i3 of top_k, 0420)
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && (blocks->ne[2] == 1 || blocks->ne[2] == top_k->ne[3]) && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// Lamplight 0543: how this graph's QSA layers read Progressive Memory (LLAMA_KV_TIERS):
//  1 gather: a word or a short round (LLAMA_KV_TIERS_QSA_ROUND words, default 8) reads just its picked cells, each from
//    the sharpest copy that holds it;
//  2 overlay: a longer batch in a chat of up to LLAMA_KV_TIERS_QSA_OVERLAY cells (default 65536) reads an f16 copy of
//    the cache with the rings laid over it, as plain attention does (0039 mode 2);
//  0 a longer batch in a longer chat reads the main cache only (its words still go into the rings): an f16 copy of a
//    long chat would cost more card memory than the tiers save. So does a batch past LLAMA_KV_TIERS_SLACK.
// LLAMA_KV_TIERS_QSA=gather|overlay forces a way (tests).
int llama_model_qwen4exp::graph::qsa_tiers_way(llm_graph_input_attn_kv * inp, llm_graph_input_kpool * inp_kpool, int il) {
    const llama_kv_cache * kvt = inp->mctx->get_kv();
    if (cparams.training || !cparams.flash_attn || kvt == nullptr || inp_kpool == nullptr ||
            (inp->tiers_mode != 1 && inp->tiers_mode != 2) || !kvt->has_tiers(il) ||
            inp->tier_idxs.size() != kvt->n_tiers() || inp->tier_slots.size() != kvt->n_tiers() ||
            inp->tier_cells.size() != kvt->n_tiers()) {
        return 0;
    }
    // Lamplight 0543: the gather and overlay ways were written for one slot table and the
    // full mask; with several slot tables (0420) or row lists (0444) QSA reads the main cache only (words still go into
    // the rings)
    if (inp_kpool->pool_idxs->ne[2] != 1 || inp_kpool->n_group > 0) {
        return 0;
    }
    static const int force = [] {
        const char * e = getenv("LLAMA_KV_TIERS_QSA");
        return e == nullptr ? 0 : strcmp(e, "gather") == 0 ? 1 : strcmp(e, "overlay") == 0 ? 2 : 0;
    }();
    static const int64_t round_max = [] {
        const char * e = getenv("LLAMA_KV_TIERS_QSA_ROUND");
        return e != nullptr && atoll(e) > 0 ? std::min<int64_t>(atoll(e), 64) : 8;
    }();
    static const int64_t overlay_max = [] {
        const char * e = getenv("LLAMA_KV_TIERS_QSA_OVERLAY");
        return e != nullptr && atoll(e) >= 0 ? atoll(e) : 65536;
    }();
    if (force != 0) {
        return force;
    }
    if (n_tokens <= round_max) {
        return 1;
    }
    if ((int64_t) inp_kpool->n_kv <= overlay_max) {
        return 2;
    }
    if (kvt->tiers_first(9)) {
        LLAMA_LOG_INFO("%s: Progressive Memory: QSA: a batch of more than %" PRId64 " words in a chat past %" PRId64 " cells reads the main "
            "cache (its words still go into the rings; LLAMA_KV_TIERS_QSA_ROUND / _OVERLAY)\n", __func__, round_max, overlay_max);
    }
    return 0;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il,
        qsa_gather *                            gather) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    // Lamplight 0420: S slot tables of P pools; the step's tokens are S slot-major runs of n_tps (S = 1: one table)
    const int64_t n_slot  = inp_kpool->pool_idxs->ne[2];
    const int64_t P       = inp_kpool->pool_idxs->ne[1];
    const int64_t n_tps   = n_tokens / n_slot;
    GGML_ASSERT(P*n_slot == n_pool && n_tps*n_slot == n_tokens);
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_4d(ctx0, pooled, idx_dim, 1, P, n_slot);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    // each slot's tokens against its own table: the op batches over dim 3 (S = 1: every token against every pool)
    ggml_tensor * score = n_slot == 1 ?
        ggml_lightning_indexer(ctx0, q, ggml_reshape_3d(ctx0, pooled, idx_dim, 1, P), weights, inp_kpool->pool_mask) :
        ggml_lightning_indexer(ctx0, ggml_reshape_4d(ctx0, q, idx_dim, n_idx_h, n_tps, n_slot), pooled,
            ggml_reshape_4d(ctx0, weights, n_idx_h, n_tps, 1, n_slot),
            ggml_reshape_4d(ctx0, inp_kpool->pool_mask, P, n_tps, 1, n_slot)); // [P, n_tps, 1, S]
    ggml_tensor * score4 = score;
    score = ggml_reshape_2d(ctx0, score, P, n_tokens); // [P, n_tokens]
    res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(P, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // Lamplight 0543: Progressive Memory gathers the picked cells instead of masking the whole cache (see build_attn_qsa)
    if (gather != nullptr) {
        ggml_tensor * gi = ggml_get_rows(ctx0, inp_kpool->pool_idxs, ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens));
        gi = ggml_reshape_2d(ctx0, gi, kpool*n_top_pool, n_tokens);
        gi = ggml_concat(ctx0, gi, inp_kpool->tail_idxs, 0);                      // [n_sel, n_tokens]
        const int64_t n_sel = gi->ne[0];
        GGML_ASSERT(n_sel == inp_kpool->n_sel && gather->n >= n_sel && gather->n % 256 == 0);
        // the same liveness as the mask below: a picked pool lives when visible, a tail cell unless it is the sentinel
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k);
        ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
        ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
        live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) inp_kpool->n_kv), 0.0f, 1.0f);
        ggml_tensor * live  = ggml_concat(ctx0, live_pool, live_tail, 0);         // [n_sel, n_tokens]
        // a dead slot reads cell 0 (a real word, never NaN) under a -inf mask
        ggml_tensor * idx_f = ggml_mul(ctx0, ggml_cast(ctx0, gi, GGML_TYPE_F32), live);
        if (gather->n > n_sel) {
            ggml_tensor * pad = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, gather->n - n_sel, n_tokens), 0.0f);
            idx_f = ggml_concat(ctx0, idx_f, pad, 0);
            live  = ggml_concat(ctx0, live,  pad, 0);
        }
        // one spare entry (cell 0) past the end: the row a ring writes to when it doesn't hold the cell
        idx_f = ggml_concat(ctx0, ggml_reshape_1d(ctx0, idx_f, gather->n*n_tokens),
                ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 0.0f), 0);
        gather->idxs_ext = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);
        gather->idxs = ggml_view_1d(ctx0, gather->idxs_ext, gather->n*n_tokens, 0);
        // 0 for a live slot, -1e30 (-inf once in f16) for a dead one
        gather->mask = ggml_cast(ctx0, ggml_scale_bias(ctx0, live, 1e30f, -1e30f), GGML_TYPE_F16);
        gather->mask = ggml_reshape_4d(ctx0, gather->mask, gather->n, 1, 1, n_tokens);
        cb(gather->idxs, "indexer_gather", il);
        return nullptr;
    }

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group, kpool*P, kpool - 1);

        // a slot's tokens pick from its own table (0420), so the groups stay within a slot: every op batches over dim 3
        ggml_tensor * top_k4 = n_slot == 1 ? top_k : ggml_reshape_4d(ctx0, ggml_cont(ctx0, top_k), n_top_pool, n_tps, 1, n_slot);
        ggml_tensor * tail4  = n_slot == 1 ? inp_kpool->tail_idxs : ggml_reshape_4d(ctx0, inp_kpool->tail_idxs, kpool - 1, n_tps, 1, n_slot);
        ggml_tensor * score_ = n_slot == 1 ? score : score4;

        *sel_rows = qsa_top_k_rows(ctx0, top_k4, score_, inp_kpool->pool_idxs, tail4,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups, 1, S]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k4, score_, inp_kpool->pool_idxs, tail4,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group, 1, S]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_QSA_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_QSA_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        // a token's picks index its slot's table (0420: pool_idxs has one table per slot, by dim 3 of top_k)
        ggml_tensor * sel = n_slot == 1 ?
            ggml_top_k_mask(ctx0, keep, top_k, score, ggml_reshape_2d(ctx0, inp_kpool->pool_idxs, kpool, P), inp_kpool->tail_idxs) :
            ggml_top_k_mask(ctx0, keep, ggml_reshape_4d(ctx0, ggml_cont(ctx0, top_k), n_top_pool, n_tps, 1, n_slot), score4,
                inp_kpool->pool_idxs, ggml_reshape_4d(ctx0, inp_kpool->tail_idxs, kpool - 1, n_tps, 1, n_slot));
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        sel = ggml_reshape_2d(ctx0, sel, inp_kpool->n_kv, n_tokens); // [n_kv, n_tokens]
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    // a slot's picks index its own table (0420), batched by slot: [kpool, n_top_pool*n_tps, S]
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_2d(ctx0, top_k, n_top_pool*n_tps, n_slot)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, P, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il,
        const qsa_gather *        gather,
        int                       tiers_way) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // Lamplight 0543: Progressive Memory (LLAMA_KV_TIERS) keeps the newest words again in sharper rings
    const llama_kv_cache * kvt = mctx_cur->get_kv();
    const bool tiered = !cparams.training && inp->tiers_mode > 0 && kvt != nullptr && kvt->has_tiers(il) &&
            inp->tier_idxs.size() == kvt->n_tiers();

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        if (tiered) {
            mctx_cur->split_write_begin(); // the rings get this word too, so they stay current
        }
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        if (tiered) {
            mctx_cur->split_write_end();
        }
        // every word also goes into each tier's ring, from the same full-precision (turned) K and V
        for (uint32_t t = 0; tiered && t < kvt->n_tiers(); ++t) {
            ggml_build_forward_expand(gf, kvt->cpy_k_tier(ctx0, k_cur, inp->tier_idxs[t], il, t));
            ggml_build_forward_expand(gf, kvt->cpy_v_tier(ctx0, v_cur, inp->tier_idxs[t], il, t));
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);
    ggml_tensor * cur = nullptr;

    // a cache view as rows of one cell each (all heads), for get_rows/set_rows
    auto cell_rows = [&](ggml_tensor * t4) {
        GGML_ASSERT(t4->ne[3] == 1 && t4->nb[1]*t4->ne[1] == t4->nb[2]);
        return ggml_view_2d(ctx0, t4, t4->ne[0]*t4->ne[1], t4->ne[2], t4->nb[2], 0);
    };

    if (tiered && tiers_way == 1 && gather != nullptr && gather->idxs != nullptr) {
        // gather: read just the cells QSA picked, each from the sharpest copy that holds it. Per tier, a map from
        // cell to ring slot (built once a graph, from the same slot/cell lists the overlay uses). One attention per
        // word over its own cells, each word a stream of its own.
        const int64_t n_kv = mctx_cur->get_n_kv();
        if (qsa_tier_maps.empty()) {
            for (uint32_t t = 0; t < kvt->n_tiers(); ++t) {
                ggml_tensor * m  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_kv), -1.0f);
                ggml_tensor * sl = ggml_cast(ctx0, inp->tier_slots[t], GGML_TYPE_F32);
                sl = ggml_reshape_2d(ctx0, sl, 1, sl->ne[0]);
                m = ggml_set_rows(ctx0, m, sl, inp->tier_cells[t]);
                ggml_format_name(m, "qsa_tier%u_map", t);
                qsa_tier_maps.push_back(m);
            }
        }
        GGML_ASSERT(qsa_tier_maps.size() == kvt->n_tiers() && qsa_tier_maps[0]->ne[1] == n_kv);
        const int64_t N = gather->idxs->ne[0];
        // per tier, where each picked cell's ring row goes: row j when the ring holds the cell (the sharpest is written
        // last, so it wins), else the spare row N
        ggml_tensor * iota = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, N), 1.0f)), 1.0f, -1.0f);
        std::vector<ggml_tensor *> slot(kvt->n_tiers()), dest(kvt->n_tiers());
        for (uint32_t t = 0; t < kvt->n_tiers(); ++t) {
            ggml_tensor * s   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, qsa_tier_maps[t], gather->idxs), N); // F32 [N], -1 none
            ggml_tensor * has = ggml_clamp(ctx0, ggml_scale_bias(ctx0, s, 1.0f, 1.0f), 0.0f, 1.0f);
            slot[t] = ggml_cast(ctx0, ggml_clamp(ctx0, s, 0.0f, (float) (kvt->tier_ring(t) - 1)), GGML_TYPE_I32);
            // N + has*(j - N): j or N, small whole numbers, exact in f32
            dest[t] = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, iota, 1.0f, -(float) N), has), 1.0f, (float) N), GGML_TYPE_I32);
        }
        // the picked cells from the main cache, then each ring's rows written over them, widest first; a picked row is
        // copied, never mixed, so nothing is rounded on the way and a stale ring row never reaches the attention
        auto read = [&](ggml_tensor * main4, bool is_k) {
            ggml_tensor * g = ggml_get_rows(ctx0, cell_rows(main4), gather->idxs_ext);      // F32 [D, N + 1]
            for (int t = (int) kvt->n_tiers() - 1; t >= 0; --t) {
                ggml_tensor * ring = is_k ? kvt->get_k_tier(ctx0, il, t) : kvt->get_v_tier(ctx0, il, t);
                g = ggml_set_rows(ctx0, g, ggml_get_rows(ctx0, cell_rows(ring), slot[t]), dest[t]);
            }
            ggml_tensor * f = ggml_cast(ctx0, ggml_view_2d(ctx0, g, g->ne[0], N, g->nb[1], 0), GGML_TYPE_F16); // [D, N]
            return ggml_reshape_4d(ctx0, f, main4->ne[0], main4->ne[1], gather->n, N/gather->n);
        };
        ggml_tensor * kg = read(k, true);
        ggml_tensor * vg = read(v, false);
        cb(kg, "qsa_tiers_k", il);
        cb(vg, "qsa_tiers_v", il);
        // each word is its own stream over its own picked cells
        cur = build_attn_mha(q, kg, vg, nullptr, gather->mask, nullptr, nullptr, nullptr, 0, kq_scale, il);
        if (kvt->tiers_first(8)) {
            LLAMA_LOG_INFO("%s: Progressive Memory: QSA picks its cells, then reads each from the sharpest copy that holds it\n", __func__);
        }
    } else if (sel_rows) {
        // Lamplight 0444: one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_slot   = sel_rows->ne[3];
        const int64_t n_grp    = sel_rows->ne[1];
        const int64_t n_group  = sel->ne[1]/n_grp;
        const int64_t n_tps    = q->ne[2]/n_slot;
        const int64_t n_pad    = n_group*n_grp - n_tps;
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*n_grp && n_tps*n_slot == q->ne[2]);
        sel      = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, n_grp*n_slot);
        sel_rows = ggml_reshape_2d(ctx0, sel_rows, sel_rows->ne[0], n_grp*n_slot);
        cb(sel, "kq_mask_qsa", il);

        // pad each slot's queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, ggml_reshape_4d(ctx0, q, q->ne[0], q->ne[1], n_tps, n_slot), 0, 0, n_pad, 0);
        q = ggml_reshape_3d(ctx0, q, q->ne[0], q->ne[1], n_group*n_grp*n_slot);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, nullptr, sel, sel_rows, nullptr, nullptr, 0, kq_scale, il, nullptr, LLM_FUSED_OP_QSA_ROWS);
        cur = ggml_view_3d(ctx0, cur, cur->ne[0], n_tps, n_slot, cur->nb[1], n_group*n_grp*cur->nb[1], 0);
        cur = n_slot == 1 ? ggml_reshape_2d(ctx0, cur, cur->ne[0], n_tps) : ggml_cont_2d(ctx0, cur, cur->ne[0], n_tps*n_slot);
    } else {
        if (tiered && tiers_way == 2 && inp->tier_slots.size() == kvt->n_tiers()) {
            // overlay (a big batch): read the main cache as f16 and lay each ring's copies of the newest words over
            // it, the widest first so the sharpest wins, as plain attention does (Lamplight 0039)
            const int64_t n_kv = mctx_cur->get_n_kv();
            auto overlay = [&](ggml_tensor * main4, bool is_k) {
                ggml_tensor * f = ggml_cast(ctx0, main4, GGML_TYPE_F16);
                f = ggml_reshape_2d(ctx0, f, f->ne[0]*f->ne[1], f->ne[2]);
                for (int t = (int) kvt->n_tiers() - 1; t >= 0; --t) {
                    ggml_tensor * ring = is_k ? kvt->get_k_tier(ctx0, il, t) : kvt->get_v_tier(ctx0, il, t);
                    f = ggml_set_rows(ctx0, f, ggml_get_rows(ctx0, cell_rows(ring), inp->tier_slots[t]), inp->tier_cells[t]);
                }
                return ggml_reshape_4d(ctx0, f, main4->ne[0], main4->ne[1], n_kv, 1);
            };
            k = overlay(k, true);
            v = overlay(v, false);
            cb(k, "qsa_tiers_k", il);
            cb(v, "qsa_tiers_v", il);
            inp->tiers_used = std::max(inp->tiers_used, 2);
        } else if (tiered && inp->tiers_mode == 3) {
            inp->tiers_used = std::max(inp->tiers_used, 3); // a batch past the slack reads the main cache
        }

        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // Lamplight 0543: with Progressive Memory, QSA may gather its picked cells instead of masking the cache
    const int tiers_way = qsa ? qsa_tiers_way(inp, inp_kpool, il) : 0;
    qsa_gather gather;
    gather.n = GGML_PAD((int64_t) (inp_kpool ? inp_kpool->n_sel : 0), 256);

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il, tiers_way == 1 ? &gather : nullptr) : nullptr;

    // each query head packs the query and the gate together: Q is [ (n_embd_head * 2) * n_head, n_tokens ]
    // Lamplight 0459 (upstream #33853): through build_qkv, so a file with one packed Q, K, V weight works too
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il, &gather, tiers_way);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Lamplight 0192: a dense block has no router
    if (model.layers[il].ffn_gate_inp == nullptr && model.layers[il].ffn_up != nullptr) {
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    const llm_graph_moe_latent latent = { model.layers[il].ffn_latent_down, model.layers[il].ffn_latent_up, model.layers[il].ffn_latent_group }; // Lamplight 0658

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s,
            nullptr, nullptr, 1e-5f,
            latent.down != nullptr ? &latent : nullptr);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * keep = nullptr;   // Lamplight 0305: F32 [1, ple_n_heads * n_tokens], 1 or 0 per lookup (LLAMA_TABLE_KEEP)
    ggml_tensor * rows2  = nullptr; // Lamplight 0331: I32 [ple2_n_heads * n_tokens], the second head's table rows
    ggml_tensor * cover2 = nullptr; // Lamplight 0331: F32 [1, ple2_n_heads * n_tokens], 1 when its whole n-gram is covered

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<float> keep_val;
    std::vector<int32_t> idx2;
    std::vector<float>   cover_val;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);
    if (rows2) {
        idx2.assign(hparams.ple2_n_heads * n_tokens, 0);
        cover_val.assign(hparams.ple2_n_heads * n_tokens, 0.0f);
    }

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }

        // Lamplight 0331: the second head hashes the last ple2_ngram_size tokens into its own slots; it adds anything only
        // when every one of those tokens is covered (a cut or a missing token reads as EOS, normally not covered)
        if (rows2) {
            const int64_t m  = hparams.ple2_ngram_size;
            const int64_t n2 = hparams.ple2_n_heads;
            const auto & mask = model.ple2_mask_host;
            bool covered = true;
            uint64_t mixed = 0;
            for (int64_t j = 0; j < m; ++j) {
                const int64_t t = ctx[j];
                covered = covered && t >= 0 && (size_t) t < mask.size() && mask[t] != 0;
                mixed = j == 0 ? (uint64_t) t * hparams.ple2_layer_multipliers[0] : mixed ^ ((uint64_t) t * hparams.ple2_layer_multipliers[j]);
            }
            for (int64_t h = 0; h < n2; ++h) {
                const uint32_t slot = (uint32_t) (mixed % hparams.ple2_head_slots[h]) + hparams.ple2_head_offsets[h];
                idx2[i * n2 + h]      = model.ple2_table ? (int32_t) slot : model.ple2_rows_host[slot]; // 0334: own table
                cover_val[i * n2 + h] = covered ? 1.0f : 0.0f;
            }
        }
    }

    // Lamplight 0305 (A11b): count the rows the hash picked, before any mask
    if (model.per_layer_tok_embd_count) {
        model.per_layer_tok_embd_count->add(idx.data(), idx.size());
    }

    // Lamplight 0305: a dropped row reads the fill row (a kept one, so a table window never reads it for nothing) and is
    // then multiplied by 0; a kept one by 1, which leaves it exactly as it was
    // Lamplight 0331: a first-head lookup that lands on a row the second head owns reads zeros too (kept id, times 0), so
    // other n-grams never read the trained rows
    if (keep) {
        const llama_table_keep * tk = model.per_layer_tok_embd_keep.get();
        const auto & hidden = model.ple2_hidden;
        keep_val.resize(idx.size());
        uint64_t dropped = 0;
        for (size_t j = 0; j < idx.size(); ++j) {
            const int32_t r = idx[j];
            const bool hid = !hidden.empty() && ((hidden[r >> 6] >> (r & 63)) & 1);
            const bool k   = !tk || tk->kept(r);
            keep_val[j] = (k && !hid) ? 1.0f : 0.0f;
            if (!k) {
                idx[j] = tk->fill_row;
                ++dropped;
            }
        }
        if (tk) {
            tk->n_looked  += idx.size();
            tk->n_dropped += dropped;
        }
        ggml_backend_tensor_set(keep, keep_val.data(), 0, keep_val.size()*sizeof(float));
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            if (rows2 && !model.ple2_table) { // one call, so a table window holds both heads' rows at once
                std::vector<int32_t> all(idx);
                all.insert(all.end(), idx2.begin(), idx2.end());
                llama_prefetch_rows(ple, all.data(), all.size());
            } else {
                llama_prefetch_rows(ple, idx.data(), idx.size());
            }
        }
    }
    if (rows2) {
        ggml_backend_tensor_set(rows2,  idx2.data(),      0, idx2.size()*sizeof(int32_t));
        ggml_backend_tensor_set(cover2, cover_val.data(), 0, cover_val.size()*sizeof(float));
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    if (model.per_layer_tok_embd_keep || !model.ple2_hidden.empty()) {
        ple_inp->keep = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_heads * n_tokens);
        ggml_set_input(ple_inp->keep);
    }
    ggml_tensor * keep = ple_inp->keep;
    // Lamplight 0331: the second head's rows and cover
    const int64_t n2 = hparams.ple2_n_heads;
    if (n2 > 0 && !model.ple2_mask_host.empty()) {
        ple_inp->rows2 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n2 * n_tokens);
        ggml_set_input(ple_inp->rows2);
        ple_inp->cover2 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n2 * n_tokens);
        ggml_set_input(ple_inp->cover2);
    }
    ggml_tensor * rows2  = ple_inp->rows2;
    ggml_tensor * cover2 = ple_inp->cover2;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    if (keep) {
        emb = ggml_mul(ctx0, emb, keep); // Lamplight 0305: dropped rows read as zeros
    }
    ple2_emb = nullptr;
    if (rows2) {
        // Lamplight 0334: the head's own table (any type get_rows reads, e.g. Q8_0) or freed rows of the first head's
        ggml_tensor * e2 = ggml_get_rows(ctx0, model.ple2_table ? model.ple2_table : model.per_layer_tok_embd, rows2);
        if (!model.ple2_table && model.per_layer_tok_embd_s) {
            e2 = ggml_scale(ctx0, e2, model.per_layer_tok_embd_scale);
        }
        e2 = ggml_mul(ctx0, e2, cover2);
        ple2_emb = ggml_reshape_2d(ctx0, e2, hparams.ple_head_dim * n2, n_tokens);
        cb(ple2_emb, "ple2_embd", -1);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // Lamplight 0191 (Avalon 64d4edd3): with LLAMA_PLE_GATE_FIRST=1 the gate is queued here, before the value is
    // broadcast. The walk of the graph would otherwise place the broadcast (one row per hc stream a token) first, alive
    // for nothing while the key and the query are, which can raise a prompt's compute buffer. The same nodes, their order
    // alone. Off until a real brain on our cards shows a smaller buffer
    static const bool gate_first = getenv("LLAMA_PLE_GATE_FIRST") && atoi(getenv("LLAMA_PLE_GATE_FIRST")) != 0;
    if (gate_first) {
        ggml_build_forward_expand(gf, gate);
    }

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;
    // Lamplight 0190: an F16/BF16 kernel is cast to F32 first (a few KiB a layer), so the matmul keeps the
    // activations in F32 and the words match the old sum of shifted copies; upstream #33380 feeds the file type
    // straight in, which rounds the activations to F16 on CPU and in cuBLAS. LLAMA_PLE_CONV_F32=0: upstream's way
    static const bool ple_conv_f32 = !getenv("LLAMA_PLE_CONV_F32") || atoi(getenv("LLAMA_PLE_CONV_F32")) != 0;
    if (ple_conv_f32 && w->type != GGML_TYPE_F32) {
        w = ggml_cast(ctx0, w, GGML_TYPE_F32);
    }

    // Lamplight 0412: in a tree round every row is a conv of its own over its ancestors: [hist + 1, hc_dim, n_tokens]
    const int64_t n_out = padded->ne[0] - hist;
    const int64_t n_run = padded->ne[2];
    GGML_ASSERT(n_out*n_run == n_seq_tokens*n_seqs);

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_run);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_out, hc_dim, n_run);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// Lamplight 0331 / 0333 (word-table model 1b): gate_il * proj_il(second-head rows), added to every hc stream of layer il's
// input. The rows are looked up once per token (build_inp_ple) and shared by every listed layer; a gate of zeros adds exact
// zeros, so the words are the first head's alone
ggml_tensor * llama_model_qwen4exp::graph::build_ple2_add(ggml_tensor * res_hc, int il) {
    const auto & layer = model.layers[il];
    if (!ple2_emb || !layer.ple2_proj || !layer.ple2_gate) {
        return res_hc;
    }
    const int64_t n_tokens = res_hc->ne[2];
    ggml_tensor * p = build_lora_mm(layer.ple2_proj, ple2_emb);   // [n_embd, T]
    p = ggml_mul(ctx0, p, layer.ple2_gate);
    cb(p, "ple2_add", il);
    return ggml_add(ctx0, res_hc, ggml_reshape_3d(ctx0, p, n_embd, 1, n_tokens));
}
