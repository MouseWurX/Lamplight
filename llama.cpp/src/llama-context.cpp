#include "llama-context.h"
#include "llama-load-stream.h" // Lamplight 0200

#include <deque>
#include <map>

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-moe-focus.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "models/models.h"
#include "llama-memory-hybrid.h"
#include "llama-expert-tiers.h"
#include "llama-ext.h"
#include "llama-prompt-prefetch.h" // Lamplight 0344
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <condition_variable>
#include <mutex>
#include <thread>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_qsa_rows_probe = { // Lamplight 0444
    /*.op               =*/ LLM_FUSED_OP_QSA_ROWS,
    /*.name             =*/ "attention over the picked cells",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// Lamplight 0536 fill-slow-scratch: ggml-cuda has no batch kernel (MMQ) for a few squeezed types, IQ1_M among them. A read
// through such experts sorts its rows by expert into scratch taken from the card's pool (ggml_cuda_mul_mat_id, the path that
// syncs): the rows in and out as F32, then one expert and its rows as F16. Keep the list in step with ggml_cuda_should_use_mmq.
static bool moe_slow_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return false;
        default:
            return ggml_is_quantized(t);
    }
}

// the most scratch one such step of the graph takes; the pool reuses it from step to step
static size_t moe_slow_scratch(ggml_cgraph * gf) {
    size_t res = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->op != GGML_OP_MUL_MAT_ID || !moe_slow_type(t->src[0]->type)) {
            continue;
        }
        const ggml_tensor * w    = t->src[0];
        const size_t        n_in = w->ne[0], n_out = w->ne[1], n_tok = t->ne[2], n_row = t->ne[1]*n_tok;
        const size_t sorted = n_row*(n_in + n_out)*sizeof(float) + 2*n_row*sizeof(int32_t);
        const size_t one    = (n_in*n_out + n_tok*(n_in + n_out))*sizeof(ggml_fp16_t); // at worst every word picks it
        res = std::max(res, sorted + one);
    }
    return res;
}

// CUDA only; LLAMA_MOE_CACHE_FILL_SCRATCH=0 turns it off, 1 counts it on any card (the engine test)
static bool moe_slow_scratch_on(ggml_backend_dev_t dev) {
    const char * e = getenv("LLAMA_MOE_CACHE_FILL_SCRATCH");
    if (e != nullptr && *e != 0) {
        return atoi(e) != 0;
    }
    return strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
}

// Lamplight 0634 chat-grow: how many tokens the chat memory has room for at first, 0 to make it whole. A guesser's follows
// its brain's (parent: that one's cells now, 0 if it has a fixed size)
static uint32_t grow_from(const llama_cparams & cparams, bool guesser, uint32_t parent, uint32_t * step) {
    const char * on = getenv("LLAMA_KV_GROW");
    if (on == nullptr || atoi(on) <= 0) {
        return 0;
    }
    auto env_u = [](const char * name, uint32_t def) {
        const char * v = getenv(name);
        return GGML_PAD(v != nullptr && atol(v) > 0 ? (uint32_t) std::min<long>(atol(v), 1 << 30) : def, 256u);
    };
    uint32_t from = env_u("LLAMA_KV_GROW_FROM", 65536);
    *step = env_u("LLAMA_KV_GROW_STEP", from);
    if (guesser) {
        from = parent;
    } else if (cparams.moe_cache_size == 0) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_KV_GROW NOT USED: there is no expert cache to lend the room to (--moe-cache-mib)\n", __func__);
        return 0;
    }
    if (from > 0) {
        from = std::max(from, GGML_PAD(cparams.n_ubatch, 256u)); // the working memory is measured with a full step in it
    }
    return from < cparams.n_ctx ? from : 0;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    emask(std::make_unique<llama_adapter_emask>()),
    dials(std::make_unique<llama_adapter_dials>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3);

    // Lamplight 0130: upstream turns the replay on for these brains; here it waits behind LLAMA_RS_REPLAY=1 (off unless
    // set) until Bob's held-out jobs show that guess-ahead on hybrid brains gives answers as good as with snapshots
    if (cparams.rs_replay) {
        const char * e = getenv("LLAMA_RS_REPLAY");
        if (e == nullptr || atoi(e) == 0) {
            cparams.rs_replay = false;
        }
    }
    cparams.tree_gdn = llama_tree_gdn_on(model.arch, cparams.rs_replay); // Lamplight 0260

    // Lamplight 0266 drafter-rings: a drafter (an MTP context, a DFlash/DSpine/DSpark or EAGLE draft) reads only the
    // last LLAMA_DRAFT_WINDOW positions, its memory a ring of that many (as FLYX's mtp_window and mtp_ring)
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_EAGLE3) {
        if (const char * w = getenv("LLAMA_DRAFT_WINDOW"); w != nullptr && atoi(w) > 0) {
            cparams.draft_window = (uint32_t) atoi(w);
        }
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;
    ctx_parent        = params.ctx_other; // Lamplight 0466: kept for every architecture

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_DFLY) { // Lamplight 0492
        if (params.ctx_other == nullptr) {
            throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
        }
        if (const char * why = static_cast<const llama_model_dfly &>(model).check_target(params.ctx_other)) {
            throw std::runtime_error(model.arch_name() + " can't guess here: " + why);
        }
        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;

            // the draft reads the target's embedding and lm_head with plain get_rows / mul_mat, which a trellis-coded
            // tensor does not support and a banded one (left null) does not have
            const llama_model * target = llama_get_model(params.ctx_other);
            auto shareable = [](const ggml_tensor * t) { return t != nullptr && !ggml_is_trellis_type(t->type); };
            if ((model.tok_embd == nullptr && !shareable(target->tok_embd)) ||
                (model.output   == nullptr && !shareable(target->output))) {
                throw std::runtime_error(model.arch_name() + " needs the target model's token embedding and output, "
                        "but the target has no plain one to share (missing, or trellis-coded)");
            }
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // Lamplight 0465 (upstream #29286): the draft reads the concatenated target layer features
        if (model.arch == LLM_ARCH_DFLASH && params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd_layer_inp();
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // Lamplight 0025: LLAMA_KQ_MASK_BUILD=1 makes the attention mask in the graph from positions (off by default;
    // never for ALiBi brains, whose mask holds distances, not just 0 or -inf)
    // Lamplight 0026: LLAMA_KQ_MASK_POS=1: no mask table at all with flash attention (off by default; same rules)
    if (const char * mp = getenv("LLAMA_KQ_MASK_POS"); mp != nullptr && atoi(mp) > 0) {
        if (model.hparams.use_alibi) {
            LLAMA_LOG_WARN("%s: LLAMA_KQ_MASK_POS NOT USED: this brain uses ALiBi\n", __func__);
        } else {
            cparams.kq_mask_pos = true; // checked against the devices below
        }
        // Lamplight 0364: Mistral Nano 5's indexer and its top-k mask read the mask table itself (cells x words), which
        // 0026 replaces with a list of positions; GUPPI sets the key on CUDA and the processor (npc run 1, Dec 20: an
        // assert at load, ggml_lightning_indexer mask->ne[0] == k->ne[2])
        if (cparams.kq_mask_pos && (model.arch == LLM_ARCH_NEMOCHONK || model.arch == LLM_ARCH_KIMI_K31 ||
                model.arch == LLM_ARCH_HY_V4_FLASH)) { // Kimi K3.1's and Hy4 flash's indexers too
            LLAMA_LOG_INFO("%s: LLAMA_KQ_MASK_POS not used: this brain's indexer reads the mask table\n", __func__);
            cparams.kq_mask_pos = false;
        }
    }
    if (const char * mb = getenv("LLAMA_KQ_MASK_BUILD"); mb != nullptr && atoi(mb) > 0) {
        if (model.hparams.use_alibi) {
            LLAMA_LOG_WARN("%s: LLAMA_KQ_MASK_BUILD NOT USED: this brain uses ALiBi\n", __func__);
        } else {
            cparams.kq_mask_build = true;
        }
    }

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE && getenv("LLAMA_KV_TIERS") == nullptr) { // Lamplight 0039: Progressive Memory needs the plain mask
            cparams.auto_fkvr = cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK; // NemoChonk: its sparse mask needs the plain mask
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }

        // Lamplight 0444: the lists index one K/V stream, so a chat memory split per slot keeps the mask
        const char * LLAMA_QSA_ROWS = getenv("LLAMA_QSA_ROWS");
        cparams.qsa_rows = false;
        cparams.auto_fqr = LLAMA_QSA_ROWS && atoi(LLAMA_QSA_ROWS) != 0 && model.arch == LLM_ARCH_QWEN4EXP &&
            hparams.indexer_kpool > 0 && getenv("LLAMA_KV_TIERS") == nullptr && (cparams.kv_unified || cparams.n_seq_max == 1);
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }

        // Lamplight 0416
        if (const char * v = getenv("LLAMA_GRAPH_SLOTS")) {
            graph_slots.resize(std::min(std::max(atoi(v), 0), 32));
        }
        if (const char * v = getenv("LLAMA_MOE_DOORBELL")) {
            graph_slots_blocked = atoi(v) > 0;
        }
        if (const char * v = getenv("LLAMA_GRAPH_SLOTS_TOKENS")) {
            graph_slots_tokens = (uint32_t) std::min(std::max(atoi(v), 1), 64);
        }
        if (const char * v = getenv("LLAMA_GRAPH_TIMES")) {
            graph_times_every = std::max(atoi(v), 0);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // Lamplight 0552: a draft (MTP) context's graphs never reach the words, so with exact rounds on
        // (GGML_CUDA_EXACT_ROUNDS=1) its backends keep their fastest kernels; likewise a drafter brain's (DFlash, EAGLE-3)
        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_EAGLE3) {
            for (auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto * set_exact_fn = reg ? (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_exact_rounds") : nullptr;
                if (set_exact_fn) {
                    set_exact_fn(backend.get(), false);
                }
            }
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // Lamplight 0643: a sliding window is made with room for one reading step. Borrowed steps (0048) grow past the step it
        // is made with here, and each such read failed first ("n_tokens = 3496 > size = 2304") and was then read in pieces.
        // The window now has room for the biggest step borrowing may take, as long as that costs LLAMA_KV_WINDOW_STEP MiB
        // or less (256; 0: the window and the steps as before), and borrowing stops at the step it has room for
        llama_cparams cparams_mem = cparams;
        const char *  ws_env  = getenv("LLAMA_KV_WINDOW_STEP");
        const int64_t ws_mib  = ws_env != nullptr && *ws_env ? atoll(ws_env) : 256;
        const char *  bo_env  = getenv("LLAMA_MOE_CACHE_BORROW");
        const uint32_t n_win  = hparams.n_swa*(cparams.kv_unified ? cparams.n_seq_max : 1);
        if (ws_mib > 0 && bo_env != nullptr && atoi(bo_env) > 0 && cparams.moe_cache_size > 0 && hparams.n_swa > 0 &&
                hparams.swa_type != LLAMA_SWA_TYPE_NONE && !params.swa_full && n_win + cparams.n_ubatch < cparams.n_ctx_seq) {
            uint32_t want = 16384;
            if (const char * bu = getenv("LLAMA_MOE_CACHE_BORROW_UB"); bu != nullptr && atol(bu) > 0) {
                want = (uint32_t) atol(bu);
            }
            want = std::max(std::min({ want, cparams.n_batch, cparams.n_ctx }), cparams.n_ubatch);
            size_t cell = 0;
            for (uint32_t il = 0; il < hparams.n_layer(); il++) {
                if (hparams.is_swa(il)) {
                    cell += ggml_row_size(params.type_k, hparams.n_embd_k_gqa(il)) + ggml_row_size(params.type_v, hparams.n_embd_v_gqa(il));
                }
            }
            cell *= cparams.kv_unified ? 1 : cparams.n_seq_max;
            uint32_t ub = cparams.n_ubatch;
            while (ub < want && (std::min(2*ub, want) - cparams.n_ubatch)*cell <= (size_t) ws_mib*1024*1024) {
                ub = std::min(2*ub, want);
            }
            cparams.window_ub    = ub;
            cparams_mem.n_ubatch = ub;
            LLAMA_LOG_INFO("%s: sliding window: room for reading steps up to %u (own step %u, %.1f MiB more; LLAMA_KV_WINDOW_STEP=0 off)\n",
                    __func__, ub, cparams.n_ubatch, (ub - cparams.n_ubatch)*cell/1048576.0);
        }

        // Lamplight 0634 chat-grow (LLAMA_KV_GROW=1, off unless set)
        const uint32_t from = grow_from(cparams, ctx_parent != nullptr,
                ctx_parent != nullptr && ctx_parent->grow_max > 0 ? ctx_parent->memory->grow_size() : 0, &grow_step);
        if (from > 0) {
            cparams_mem.n_ctx     = from;
            cparams_mem.n_ctx_seq = from;
        }
        memory.reset(model.create_memory(params_mem, cparams_mem));
        if (from > 0) {
            const char * why = !memory ? "this brain keeps none" : model.n_devices() > 1 ? "the brain is on more than one card" : memory->grow_refuse(cparams.n_ctx);
            if (why == nullptr) {
                grow_max   = cparams.n_ctx;
                grow_first = from;
                memory->grow_ask([this](uint32_t need) { grow_root()->grow_room(need, false); });
                LLAMA_LOG_INFO("%s: the chat memory starts with room for %u tokens and grows up to %u when the chat needs it (LLAMA_KV_GROW=1)\n",
                        __func__, from, grow_max);
            } else {
                LLAMA_LOG_WARN("%s: !!! LLAMA_KV_GROW NOT USED, the chat memory is made for all %u tokens now: %s\n", __func__, cparams.n_ctx, why);
                grow_make_whole(params);
            }
        }
        if (ctx_parent != nullptr && ctx_parent->grow_max > 0 && grow_max == 0 && memory && memory->grow_shares()) {
            // this context reads the parent's cells or tensors, which must stay where they are from now on
            if (!ctx_parent->grow_to(ctx_parent->grow_max)) {
                throw std::runtime_error("no room for the whole chat memory, which another context shares");
            }
            ctx_parent->grow_max = 0;
            grow_make_whole(params);
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.n_layer_physical() &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // Lamplight 0027: with the KV cache in RAM (-nkvo) attention runs on the processor, the scheduler cuts the
        // graph differently and the expert picks can land in the same split as the cache's lookup, which the cache
        // can't handle (it aborted at warm-up). Refuse it here, plainly, and load without the cache.
        // Lamplight 0139: coded experts (ggml_trellis_mul_mat_id) have no copy-cache path yet
        if (cparams.moe_cache_size > 0 && model.trellis.experts) {
            LLAMA_LOG_WARN("%s: MoE cache NOT USED: the experts are trellis-coded (NariQ); loading without it\n", __func__);
            cparams.moe_cache_size = 0;
        }
        if (cparams.moe_cache_size > 0 && !cparams.offload_kqv) {
            LLAMA_LOG_WARN("%s: MoE cache NOT USED: it doesn't work with the KV cache in RAM (-nkvo); loading without it\n", __func__);
            cparams.moe_cache_size = 0;
        }

        // Lamplight 0061: LLAMA_MOE_CACHE_FILL=1 grows the cache into the card memory still free once the weights and
        // the chat memory are in, less LLAMA_MOE_CACHE_FILL_SPARE_MIB (default 512, for the working buffers made next
        // and the card's own pool). Never smaller than --moe-cache-mib. Only in the real load: the fit's measuring pass
        // (no_alloc) sees the size asked for, so the fit is unchanged and the cache takes what the fit left. Lossless.
        if (cparams.moe_cache_size > 0 && !model.no_alloc()) {
            if (const char * fill = getenv("LLAMA_MOE_CACHE_FILL"); fill != nullptr && atoi(fill) > 0) {
                size_t spare = 512ull*1024*1024;
                if (const char * sp = getenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB"); sp != nullptr && atof(sp) >= 0) {
                    spare = (size_t) (atof(sp)*1024*1024);
                }
                size_t free_all = 0;
                int n_dev = 0;
                for (ggml_backend_t b : backend_ptrs) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(b);
                    if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                        continue;
                    }
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    free_all += fr > spare ? fr - spare : 0;
                    n_dev++;
                }
                if (n_dev > 0 && free_all > cparams.moe_cache_size) {
                    LLAMA_LOG_INFO("%s: MoE cache fills the card: %.0f MiB instead of %.0f (free card memory less a %.0f MiB spare per card)\n", __func__,
                        free_all/1048576.0, cparams.moe_cache_size/1048576.0, spare/1048576.0);
                    moe_cache_fill_asked = cparams.moe_cache_size; // Lamplight 0072
                    moe_cache_fill_spare = spare;
                    moe_cache_fill_check = true;
                    cparams.moe_cache_size = free_all;
                } else {
                    LLAMA_LOG_INFO("%s: MoE cache fill: no more card memory free than the %.0f MiB asked for; kept\n", __func__, cparams.moe_cache_size/1048576.0);
                }
            }
        }

        // Lamplight 0070: stream ahead's zones (0059, 0067) come out of the copy cache in the real load, so the fit's
        // measuring pass (no_alloc) sees the same cache and places the same layers. Turning stream ahead on otherwise
        // meant a smaller --moe-cache-mib, the fit put one more layer on the card and the words changed (the test PC, Nov 23).
        if (cparams.moe_cache_size > 0 && !model.no_alloc()) {
            const char * sa = getenv("LLAMA_MOE_STREAM_AHEAD");
            if (sa != nullptr && atoi(sa) > 0) {
                auto mib_of = [](const char * name, int def) {
                    const char * v = getenv(name);
                    return v && *v ? std::clamp(atoi(v), 1, 16384) : def;
                };
                size_t zones = (size_t) mib_of("LLAMA_MOE_STREAM_AHEAD_MIB", 256) << 20;
                if (const char * nx = getenv("LLAMA_MOE_STREAM_NEXT"); nx != nullptr && atoi(nx) > 0) {
                    zones += (size_t) mib_of("LLAMA_MOE_STREAM_NEXT_MIB", 256) << 20;
                }
                const size_t keep = std::min(cparams.moe_cache_size/2, (size_t) 256 << 20); // the cache keeps at least this (or half)
                const size_t take = std::min(zones, cparams.moe_cache_size - keep);
                cparams.moe_cache_size -= take;
                LLAMA_LOG_INFO("%s: stream ahead: its zones take %.0f MiB out of the copy cache (now %.0f MiB), so the fit places the same layers\n",
                        __func__, take/1048576.0, cparams.moe_cache_size/1048576.0);
            }
        }
        llama_ram_register_open(model, backend_ptrs); // Lamplight 0109 (off unless LLAMA_MOE_REGISTER_RAM=1)
        ram_registered_open = true;
        if (cparams.moe_cache_size > 0 && model.hparams.n_expert_varies()) {
            // Lamplight 0312: the copy cache (and its drive tier) sizes every layer by one expert count
            LLAMA_LOG_WARN("%s: !!! MoE copy cache NOT USED: this brain's layers have different expert counts (a cut brain)\n", __func__);
            cparams.moe_cache_size = 0;
        }
        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);

            // Lamplight 0634: a cache that can't be made again at another size: the whole chat memory now, out of its part
            if (const char * why = grow_max > 0 ? moe_cache->remake_refuse() : nullptr; why != nullptr) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_KV_GROW NOT USED, the chat memory is made for all %u tokens now: %s\n", __func__, grow_max, why);
                const size_t more = memory->grow_bytes(grow_max) - memory->grow_bytes(memory->grow_size());
                moe_cache.reset();
                grow_make_whole(params);
                cparams.moe_cache_size -= std::min(cparams.moe_cache_size/2, more);
                moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
            }

            // Lamplight 0393: the RAM cache waits for the second stream before it gives RAM back mid-step
            moe_cache->set_ram_drain([](void * ud) { static_cast<llama_context *>(ud)->stream_ahead_drain(); }, this);

            // Lamplight 0527 (LLAMA_MOE_FOCUS=1): learn which experts matter, then stop streaming the others. The main
            // brain's own context only: a guesser's few layers are not worth it
            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                moe_focus = llama_moe_focus::make(model, moe_cache.get());
                if (llama_moe_standin::asked() && moe_focus == nullptr) { // Lamplight 0608
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_STANDIN=score NOT USED: it needs expert focus (LLAMA_MOE_FOCUS=1) on\n", __func__);
                }
            }

            // Lamplight 0022: LLAMA_MOE_CACHE_LEND=<tokens> lends the cache to prompt reading. Up to that many tokens a
            // decode reads with the cache in place, in working memory laid out for that step; a bigger decode frees the
            // cache, reads in steps of -ub, and the cache comes back (the same experts, uploaded again) when writing starts.
            // Off unless set; -ub must be bigger than it, and -b at least -ub, or nothing is ever lent. It is read in the
            // measuring pass too (no_alloc, used by --fit), so the fit sees the smaller step with the cache, not both at once.
            // Lamplight 0024: LLAMA_MOE_CACHE_READ_LAYERS=<tokens>: a longer decode reads with the cache holding whole
            // layers (they read on the card, nothing uploaded for them), back to the hot experts for writing. Off unless
            // set; not together with LLAMA_MOE_CACHE_LEND (that one frees the cache instead).
            // Lamplight 0048: LLAMA_MOE_CACHE_BORROW=1, reading steps above -ub (up to LLAMA_MOE_CACHE_BORROW_UB, default
            // 16384, at most -b) borrow the cache's coldest slots; the scheduler takes the card's working memory from the cache
            if (moe_cache->borrow_on()) {
                uint32_t max_ub = 16384;
                if (const char * bu = getenv("LLAMA_MOE_CACHE_BORROW_UB"); bu != nullptr && atol(bu) > 0) {
                    max_ub = (uint32_t) atol(bu);
                }
                max_ub = std::min({ max_ub, cparams.n_batch, cparams.n_ctx });
                if (cparams.window_ub > 0) {
                    max_ub = std::min(max_ub, cparams.window_ub); // Lamplight 0643
                }
                cparams.moe_cache_borrow        = true;
                cparams.moe_cache_borrow_own_ub = cparams.n_ubatch;
                cparams.moe_cache_borrow_max_ub = std::max(max_ub, cparams.n_ubatch);
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if (backend_ptrs[i] == moe_cache->borrow_backend()) {
                        cparams.moe_cache_borrow_real_buft = backend_buft[i];
                        backend_buft[i] = moe_cache->borrow_buft(backend_buft[i]);
                    }
                }
                LLAMA_LOG_INFO("%s: borrowed reading: own step %u, bigger steps up to %u borrow from the MoE cache (-b %u)\n",
                        __func__, cparams.moe_cache_borrow_own_ub, cparams.moe_cache_borrow_max_ub, cparams.n_batch);
                if (cparams.moe_cache_borrow_max_ub <= cparams.n_ubatch) {
                    LLAMA_LOG_WARN("%s: borrowed reading: no bigger step than -ub %u (raise -b to let it borrow)\n", __func__, cparams.n_ubatch);
                }
            }
            // Lamplight 0049: LLAMA_MOE_CACHE_TAIL=1 lends the chat memory past LLAMA_MOE_CACHE_TAIL_KEEP cells (default
            // 8192) to the cache as a shelf for evicted experts; the chat takes it back LLAMA_MOE_CACHE_TAIL_STEP cells
            // (default 8192) at a time as it grows
            if (moe_cache->tail_wanted()) {
                llama_kv_cache * kv = dynamic_cast<llama_kv_cache *>(memory.get());
                if (auto * h = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
                    kv = h->get_mem_attn();
                } else if (auto * w = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
                    kv = w->get_base();
                }
                auto env_u = [](const char * name, uint32_t def) {
                    const char * v = getenv(name);
                    return v != nullptr && atol(v) > 0 ? (uint32_t) atol(v) : def;
                };
                const uint32_t keep = GGML_PAD(std::max<uint32_t>(256, env_u("LLAMA_MOE_CACHE_TAIL_KEEP", 8192)), 256u);
                const uint32_t step = env_u("LLAMA_MOE_CACHE_TAIL_STEP", 8192);
                const char * why = kv == nullptr ? "this brain keeps no chat memory of that kind" : kv->tail_refuse();
                if (why != nullptr) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_TAIL NOT USED: %s\n", __func__, why);
                } else if (moe_cache->tail_attach(kv->tail_tensors(), kv->get_size(), std::min(keep, kv->get_size()))) {
                    llama_moe_cache * mc = moe_cache.get();
                    kv->tail_lend(keep, step, {
                        [mc](uint32_t from, uint32_t to) { mc->tail_take(from, to); },
                        [mc]() { mc->tail_lost(); },
                    });
                }
            }
            if (const char * rl = getenv("LLAMA_MOE_CACHE_READ_LAYERS"); rl != nullptr && *rl != '\0' && getenv("LLAMA_MOE_CACHE_LEND") == nullptr) {
                const long v = strtol(rl, nullptr, 10);
                if (v > 32) {
                    cparams.moe_cache_read_ub = (uint32_t) v;
                    LLAMA_LOG_INFO("%s: MoE cache holds whole layers for reads of more than %u tokens\n", __func__, cparams.moe_cache_read_ub);
                } else if (v != 0) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_READ_LAYERS=%s NOT USED: it must be over 32 tokens\n", __func__, rl);
                }
            }
            if (const char * lend = getenv("LLAMA_MOE_CACHE_LEND"); lend != nullptr && *lend != '\0') {
                const long v = strtol(lend, nullptr, 10);
                if (v > 32 && (uint32_t) v < cparams.n_ubatch) {
                    cparams.moe_cache_lend_ub = (uint32_t) v;
                    LLAMA_LOG_INFO("%s: MoE cache lent to prompt reading above %u tokens (reading step %u, %u with the cache)\n",
                            __func__, cparams.moe_cache_lend_ub, cparams.n_ubatch, cparams.moe_cache_lend_ub);
                } else if (v != 0) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_LEND=%s NOT USED: it must be over 32 and under the reading step (-ub %u)\n",
                            __func__, lend, cparams.n_ubatch);
                }
                if (cparams.moe_cache_lend_ub > 0) {
                    if (const char * behind = getenv("LLAMA_MOE_CACHE_LEND_BEHIND"); behind != nullptr && *behind != '\0') {
                        const long b = strtol(behind, nullptr, 10);
                        if (b > 0 && b <= 4096) {
                            cparams.moe_cache_lend_behind = (uint32_t) b;
                            LLAMA_LOG_INFO("%s: MoE cache refilled behind the writing, in use again from written token %u\n", __func__, cparams.moe_cache_lend_behind);
                        } else if (b != 0) {
                            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_LEND_BEHIND=%s NOT USED: it must be 1 to 4096 tokens\n", __func__, behind);
                        }
                    }
                }
            }
        }

        if (grow_max > 0 && !moe_cache && ctx_parent == nullptr) { // Lamplight 0634
            LLAMA_LOG_WARN("%s: !!! LLAMA_KV_GROW NOT USED, the chat memory is made for all %u tokens now: the expert cache is off\n", __func__, grow_max);
            grow_make_whole(params);
        }

        if (!model.no_alloc()) {
            llama_expert_tiers_pin_warm(model); // Lamplight 0020, off unless LLAMA_EXPERT_WARM_MIB is set
        }

        // Lamplight 0026: only the CUDA and CPU flash attention read position masks; with layers on any other
        // device (or split over several) the knob is dropped and the 0025 / stock mask is used
        if (cparams.kq_mask_pos) {
            ggml_backend_dev_t dev = model.dev_layer(0);
            bool ok = dev != nullptr;
            for (uint32_t il = 1; ok && il < model.hparams.n_layer(); ++il) {
                ok = model.dev_layer(il) == dev;
            }
            // Lamplight 0486: the device of split mode tensor belongs to no backend registry
            ggml_backend_reg_t dev_reg = ok ? ggml_backend_dev_backend_reg(dev) : nullptr;
            const char * reg = dev_reg ? ggml_backend_reg_name(dev_reg) : "";
            ok = ok && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || strncmp(reg, "CUDA", 4) == 0);
            if (ok) {
                LLAMA_LOG_INFO("%s: attention mask as positions (no table) on %s, with flash attention\n", __func__, ggml_backend_dev_name(dev));
            } else {
                cparams.kq_mask_pos = false;
                LLAMA_LOG_WARN("%s: LLAMA_KQ_MASK_POS NOT USED: needs every layer on one CUDA card (or the processor)\n", __func__);
            }
        }

        // Lamplight 0025: the made mask goes on the card when one card runs every layer; otherwise the scheduler
        // places it like any other op (it is still made from positions, just maybe on the processor)
        if (cparams.kq_mask_build) {
            ggml_backend_dev_t dev = model.dev_layer(0);
            bool one = dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
            for (uint32_t il = 1; one && il < model.hparams.n_layer(); ++il) {
                one = model.dev_layer(il) == dev;
            }
            for (ggml_backend_t b : backend_ptrs) {
                if (one && ggml_backend_get_device(b) == dev) {
                    cparams.kq_mask_backend = b;
                }
            }
            LLAMA_LOG_INFO("%s: attention mask made from positions, on %s\n", __func__,
                    cparams.kq_mask_backend ? ggml_backend_dev_name(dev) : "the scheduler's choice");
        }

        // Lamplight 0225: an MTP context with LLAMA_DRAFT_HEAD=sign drafts from the 1-bit copy of the head
        // Lamplight 0230: on by default when the head sits on a card (test PC: +7% tok/s, draft time -30%, same guesses kept);
        // LLAMA_DRAFT_HEAD=full keeps the full head
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            const char * dh = getenv("LLAMA_DRAFT_HEAD");
            if (dh == nullptr || *dh == '\0') {
                const ggml_tensor * w = model.output;
                if (w && w->buffer && !ggml_backend_buffer_is_host(w->buffer) && model.make_output_sign()) {
                    LLAMA_LOG_INFO("%s: MTP drafts use the 1-bit draft head (default on a card; LLAMA_DRAFT_HEAD=full turns it off)\n", __func__);
                }
            } else if (strcmp(dh, "full") == 0) {
                // the full head
            } else {
                if (strcmp(dh, "sign") != 0) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_DRAFT_HEAD=%s NOT USED: it must be sign or full\n", __func__, dh);
                } else if (!model.make_output_sign()) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_DRAFT_HEAD=sign NOT USED: this head can't be copied (not loaded, banded, NVFP4-scaled, repacked or coded)\n", __func__);
                }
            }
        }
        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // Lamplight 0299 grow-load: the brain's mapped expert weights may still be downloading. The MoE cache brings them to
    // the card one expert at a time and waits for each one; where something else could read them, wait for all here.
    if (!model.no_alloc() && !model.grow_deferred.empty() && llama_grow_active()) {
        std::string why = "no MoE cache (--moe-cache-mib) to bring them in one expert at a time";
        std::set<const ggml_tensor *> served;
        if (moe_cache) {
            served = moe_cache->grow_served(why);
        }
        llama_grow_settle(model.grow_deferred, served, why.c_str());
    }

    // Lamplight 0466: last, so a constructor that throws leaves nothing behind in the parent
    if (ctx_parent) {
        ctx_parent->ctx_children.push_back(this);
        ctx_listed = true;
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    if (moe_cache) {
        moe_cache->in_graph_flush(); // Lamplight 0366: the cache's totals and state come back while the cards are there
    }
    llama_prompt_prefetch_stop(prompt_prefetch); // Lamplight 0344: its threads read the model's mapped table
    // Lamplight 0466: the guesser's graphs lie in this context's compute buffers
    sched_children_drop();
    for (llama_context * c : ctx_children) {
        c->ctx_parent = nullptr;
        c->ctx_listed = false;
    }
    if (ctx_listed) {
        auto & cc = ctx_parent->ctx_children;
        cc.erase(std::remove(cc.begin(), cc.end(), this), cc.end());
        if (ctx_parent->share_last == this) {
            ctx_parent->share_last = nullptr;
        }
    }
    // Lamplight 0339: the upload rings wait on and free through the cards' backends, which are members declared after
    // them and so would be freed first (a use after free that crashed on Vulkan); free the rings while the backends live
    free_upload_rings();
    if (ram_registered_open) {
        llama_ram_register_close(model, backend_ptrs); // Lamplight 0109: after the cards finished
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx && sched && !sched_child) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // Lamplight 0444: before the row lists of the other layers, which the same attention op would otherwise vouch for
    if (cparams.auto_fqr) {
        cparams.qsa_rows = cparams.flash_attn;
        resolve(llm_fused_op_qsa_rows_probe, cparams.qsa_rows);
        cparams.auto_fqr = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    graph_slots_drop(); // 0416: they lie in its buffers
    sched_children_drop(); // 0466: and so do the guesser's graphs
    if (!sched_new_child(params)) {
        sched.reset(ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));
    }

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

// Lamplight 0466 share-work: from llama.cpp #34202 (ggml-org/llama.cpp, MIT), made for the graph slots (0416) and the
// expert cache's borrowed buffers (0048): the guesser stays inside the part the working memory owns, so it never runs over
// a lent slot of the cache, and nothing grows: a guesser that needs more keeps its own buffers
bool llama_context::sched_new_child(const sched_params & params) {
    llama_context * p = ctx_parent;
    sched_child = false;
    const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
    if (p == nullptr || env == nullptr || atoi(env) == 0) {
        return false;
    }

    const char * why = nullptr;
    if (share_failed) {
        why = "its graphs don't fit in them";
    } else if (!p->sched || p->sched_child || p->model.no_alloc() || model.no_alloc()) {
        why = "they aren't there";
    } else if (params.parallel || p->cparams.pipeline_parallel) {
        why = "the brain runs over several cards in turn";
    } else if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || p->model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        why = "of split mode tensor"; // upstream #34863: each graph would make the other's again
    } else if (cparams.training || p->cparams.training) {
        why = "of training";
    } else if (cparams.moe_cache_borrow) {
        why = "it borrows from an expert cache of its own";
    } else if (backend_ptrs.size() != p->backend_ptrs.size()) {
        why = "it runs on other devices";
    }

    std::vector<size_t> max_sizes(backend_ptrs.size(), SIZE_MAX);
    for (size_t i = 0; !why && i < backend_ptrs.size(); ++i) {
        const bool borrows = p->cparams.moe_cache_borrow && p->moe_cache && p->moe_cache->borrow_backend() == p->backend_ptrs[i];
        const auto buft_p  = borrows ? p->cparams.moe_cache_borrow_real_buft : p->backend_buft[i];
        if (ggml_backend_get_device(backend_ptrs[i]) != ggml_backend_get_device(p->backend_ptrs[i]) || buft_p != backend_buft[i]) {
            why = "it runs on other devices";
        }
        if (borrows) {
            max_sizes[i] = p->moe_cache->borrow_own();
        }
        if (const char * v = getenv("LLAMA_SHARE_TEST_MAX_KIB")) { // tests only: as if the brain's buffers were this small
            max_sizes[i] = std::min<size_t>(max_sizes[i], (size_t) atoll(v)*1024);
        }
    }
    if (why) {
        LLAMA_LOG_WARN("%s: !!! the main brain's working memory NOT SHARED with this context, because %s\n", __func__, why);
        return false;
    }

    sched.reset(ggml_backend_sched_new_child(p->sched.get(), backend_ptrs.data(), params.max_nodes, params.op_offload, max_sizes.data()));
    sched_child = true;
    LLAMA_LOG_INFO("%s: this context runs in the main brain's working memory (LLAMA_SHARE_COMPUTE_BUFFERS=1)\n", __func__);
    share_sync();
    return true;
}

void llama_context::sched_unshare() {
    GGML_ASSERT(sched_child);
    synchronize();
    share_failed = true;
    if (ctx_parent->share_last == this) {
        ctx_parent->share_last = nullptr;
    }
    sched_child = false;

    const auto params = sched_params_cur;
    graph_slots_drop();
    gf_res_prev_active = nullptr;
    sched.reset();
    sched_new(params);
}

void llama_context::sched_children_drop() {
    for (llama_context * c : ctx_children) {
        if (!c->sched_child) {
            continue;
        }
        c->synchronize();
        c->graph_slots_drop();
        c->gf_res_prev_active = nullptr;
        c->sched.reset();
        c->sched_child        = false;
        c->sched_need_reserve = true;
    }
    share_last = nullptr;
}

void llama_context::share_sync() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root == this && ctx_children.empty()) {
        return;
    }
    if (root->share_last != nullptr && root->share_last != this) {
        ggml_backend_sched_synchronize(root->share_last->sched.get());
    }
    root->share_last = root == this || ctx_listed ? this : nullptr; // a constructor may still throw, and reserves only
}

// Lamplight 0614: for a cache that is made again at once
void llama_context::moe_cache_drop() {
    if (auto ram = moe_cache->ram_take()) {
        grow_ram = std::move(ram);
    }
    moe_cache.reset();
}

// the expert cache again, at the size cparams.moe_cache_size says now (0072, 0634). Nothing may be using it
void llama_context::moe_cache_make(bool ranked_fill) {
    if (moe_cache && cparams.moe_cache_borrow && cparams.moe_cache_borrow_real_buft) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == moe_cache->borrow_backend()) {
                backend_buft[i] = cparams.moe_cache_borrow_real_buft;
            }
        }
    }
    if (moe_cache && (grow_moving || grow_probe)) {
        moe_cache_drop(); // Lamplight 0614
    }
    moe_cache.reset();
    moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft,
            cparams.moe_cache_size, cparams.moe_cache_cpu_share, ranked_fill, &grow_ram);
    if (moe_focus) {
        moe_focus->set_cache(moe_cache.get()); // Lamplight 0527
    }
    moe_cache->set_ram_drain([](void * ud) { static_cast<llama_context *>(ud)->stream_ahead_drain(); }, this); // 0393
    if (cparams.moe_cache_borrow) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == moe_cache->borrow_backend()) {
                backend_buft[i] = moe_cache->borrow_buft(backend_buft[i]);
            }
        }
    }
}

// Lamplight 0634 chat-grow (LLAMA_KV_GROW=1, off unless set): a big chat costs room from the first word although it is
// empty then. With this the chat memory (and its guesser's) is made for LLAMA_KV_GROW_FROM tokens (default 65536), so the
// expert cache, the reading step and everything planned from them are those of a chat that small, and it is as fast. When
// the chat needs more, the experts leave the card (RAM has them too, or since 0614 the drive), the chat's rows are copied card to card into
// bigger tensors, and the cache is made again in what is left, with the use counts it had and its most used experts.
// The chat is not read again. The words are those of a chat memory made whole: only where things lie changes.

llama_context * llama_context::grow_root() {
    return ctx_parent != nullptr && ctx_parent->grow_max > 0 ? ctx_parent : this;
}

void llama_context::grow_make_whole(const llama_context_params & params) {
    llama_memory_params params_mem = {
        /*.type_k    =*/ params.type_k,
        /*.type_v    =*/ params.type_v,
        /*.swa_full  =*/ params.swa_full,
        /*.ctx_type  =*/ cparams.ctx_type,
        /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        /*.no_alloc  =*/ model.no_alloc(),
    };
    grow_max = 0;
    memory.reset();
    llama_cparams cparams_mem = cparams;
    if (cparams.window_ub > 0) {
        cparams_mem.n_ubatch = cparams.window_ub; // 0643: the sliding window keeps its room for borrowed steps
    }
    memory.reset(model.create_memory(params_mem, cparams_mem));
}

size_t llama_context::card_work() const {
    size_t res = 0;
    for (size_t i = 0; sched && !sched_child && i < backend_ptrs.size(); ++i) {
        const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i]));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            res += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
    }
    return res;
}

bool llama_context::grow_room(uint32_t n_cells, bool shrink) {
    if (grow_max == 0) {
        return n_cells <= cparams.n_ctx;
    }
    GGML_ASSERT(grow_root() == this);
    if (n_cells > grow_max) {
        return false;
    }
    const uint32_t now  = memory->grow_size();
    const uint32_t want = std::max(grow_first, (uint32_t) std::min<uint64_t>(grow_max, ((uint64_t) n_cells + grow_step - 1)/grow_step*grow_step));
    if (want == now || (want < now && !shrink)) {
        return true;
    }
    if (want < now) {
        return grow_to(want) || true; // cells further on are still in use: it stays as it is
    }
    if (grow_refused > 0 && n_cells >= grow_refused) {
        return false;
    }
    if (grow_to(want)) {
        return true;
    }
    const uint32_t least = std::min(grow_max, GGML_PAD(n_cells, 256u)); // not a whole step: what is needed
    if (least < want && grow_to(least)) {
        return true;
    }
    grow_refused = n_cells;
    return false;
}

bool llama_context::grow_to(uint32_t n) {
    const uint32_t n_old = memory->grow_size();
    if (n == n_old) {
        return true;
    }
    std::vector<llama_context *> family = { this };
    for (llama_context * c : ctx_children) {
        if (c->grow_max > 0) {
            family.push_back(c);
        }
    }
    for (llama_context * c : family) {
        if (n < c->memory->grow_last()) {
            return false;
        }
    }

    const int64_t t0 = ggml_time_us();
    for (llama_context * c : ctx_children) {
        c->synchronize();
    }
    synchronize();
    stream_ahead_drain();

    ggml_backend_dev_t card = nullptr;
    for (ggml_backend_t b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        const auto type = ggml_backend_dev_type(dev);
        if (card == nullptr && (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            card = dev;
        }
    }
    const auto card_free = [&]() {
        size_t fr = 0, tot = 0;
        if (card != nullptr) {
            ggml_backend_dev_memory(card, &fr, &tot);
        }
        return fr;
    };
    const auto chat_bytes = [&](uint32_t cells) {
        size_t res = 0;
        for (llama_context * c : family) {
            res += c->memory->grow_bytes(cells);
        }
        return res;
    };
    const auto work_bytes = [&]() {
        size_t res = 0;
        for (llama_context * c : family) {
            res += c->card_work();
        }
        return res;
    };

    // the room the three share: added up, not measured, so other programs and slow drivers can't change the plan
    const size_t free0 = card_free();
    const size_t work0 = work_bytes();
    if (grow_have == 0 || grow_family != family.size()) {
        size_t held = 0; // what the cache takes; its size can be more than all experts
        for (const auto & [bt, size] : moe_cache->memory_breakdown()) {
            held += ggml_backend_buft_is_host(bt) ? 0 : size;
        }
        grow_have   = std::min(cparams.moe_cache_size, held + free0) + chat_bytes(n_old) + work0;
        grow_family = family.size();
        grow_works.clear();
        if (grow_cache_min == 0) {
            grow_cache_min = std::min(moe_cache_fill_asked > 0 ? moe_cache_fill_asked : cparams.moe_cache_size, cparams.moe_cache_size)/4;
            if (const char * v = getenv("LLAMA_KV_GROW_CACHE_MIN_MIB"); v != nullptr && atof(v) >= 0) {
                grow_cache_min = (size_t) (atof(v)*1024*1024);
            }
        }
    }
    grow_works[n_old] = work0;
    const size_t work = grow_works.count(n) ? grow_works[n] : work0;
    // a size it had before had room then: its working memory may since have been counted beside a smaller cache
    const size_t moe_least = moe_cache->least_size();
    const size_t cache_min = std::max(grow_cache_min, moe_least);
    if (!grow_works.count(n) && grow_have < chat_bytes(n) + work + cache_min) {
        LLAMA_LOG_WARN("%s: the chat memory stays at %u tokens: %u would leave the expert cache less than %.0f MiB\n", __func__, n_old, n, cache_min/1048576.0);
        return false;
    }

    // everything that names the chat memory's or the cache's tensors goes, then the cache
    moe_scratch_drop();
    const llama_moe_cache::use_counts uses = moe_cache->use_take();
    moe_cache->in_graph_flush();
    std::vector<llama_context *> shared;
    const auto graphs_drop = [](llama_context * c) {
        c->gf_res_prev_active = nullptr;
        c->graph_slots_drop();
        for (auto & r : c->gf_res_prev) {
            r->reset();
        }
        c->gf_res_reserve->reset();
        c->sched.reset();
        c->sched_need_reserve = true;
    };
    for (llama_context * c : ctx_children) {
        // Lamplight 0637: the brain's working memory is another one now, so a guesser that didn't fit in it tries again
        const bool retry = c->share_failed && !cparams.moe_cache_borrow;
        if (c->sched_child || retry) {
            shared.push_back(c);
        }
        if (c->sched_child || retry || c->grow_max > 0) {
            graphs_drop(c);
            c->sched_child = false;
        }
        c->share_failed = c->share_failed && !retry;
    }
    // Lamplight 0637: and so is the room on the card, so a reading step the live guard cut for good is looked at again
    if (live_guard) {
        live_guard->remade();
    }
    share_last = nullptr;
    graphs_drop(this);
    if (moe_focus) {
        moe_focus->set_cache(nullptr);
    }
    moe_cache_drop();
    size_t scratch = 0;
    for (llama_context * c : family) {
        for (ggml_backend_t b : c->backend_ptrs) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
            using trim_t = size_t (*)(ggml_backend_t);
            for (const char * name : { "ggml_backend_cuda_trim_pool", "ggml_backend_vk_trim_pool" }) {
                if (auto trim = reg ? (trim_t) ggml_backend_reg_get_proc_address(reg, name) : nullptr) {
                    scratch += trim(b);
                }
            }
        }
    }

    bool ok = true;
    const int64_t t1 = ggml_time_us();
    for (size_t i = 0; ok && i < family.size(); ++i) {
        ok = family[i]->memory->grow_to(n);
        for (size_t j = i; !ok && j-- > 0; ) {
            if (!family[j]->memory->grow_to(n_old)) {
                throw std::runtime_error("the chat memory couldn't go back to its size");
            }
        }
    }
    uint32_t n_now = memory->grow_size();
    const int64_t t2 = ggml_time_us();

    // the guessers' own working memories first: the brain's then knows what is left
    for (llama_context * c : family) {
        if (c != this && std::find(shared.begin(), shared.end(), c) == shared.end()) {
            c->sched_reserve();
        }
    }
    size_t work_now = ok ? work : work0;
    const size_t taken = work_bytes();
    // Lamplight 0637: at a size it never had, the working memory is measured with the smallest cache there can be. With the
    // whole one it took two, the second a little smaller, and on Vulkan each is more than a second
    if (ok && !grow_works.count(n)) {
        cparams.moe_cache_size = moe_least;
        bool made = true;
        try {
            moe_cache_make(false);
        } catch (const std::exception &) {
            made = false; // the loop below finds what there is room for
        }
        if (made) {
            grow_probed          = 0;
            grow_probe           = true;
            moe_cache_fill_check = true;
            try {
                sched_reserve();
            } catch (...) {
                grow_probe = false;
                throw;
            }
            grow_probe = false;
            if (grow_probed > 0) {
                work_now = taken + grow_probed;
            }
            gf_res_reserve->reset();
            sched.reset();
            if (moe_focus) {
                moe_focus->set_cache(nullptr);
            }
            moe_cache_drop();
        }
    }
    const auto cache_room = [&]() {
        const size_t used = chat_bytes(n_now) + work_now;
        return std::max(cache_min, grow_have > used ? grow_have - used : 0);
    };
    cparams.moe_cache_size = cache_room();
    for (int tries = 0; ; ++tries) {
        try {
            moe_cache_make(false);
            break;
        } catch (const std::exception & err) {
            if (tries == 3 && n_now > n_old && memory->grow_last() <= n_old) {
                // no room even for a small one: back to the size it had
                for (llama_context * c : family) {
                    if (!c->memory->grow_to(n_old)) {
                        throw;
                    }
                }
                ok       = false;
                n_now    = n_old;
                work_now = work0;
                cparams.moe_cache_size = cache_room();
                continue;
            }
            if (tries >= 7) {
                throw;
            }
            LLAMA_LOG_WARN("%s: no room for an expert cache of %.0f MiB (%s), another program may have taken it; a smaller one\n",
                    __func__, cparams.moe_cache_size/1048576.0, err.what());
            cparams.moe_cache_size = std::max(cache_min, cparams.moe_cache_size/4*3);
        }
    }
    const size_t asked = moe_cache_fill_asked;
    const size_t spare = moe_cache_fill_spare;
    moe_cache_fill_asked = std::min(cache_min, cparams.moe_cache_size);
    moe_cache_fill_spare = 0;
    moe_cache_fill_check = true;
    grow_work   = work_now > taken ? work_now - taken : 0;
    grow_moving = true;
    try {
        sched_reserve();
    } catch (...) {
        grow_moving = false;
        throw;
    }
    grow_moving = false;
    moe_cache_fill_asked = asked;
    moe_cache_fill_spare = spare;
    for (llama_context * c : shared) {
        c->sched_reserve();
    }
    grow_works[n_now] = work_bytes();
    const int64_t t3 = ggml_time_us();

    const auto [n_put, b_put] = moe_cache->use_put(uses);
    const int64_t t4 = ggml_time_us();
    if (n_now < n_old) {
        grow_refused = 0;
    }
    LLAMA_LOG_INFO("%s: the chat memory %s from %u to %u tokens in %.0f ms (%u in use): expert cache now %.0f MiB, its %zu most used experts (%.0f MiB) "
            "are back; %.0f ms to copy the chat, %.0f for the working memory, %.0f for the experts; %.0f MiB of scratch let go; card free %.0f -> %.0f MiB\n", __func__,
            ok ? n_now > n_old ? "grew" : "shrank" : "did not go", n_old, n, (t4 - t0)/1000.0, memory->grow_used(), cparams.moe_cache_size/1048576.0,
            n_put, b_put/1048576.0, (t2 - t1)/1000.0, (t3 - t2)/1000.0, (t4 - t3)/1000.0, scratch/1048576.0, free0/1048576.0, card_free()/1048576.0);
    return ok;
}

void llama_context::sched_reserve() {
    // Lamplight 0568 dflash-rows-early: a guesser that reads the brain's rows on the card adds copies that fit in the working
    // memory as it is, so only the ready graphs go. Making it again here, at the first prompt, freed it on a card the guesser
    // had just filled, and on Windows the new one landed in shared RAM
    if (layer_inp_changed) {
        layer_inp_changed = false;
        if (!sched_need_reserve && sched && !sched_child && layer_inp_dev != nullptr && llama_dflash_rows_early() &&
                model.n_devices() == 1 && !moe_cache && !cparams.pipeline_parallel && !cparams.training) {
            LLAMA_LOG_INFO("%s: the working memory stays as it is, only the graphs are made again (0568)\n", __func__);
            synchronize();
            share_sync();
            gf_res_prev_active = nullptr;
            graph_slots_drop();
            for (auto & res : gf_res_prev) {
                res->reset();
            }
            ggml_backend_sched_reset(sched.get());
            return;
        }
        sched_need_reserve = true;
    }
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    share_sync(); // Lamplight 0466

    moe_scratch_drop(); // Lamplight 0511: made again at the end, over the new working memory

    // Lamplight 0527: room for the graph that counts and leaves experts out; process_ubatch sets what each graph does
    cparams.moe_focus_measure = moe_focus != nullptr;
    cparams.moe_focus_stop    = moe_focus != nullptr;
    cparams.moe_standin       = moe_focus != nullptr && moe_focus->has_standin();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    // Lamplight 0022: with the cache in place, the working memory only needs the smaller step
    uint32_t n_tokens = std::min(cparams.n_ctx, cparams.moe_cache_lend_ub > 0 && !cparams.moe_cache_lent ?
            std::min(cparams.n_ubatch, cparams.moe_cache_lend_ub) : cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    graph_slots_drop();

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    // Lamplight 0345 vk-lend-measure: settle which fused ops the cards run before the working memory is measured for
    // the MoE cache (0072's fill, 0048's borrowed reading). They were settled after it, at the end, and on Vulkan the
    // fused top-k mask falls back there: the real step then needed 1830 MiB where 1284 MiB had been measured and lent,
    // so the first big step ran past the lent region (device lost at the warm-up), or the check aborted.
    // LLAMA_FUSED_EARLY=0 settles them at the end as before.
    if (moe_cache && !model.no_alloc() && (moe_cache_fill_check || cparams.moe_cache_borrow)) {
        static const bool early = [] { const char * v = getenv("LLAMA_FUSED_EARLY"); return !v || atoi(v) != 0; }();
        if (early) {
            resolve_fused_ops(mctx.get(), n_seqs);
        }
    }

    // Lamplight 0072: a filled cache (0061) was sized before the working memory existed, and the 512 MiB spare
    // doesn't cover a big reading step's buffer; on Windows the card then quietly spills into shared memory (Calibrate,
    // BE36: 1030 MB spilled, reading 2.3x slower). So the first reserve measures the working memory of the biggest step
    // and of writing on each card, and if free memory less the spare can't hold it, makes the cache that much smaller
    // (never under the size asked for). Same cache, same steps, so the same words; only the cache size changes.
    if (moe_cache_fill_check && moe_cache && !model.no_alloc()) {
        const size_t spare = moe_cache_fill_spare;
        moe_cache_fill_check = false;
        // Lamplight 0085: with borrowed reading too (it was skipped, but the card still owns the own step's working
        // memory; the test PC's Conductor flip spilled 308 MB that way), and before the borrow is set up, so a smaller
        // cache gets its borrowing buffer type again. LLAMA_MOE_CACHE_FILL_STEP=N measures a step of N tokens if that's
        // bigger, so a context made at the writing step leaves room for the reading step a switch will ask for (Bob's
        // Conductor sets it), and the cache keeps one size across switches. Only the shelf (tail) is still skipped.
        if (moe_cache->tail_wanted()) {
            LLAMA_LOG_INFO("%s: MoE cache fill: the shelf is on, no size check\n", __func__);
        } else {
            std::vector<size_t> sz(backend_ptrs.size(), 0);
            std::vector<size_t> need(backend_ptrs.size(), 0);
            bool ok = true;
            size_t short_by = 0;
            size_t work     = 0;
            size_t scratch_all = 0; // the part of `work` that is 0536's
            const char * fill_step = getenv("LLAMA_MOE_CACHE_FILL_STEP");
            auto measure_fill = [&](uint32_t nt0) {
                std::fill(need.begin(), need.end(), 0);
                ok       = true;
                short_by = 0;
                work     = 0;
                scratch_all = 0;
                size_t scratch = 0; // Lamplight 0536
                uint32_t nt_fill = nt0;
                if (fill_step != nullptr && atol(fill_step) > 0) {
                    nt_fill = std::max<uint32_t>(nt_fill, std::min<uint32_t>(cparams.n_ctx, (uint32_t) atol(fill_step)));
                }
                for (uint32_t nt : { nt_fill, n_seqs }) {
                    std::fill(sz.begin(), sz.end(), 0);
                    const uint32_t no = std::max<uint32_t>(1, std::min(nt, cparams.n_outputs_max));
                    ggml_cgraph * gf = graph_reserve(nt, n_seqs, nt == n_seqs ? n_seqs : no, mctx.get(), true, sz.data());
                    if (!gf) {
                        ok = false;
                        break;
                    }
                    for (size_t i = 0; i < sz.size(); ++i) {
                        need[i] = std::max(need[i], sz[i]);
                    }
                    scratch = std::max(scratch, moe_slow_scratch(gf));
                }
                for (size_t i = 0; ok && i < backend_ptrs.size(); ++i) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                    if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                        continue;
                    }
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    if (const char * tf = getenv("LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB"); tf != nullptr && atof(tf) >= 0) {
                        fr = (size_t) (atof(tf)*1024*1024); // for the engine test only: the stand-in card's free memory doesn't move
                    }
                    // Lamplight 0536: the scratch comes from the card's pool in the middle of the read, outside the buffers
                    // measured above, and nothing gives cache memory back in the middle of a step
                    const size_t extra = moe_slow_scratch_on(dev) ? scratch : 0;
                    if (grow_moving) {
                        fr = grow_work + extra; // Lamplight 0634: what the old working memory took is there for the new one
                    }
                    if (extra > 0) {
                        LLAMA_LOG_INFO("%s: MoE cache fill: leaves %.0f MiB more on %s for reading experts of a type without a fast "
                                "batch kernel (LLAMA_MOE_CACHE_FILL_SCRATCH=0 off)\n", __func__, extra/1048576.0, ggml_backend_dev_name(dev));
                    }
                    need[i] += extra;
                    scratch_all += extra;
                    work    += need[i];
                    if (need[i] + spare > fr) {
                        short_by += need[i] + spare - fr;
                    }
                }
            };
            measure_fill(n_tokens);
            if (grow_probe) { // Lamplight 0637: only the figure was wanted
                grow_probed        = ok ? work - scratch_all : 0;
                sched_need_reserve = true;
                return;
            }
            // Lamplight 0503: when the reading step's working memory would take more than half of the cache, the step
            // halves once if that keeps more of it (GUPPI sets LLAMA_MOE_CACHE_FILL_HALVE_STEP=1). npc, Mistral 5 Nano
            // IQ2_XXS on a 5070 Ti 16 GB (iq2-4/iq2-5, Dec 24): the cache went 3957 -> 1976 MiB at step 2048 and
            // writing ran 60.0/58.2/58.4 tok/s (long 62.5), read 1215; at 1024 it kept 3392 MiB, wrote 65.2/61.8/63.3
            // (long 67.7) and read 884. The words follow the step size
            if (ok && short_by > 0 && !grow_moving && moe_cache_fill_asked < cparams.moe_cache_size && n_tokens >= 1024 &&
                (fill_step == nullptr || atol(fill_step) <= 0) &&
                !moe_scratch_backend(cparams.moe_cache_size - short_by) && // 0511 gives most of it back while writing
                getenv("LLAMA_MOE_CACHE_FILL_HALVE_STEP") && atoi(getenv("LLAMA_MOE_CACHE_FILL_HALVE_STEP")) > 0) {
                const size_t now  = cparams.moe_cache_size;
                // what the cache holds on the cards (the asked size can be more than the brain's experts)
                size_t real = 0;
                for (const auto & [bt, n] : moe_cache->memory_breakdown()) {
                    if (!ggml_backend_buft_is_host(bt)) {
                        real += n;
                    }
                }
                real = std::min(real, now);
                const auto cut_of = [&]() { return now - (now > moe_cache_fill_asked + short_by ? now - short_by : moe_cache_fill_asked); };
                const size_t cut0 = cut_of();
                if (2*cut0 > real) {
                    const uint32_t half = n_tokens / 2;
                    measure_fill(half);
                    const size_t cut1 = ok ? cut_of() : cut0;
                    if (ok && cut1 < cut0) {
                        LLAMA_LOG_INFO("%s: MoE cache fill: reading step %u -> %u, so the cache keeps %.0f MiB instead of %.0f "
                                "(LLAMA_MOE_CACHE_FILL_HALVE_STEP=0 keeps the step)\n", __func__, n_tokens, half,
                                (real > cut1 ? real - cut1 : 0)/1048576.0, (real > cut0 ? real - cut0 : 0)/1048576.0);
                        n_tokens         = half;
                        cparams.n_ubatch = half;
                    } else {
                        measure_fill(n_tokens);
                    }
                }
            }
            if (!ok) {
                LLAMA_LOG_WARN("%s: !!! MoE cache fill: couldn't measure the working memory; the cache keeps %.0f MiB\n", __func__,
                        cparams.moe_cache_size/1048576.0);
            } else if (short_by == 0) {
                LLAMA_LOG_INFO("%s: MoE cache fill: the working memory (%.0f MiB) fits beside the %.0f MiB cache\n", __func__,
                        work/1048576.0, cparams.moe_cache_size/1048576.0);
            } else {
                const size_t asked = moe_cache_fill_asked;
                const size_t now   = cparams.moe_cache_size;
                const size_t size  = now > asked + short_by ? now - short_by : asked;
                LLAMA_LOG_INFO("%s: MoE cache fill: the working memory (%.0f MiB) doesn't fit beside the cache, so the cache "
                        "shrinks from %.0f to %.0f MiB\n", __func__, work/1048576.0, now/1048576.0, size/1048576.0);
                if (size < now) {
                    cparams.moe_cache_size = size;
                    moe_cache_make(!grow_moving);
                    sched.reset();
                    sched_new({
                        /*.max_nodes  =*/ max_nodes,
                        /*.parallel   =*/ cparams.pipeline_parallel,
                        /*.op_offload =*/ cparams.op_offload,
                    });
                }
            }
        }
    }

    // Lamplight 0048: measure the working memory of writing and of the own step (it owns that much), then of bigger
    // steps; the biggest step whose working memory fits in what it owns plus what the cache lends is the reading step
    if (cparams.moe_cache_borrow && moe_cache && !model.no_alloc()) {
        ggml_backend_t bb = moe_cache->borrow_backend();
        int ib = -1;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == bb) {
                ib = (int) i;
            }
        }
        std::vector<size_t> sz(backend_ptrs.size(), 0);
        auto measure = [&](uint32_t nt) -> size_t {
            std::fill(sz.begin(), sz.end(), 0);
            const uint32_t no = std::max<uint32_t>(1, std::min(nt, cparams.n_outputs_max));
            if (!graph_reserve(nt, n_seqs, nt == n_seqs ? n_seqs : no, mctx.get(), true, sz.data())) {
                return SIZE_MAX;
            }
            return ib >= 0 ? sz[ib] : SIZE_MAX;
        };
        const uint32_t own_ub   = std::min(cparams.n_ctx, cparams.moe_cache_borrow_own_ub);
        const size_t   own_step = std::max(measure(n_seqs), measure(own_ub));
        size_t         own      = own_step;
        // Lamplight 0065 (LLAMA_MOE_CACHE_BORROW_WRITE=1, off unless set): borrowed writing buffers. The card owns only
        // what writing needs (a graph of up to 16 tokens, so drafts fit too; =N sets N); every reading step, the own
        // one too, borrows the cache's coldest slots. The working memory the own step held all the time is free for the
        // cache. Same steps and graphs, so the same words. From Avalon's borrowed compute buffers (freriadoc/Avalon, MIT).
        uint32_t bw_write = 0;
        if (const char * v = getenv("LLAMA_MOE_CACHE_BORROW_WRITE"); v != nullptr && atoi(v) > 0) {
            bw_write = std::min<uint32_t>(own_ub, std::max<uint32_t>(n_seqs, atoi(v) > 1 ? (uint32_t) atoi(v) : 16u));
        }
        if (bw_write > 0 && bw_write < own_ub && own_step != SIZE_MAX) {
            const size_t w = std::max(measure(n_seqs), measure(bw_write));
            if (w != SIZE_MAX && w < own_step) {
                own = w;
            }
        }
        if (ib < 0 || own == SIZE_MAX || !moe_cache->borrow_setup(own)) {
            LLAMA_LOG_WARN("%s: !!! borrowed reading NOT USED: reading at the own step %u\n", __func__, own_ub);
            cparams.moe_cache_borrow = false;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (backend_ptrs[i] == bb && cparams.moe_cache_borrow_real_buft) {
                    backend_buft[i] = cparams.moe_cache_borrow_real_buft;
                }
            }
            cparams.n_ubatch = own_ub;
            n_tokens = own_ub;
            sched.reset(); // 0066: sched_new would reuse the scheduler made with the borrowing buffer type
            sched_new({
                /*.max_nodes  =*/ max_nodes,
                /*.parallel   =*/ cparams.pipeline_parallel,
                /*.op_offload =*/ cparams.op_offload,
            });
        } else {
            const size_t room = moe_cache->borrow_own() + moe_cache->borrow_lendable();
            if (own < own_step) {
                if (own_step > room) {
                    // 0065: the own step can't borrow its working memory here: the card owns it, as without the switch
                    LLAMA_LOG_WARN("%s: !!! borrowed writing NOT USED: the own step %u needs %.2f MiB, the cache lends %.2f MiB\n",
                            __func__, own_ub, own_step/1024.0/1024.0, room/1024.0/1024.0);
                    own = own_step;
                    moe_cache->borrow_setup(own);
                } else {
                    LLAMA_LOG_INFO("%s: borrowed writing: writing (up to %u tokens) owns %.2f MiB, the own step %u borrows its %.2f MiB: "
                            "%.2f MiB of the card freed for the cache\n", __func__, bw_write, moe_cache->borrow_own()/1024.0/1024.0,
                            own_ub, own_step/1024.0/1024.0, (own_step - std::min(own_step, moe_cache->borrow_own()))/1024.0/1024.0);
                    moe_cache->borrow_set_small(own_step);
                }
            }
            uint32_t best = own_ub;
            size_t   best_need = own_step;
            std::vector<std::pair<uint32_t, size_t>> needs;
            LLAMA_LOG_INFO("%s: borrowed reading: step %5u needs %8.2f MiB of working memory (%s)\n", __func__, own_ub, own_step/1024.0/1024.0,
                    own < own_step ? "borrowed" : "owned");
            for (uint32_t ub = own_ub*2; ; ub *= 2) {
                const uint32_t u = std::min(ub, cparams.moe_cache_borrow_max_ub);
                if (u <= best) {
                    break;
                }
                const size_t need = measure(u);
                const bool fits = need != SIZE_MAX && need <= room;
                LLAMA_LOG_INFO("%s: borrowed reading: step %5u needs %8.2f MiB (%.2f MiB borrowed)%s\n", __func__, u, need/1024.0/1024.0,
                        need > moe_cache->borrow_own() && need != SIZE_MAX ? (need - moe_cache->borrow_own())/1024.0/1024.0 : 0.0,
                        fits ? "" : ", more than the cache lends");
                if (!fits) {
                    break;
                }
                needs.emplace_back(u, need);
                best = u;
                if (u == cparams.moe_cache_borrow_max_ub) {
                    break;
                }
            }
            // Lamplight 0064 (LLAMA_MOE_STEP_FIT=1, off unless set): the working memory grows about in a line with the
            // step (need = a + b x tokens), so a line fitted to the steps measured above gives the biggest step on a
            // 256-token grid that fits what the cache lends, not just a power of two.
            // The step it picks is measured again before it's used. From Avalon's ubatch_fit (freriadoc/Avalon, MIT).
            const bool step_fit = [] { const char * v = getenv("LLAMA_MOE_STEP_FIT"); return v && atoi(v) > 0; }();
            if (step_fit) {
                std::vector<std::pair<double, double>> pts = { { (double) own_ub, (double) own_step } };
                for (const auto & [u, need] : needs) {
                    pts.emplace_back((double) u, (double) need);
                }
                if (pts.size() >= 2) {
                    double mx = 0, my = 0;
                    for (const auto & [x, y] : pts) { mx += x; my += y; }
                    mx /= pts.size(); my /= pts.size();
                    double sxx = 0, sxy = 0;
                    for (const auto & [x, y] : pts) { sxx += (x - mx)*(x - mx); sxy += (x - mx)*(y - my); }
                    const double b = sxx > 0 ? sxy/sxx : 0.0;
                    const double a = my - b*mx;
                    const uint32_t grid = 256;
                    uint32_t u = std::max(own_ub, cparams.moe_cache_borrow_max_ub/grid*grid);
                    // Avalon keeps a margin of 256 MiB + 10% on the line's guess; here the guess is measured before it's
                    // used (and the card's own scratch keeps its spare below), so the line only says where to start
                    auto fits_line = [&](uint32_t t) {
                        return a + b*t <= (double) room;
                    };
                    while (u > best && !fits_line(u)) {
                        u -= grid;
                    }
                    // check the line's pick with a real measure, a grid step lower each time it's wrong (a few times)
                    for (int tries = 0; u > best && tries < 8; tries++, u -= grid) {
                        const size_t need = measure(u);
                        if (need != SIZE_MAX && need <= room) {
                            LLAMA_LOG_INFO("%s: fitted step: need = %.1f MiB + %.4f MiB x tokens, step %u needs %.2f MiB (the doubling picked %u)\n",
                                    __func__, a/1048576.0, b/1048576.0, u, need/1048576.0, best);
                            needs.emplace_back(u, need);
                            best = u;
                            break;
                        }
                    }
                }
            }
            // the card's own scratch (outside the scheduler) grows with the step too: keep room free for it
            {
                ggml_backend_dev_t dev = ggml_backend_get_device(bb);
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                // Lamplight 0057: 1024 MiB on NVIDIA cards (CUDA's own pool grows outside the scheduler; Avalon ran out of
                // memory at 400 on a 4090), 512 elsewhere
                size_t spare = (strstr(ggml_backend_dev_name(dev), "CUDA") != nullptr ? 1024ull : 512ull)*1024*1024;
                if (const char * sp = getenv("LLAMA_MOE_CACHE_BORROW_SPARE_MIB"); sp != nullptr && atol(sp) >= 0) {
                    spare = (size_t) atol(sp)*1024*1024;
                }
                while (best > own_ub) {
                    const size_t scratch = (size_t) (best - own_ub)*model.hparams.n_embd*std::max<uint32_t>(1, model.hparams.n_expert_used_max())*2;
                    if (scratch + spare <= free) {
                        break;
                    }
                    LLAMA_LOG_WARN("%s: borrowed reading: step %u would need about %.0f MiB of card scratch, %.0f MiB free: a smaller step\n",
                            __func__, best, (scratch + spare)/1024.0/1024.0, free/1024.0/1024.0);
                    best = step_fit ? (best > own_ub + 256 ? (best - 256)/256*256 : own_ub) : best/2; // 0064: a grid step at a time
                    best = std::max(best, own_ub);
                }
            }
            best_need = 0;
            for (const auto & [u, need] : needs) {
                if (u == best) {
                    best_need = need;
                }
            }
            if (best_need == 0) {
                best_need = best == own_ub ? own_step : measure(best); // 0064: a grid step that wasn't measured yet
                if (best_need == SIZE_MAX) {
                    best = own_ub;
                    best_need = own_step;
                }
            }
            // Lamplight 0066: no bigger step and no borrowed writing: borrowing only costs here (lent slots, striped
            // copies), so it's turned off and the card reads at the own step as without it. LLAMA_MOE_CACHE_BORROW_ALWAYS=1
            // keeps it on anyway (tests).
            const bool always = [] { const char * v = getenv("LLAMA_MOE_CACHE_BORROW_ALWAYS"); return v && atoi(v) > 0; }();
            if (best <= own_ub && moe_cache->borrow_own() >= own_step && !always) {
                LLAMA_LOG_WARN("%s: borrowed reading: no reading step bigger than the own %u fits here, so borrowing is turned off\n", __func__, own_ub);
                moe_cache->borrow_off();
                cparams.moe_cache_borrow = false;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    if (backend_ptrs[i] == bb && cparams.moe_cache_borrow_real_buft) {
                        backend_buft[i] = cparams.moe_cache_borrow_real_buft;
                    }
                }
                cparams.n_ubatch = own_ub;
                n_tokens = own_ub;
                sched.reset(); // sched_new would reuse the scheduler made with the borrowing buffer type
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ cparams.pipeline_parallel,
                    /*.op_offload =*/ cparams.op_offload,
                });
            } else {
            moe_cache->borrow_set_step(best_need);
            cparams.n_ubatch = best;
            n_tokens = std::min(cparams.n_ctx, best);
            LLAMA_LOG_INFO("%s: borrowed reading: reading step %u (own %u)\n", __func__, best, own_ub);
            }
        }
    }

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    const size_t scratch_from = moe_scratch_measure(n_tokens, n_seqs, mctx.get()); // Lamplight 0511

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    moe_scratch_tries = 8; // Lamplight 0511
    moe_scratch_begin(scratch_from);

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (sched_child) { // Lamplight 0466
            backend_buf_exp_size[i] = 0;
            LLAMA_LOG_INFO("%s: %10s compute buffer: the main brain's (%.2f MiB used of it)\n", __func__, ggml_backend_buft_name(buft),
                    ggml_backend_sched_get_plan_size(sched.get(), backend)/1024.0/1024.0);
        } else if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    if (sched_child || !ctx_children.empty()) {
        sched_reserve(); // Lamplight 0466: a child whose buffers went makes its scheduler again
        share_sync();
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        graph_slots_drop();
        if (moe_cache) {
            moe_cache->scratch_lose(); // Lamplight 0511: the update may compute in the working memory
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

void llama_context::synchronize_sampling() {
    if (!sampling.outputs_ready) {
        synchronize();
        sampling.outputs_ready = true;
    }
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    synchronize();

    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = cb_eval_user_data;

    // a reused graph keeps the scheduler's callback, so set it there too
    if (sched) { // Lamplight 0466: gone while the main brain's buffers are made again
        sched_set_eval();
    }
}

// Lamplight 0549 eval-tap
void llama_context::sched_set_eval() {
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    ggml_backend_sched_set_eval_tap(sched.get(), cparams.eval_tap);
}

bool llama_context::set_eval_tap(uint32_t what) {
    synchronize();
    if (sched && !ggml_backend_sched_set_eval_tap(sched.get(), what)) {
        cparams.eval_tap = 0;
        return false;
    }
    cparams.eval_tap = what;
    return true;
}

// Lamplight 0625 input-sums
void llama_context::set_input_sums(const llama_input_sum * list, size_t n) {
    synchronize();
    input_sums.clear();
    for (size_t i = 0; i < n; i++) {
        input_sums.push_back({ list[i].weight, list[i].sums, list[i].expert0 });
    }
    cparams.input_sums = n > 0 ? &input_sums : nullptr;
    cparams.input_sums_gen++;
    sched_need_reserve = true;
}

int64_t llama_context::get_eval_tap_hidden() const {
    return sched ? ggml_backend_sched_get_eval_tap_hidden(sched.get()) : 0;
}

void llama_context::set_keep_expert_ids(bool keep) {
    set_keep_trace(keep ? LLAMA_KEEP_TRACE_EXPERTS : LLAMA_KEEP_TRACE_NONE);
}

bool llama_context::set_keep_trace(int32_t what) {
    if (what < LLAMA_KEEP_TRACE_EXPERTS || what > LLAMA_KEEP_TRACE_HEADS) {
        what = LLAMA_KEEP_TRACE_NONE;
    }
    if (what > LLAMA_KEEP_TRACE_EXPERTS) {
        for (const auto & b : backends) { // the ones that know ggml_sum_sqr_runs
            ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
            const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_ACCEL && reg != "CPU" && reg != "CUDA" && reg != "ROCm" && reg != "Vulkan") {
                LLAMA_LOG_WARN("%s: %s can't work out the trace\n", __func__, reg.c_str());
                keep_trace_use(LLAMA_KEEP_TRACE_NONE);
                return false;
            }
        }
    }
    const bool changed = cparams.keep_trace != what;
    keep_trace_use(what);
    if (what == LLAMA_KEEP_TRACE_NONE) {
        return true;
    }
    if (!ids_keep_ensure()) {
        keep_trace_use(LLAMA_KEEP_TRACE_NONE);
        return false;
    }
    if (what == LLAMA_KEEP_TRACE_EXPERTS || !changed) {
        return true; // the picks' copies take no working memory: laid out on the next step
    }
    // Lamplight 0551: the numbers need a little working memory. A full card is found out here, not in the middle of an answer
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: no room to work out the trace on the card: %s\n", __func__, e.what());
        keep_trace_use(LLAMA_KEEP_TRACE_NONE);
        sched_need_reserve = true;
        return false;
    }
    return true;
}

void llama_context::keep_trace_use(int32_t what) {
    synchronize();
    const bool keep = what != LLAMA_KEEP_TRACE_NONE;

    // the graph is rebuilt on the next step (graph reuse compares this) with or without the copies into the kept
    // tensors, and the scheduler lays out its memory again
    if (cparams.keep_trace != what) {
        sched_need_reserve = true;
    }
    if (keep && cparams.keep_trace != what) {
        // the picks and the busiest groups differ in number and in place: made again for what is kept now
        cparams.expert_ids_keep   = nullptr;
        cparams.trace_vals_keep   = nullptr;
        cparams.trace_scratch     = nullptr;
        cparams.expert_ids_keep_n = 0;
        cparams.expert_ids_keep_gen++;
        ids_keep  = {};
        vals_keep = {};
    }
    cparams.keep_expert_ids = keep;
    cparams.keep_trace      = what;
    clear_kept_expert_ids();
}

bool llama_context::ids_keep_ensure() {
    const auto & hparams = model.hparams;
    const uint32_t n_layer = hparams.n_layer();
    const int32_t what = cparams.keep_trace;

    // what each layer needs now: k picks (the live experts-per-word count, or the brain's own) for n_ubatch tokens
    std::vector<int32_t> need(n_layer, 0);
    std::vector<int32_t> need_vals(n_layer, 0); // Lamplight 0551
    std::vector<size_t>  scratch(n_layer, 0);
    auto small = [&](const ids_keep_state & st, const std::vector<int32_t> & need) {
        bool res = st.t.size() != n_layer || st.n_ubatch < cparams.n_ubatch || st.n_batch < cparams.n_batch;
        for (uint32_t il = 0; il < n_layer && !res; il++) {
            res = st.k_alloc[il] < need[il];
        }
        return res;
    };
    for (uint32_t il = 0; il < n_layer; il++) {
        if (what == LLAMA_KEEP_TRACE_NEURONS || what == LLAMA_KEEP_TRACE_HEADS) {
            need[il]      = what == LLAMA_KEEP_TRACE_HEADS ? llm_trace_heads_used(hparams.n_head(il)) : LLM_TRACE_N_USED;
            need_vals[il] = need[il] > 0 ? 1 : 0;
            scratch[il]   = 2*GGML_PAD((what == LLAMA_KEEP_TRACE_HEADS ? hparams.n_head(il) : LLM_TRACE_N_GROUP)*cparams.n_ubatch*sizeof(float), 256);
            continue;
        }
        if (model.layers[il].ffn_gate_inp == nullptr || hparams.n_expert_used(il) == 0) {
            continue;
        }
        uint32_t k = hparams.n_expert_used(il);
        if (cparams.expert_used && il < cparams.expert_used_n && cparams.expert_used[il] > 0) {
            k = cparams.expert_used[il];
        }
        need[il]      = (int32_t) k;
        need_vals[il] = what == LLAMA_KEEP_TRACE_MASS ? LLM_TRACE_MASS_VALS*(int32_t) k : 0;
        scratch[il]   = what == LLAMA_KEEP_TRACE_MASS ? std::max(2*GGML_PAD(LLM_TRACE_VK_FUSE_TOKENS*k*hparams.n_embd*sizeof(float), 256), 3*GGML_PAD(k*cparams.n_ubatch*sizeof(float), 256)) : 0;
    }
    const bool with_vals = what != LLAMA_KEEP_TRACE_EXPERTS;
    if (!small(ids_keep, need) && !(with_vals && small(vals_keep, need_vals))) {
        return true;
    }

    synchronize();
    cparams.expert_ids_keep   = nullptr;
    cparams.trace_vals_keep   = nullptr;
    cparams.trace_scratch     = nullptr;
    cparams.expert_ids_keep_n = 0;
    cparams.expert_ids_keep_gen++;
    sched_need_reserve = true;
    if (!keep_make(ids_keep, need, {}, GGML_TYPE_I32, "expert_ids_kept") ||
            (with_vals && !keep_make(vals_keep, need_vals, scratch, GGML_TYPE_F32, "trace_vals_kept"))) {
        ids_keep  = {};
        vals_keep = {};
        return false;
    }
    cparams.expert_ids_keep   = ids_keep.t.data();
    cparams.trace_vals_keep   = with_vals ? vals_keep.t.data() : nullptr;
    cparams.trace_scratch     = with_vals ? vals_keep.scratch.data() : nullptr;
    cparams.expert_ids_keep_n = n_layer;
    cparams.expert_ids_keep_gen++;
    return true;
}

bool llama_context::keep_make(ids_keep_state & st, const std::vector<int32_t> & need, const std::vector<size_t> & scratch, ggml_type type, const char * name) {
    const uint32_t n_layer = need.size();
    st = {};
    st.t.assign(n_layer, nullptr);
    st.scratch.assign(n_layer, nullptr);
    st.dev_of.assign(n_layer, -1);
    st.slot.assign(n_layer, -1);
    st.k_alloc.assign(n_layer, 0);
    st.host.assign(n_layer, {});
    st.k.assign(n_layer, 0);
    st.bad.assign(n_layer, 0);
    st.n_ubatch = cparams.n_ubatch;
    st.n_batch  = cparams.n_batch;

    // the layers of each device: the one that holds the layer's router, so the copy stays next to the picks
    std::vector<ggml_backend_dev_t> dev_list;
    for (uint32_t il = 0; il < n_layer; il++) {
        if (need[il] == 0) {
            continue;
        }
        const ggml_tensor * router = model.layers[il].ffn_gate_inp;
        ggml_backend_dev_t dev = router && router->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(router->buffer)) :
            router ? nullptr : model.dev_layer(il);
        ggml_backend_t backend = nullptr;
        for (auto & b : backends) {
            if (dev && ggml_backend_get_device(b.get()) == dev) {
                backend = b.get();
                break;
            }
        }
        if (!backend) {
            backend = backend_cpu;
            dev     = ggml_backend_get_device(backend_cpu);
        }
        int32_t d = -1;
        for (size_t j = 0; j < dev_list.size(); j++) {
            if (dev_list[j] == dev) {
                d = (int32_t) j;
            }
        }
        if (d < 0) {
            d = (int32_t) dev_list.size();
            dev_list.push_back(dev);
            st.devs.emplace_back();
            st.devs.back().backend = backend;
        }
        auto & D = st.devs[d];
        st.dev_of[il] = d;
        st.slot[il]   = D.n_slots++;
        D.k_max       = std::max(D.k_max, need[il]);
        st.k_alloc[il] = need[il];
    }
    for (size_t d = 0; d < st.devs.size(); d++) {
        auto & D = st.devs[d];
        ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead()*(n_layer + 2), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * c = ggml_init(ip);
        if (!c) {
            LLAMA_LOG_ERROR("%s: could not make %s\n", __func__, name);
            st = {};
            return false;
        }
        st.ctxs.emplace_back(c);
        D.big = ggml_new_tensor_3d(c, type, D.k_max, D.n_slots, cparams.n_ubatch);
        ggml_format_name(D.big, "%s_dev%zu", name, d);
        for (uint32_t il = 0; il < n_layer; il++) {
            if (st.dev_of[il] == (int32_t) d) {
                st.t[il] = ggml_view_2d(c, D.big, need[il], cparams.n_ubatch, D.big->nb[2], st.slot[il]*D.big->nb[1]);
                ggml_format_name(st.t[il], "%s-%u", name, il);
            }
        }
        size_t n_scratch = 0;
        for (uint32_t il = 0; il < scratch.size(); il++) {
            n_scratch = st.dev_of[il] == (int32_t) d ? std::max(n_scratch, scratch[il]) : n_scratch;
        }
        if (n_scratch > 0) {
            D.scratch = ggml_new_tensor_1d(c, GGML_TYPE_F32, n_scratch/sizeof(float));
            ggml_format_name(D.scratch, "%s_scratch_dev%zu", name, d);
            for (uint32_t il = 0; il < n_layer; il++) {
                st.scratch[il] = st.dev_of[il] == (int32_t) d ? D.scratch : st.scratch[il];
            }
        }
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev_list[d]);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: no room for %s on %s\n", __func__, name, ggml_backend_buft_name(buft));
            st = {};
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        st.bufs.emplace_back(buf);

        // the stage holds every token of the biggest batch, pinned so the copy really is async
        D.stage_n = (size_t) cparams.n_batch*D.k_max*D.n_slots;
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev_list[d]);
        if (host_buft) {
            D.stage_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, D.stage_n*sizeof(int32_t)));
        }
        if (D.stage_buf) {
            D.stage = (int32_t *) ggml_backend_buffer_get_base(D.stage_buf.get());
        } else {
            D.stage_vec.resize(D.stage_n);
            D.stage = D.stage_vec.data();
        }
    }
    return true;
}

void llama_context::ids_keep_room(uint32_t n_tokens) {
    for (const auto * st : { &ids_keep, &vals_keep }) {
        for (const auto & D : st->devs) {
            if (D.stage_at + (size_t) n_tokens*D.k_max*D.n_slots > D.stage_n) {
                ids_keep_drain(); // nobody read the earlier batches yet: sort them out first (waits)
                return;
            }
        }
    }
}

void llama_context::ids_keep_read(const llm_graph_result * res) {
    keep_read(ids_keep, res->ids_kept);
    keep_read(vals_keep, res->vals_kept);
    trace_shape.resize(model.hparams.n_layer(), { 0, 0 });
    for (const auto & e : res->trace_shape) {
        trace_shape[e[0]] = { e[1], e[2] };
    }
}

void llama_context::keep_read(ids_keep_state & st, const std::vector<std::array<int32_t, 3>> & kept) {
    // one block per device: the first n tokens of all its layers, n the most any of its layers computed
    for (size_t d = 0; d < st.devs.size(); d++) {
        auto & D = st.devs[d];
        ids_keep_state::pending p;
        p.dev = (int32_t) d;
        int32_t n = 0;
        for (const auto & e : kept) {
            const int32_t il = e[0];
            if (il >= 0 && (size_t) il < st.t.size() && st.dev_of[il] == (int32_t) d) {
                p.layers.push_back(e);
                n = std::max(n, e[2]);
            }
        }
        if (n == 0) {
            continue;
        }
        const size_t ints = (size_t) n*D.k_max*D.n_slots;
        if (D.stage_at + ints > D.stage_n) {
            for (const auto & e : p.layers) {
                st.bad[e[0]] = 1; // no room (ids_keep_room makes it before every decode, so this shouldn't happen)
            }
            continue;
        }
        p.at = D.stage_at;
        D.stage_at += ints;
        // queued on the stream that computed this micro-batch, so it lands before the next one writes the tensor again
        ggml_backend_tensor_get_async(D.backend, D.big, D.stage + p.at, 0, ints*sizeof(int32_t));
        st.queued.push_back(std::move(p));
    }
}

void llama_context::ids_keep_drain() {
    if (ids_keep.queued.empty() && vals_keep.queued.empty()) {
        return;
    }
    synchronize();
    for (auto * st : { &ids_keep, &vals_keep }) {
        keep_sort(*st);
    }
}

void llama_context::keep_sort(ids_keep_state & st) {
    auto put = [&](int32_t il, int32_t k, const int32_t * src, int32_t n, size_t stride) {
        if (st.bad[il]) {
            return;
        }
        if (st.k[il] != 0 && st.k[il] != k) {
            st.bad[il] = 1; // a changed count within one read
            return;
        }
        st.k[il] = k;
        auto & h = st.host[il];
        for (int32_t i = 0; i < n; i++) {
            h.insert(h.end(), src + i*stride, src + i*stride + k);
        }
    };
    for (const auto & p : st.queued) {
        const auto & D = st.devs[p.dev];
        const size_t tok = (size_t) D.k_max*D.n_slots;
        for (const auto & e : p.layers) {
            put(e[0], e[1], D.stage + p.at + (size_t) st.slot[e[0]]*D.k_max, e[2], tok);
        }
    }
    st.queued.clear();
    for (auto & D : st.devs) {
        D.stage_at = 0;
    }
}

int32_t llama_context::get_kept_expert_ids(int32_t il, const int32_t ** ids, int32_t * k) {
    auto & st = ids_keep;
    ids_keep_drain();
    if (ids) {
        *ids = nullptr;
    }
    if (k) {
        *k = 0;
    }
    if (il < 0 || (size_t) il >= st.t.size() || !st.t[il]) {
        return 0;
    }
    if (st.bad[il]) {
        return -1;
    }
    if (st.k[il] == 0) {
        return 0;
    }
    if (ids) {
        *ids = st.host[il].data();
    }
    if (k) {
        *k = st.k[il];
    }
    return (int32_t) (st.host[il].size()/st.k[il]);
}

int32_t llama_context::get_kept_trace_values(int32_t il, const float ** values, int32_t * k) {
    auto & st = vals_keep;
    ids_keep_drain();
    if (values) {
        *values = nullptr;
    }
    if (k) {
        *k = 0;
    }
    if (il < 0 || (size_t) il >= st.t.size() || !st.t[il] || st.k[il] == 0) {
        return 0;
    }
    if (st.bad[il]) {
        return -1;
    }
    const auto & h = st.host[il];
    const size_t w = st.k[il];
    const size_t n = h.size()/w;
    auto val = [&](size_t i) {
        float v;
        memcpy(&v, &h[i], sizeof(v));
        return v;
    };
    // the card keeps sums of squares. With MASS those of the picks' outputs, followed by what they are weighted by where the
    // weighted outputs lie inside a merged kernel (build_trace_mass)
    const bool   mass   = cparams.keep_trace == LLAMA_KEEP_TRACE_MASS;
    const size_t n_pick = !mass ? 1 : (size_t) il < ids_keep.k.size() ? ids_keep.k[il] : 0;
    if (n_pick == 0 || w % n_pick != 0) {
        return -1;
    }
    const float width = !mass && (size_t) il < trace_shape.size() ? (float) std::max(1, trace_shape[il][0]) : 1.0f;
    vals_out.resize(n*n_pick);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n_pick; j++) {
            float v = val(i*w + j);
            v = mass ? std::sqrt(v) : v/width;
            for (size_t m = n_pick; m < w; m += n_pick) {
                v *= std::fabs(val(i*w + m + j));
            }
            vals_out[i*n_pick + j] = v;
        }
    }
    if (values) {
        *values = vals_out.data();
    }
    if (k) {
        *k = (int32_t) n_pick;
    }
    return (int32_t) n;
}

void llama_context::get_kept_trace_shape(int32_t * n_width, int32_t * n_group) const {
    std::array<int32_t, 2> widest = { 0, 0 };
    for (const auto & e : trace_shape) {
        widest = std::max(widest, e);
    }
    if (n_width) {
        *n_width = widest[0];
    }
    if (n_group) {
        *n_group = widest[1];
    }
}

void llama_context::clear_kept_expert_ids() {
    synchronize();
    trace_shape.clear();
    for (auto * st : { &ids_keep, &vals_keep }) {
        st->queued.clear();
        for (auto & D : st->devs) {
            D.stage_at = 0;
        }
        for (size_t il = 0; il < st->host.size(); il++) {
            st->host[il].clear();
            st->k[il]   = 0;
            st->bad[il] = 0;
        }
    }
}

void llama_context::get_tensors(ggml_tensor * const * ts, void * const * dsts, const size_t * sizes, int32_t n) {
    std::vector<ggml_backend_t> used;
    for (int32_t i = 0; i < n; i++) {
        if (!ts[i] || !dsts[i] || sizes[i] == 0) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_last(), ts[i]);
        if (!backend) {
            ggml_backend_tensor_get(ts[i], dsts[i], 0, sizes[i]);
            continue;
        }
        ggml_backend_tensor_get_async(backend, ts[i], dsts[i], 0, sizes[i]);
        if (std::find(used.begin(), used.end(), backend) == used.end()) {
            used.push_back(backend);
        }
    }
    for (auto * backend : used) {
        ggml_backend_synchronize(backend);
    }
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    layer_inp_changed = true; // Lamplight 0568: sched_reserve decides

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        layer_inp_changed = true; // Lamplight 0568
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // Lamplight 0483 (upstream #35226 by Sanker and #35642 by Aman Gupta): a device of the draft itself, or the
    // processor, reads the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & dev : model.devices) {
        if (ggml_backend_dev_supports_buft(dev.dev, buft)) {
            return true;
        }
    }
    if (backend_cpu && ggml_backend_supports_buft(backend_cpu, buft)) {
        return true;
    }

    // backends also has the devices added only for ctx_other, e.g. the target's card when the draft is on another one:
    // the rows are gathered there and only they are copied. A buffer split by tensor would be copied whole every round,
    // host copies are faster then
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(buft);
    if (src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd_layer_inp(), cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

// Lamplight 0260: after a tree round the rejected rows leave the outputs (host and device copies alike), so drafters
// and samplers that read rows by batch index see the accepted path as a plain chain
bool llama_context::tree_compact(const int32_t * drop, int32_t n_drop) {
    if (n_drop <= 0) {
        return true;
    }
    synchronize();
    output_reorder();

    const int64_t n_rows = std::min<int64_t>(tree_n_rows, (int64_t) output_ids.size()); // batch rows of the last decode
    std::vector<uint8_t> gone(n_rows, 0);
    for (int32_t k = 0; k < n_drop; ++k) {
        if (drop[k] < 0 || drop[k] >= n_rows) {
            LLAMA_LOG_ERROR("%s: row %d is not in the last batch (%lld rows)\n", __func__, drop[k], (long long) n_rows);
            return false;
        }
        gone[drop[k]] = 1;
    }

    const uint64_t n_vocab    = model.vocab.n_tokens();
    const uint64_t n_embd_out = model.hparams.n_embd_out();
    const uint64_t n_embd_li  = model.hparams.n_embd_layer_inp();

    auto move_rows = [](float * data, size_t row, int64_t from, int64_t to) {
        if (data && from != to) {
            std::memmove(data + (size_t) to*row, data + (size_t) from*row, row*sizeof(float));
        }
    };

    // rows kept, in order; dense buffers are indexed by batch row
    std::vector<int32_t> new_ids(n_rows, -1);
    int64_t r_new = 0;
    int32_t o_new = 0;
    std::vector<std::pair<int64_t, int64_t>> dense_moves;
    for (int64_t r = 0; r < n_rows; ++r) {
        if (gone[r]) {
            continue;
        }
        dense_moves.push_back({r, r_new});
        const int32_t o = output_ids[r];
        if (o >= 0) {
            if (o != o_new) {
                if (logits.has_data())    { move_rows(logits.data, n_vocab, o, o_new); }
                if (embd.has_data())      { move_rows(embd.data, n_embd_out, o, o_new); }
                if (embd_nextn.has_data() && cparams.embeddings_nextn_masked) { move_rows(embd_nextn.data, n_embd_out, o, o_new); }
                if (sampling.logits.has_data())     { move_rows(sampling.logits.data, n_vocab, o, o_new); sampling.logits_count[o_new] = sampling.logits_count[o]; }
                if (sampling.probs.has_data())      { move_rows(sampling.probs.data, n_vocab, o, o_new); sampling.probs_count[o_new] = sampling.probs_count[o]; }
                if (sampling.candidates.has_data()) {
                    std::memmove(sampling.candidates.data + (size_t) o_new*n_vocab, sampling.candidates.data + (size_t) o*n_vocab, n_vocab*sizeof(llama_token));
                    sampling.candidates_count[o_new] = sampling.candidates_count[o];
                }
                if (sampling.sampled.has_data())    { sampling.sampled.data[o_new] = sampling.sampled.data[o]; }
            }
            new_ids[r_new] = o_new++;
        }
        ++r_new;
    }
    for (const auto & m : dense_moves) {
        if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
            move_rows(embd_nextn.data, n_embd_out, m.first, m.second);
        }
        for (auto & layer : embd_layer_inp) {
            if (layer.has_data()) {
                move_rows(layer.data, n_embd_li, m.first, m.second);
            }
        }
    }
    // the device copies drafters read in place
    for (ggml_tensor * t : { layer_inp_dev, h_nextn_dev }) {
        if (t == nullptr) {
            continue;
        }
        std::vector<uint8_t> row(t->nb[1]);
        for (const auto & m : dense_moves) {
            if (m.first != m.second && m.first < t->ne[1]) {
                ggml_backend_tensor_get(t, row.data(), m.first*t->nb[1], t->nb[1]);
                ggml_backend_tensor_set(t, row.data(), m.second*t->nb[1], t->nb[1]);
            }
        }
    }
    std::fill(output_ids.begin(), output_ids.end(), -1);
    std::copy(new_ids.begin(), new_ids.begin() + r_new, output_ids.begin());
    tree_n_rows = (uint32_t) r_new;
    n_outputs   = o_new;
    return true;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_sampler_keep_logits(llama_seq_id seq_id, bool keep) {
    if (keep) {
        sampling.keep_logits.insert(seq_id);
    } else {
        sampling.keep_logits.erase(seq_id);
    }
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// Lamplight 0616 cvec-refuse
bool llama_context::has_adapter_cvec_place(int32_t place) {
    if (!cvec->graph_place_any()) {
        sched_reserve(); // makes the graphs when they are due; nothing to do otherwise
    }
    return cvec->graph_place_has(place);
}

// Lamplight 0329 refusal-dial
bool llama_context::set_adapter_cvec_gate(
            const float * dirs,
            const float * scales,
                 size_t   n_place,
                int32_t   n_embd,
                   bool   gated) {
    LLAMA_LOG_DEBUG("%s: n_place = %zu, gated = %d\n", __func__, n_place, gated);

    bool res = cvec->gate_set(model, dirs, scales, n_place, n_embd, gated);

    sched_need_reserve = true;

    return res;
}

// Lamplight 0440 refusal-gate-threshold
bool llama_context::set_adapter_cvec_gate_thresholds(const float * thr, size_t n_place, bool whole) {
    const bool res = cvec->gate_set_thresholds(thr, n_place, whole);

    sched_need_reserve = true;

    return res;
}

void llama_context::gate_count(const llm_graph_result * res, const llama_ubatch & ubatch) {
    const size_t n_place = cvec->gate_n_place();
    const uint32_t n_tokens = ubatch.n_tokens;
    if (n_place == 0 || n_tokens == 0) {
        return;
    }

    // the output tokens, in the order the graph keeps them
    std::vector<uint32_t> outs;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (ubatch.output && ubatch.output[i]) {
            outs.push_back(i);
        }
    }

    size_t n_floats = 0;
    for (const auto & g : res->t_gate_c) {
        n_floats += ggml_nelements(g.c);
    }
    gate_buf.resize(n_floats);
    size_t off = 0;
    for (const auto & g : res->t_gate_c) {
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_last(), g.c);
        GGML_ASSERT(backend != nullptr);
        ggml_backend_tensor_get_async(backend, g.c, gate_buf.data() + off, 0, ggml_nbytes(g.c));
        off += ggml_nelements(g.c);
    }
    ggml_backend_sched_synchronize(sched_last());

    const size_t n_words = (n_place + 63) / 64;
    std::vector<uint64_t> tok_bits(n_tokens * n_words, 0);
    std::vector<uint8_t>  place_open(n_tokens);
    std::vector<float>    place_max(n_tokens);
    auto stats_for = [&](llama_seq_id s) -> gate_seq_stats & {
        auto & st = gate_stats[s];
        if (st.n_words != n_words || st.c_max.size() != n_place) {
            st = gate_seq_stats();
            st.n_words = n_words;
            st.c_max.assign(n_place, -INFINITY);
        }
        return st;
    };

    off = 0;
    for (const auto & g : res->t_gate_c) {
        const float * c = gate_buf.data() + off;
        const int64_t rows = ggml_nelements(g.c);
        off += rows;
        if (g.place < 0 || (size_t) g.place >= n_place) {
            continue;
        }
        const float t = cvec->gate_threshold(g.place);
        std::fill(place_open.begin(), place_open.end(), 0);
        std::fill(place_max.begin(), place_max.end(), -INFINITY);
        for (int64_t r = 0; r < rows; r++) {
            const int64_t k = r / g.per;
            if (g.outs ? k >= (int64_t) outs.size() : k >= (int64_t) n_tokens) {
                break;
            }
            const uint32_t i = g.outs ? outs[k] : (uint32_t) k;
            place_max[i] = std::max(place_max[i], c[r]);
            if (c[r] > t) {
                place_open[i] = 1;
            }
        }
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (place_max[i] == -INFINITY) {
                continue; // this token has no row here
            }
            if (place_open[i]) {
                tok_bits[i * n_words + g.place / 64] |= 1ull << (g.place % 64);
            }
            for (int32_t j = 0; j < ubatch.n_seq_id[i]; j++) {
                auto & st = stats_for(ubatch.seq_id[i][j]);
                st.c_max[g.place] = std::max(st.c_max[g.place], place_max[i]);
            }
        }
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        const llama_pos pos = ubatch.pos[i];
        if (pos < 0) {
            continue;
        }
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; j++) {
            auto & st = stats_for(ubatch.seq_id[i][j]);
            if ((size_t) pos >= st.seen.size()) {
                st.seen.resize((size_t) pos + 1, 0);
                st.open.resize(((size_t) pos + 1) * n_words, 0);
            }
            st.seen[pos] = 1;
            std::copy_n(tok_bits.begin() + (size_t) i * n_words, n_words, st.open.begin() + (size_t) pos * n_words);
        }
    }
}

int32_t llama_context::get_adapter_cvec_gate_stats(llama_seq_id seq, int64_t * n_tok, int64_t * n_open,
                                                   int64_t * open_place, float * c_max, size_t n_place) const {
    const size_t n = cvec->gate_n_place();
    auto it = gate_stats.find(seq);
    const gate_seq_stats * st = it == gate_stats.end() ? nullptr : &it->second;
    int64_t tok = 0, opened = 0;
    std::vector<int64_t> per(n_place, 0);
    if (st) {
        // positions past the end of the sequence were guesses thrown away
        llama_pos end = (llama_pos) st->seen.size() - 1;
        if (memory) {
            end = std::min(end, memory->seq_pos_max(seq));
        }
        for (llama_pos pos = 0; pos <= end; pos++) {
            if (!st->seen[pos]) {
                continue;
            }
            tok++;
            const uint64_t * b = st->open.data() + (size_t) pos * st->n_words;
            bool any = false;
            for (size_t w = 0; w < st->n_words; w++) {
                any = any || b[w] != 0;
            }
            opened += any;
            for (size_t p = 0; p < n_place && p < st->n_words * 64; p++) {
                per[p] += (b[p / 64] >> (p % 64)) & 1;
            }
        }
    }
    if (n_tok)  { *n_tok  = tok; }
    if (n_open) { *n_open = opened; }
    for (size_t p = 0; p < n_place; p++) {
        if (open_place) { open_place[p] = per[p]; }
        if (c_max)      { c_max[p] = st && p < st->c_max.size() ? st->c_max[p] : -INFINITY; }
    }
    return (int32_t) n;
}

// Lamplight 0449 refusal-gate-latch
void llama_context::set_adapter_cvec_gate_latch(bool on) {
    cvec->gate_set_latch(on);
    sched_need_reserve = true; // the graph gets (or loses) the mask
}

void llama_context::set_adapter_cvec_gate_seq_latched(llama_seq_id seq, bool latched) {
    cvec->gate_set_seq_latched(seq, latched); // only the mask's values change: graphs stay
}

llama_pos llama_context::get_adapter_cvec_gate_first_open(llama_seq_id seq, llama_pos from, int32_t * place) const {
    if (place) {
        *place = -1;
    }
    auto it = gate_stats.find(seq);
    if (it == gate_stats.end()) {
        return -1;
    }
    const gate_seq_stats & st = it->second;
    llama_pos end = (llama_pos) st.seen.size() - 1;
    if (memory) {
        end = std::min(end, memory->seq_pos_max(seq));
    }
    for (llama_pos pos = std::max<llama_pos>(0, from); pos <= end; pos++) {
        if (!st.seen[pos]) {
            continue;
        }
        const uint64_t * b = st.open.data() + (size_t) pos * st.n_words;
        for (size_t w = 0; w < st.n_words; w++) {
            if (b[w] != 0) {
                if (place) {
                    int32_t bit = 0;
                    while (((b[w] >> bit) & 1) == 0) {
                        bit++; // no __builtin_ctzll: MSVC builds this too
                    }
                    *place = (int32_t) (w * 64 + bit);
                }
                return pos;
            }
        }
    }
    return -1;
}

void llama_context::reset_adapter_cvec_gate_stats(llama_seq_id seq) {
    if (seq < 0) {
        gate_stats.clear();
    } else {
        gate_stats.erase(seq);
    }
}

bool llama_context::set_expert_mask(const uint8_t * keep, size_t len) {
    const auto & hparams = model.hparams;
    const size_t n_expert = hparams.n_expert;
    const size_t n_layer  = hparams.n_layer();

    // a layer must keep at least as many experts as it uses for each word, the live count included
    std::vector<uint32_t> n_keep;
    if (keep != nullptr && n_expert > 0 && len == n_layer*n_expert) {
        n_keep.assign(n_layer, 0);
        for (size_t il = 0; il < n_layer; il++) {
            for (size_t e = 0; e < n_expert; e++) {
                n_keep[il] += keep[il*n_expert + e] != 0;
            }
            if (il < expert_used_live.size() && expert_used_live[il] > n_keep[il]) {
                LLAMA_LOG_ERROR("%s: layer %zu keeps %u experts, it uses %u for each word\n", __func__, il, n_keep[il], expert_used_live[il]);
                return false;
            }
        }
    }

    bool res = emask->apply(model, keep, len);
    if (res) {
        emask_n_keep = std::move(n_keep);
    }

    sched_need_reserve = true;

    return res;
}

int32_t llama_context::set_expert_used(const int32_t * used, size_t n) {
    const auto & hparams = model.hparams;
    const uint32_t n_layer  = hparams.n_layer();
    const uint32_t n_expert = hparams.n_expert;

    if (n_expert == 0 || hparams.router_layer >= 0) {
        LLAMA_LOG_ERROR("%s: the model has no experts, or its layers share one router\n", __func__);
        return -4;
    }
    if (hparams.n_expert_varies()) {
        LLAMA_LOG_ERROR("%s: this brain's layers have different expert counts (a cut brain); not supported yet\n", __func__);
        return -4;
    }

    std::vector<uint32_t> next;
    if (used != nullptr && n > 0) {
        if (n != n_layer) {
            LLAMA_LOG_ERROR("%s: %zu counts, the model has %u layers\n", __func__, n, n_layer);
            return -1;
        }
        next.assign(n_layer, 0);
        bool any = false;
        for (uint32_t il = 0; il < n_layer; il++) {
            if (used[il] < 0 || (uint32_t) used[il] > n_expert || used[il] > LLAMA_MAX_EXPERTS) {
                LLAMA_LOG_ERROR("%s: layer %u: %d experts per word, it must be from 1 to %u (0 = the model's own)\n", __func__, il, used[il], n_expert);
                return -1;
            }
            // the model's own count is the same as none set
            next[il] = (uint32_t) used[il] == hparams.n_expert_used(il) ? 0 : (uint32_t) used[il];
            any = any || next[il] > 0;
            if (il < emask_n_keep.size() && next[il] > emask_n_keep[il]) {
                LLAMA_LOG_ERROR("%s: layer %u: the expert mask keeps %u experts, fewer than %u\n", __func__, il, emask_n_keep[il], next[il]);
                return -2;
            }
            // the MoE cache sized its slots and its zero slots for the model's own count
            if (moe_cache && next[il] > hparams.n_expert_used_max()) {
                LLAMA_LOG_ERROR("%s: layer %u: more than %u experts per word while the MoE cache is on\n", __func__, il, hparams.n_expert_used_max());
                return -5;
            }
        }
        if (!any) {
            next.clear();
        }
    }

    if (next == expert_used_live) {
        return 0;
    }

    synchronize();

    std::vector<uint32_t> prev = std::move(expert_used_live);

    auto point = [this]() {
        cparams.expert_used     = expert_used_live.empty() ? nullptr : expert_used_live.data();
        cparams.expert_used_n   = (uint32_t) expert_used_live.size();
        cparams.expert_used_gen++;
    };

    expert_used_live = std::move(next);
    point();

    // lay the working memory out again now, so a count that doesn't fit is refused here and not in the next decode
    sched_need_reserve = true;
    try {
        sched_reserve();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s, keeping the counts as they were\n", __func__, err.what());
        expert_used_live = std::move(prev);
        point();
        sched_need_reserve = true;
        sched_reserve();
        return -3;
    }

    LLAMA_LOG_INFO("%s: %s\n", __func__, expert_used_live.empty() ? "back to the model's own experts per word" : "experts per word set");

    return 0;
}

int32_t llama_context::get_expert_used(int32_t il) const {
    const auto & hparams = model.hparams;
    if (il < 0 || (uint32_t) il >= hparams.n_layer_all) {
        return -1;
    }
    if ((size_t) il < expert_used_live.size() && expert_used_live[il] > 0) {
        return (int32_t) expert_used_live[il];
    }
    return (int32_t) hparams.n_expert_used(il);
}

bool llama_context::set_dials(const struct llama_dial * d, size_t n) {
    bool res = dials->apply(model, d, n);

    sched_need_reserve = true;

    return res;
}

// Lamplight 0511 moe-scratch: the working memory that only big reading steps use holds experts while writing
void llama_context::moe_scratch_drop() {
    if (!moe_cache || !moe_cache->scratch_on()) {
        return;
    }
    moe_cache->scratch_end();
    gf_res_prev_active = nullptr;
    graph_slots_drop();
}

ggml_backend_t llama_context::moe_scratch_backend(size_t cache_size) const {
    if (!moe_cache || model.no_alloc() || cparams.pipeline_parallel || cparams.training || sched_child || cparams.moe_cache_borrow ||
            cparams.moe_cache_lend_ub > 0 || std::min(cparams.n_ctx, cparams.n_ubatch) <= 32 || cparams.n_seq_max > 32) {
        return nullptr;
    }
    if (const char * v = getenv("LLAMA_SHARE_COMPUTE_BUFFERS"); v != nullptr && atoi(v) != 0) {
        return nullptr; // 0466: a guesser's graphs would run over the slots every round
    }
    return moe_cache->scratch_backend(cache_size);
}

// the bytes of the card's working memory that small batches need, 0 if nothing is to be lent
size_t llama_context::moe_scratch_measure(uint32_t n_tokens, uint32_t n_seqs, const llama_memory_context_i * mctx) {
    moe_scratch_from_32 = 0;
    moe_scratch_tokens  = 32;
    moe_scratch_between = 0;
    ggml_backend_t backend = n_tokens > 32 ? moe_scratch_backend(SIZE_MAX) : nullptr;
    if (backend == nullptr) {
        return 0;
    }
    const char * mm = getenv("LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB"); // small graphs differ a little from the measured ones
    size_t need = 0;
    const auto measure = [&](uint32_t nt) {
        std::vector<size_t> sz(backend_ptrs.size(), 0);
        if (!graph_reserve(nt, n_seqs, std::max<uint32_t>(1, std::min(nt, cparams.n_outputs_max)), mctx, true, sz.data())) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_SCRATCH NOT USED: couldn't measure a small batch\n", __func__);
            return false;
        }
        for (size_t i = 0; i < sz.size(); ++i) {
            if (backend_ptrs[i] == backend) {
                need = std::max(need, sz[i]);
            }
        }
        return true;
    };
    const auto kept = [&]() {
        const double margin = mm != nullptr && *mm != 0 ? atof(mm)*1024*1024 : std::max(need/8.0, 16.0*1024*1024);
        return GGML_PAD((size_t) std::max(1.0, need + margin), 4096); // a margin below 0 is for tests
    };
    // Lamplight 0515: a batch of 32 can pick more experts than a group of layers has slots. It then copies those layers
    // whole, which is most of what it needs (Hy4.1 flash and Mistral 5 Nano at 16 GB: 500 to 900 MiB). Keep only what
    // batches need that find a slot for every pick; bigger ones are rare while writing and run without the lent slots
    const uint32_t fit = std::max(moe_cache->scratch_fit_tokens()/n_seqs*n_seqs, n_seqs);
    if (!measure(n_seqs) || !measure(fit)) {
        return 0;
    }
    const size_t from = kept();
    if (fit < 32/n_seqs*n_seqs) {
        if (!measure(32/n_seqs*n_seqs)) {
            return 0;
        }
        if (kept() > from) {
            moe_scratch_from_32 = kept();
            moe_scratch_tokens  = fit;
        }
    }
    LLAMA_LOG_INFO("%s: small batches (up to %u tokens) keep %.2f MiB of the working memory, up to 32 tokens would need %.2f\n",
            __func__, fit, from/1048576.0, std::max(from, kept())/1048576.0);
    return from;
}

void llama_context::moe_scratch_begin(size_t from) {
    if (from == 0) {
        return;
    }
    moe_scratch_from = 0;
    ggml_backend_t backend = moe_scratch_backend(SIZE_MAX);
    std::vector<llama_moe_cache::scratch_part> parts;
    size_t all = 0;
    for (int c = 0; backend != nullptr; ++c) {
        ggml_backend_buffer_t buf = ggml_backend_sched_get_chunk(sched.get(), backend, c, nullptr);
        if (buf == nullptr) {
            break;
        }
        const size_t size = ggml_backend_buffer_get_size(buf);
        const size_t off  = c == 0 ? from : 0; // a small batch stays in the first buffer
        all += size;
        if (size > off) {
            parts.push_back({ buf, off, size - off });
        } else if (c == 0) {
            break;
        }
    }
    if (parts.empty() || parts.front().off != from) {
        LLAMA_LOG_INFO("%s: the working memory (%.2f MiB) has no room to lend: small batches keep %.2f MiB\n", __func__, all/1048576.0, from/1048576.0);
        return;
    }
    moe_cache->scratch_begin(parts, moe_scratch_tokens);
    moe_scratch_from    = moe_cache->scratch_on() ? from : 0;
    moe_scratch_lent_tokens = moe_cache->scratch_tokens();
    moe_scratch_buffers = ggml_backend_sched_get_buffers_gen(sched.get());
}

bool llama_context::moe_scratch_before_graph(uint32_t n_tokens) {
    if (ggml_backend_sched_get_buffers_gen(sched.get()) != moe_scratch_buffers) {
        LLAMA_LOG_INFO("%s: the working memory was made again, its slots with it\n", __func__);
        return false;
    }
    ggml_backend_t backend = moe_scratch_backend(SIZE_MAX);
    if (backend == nullptr) {
        return false;
    }
    size_t first = 0;
    ggml_backend_sched_get_chunk(sched_last(), backend, 0, &first);
    if (first <= moe_scratch_from && ggml_backend_sched_get_plan_size(sched_last(), backend) <= first) {
        return true;
    }
    if (n_tokens <= moe_cache->scratch_tokens()) {
        const size_t plan = ggml_backend_sched_get_plan_size(sched_last(), backend);
        LLAMA_LOG_INFO("%s: a batch of %u tokens needs %.2f MiB of working memory, %.2f MiB were kept for it: more is kept from now on\n",
                __func__, n_tokens, plan/1048576.0, moe_scratch_from/1048576.0);
        moe_scratch_from = moe_scratch_tries-- > 0 ? GGML_PAD(std::max(plan, moe_scratch_from) + plan/16, 4096) : 0;
        return false;
    }
    moe_cache->scratch_lose();
    return true;
}

// Lamplight 0416 graph-slots
void llama_context::graph_slots_drop() {
    graph_slot_active = nullptr;
    for (auto & s : graph_slots) {
        s = {};
    }
}

bool llama_context::graph_slots_usable(const llama_ubatch & ubatch) const {
    if (graph_slots.empty() || graph_reuse_disable || ubatch.n_tokens > graph_slots_tokens || !sched || graph_nodes_reserved == 0) {
        return false;
    }
    // these work with the last graph built only: copies of the inputs in turn, a callback on each node, the kept picks,
    // the doorbell, a sampler that remembers its input tensors
    if (graph_slots_blocked || cparams.pipeline_parallel || cparams.cb_eval || cparams.keep_expert_ids || cparams.training || opt_ctx) {
        return false;
    }
    return std::none_of(sampling.samplers.begin(), sampling.samplers.end(), [](const auto & s) {
        return llama_sampler_backend_has_inputs(s.second);
    });
}

// the ready graph for this batch, or a new one in the slot that was free or unused the longest; graph_slot_active is set.
// nullptr: the batch takes the big scheduler
llm_graph_result * llama_context::graph_slot_get(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx) {
    graph_slot_active = nullptr;
    if (!graph_slots_usable(ubatch)) {
        return nullptr;
    }
    const uint64_t gen    = ggml_backend_sched_get_buffers_gen(sched.get());
    const uint64_t gen_kv = llama_kv_cache_copies_gen();

    graph_slot * pick = nullptr;
    for (auto & s : graph_slots) {
        if (s.ready && (s.gen != gen || s.gen_kv != gen_kv)) {
            s.ready = false; // the compute buffers moved, or a layer's second copy of its keys and values went on or off
        }
        const bool shape = s.ready && s.n_tokens == ubatch.n_tokens && s.n_outputs == n_outputs;
        if (shape) {
            graph_slot_active = &s;
            if (s.res->can_reuse(graph_params(s.res.get(), ubatch, mctx, gtype))) {
                return s.res.get();
            }
            graph_slot_active = nullptr;
        }
        if (!pick || (s.ready ? s.used : 0) < (pick->ready ? pick->used : 0)) {
            pick = &s;
        }
    }

    auto & s = *pick;
    const size_t max_nodes = std::min<size_t>(graph_max_nodes(), 4*graph_nodes_reserved + 4096);
    if (!s.sched || s.max_nodes < max_nodes) {
        s = {};
        s.sched.reset(ggml_backend_sched_new_shared(sched.get(), max_nodes));
        ggml_backend_sched_set_copy_callback(s.sched.get(), sched_copy_experts, this);
        s.res = std::make_unique<llm_graph_result>(max_nodes);
        s.max_nodes = max_nodes;
    }
    s.ready = false;
    s.res->reset();
    ggml_backend_sched_reset(s.sched.get());

    graph_slot_active = &s;
    auto * gf = model.build_graph(graph_params(s.res.get(), ubatch, mctx, gtype));
    if (!gf || !ggml_backend_sched_alloc_graph(s.sched.get(), gf)) {
        // it doesn't fit in the compute buffers as they are: the big scheduler makes them bigger
        s = {};
        graph_slot_active = nullptr;
        return nullptr;
    }
    s.gen       = gen;
    s.gen_kv    = llama_kv_cache_copies_gen(); // making the graph may have changed it
    s.n_tokens  = ubatch.n_tokens;
    s.n_outputs = n_outputs;
    return s.res.get();
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    share_sync(); // Lamplight 0466: whoever ran in these compute buffers last is done

    // Lamplight 0123 (LLAMA_KV_BODY): before a batch, the whole groups of words before it are sealed from a ring, on
    // the processor, once the back ends are done writing them (before apply, so no slot they sit in is reused yet)
    if (mctx && memory) {
        llama_kv_cache * kv = dynamic_cast<llama_kv_cache *>(memory.get());
        if (auto * h = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            kv = h->get_mem_attn();
        } else if (auto * w = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
            kv = w->get_base();
        }
        if (kv != nullptr && kv->body_due(ubatch)) {
            ggml_backend_sched_synchronize(sched.get());
            kv->body_seal(ubatch, cparams.n_threads_batch);
        }
    }
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // Lamplight 0527 (LLAMA_MOE_FOCUS)
    if (moe_focus && moe_focus_paused) { // Lamplight 0540
        cparams.moe_focus_measure = false;
        cparams.moe_focus_stop    = false;
        cparams.moe_standin       = false;
    } else if (moe_focus) {
        if (moe_focus->before(ubatch.n_tokens)) {
            synchronize();
            stream_ahead_drain();
            moe_focus->start();
        }
        cparams.moe_focus_measure = moe_focus->measure(ubatch.n_tokens);
        cparams.moe_focus_stop    = moe_focus->stopping(ubatch.n_tokens);
        cparams.moe_standin       = moe_focus->standing_in(ubatch.n_tokens); // Lamplight 0608
    }
    if (moe_cache) {
        moe_cache->standin_run(cparams.moe_standin);
    }

    // Lamplight 0042 (LLAMA_MOE_DOORBELL): between two words the card and the cache's thread are done; what the last
    // word decided goes up now, and when the doorbell goes on or off the graph is made again
    if (moe_cache && moe_cache->doorbell_between_words(ubatch.n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads)) {
        gf_res_prev_active = nullptr;
        graph_slots_drop();
    }

    const int64_t t_start_us = graph_times_every > 0 ? ggml_time_us() : 0;

    // Lamplight 0515: a batch of up to 32 tokens too big for the lent slots runs without them, so each layer is read the
    // way it is without lending: a layer copied whole instead of read from its slots can round differently (Mistral 5
    // Nano on CUDA, iq2-13). When such batches keep coming while writing (a guesser with long guesses, many chats), less
    // is lent, so they fit too
    if (moe_cache && moe_scratch_from > 0 && ubatch.n_tokens <= 32) {
        if (ubatch.n_tokens <= moe_scratch_lent_tokens) {
            moe_scratch_between = std::max(moe_scratch_between - 1, 0);
        } else {
            if (moe_cache->scratch_on()) {
                synchronize();
                moe_scratch_drop();
            }
            if (moe_scratch_from_32 > 0 && (moe_scratch_between += 4) >= 32) {
                LLAMA_LOG_INFO("%s: batches of up to 32 tokens keep emptying the slots in the working memory: %.2f MiB are kept for them instead of %.2f\n",
                        __func__, std::max(moe_scratch_from, moe_scratch_from_32)/1048576.0, moe_scratch_from/1048576.0);
                moe_scratch_from        = std::max(moe_scratch_from, moe_scratch_from_32);
                moe_scratch_from_32     = 0;
                moe_scratch_tokens      = 32;
                moe_scratch_lent_tokens = 32; // tried below; what fits is known then
            }
        }
    }

    // Lamplight 0511: lent again after it ended
    if (moe_cache && moe_scratch_from > 0 && !moe_cache->scratch_on() && ubatch.n_tokens <= moe_scratch_lent_tokens) {
        synchronize();
        moe_scratch_begin(moe_scratch_from);
        if (moe_cache->scratch_on() && ubatch.n_tokens > moe_scratch_lent_tokens) {
            moe_scratch_drop();
        }
        gf_res_prev_active = nullptr;
        graph_slots_drop();
    }

    // Lamplight 0416: a small batch runs the ready graph of its shape
    llm_graph_result * res_slot = graph_slot_get(ubatch, gtype, mctx);
    bool built = res_slot != nullptr && !graph_slot_active->ready;
    if (res_slot) {
        graph_slot_active->ready = true;
        graph_slot_active->used  = ++graph_slots_clock;
        n_reused += !built;
    }

    auto * res = res_slot ? res_slot : get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (res_slot) {
        // built or found above
    } else if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams) &&
            (!sched_child || gf_res_prev_gen == ggml_backend_sched_get_buffers_gen(sched.get()))) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        sched_set_eval();

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        bool allocated = ggml_backend_sched_alloc_graph(sched.get(), gf);
        if (!allocated && sched_child) { // Lamplight 0466
            sched_unshare();
            res->reset();
            ggml_backend_sched_reset(sched.get());
            sched_set_eval();
            gf = model.build_graph(graph_params(res, ubatch, mctx, gtype));
            allocated = gf != nullptr && ggml_backend_sched_alloc_graph(sched.get(), gf);
        }
        if (!allocated) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
        gf_res_prev_gen    = ggml_backend_sched_get_buffers_gen(sched.get());
        built = true;
    }

    // Lamplight 0511: a graph that runs over the slots in the working memory empties them; one that also reads them (it
    // needs more than the small batches measured at the start) or that moved the working memory ends the lending
    if (moe_cache && moe_cache->scratch_on() && !moe_scratch_before_graph(ubatch.n_tokens)) {
        moe_scratch_drop();
        res = get_gf_res_prev();
        res->reset();
        ggml_backend_sched_reset(sched.get());
        sched_set_eval();
        gf = model.build_graph(graph_params(res, ubatch, mctx, gtype));
        if (!gf || !ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        gf_res_prev_active = res;
        gf_res_prev_gen    = ggml_backend_sched_get_buffers_gen(sched.get());
        built = true;
    }
    const int64_t t_built_us = graph_times_every > 0 ? ggml_time_us() : 0;

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // Lamplight 0048: a graph at a borrowed step runs over the cache's first slots: empty them first
        if (cparams.moe_cache_borrow && moe_cache) {
            moe_cache->borrow_before_graph(ggml_backend_sched_get_plan_size(sched_last(), moe_cache->borrow_backend()));
        }

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    ggml_backend_sched_set_timing_kind(sched_last(), (int) ubatch.n_tokens); // Lamplight 0029
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    if (moe_focus && !moe_focus_paused && moe_focus->after(ubatch.n_tokens, cparams.moe_focus_measure, cparams.moe_standin)) { // Lamplight 0527
        ggml_backend_sched_synchronize(sched_last());
        stream_ahead_drain(); // it may still copy from the RAM cache
        moe_focus->finish();
    }

    if (graph_times_every > 0) { // LLAMA_GRAPH_TIMES: what making graphs costs, by batch size
        ggml_backend_sched_synchronize(sched_last());
        auto & t = graph_times[ubatch.n_tokens];
        t.n++;
        t.n_built  += built;
        t.us_build += built ? t_built_us - t_start_us : 0;
        t.us_run   += ggml_time_us() - t_built_us;
        if (t.n % graph_times_every == 0) {
            LLAMA_LOG_WARN("graph times (%s), %u tokens: %lld graphs, %lld made at %.2f ms each, the rest of a run %.2f ms\n",
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "MTP" : "main", ubatch.n_tokens, (long long) t.n, (long long) t.n_built,
                    t.n_built ? t.us_build/1e3/t.n_built : 0.0, t.us_run/1e3/t.n);
            t = {};
        }
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

// Lamplight 0492 dfly21: Hy4.1 flash's guesser reads the main brain's cached keys and last hidden state. This is the main
// brain's side: what each output word leaves behind for it
bool llama_context::set_dfly_guesser(const llama_model * model_dft) {
    std::vector<int32_t> layers;
    if (model_dft != nullptr) {
        if (model_dft->arch != LLM_ARCH_DFLY) {
            return false;
        }
        if (const char * why = static_cast<const llama_model_dfly *>(model_dft)->check_target(this)) {
            LLAMA_LOG_ERROR("%s: the DFly guesser can't be used: %s\n", __func__, why);
            return false;
        }
        layers = model_dft->target_layer_ids;
    }
    if (layers != cparams.dfly_layers) {
        synchronize();
        cparams.dfly_layers = std::move(layers);
        sched_need_reserve = true; // the picked cells are copied out of the graph
    }
    dfly_rows.clear();
    return true;
}

void llama_context::dfly_capture(const llm_graph_result * res, const llama_ubatch & ubatch) {
    ggml_tensor * t_h = res->get_embd();
    GGML_ASSERT(t_h != nullptr && t_h->ne[1] == (int64_t) n_outputs);

    // the words are picked from the output right after this, so waiting here costs nothing
    ggml_backend_sched_synchronize(sched_last());

    const size_t n_embd = t_h->ne[0];
    std::vector<float> h(n_embd*n_outputs);
    ggml_backend_tensor_get(t_h, h.data(), 0, h.size()*sizeof(float));

    // all the layers have picks, or none (the chat is short enough to be read whole)
    size_t n_cells = 0;
    std::vector<std::vector<int32_t>> cells;
    for (const int32_t il : cparams.dfly_layers) {
        const auto it = res->t_dfly_cells.find(il);
        if (it == res->t_dfly_cells.end()) {
            GGML_ASSERT(cells.empty());
            break;
        }
        n_cells = it->second->ne[0];
        cells.emplace_back(n_cells*n_outputs);
        ggml_backend_tensor_get(it->second, cells.back().data(), 0, cells.back().size()*sizeof(int32_t));
    }

    // a chat that goes back and writes other words: the old ones after them are gone
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            auto it = dfly_rows.find(ubatch.seq_id[i][s]);
            if (it != dfly_rows.end()) {
                it->second.erase(it->second.lower_bound(ubatch.pos[i]), it->second.end());
            }
        }
    }

    const bool all = n_outputs == ubatch.n_tokens;
    uint32_t   o   = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (!all && !ubatch.output[i]) {
            continue;
        }
        llama_dfly_row row;
        row.h.assign(h.begin() + o*n_embd, h.begin() + (o + 1)*n_embd);
        for (const auto & c : cells) {
            row.cells.insert(row.cells.end(), c.begin() + o*n_cells, c.begin() + (o + 1)*n_cells);
        }
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            auto & rows = dfly_rows[ubatch.seq_id[i][s]];
            rows[ubatch.pos[i]] = row;
            while (rows.size() > 32) { // a guess goes on from one of the words of the last batch
                rows.erase(rows.begin());
            }
        }
        ++o;
    }
}

// the guesser's side: W guesses for each of the chats, in one graph. 0 = ok; a chat the guesser can't go on from gets -1s
int32_t llama_context::dfly_draft(const llama_seq_id * seq_ids, const llama_token * id_last, int32_t n_seqs, int32_t n_draft, llama_token * out, float * conf) {
    if (model.arch != LLM_ARCH_DFLY) {
        LLAMA_LOG_ERROR("%s: not a DFly guesser\n", __func__);
        return -1;
    }
    const auto & dfly = static_cast<const llama_model_dfly &>(model);
    if (n_seqs < 1 || n_seqs > (int32_t) cparams.n_seq_max || n_draft < 1 || n_draft > (int32_t) dfly.n_draft_max()) {
        LLAMA_LOG_ERROR("%s: %d chats, %d guesses: at most %u and %u\n", __func__, n_seqs, n_draft, cparams.n_seq_max, dfly.n_draft_max());
        return -1;
    }

    llama_context & tgt = *cparams.ctx_other;
    tgt.synchronize();
    sched_reserve();

    std::fill(out,  out  + n_seqs*n_draft, LLAMA_TOKEN_NULL);
    std::fill(conf, conf + n_seqs*n_draft, 0.0f);

    const llama_kv_cache * kv = llama_model_dfly::target_cache(&tgt);
    const size_t n_embd  = model.hparams.n_embd;
    const size_t n_layer = dfly.target_layer_ids.size();
    const size_t top_k   = model.hparams.indexer_top_k;

    // which chats can be gone on from, and the cells each layer reads
    struct chat {
        int32_t                           idx;
        llama_pos                         pos; // of the last word, which the main brain has not read yet
        const llama_dfly_row            * row;
        std::vector<std::vector<int32_t>> cells;
    };
    std::vector<chat> chats;
    size_t n_max = 0;
    std::vector<uint8_t> seen;
    for (int32_t i = 0; i < n_seqs; ++i) {
        const auto it = tgt.dfly_rows.find(seq_ids[i]);
        const auto & cells = kv->get_cells(seq_ids[i]);
        const auto & own   = cells.seq_pos_get(seq_ids[i]); // (position, cell)
        if (it == tgt.dfly_rows.end() || own.empty()) {
            continue;
        }
        const llama_pos last = own.rbegin()->first;
        const auto row = it->second.find(last);
        if (row == it->second.end()) {
            continue;
        }
        chat c = { i, last + 1, &row->second, {} };
        if (own.size() <= top_k) {
            c.cells.resize(1);
            for (const auto & [p, cell] : own) {
                c.cells[0].push_back((int32_t) cell);
            }
        } else {
            if (row->second.cells.empty()) {
                continue;
            }
            const size_t n = row->second.cells.size()/n_layer;
            c.cells.resize(n_layer);
            for (size_t il = 0; il < n_layer; ++il) {
                seen.assign(cells.size(), 0);
                for (size_t j = 0; j < n; ++j) {
                    const int32_t cell = row->second.cells[il*n + j];
                    // picks scored -inf are cells of other chats, or ones that are among the others already
                    if (cell >= 0 && (uint32_t) cell < cells.size() && !seen[cell] && cells.seq_has(cell, seq_ids[i])) {
                        seen[cell] = 1;
                        c.cells[il].push_back(cell);
                    }
                }
            }
        }
        for (const auto & v : c.cells) {
            n_max = std::max(n_max, v.size());
        }
        chats.push_back(std::move(c));
    }
    if (chats.empty()) {
        return 0;
    }

    const uint32_t B = chats.size();
    const uint32_t W = n_draft;

    if (!dfly_step) {
        dfly_step = std::make_unique<llama_dfly_step>();
    }
    auto & st = *dfly_step;
    st.B = B;
    st.W = W;
    st.T = llama_dfly_step::total(n_max, W);
    st.tokens.assign((size_t) W*B, model.vocab.token_mask());
    st.pos.resize((size_t) W*B);
    st.h.resize(n_embd*B);
    st.rows.resize(n_layer);
    st.n_rows.resize(n_layer);
    const size_t K = st.K();
    for (uint32_t b = 0; b < B; ++b) {
        st.tokens[b*W] = id_last[chats[b].idx];
        for (uint32_t j = 0; j < W; ++j) {
            st.pos[b*W + j] = chats[b].pos + j;
        }
        std::copy(chats[b].row->h.begin(), chats[b].row->h.end(), st.h.begin() + b*n_embd);
    }
    for (size_t il = 0; il < n_layer; ++il) {
        st.rows[il].assign(K*B, 0);
        st.n_rows[il].resize(B);
        for (uint32_t b = 0; b < B; ++b) {
            const auto & v = chats[b].cells.size() == 1 ? chats[b].cells[0] : chats[b].cells[il];
            std::copy(v.begin(), v.end(), st.rows[il].begin() + b*K);
            st.n_rows[il][b] = v.size();
        }
    }

    llama_batch_allocr alloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = alloc.ubatch_reserve(W, B);

    n_outputs = W*B;
    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += W*B;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), nullptr, status);
    if (!res) {
        return status == GGML_STATUS_ABORTED ? 2 : -3;
    }

    std::vector<std::vector<llama_token>> guess(W, std::vector<llama_token>(B));
    std::vector<std::vector<float>>       sure (W, std::vector<float>(B, 1.0f));
    for (uint32_t s = 0; s < W; ++s) {
        ggml_tensor * t = res->t_dfly_guess[s];
        ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched_last(), t), t, guess[s].data(), 0, B*sizeof(llama_token));
        if (!res->t_dfly_conf.empty()) {
            t = res->t_dfly_conf[s];
            ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched_last(), t), t, sure[s].data(), 0, B*sizeof(float));
        }
    }
    ggml_backend_sched_synchronize(sched_last());
    synchronize();

    // LLAMA_DFLY_DUMP=<file>: what each run read and gave, for lamplight/tests/dfly21.py, which computes it again
    static const char * dump = getenv("LLAMA_DFLY_DUMP");
    if (dump && *dump) {
        if (std::ofstream f(dump, std::ios::binary | std::ios::app); f) {
            auto put = [&](const auto & v) { f.write((const char *) v.data(), v.size()*sizeof(v[0])); };
            const ggml_tensor * k0 = kv->get_k_storage(dfly.target_layer_ids[0]);
            put(std::vector<int32_t> { (int32_t) B, (int32_t) W, (int32_t) n_layer, (int32_t) n_embd, (int32_t) k0->ne[0] });
            put(st.tokens);
            put(st.pos);
            put(st.h);
            for (size_t il = 0; il < n_layer; ++il) {
                const ggml_tensor * k = kv->get_k_storage(dfly.target_layer_ids[il]);
                std::vector<uint8_t> raw(ggml_row_size(k->type, k->ne[0]));
                std::vector<float>   row(k->ne[0]);
                for (uint32_t b = 0; b < B; ++b) {
                    put(std::vector<int32_t> { st.n_rows[il][b] });
                    for (int32_t j = 0; j < st.n_rows[il][b]; ++j) {
                        ggml_backend_tensor_get(k, raw.data(), st.rows[il][b*K + j]*k->nb[1], raw.size());
                        if (k->type == GGML_TYPE_F32) {
                            memcpy(row.data(), raw.data(), raw.size());
                        } else {
                            ggml_get_type_traits(k->type)->to_float(raw.data(), row.data(), row.size());
                        }
                        put(row);
                    }
                }
            }
            for (uint32_t s = 0; s < W; ++s) {
                put(guess[s]);
                put(sure[s]);
            }
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t s = 0; s < W; ++s) {
            out [chats[b].idx*W + s] = guess[s][b];
            conf[chats[b].idx*W + s] = sure[s][b];
        }
    }
    return 0;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (model.arch == LLM_ARCH_DFLY) {
        LLAMA_LOG_ERROR("%s: a DFly guesser runs only through llama_dfly_draft\n", __func__);
        return -1;
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_last(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_last(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_last(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers,
                             const std::set<llama_seq_id> & keep_logits) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        // Lamplight 0271: or one whose raw logits are kept beside its backend sampler
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end() || keep_logits.count(seq_id) > 0) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

static void llama_pinned_upload_report(llama_pinned_upload * pu);   // Lamplight 0057
static void llama_stream_ahead_report(llama_stream_ahead * sa);     // Lamplight 0059

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    tree_n_rows = n_tokens_all; // Lamplight 0260: rows of this batch, for tree_compact
    if (balloc->has_tree()) {
        const char * why = memory ? memory->tree_unsupported() : "no chat memory";
        if (why) {
            LLAMA_LOG_ERROR("%s: this context can't verify tree rounds: %s\n", __func__, why);
            return -1;
        }
        if (balloc->has_tree_growth() && !memory->tree_can_grow()) {
            LLAMA_LOG_ERROR("%s: this context can't add rows to an open tree round\n", __func__);
            return -1;
        }
    }
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    const bool sampled_ids = model.dspark_fuse && batch_inp.tokens.front().has_state;
    const bool sampled_probs = sampled_ids && batch_inp.state[batch_inp.tokens.front().state_off + hparams.n_embd] > 0;
    if (sampled_ids) {
        const auto & first = batch_inp.tokens.front();
        if (n_tokens_all != hparams.dflash_block_size || n_tokens_all > cparams.n_ubatch ||
                n_outputs_all == 0 || n_outputs_all >= n_tokens_all || first.seq_ids.size() != 1 ||
                (sampled_probs && (n_outputs_all + 1 > 2ULL*hparams.n_embd || n_vocab <= 1 || n_vocab > (1 << 23)))) {
            LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block size or output count\n", __func__);
            return -1;
        }
        for (size_t i = 0; i < n_tokens_all; ++i) {
            const auto & row = batch_inp.tokens[i];
            if (row.seq_ids != first.seq_ids || row.id == LLAMA_TOKEN_NULL || row.has_embd ||
                    row.output != (i > 0 && i <= n_outputs_all)) {
                LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block layout\n", __func__);
                return -1;
            }
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    // Lamplight 0464 (upstream #30523): an error, not a crash
    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    // Lamplight: the kept expert picks must fit this step's experts per word before the graph is laid out, and the
    // host side needs room for every token of this batch before any copy is queued
    if (cparams.keep_expert_ids) {
        ids_keep_ensure();
        ids_keep_room(n_tokens_all);
    }

    // Lamplight 0024: whole layers in the cache for a long read, the hot experts back for writing
    if (cparams.moe_cache_read_ub > 0 && moe_cache) {
        const bool big   = (uint32_t) n_tokens_all > cparams.moe_cache_read_ub;
        const bool small = n_tokens_all <= 32;
        if ((big && !moe_cache->is_reading()) || (small && moe_cache->is_reading())) {
            synchronize();
            gf_res_prev_active = nullptr;
            graph_slots_drop();
            for (auto & r : gf_res_prev) {
                r->reset();
            }
            if (big) {
                moe_cache->begin_read_layout();
            } else {
                moe_cache->end_read_layout();
            }
        }
    }

    // Lamplight 0023: a refill running behind the writing; at the fixed token count, wait for it and use the cache
    // again (the graphs made without it are dropped, so the next one gets its slots)
    if (moe_cache && moe_cache->is_filling()) {
        const bool big = cparams.moe_cache_lend_ub > 0 && (uint32_t) n_tokens_all > cparams.moe_cache_lend_ub;
        if (big || cparams.moe_cache_fill_seen >= cparams.moe_cache_lend_behind) {
            synchronize();
            moe_cache->finish_fill();
            gf_res_prev_active = nullptr;
            graph_slots_drop();
            for (auto & r : gf_res_prev) {
                r->reset();
            }
        } else {
            cparams.moe_cache_fill_seen += (uint32_t) n_tokens_all;
        }
    }

    // Lamplight 0022: lend the MoE cache to a big read, take it back when writing starts (or for a small tail)
    if (cparams.moe_cache_lend_ub > 0 && moe_cache) {
        const bool big   = (uint32_t) n_tokens_all > cparams.moe_cache_lend_ub;
        const bool small = n_tokens_all <= 32;
        if ((big && !cparams.moe_cache_lent) || (small && cparams.moe_cache_lent)) {
            const int64_t t0 = ggml_time_us();
            synchronize();
            // the working memory goes first, so the card never holds both layouts at once
            gf_res_prev_active = nullptr;
            graph_slots_drop();
            for (auto & r : gf_res_prev) {
                r->reset();
            }
            gf_res_reserve->reset();
            sched.reset();
            sched_need_reserve = true;
            try {
                if (big) {
                    moe_cache->lend();
                } else if (cparams.moe_cache_lend_behind > 0 && moe_cache->restore_behind()) {
                    cparams.moe_cache_fill_seen = (uint32_t) n_tokens_all; // this decode is the first without it
                } else {
                    moe_cache->restore();
                }
                cparams.moe_cache_lent = big;
                sched_reserve();
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: %s while %s the MoE cache\n", __func__, err.what(), big ? "lending" : "taking back");
                return -2;
            }
            LLAMA_LOG_INFO("%s: MoE cache %s in %.1f ms\n", __func__, big ? "lent" : "back", (ggml_time_us() - t0)/1000.0);
        }
    }

    // Lamplight 0634: a chat memory that starts small grows before the batch looks for its cells
    if (grow_max > 0 && memory->grow_used() + n_tokens_all > memory->grow_size()) {
        try {
            grow_root()->grow_room(memory->grow_used() + n_tokens_all, false);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: %s while the chat memory grew\n", __func__, err.what());
            return -2;
        }
    }

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // Lamplight 0064 (LLAMA_EQUAL_PARTS=1, off unless set): a read is cut into equal parts on a 256-token grid, not
    // into full steps and a small rest (BE29's 128K read ended in an 11-token piece). Never bigger than the step, so the
    // working memory measured for the step holds. From Avalon (freriadoc/Avalon, MIT).
    uint32_t n_ub_use = cparams.n_ubatch;
    if (step_use > 0 && step_use < n_ub_use) {
        n_ub_use = step_use; // Lamplight 0287: GUPPI's step tuner
    }
    {
        static const bool equal_parts = [] { const char * v = getenv("LLAMA_EQUAL_PARTS"); return v && atoi(v) > 0; }();
        const uint32_t n_all = balloc->get_n_tokens();
        if (equal_parts && n_all > cparams.n_ubatch && cparams.causal_attn) {
            const uint32_t k    = (n_all + n_ub_use - 1)/n_ub_use;
            const uint32_t part = std::min(n_ub_use, ((n_all + k - 1)/k + 255)/256*256);
            if (part < n_ub_use) {
                n_ub_use = part;
                LLAMA_LOG_INFO("%s: equal parts: %u tokens in %u parts of up to %u (step %u)\n", __func__, n_all, (n_all + part - 1)/part, part, cparams.n_ubatch);
            }
        }
    }

    // Lamplight 0175: the live guard may read this decode at a smaller step (the card is slowed, or near its edge)
    if (llama_live_guard * g = guard()) {
        n_ub_use = g->step(n_ub_use, balloc->get_n_tokens());
    }

    while (true) {
        mctx = memory->init_batch(*balloc, n_ub_use, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all, sampled_ids, sampled_probs) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        llama_load_mem_watch(ubatch.n_tokens); // Lamplight 0379: where RAM goes while answering (LLAMA_LOAD_MEM_REPORT=1)

        if (res && cparams.keep_expert_ids && !res->ids_kept.empty()) {
            ids_keep_read(res);
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers, sampling.keep_logits)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_last(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_last(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        if (!cparams.dfly_layers.empty() && n_outputs > 0) {
            dfly_capture(res, ubatch);
        }

        // Lamplight 0440 refusal-gate-threshold: count where the refusal gate opened, per sequence
        if (!res->t_gate_c.empty()) {
            gate_count(res, ubatch);
        }

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_last(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers || sampled_ids) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_last());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_last(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_last(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_last(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // Lamplight 0057: one line per long read that went through the pinned ring (the totals so far)
    if (pinned_upload) {
        llama_pinned_upload_report(pinned_upload.get());
    }
    if (stream_ahead) {
        llama_stream_ahead_report(stream_ahead.get());
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs, bool sampled_ids, bool sampled_probs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    sampling.outputs_ready = false;
    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd_out = hparams.n_embd_out();
    const auto n_embd_layer_inp = hparams.n_embd_layer_inp();

    bool has_logits     = !sampled_ids && (!cparams.embeddings || graph_has_logits);
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd_layer_inp * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (sampled_ids && !has_sampling) {
        backend_token_count = n_outputs_max;
        backend_float_count = sampled_probs ? n_vocab*n_outputs_max : 0;
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd_layer_inp * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.candidates_count.clear();
    }

    if (has_sampling || sampled_probs) {
        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);
        sampling.probs_count.assign(n_outputs_max, 0);
    } else {
        sampling.probs = {nullptr, 0};
        sampling.probs_count.clear();
    }
    if (has_sampling || sampled_ids) {
        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);
        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.sampled = {nullptr, 0};
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd_layer_inp());
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_last(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_layer_inp = model.hparams.n_embd_layer_inp();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
        if (sampling.probs.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }
            std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
        }
        if (sampling.sampled.has_data()) {
            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd_layer_inp; ++k) {
                        std::swap(layer.data[i*n_embd_layer_inp + k], layer.data[j*n_embd_layer_inp + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    if (cparams.input_sums != nullptr) {
        // Lamplight 0625: a loop may read a weight a few times over
        return graph_max_nodes_plain() + 8u*(uint32_t) cparams.input_sums->size();
    }
    if (cparams.keep_trace > LLAMA_KEEP_TRACE_EXPERTS) {
        // Lamplight 0551: the nodes that work the numbers out
        return graph_max_nodes_plain() + 16u*model.hparams.n_layer();
    }
    return graph_max_nodes_plain();
}

uint32_t llama_context::graph_max_nodes_plain() const {
    uint32_t res;
    if (model.arch == LLM_ARCH_DORY || model.arch == LLM_ARCH_DORY2) {
        // Dory (PR #30306, #32766): every loop re-runs the shared block, so the graph grows with the loop count (at most 4)
        res = std::max<uint32_t>(1024u, 32u * 4u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_RAON1) {
        // Raon-1 (BE 0080, from Krafton's fork): the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(cparams.n_ubatch * 160u, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_RAON1_NANO) {
        // Raon-1 nano (BE 0081, from Krafton's fork): the graph does not grow with n_tokens
        res = std::max<uint32_t>(1024u, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
        model.arch == LLM_ARCH_HRM_TEXT) {
        res = std::max<uint32_t>(1024u, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_METIS16 ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_CLOVER_MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        model.arch == LLM_ARCH_XING4_0 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4 ||
        model.arch == LLM_ARCH_HY_V4_FLASH ||
        model.arch == LLM_ARCH_DFLY ||
        model.arch == LLM_ARCH_INKLING2 ||
        model.arch == LLM_ARCH_INKLING2_LOOP) {
        res = std::max<uint32_t>(1024u, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && (model.hparams.dflash_selector_rank > 0 || model.hparams.dspine_bridge_eps > 0.0f)) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        // Lamplight 0168: a dense brain with few tensors per layer (Phi-4 14B: fused qkv and gate+up, 6 a layer) ran out of
        // room with flash attention and a quantized KV cache (ggml_hash_insert "fatal error" in the scheduler, stock
        // llama.cpp b12359 too). 16 more nodes a layer covers it with room to spare.
        res += 16u*model.hparams.n_layer();
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // Lamplight: each extra expert per word adds a view and an add in its layer
    for (uint32_t il = 0; il < expert_used_live.size(); il++) {
        const uint32_t own = model.hparams.n_expert_used(il);
        if (expert_used_live[il] > own) {
            res += 2*(expert_used_live[il] - own);
        }
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    // Lamplight 0039: Progressive Memory adds about 40 tensors per attention layer for each part it reads
    if (const char * ts = getenv("LLAMA_KV_TIERS"); ts != nullptr && *ts != '\0') {
        const uint32_t n_parts = 2 + (uint32_t) std::count(ts, ts + strlen(ts), ',');
        res += model.hparams.n_layer() * n_parts * 40;
    }

    // Lamplight 0106: each extra look-ahead depth adds a guess (about 6 tensors) to every layer, and the learned
    // correction about 6 more per depth
    if (cparams.moe_cache_size > 0 && getenv("LLAMA_MOE_LOOKAHEAD") != nullptr) {
        const char * dp = getenv("LLAMA_MOE_LOOKAHEAD_DEPTH");
        const uint32_t n_depth = dp != nullptr && *dp != '\0' ? 1 + (uint32_t) std::count(dp, dp + strlen(dp), ',') : 1;
        const char * lr = getenv("LLAMA_MOE_LOOKAHEAD_LEARN");
        const bool learn = lr != nullptr && atoi(lr) > 0;
        res += model.hparams.n_layer()*std::min<uint32_t>(n_depth, 4)*(8 + (learn ? 8 : 0));
    }

    // Lamplight 0025: making a mask in the graph adds up to 64 blocks of at most 10 tensors, for up to 3 masks
    if (cparams.kq_mask_build) {
        res += 3*64*10;
    }

    // Lamplight 0252 (LLAMA_KV_STRATA): StrataFlux builds each row's attention on its own, about 80 tensors a row
    if (const char * st = getenv("LLAMA_KV_STRATA"); st != nullptr && *st != '\0') {
        const char * sr = getenv("LLAMA_KV_STRATA_ROWS");
        const uint32_t rows = sr != nullptr && atoi(sr) > 0 ? std::min(atoi(sr), 64) : 16;
        res += model.hparams.n_layer()*rows*128u;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    graph_slots_drop();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    graph_nodes_reserved = std::max<size_t>(graph_nodes_reserved, ggml_graph_n_nodes(gf));
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        if (sched_child) { // Lamplight 0466: more than the main brain's buffers hold: buffers of its own
            sched_unshare();
            return graph_reserve(n_tokens, n_seqs, n_outputs, mctx, split_only, sizes);
        }
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_last(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.emask       =*/ emask.get(),
        /*.moe_focus   =*/ moe_focus.get(),
        /*.dials       =*/ dials.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.hdmd        =*/ model.hdmd.rot.empty() ? nullptr : &model.hdmd,
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.dfly        =*/ dfly_step.get(),
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched_last(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched_last()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

// Lamplight 0019: weight prefetch while reading a prompt. Off unless LLAMA_PREFETCH_EXPERTS=1.
//
// When part of a mixture-of-experts brain stays in RAM and a big batch (prompt reading) runs its layers on the card,
// the scheduler copies each layer's experts to the card right before that layer, on the card's own stream, so the card
// waits for every copy. Here, once a layer's tensor has been sent with most of its experts in use, the same tensor of
// the next layer in RAM is copied whole into a staging buffer on the card, on a second stream of the same card, while
// this layer computes. When the scheduler asks for that tensor, the card waits for the copy (on the card, not the
// processor) and moves it from the staging buffer to its place, a copy inside the card's memory.
//
// One staging buffer per kind of expert tensor (gate, up, down, gate_up), each the size of the biggest one in RAM, so
// about one layer of experts more on the card; it is allocated at first use and, if the card has no room, the
// prefetch turns itself off with a warning. A staging buffer is only written again after the card has moved its last
// contents (an event recorded after that move). No math code and no scheduler code change: this sits in the copy
// callback llama already gives the scheduler. Only for batches that use at least half the experts (prompt reading);
// one-word writing is untouched.
// Lamplight 0057: a long read's uploads from RAM through a pinned ring (LLAMA_MOE_PINNED_UPLOAD=1, off unless set).
// The brain's experts sit in a memory map, which is plain pageable memory: the card copies from it through the driver's
// own small staging buffer, and the call returns only once the bytes are staged, so the copy is neither asynchronous
// nor at the link's speed (on Windows the driver refuses to pin a read-only file mapping). Here worker threads copy
// each piece into one of two pinned slots (page faults land on them, not on the card's stream) while the card takes
// the slot before over the link. Same bytes to the same place: the words do not change.
// Idea from Avalon (freriadoc/Avalon, MIT), whose experts sit in registered memory; the code is ours.
struct llama_pinned_upload {
    using alloc_t = void * (*)(size_t);
    using free_t  = void (*)(void *);

    size_t                 slot_bytes = 0;
    void                 * pin[2]     = { nullptr, nullptr };
    std::vector<uint8_t>   plain[2];               // test mode only (the stand-in card has no pinned memory)
    ggml_backend_event_t   done[2]    = { nullptr, nullptr };
    bool                   busy[2]    = { false, false };
    ggml_backend_t         last       = nullptr;   // the backend the slots' copies were queued on
    free_t                 pin_free   = nullptr;
    int                    turn       = 0;

    // the copy threads: each takes its share of one piece
    std::vector<std::thread> pool;
    std::mutex               mu;
    std::condition_variable  cv_go, cv_done;
    uint64_t                 job = 0;
    int                      left = 0;
    int                      n_workers = 0;
    size_t                   min_split = (size_t) 4 << 20;   // pieces smaller than this are copied by one thread
    bool                     stop = false;
    uint8_t       * job_dst = nullptr;
    const uint8_t * job_src = nullptr;
    size_t          job_n   = 0;

    uint64_t n_bytes = 0, n_pieces = 0, n_waits = 0, n_direct = 0;
    int64_t  t_copy_us = 0, t_wait_us = 0;
    uint64_t n_registered = 0, n_registered_reported = 0; // Lamplight 0109: bytes that went straight up from registered RAM

    ~llama_pinned_upload() {
        if (last) {
            ggml_backend_synchronize(last);
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto & t : pool) {
            t.join();
        }
        for (int i = 0; i < 2; i++) {
            if (done[i])          { ggml_backend_event_free(done[i]); }
            if (pin[i] && pin_free) { pin_free(pin[i]); }
        }
        report();
    }

    // the totals so far, printed only when something new went through the ring
    uint64_t n_reported = 0;
    void report() {
        if (n_registered != n_registered_reported) {
            n_registered_reported = n_registered;
            LLAMA_LOG_INFO("%s: %.2f MiB went straight up from RAM registered with the card (0109), past the ring\n", who, n_registered/1048576.0);
        }
        if (n_pieces == n_reported) {
            return;
        }
        n_reported = n_pieces;
        LLAMA_LOG_INFO("%s: %.2f MiB in %llu pieces through the pinned ring (%llu small copies direct), copying %.1f ms, waiting for a slot %.1f ms (%llu waits)\n",
                who, n_bytes/1024.0/1024.0, (unsigned long long) n_pieces, (unsigned long long) n_direct,
                t_copy_us/1000.0, t_wait_us/1000.0, (unsigned long long) n_waits);
    }

    static int env_int(const char * name, int def, int lo, int hi) {
        const char * v = getenv(name);
        if (!v || !*v) {
            return def;
        }
        const int x = atoi(v);
        return x < lo || x > hi ? def : x;
    }

    bool        pinned_mem = false;
    const char * who = "llama_pinned_upload";

    bool init(ggml_backend_t backend) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return false;
        }
        slot_bytes = (size_t) env_int("LLAMA_MOE_PINNED_UPLOAD_MIB", 64, 1, 1024) << 20;
        const int n_threads = env_int("LLAMA_MOE_PINNED_UPLOAD_THREADS", 4, 1, 32);
        const bool test = getenv("LLAMA_MOE_PINNED_UPLOAD_TEST") && atoi(getenv("LLAMA_MOE_PINNED_UPLOAD_TEST")) != 0;

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto pin_alloc = reg ? (alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pinned_alloc") : nullptr;
        pin_free       = reg ? (free_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pinned_free")  : nullptr;
        // Lamplight 0339: Vulkan's host memory the card reads straight from (LLAMA_MOE_PINNED_UPLOAD_VK=1, off unless set)
        if (reg && !(pin_alloc && pin_free) && getenv("LLAMA_MOE_PINNED_UPLOAD_VK") && atoi(getenv("LLAMA_MOE_PINNED_UPLOAD_VK")) != 0) {
            pin_alloc = (alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_pinned_alloc");
            pin_free  = (free_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_pinned_free");
        }
        for (int i = 0; i < 2; i++) {
            if (pin_alloc && pin_free) {
                pin[i] = pin_alloc(slot_bytes);
                if (!pin[i]) {
                    LLAMA_LOG_WARN("%s: !!! pinned upload NOT USED: the driver refused %zu MiB of pinned memory\n", who, slot_bytes >> 20);
                    return false;
                }
            } else if (test) {
                plain[i].resize(slot_bytes);   // the stand-in card: same pipeline, plain memory
                pin[i] = plain[i].data();
            } else {
                LLAMA_LOG_WARN("%s: !!! pinned upload NOT USED: %s has no pinned memory\n", who, ggml_backend_dev_name(dev));
                return false;
            }
            done[i] = ggml_backend_event_new(dev);   // nullptr where events aren't supported: the slot waits for the backend
        }
        if (test && !(pin_alloc && pin_free)) {
            pin_free = nullptr;   // the vectors free themselves
        }
        if (test) {
            min_split = 0;   // the tests' small brain: every piece goes through the threads
        }
        n_workers = n_threads - 1;   // the calling thread is the last copier
        for (int i = 0; i < n_workers; i++) {
            pool.emplace_back([this, i] { worker(i); });
        }
        pinned_mem = pin_alloc && pin_free;
        LLAMA_LOG_INFO("%s: long reads upload from RAM through 2 x %zu MiB of %s memory, %d copy threads\n",
                who, slot_bytes >> 20, pinned_mem ? "pinned" : "plain (test)", n_threads);
        return true;
    }

    // part i of n of the current piece
    void part(int i, int n) {
        const size_t per   = (job_n + n - 1) / n;
        const size_t begin = std::min(job_n, (size_t) i * per);
        const size_t end   = std::min(job_n, begin + per);
        if (end > begin) {
            memcpy(job_dst + begin, job_src + begin, end - begin);
        }
    }

    void worker(int me) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_go.wait(lk, [&] { return stop || job != seen; });
                if (stop) {
                    return;
                }
                seen = job;
            }
            part(me, n_workers + 1);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--left == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void copy_piece(uint8_t * dst, const uint8_t * src, size_t n) {
        if (n_workers == 0 || n < min_split) {
            memcpy(dst, src, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            job_dst = dst; job_src = src; job_n = n;
            left = n_workers;
            job++;
        }
        cv_go.notify_all();
        part(n_workers, n_workers + 1);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return left == 0; });
    }

    void wait_slot(int s) {
        if (!busy[s]) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        if (done[s]) {
            ggml_backend_event_synchronize(done[s]);
        } else {
            ggml_backend_synchronize(last);
        }
        t_wait_us += ggml_time_us() - t0;
        n_waits++;
        busy[s] = false;
    }

    // dst[offset .. offset + size) = src[0 .. size), queued on backend's stream like ggml_backend_tensor_set_async
    void upload(ggml_backend_t backend, ggml_tensor * dst, const uint8_t * src, size_t offset, size_t size) {
        if (llama_ram_registered(src, size)) {
            // Lamplight 0109: registered with the card already, so it goes straight up at the link's speed
            ggml_backend_tensor_set_async(backend, dst, src, offset, size);
            n_registered += size;
            return;
        }
        if (size < ((size_t) 256 << 10)) {
            ggml_backend_tensor_set_async(backend, dst, src, offset, size);   // a small copy isn't worth a slot
            n_direct++;
            return;
        }
        if (last && last != backend) {
            ggml_backend_synchronize(last);   // the slots' copies were on another stream
            busy[0] = busy[1] = false;
        }
        last = backend;
        for (size_t at = 0; at < size; ) {
            const size_t n = std::min(slot_bytes, size - at);
            const int s = turn;
            turn ^= 1;
            wait_slot(s);   // the card has taken this slot's last piece
            const int64_t t0 = ggml_time_us();
            copy_piece((uint8_t *) pin[s], src + at, n);
            t_copy_us += ggml_time_us() - t0;
            ggml_backend_tensor_set_async(backend, dst, pin[s], offset + at, n);
            if (done[s]) {
                ggml_backend_event_record(done[s], backend);
            }
            busy[s] = true;
            n_bytes += n;
            n_pieces++;
            at += n;
        }
    }
};

static void llama_pinned_upload_report(llama_pinned_upload * pu) {
    pu->report();
}

// Lamplight 0059: on a long read, while one expert weight of a layer computes, the layer's other expert weights
// (up and down after gate, or down after gate_up) go up from RAM on a second stream of the card into a landing zone,
// only the experts this step picked that the cache doesn't hold (the layer's weights share the same picks, so it is
// exact). When the scheduler then asks for that weight, the card's stream waits for the landing zone (an event, never a
// processor flag) and copies the experts from it card to card. LLAMA_MOE_STREAM_AHEAD=1, off unless set; the landing zone is
// LLAMA_MOE_STREAM_AHEAD_MIB (default 256) of card memory, and experts that don't fit go up as before. Lossless: the same
// bytes reach the same place. Step 2 of the BE34 streaming design; idea from Avalon (freriadoc/Avalon, MIT), code ours.
struct llama_stream_ahead {
    struct staged_t {
        std::vector<int64_t> off;         // landing offset of each expert, -1 if not staged
        ggml_tensor        * land   = nullptr; // Lamplight 0067: the zone it landed in (the landing zone, or the next layer's)
        ggml_backend_event_t ready  = nullptr;
        bool                 queued = false; // all of its copies queued on the copier and ready recorded
        bool                 waited = false; // the card's stream waits for ready already
    };
    struct job {
        const ggml_tensor * w;
        std::vector<std::pair<int64_t, size_t>> items; // expert, landing offset
        std::vector<const void *> from;                // Lamplight 0067: where each comes from (the RAM cache's copy, or the brain file's map)
        ggml_tensor * land = nullptr;                  // the zone it lands in
        ggml_backend_event_t after = nullptr;          // 0067: the card's stream recorded this once it read the zone before
        bool next = false;                             // 0067: for the next layer (staged_next)
    };

    ggml_backend_t        copier  = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    ggml_context        * ctx     = nullptr;
    ggml_tensor         * landing = nullptr;
    ggml_context_ptr      ctx_views;
    size_t                cap = 0, used = 0;
    std::unique_ptr<llama_pinned_upload> ring;    // the copier's own ring (0057), when there is pinned memory
    std::map<const ggml_tensor *, std::vector<const ggml_tensor *>> siblings;
    std::map<const ggml_tensor *, staged_t> staged;
    std::vector<ggml_backend_event_t> events;
    size_t next_event = 0;
    bool   threaded   = false;

    std::thread             th;
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<job>         q;
    bool                    stop = false;

    // Lamplight 0067 (LLAMA_MOE_STREAM_NEXT=1, with stream ahead): on a long read where a layer picks most of its
    // experts, the next layer's first expert weight goes up on the second stream into its own zone while this layer
    // computes (its misses only: what the copy cache holds is copied card to card as before). Every staged expert comes
    // from the RAM cache (0060) when it holds it, else from the brain file.
    ggml_backend_buffer_t buf_next = nullptr;
    ggml_context        * ctx_next = nullptr;
    ggml_tensor         * landing_next = nullptr;
    size_t                cap_next = 0;
    int                   next_pct = 50;
    std::map<const ggml_tensor *, const ggml_tensor *> next_first; // a layer's first expert weight in RAM -> the next layer's
    std::map<const ggml_tensor *, staged_t> staged_next;           // what went up for the next layer (keyed by its weight)
    ggml_backend_event_t next_read = nullptr; // the card's stream read the next zone (before it is filled again)
    bool   next_read_set = false;
    bool   ram_pending   = false;              // copies from the RAM cache queued since the last drain
    uint64_t n_next = 0, n_next_served = 0, n_from_ram = 0, n_next_layers = 0;
    size_t   next_bytes = 0, from_ram_bytes = 0;

    bool     verify = getenv("LLAMA_MOE_STREAM_AHEAD_VERIFY") && atoi(getenv("LLAMA_MOE_STREAM_AHEAD_VERIFY")) > 0;
    uint64_t n_checked = 0, n_bad = 0;
    uint64_t n_staged = 0, n_served = 0, n_layers = 0, n_full = 0;
    size_t   staged_bytes = 0, served_bytes = 0, reported = 0;
    int64_t  t_wait_us = 0;

    ~llama_stream_ahead() {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            th.join();
        }
        if (copier) {
            ggml_backend_synchronize(copier);
        }
        ring.reset();
        for (auto e : events) {
            if (e) { ggml_backend_event_free(e); }
        }
        if (next_read) { ggml_backend_event_free(next_read); }
        if (ctx_next) { ggml_free(ctx_next); }
        if (buf_next) { ggml_backend_buffer_free(buf_next); }
        if (ctx) { ggml_free(ctx); }
        if (buf) { ggml_backend_buffer_free(buf); }
        if (copier) { ggml_backend_free(copier); }
        report();
    }

    void report() {
        if (n_staged == reported) {
            return;
        }
        reported = n_staged;
        LLAMA_LOG_INFO("llama_stream_ahead: %llu experts (%.2f MiB) sent ahead on the second stream, %llu used (%.2f MiB) in %llu layers, "
                "%llu times the landing zone was full, the card's stream waited %.1f ms for the processor's queueing\n",
                (unsigned long long) n_staged, staged_bytes/1048576.0, (unsigned long long) n_served, served_bytes/1048576.0,
                (unsigned long long) n_layers, (unsigned long long) n_full, t_wait_us/1000.0);
        if (verify) {
            LLAMA_LOG_INFO("llama_stream_ahead: verify: %llu experts read back from the card, %llu landed wrong\n", (unsigned long long) n_checked, (unsigned long long) n_bad);
        }
        if (landing_next || n_from_ram > 0) {
            LLAMA_LOG_INFO("llama_stream_ahead: next layer: %llu experts (%.2f MiB) sent ahead for %llu layers, %llu used; %llu experts (%.2f MiB) came from the RAM cache\n",
                    (unsigned long long) n_next, next_bytes/1048576.0, (unsigned long long) n_next_layers, (unsigned long long) n_next_served,
                    (unsigned long long) n_from_ram, from_ram_bytes/1048576.0);
        }
    }

    static bool in_ram(const ggml_tensor * t) {
        return t && t->buffer && ggml_backend_buffer_is_host(t->buffer) && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }

    bool init(const llama_model & model, ggml_backend_t backend) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            std::vector<const ggml_tensor *> ts;
            for (const ggml_tensor * t : { l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps }) {
                if (in_ram(t)) {
                    ts.push_back(t);
                }
            }
            for (const ggml_tensor * t : ts) {
                for (const ggml_tensor * o : ts) {
                    if (o != t) {
                        siblings[t].push_back(o);
                    }
                }
            }
        }
        {
            const ggml_tensor * prev = nullptr;
            for (size_t il = 0; il < model.layers.size(); ++il) {
                const auto & l = model.layers[il];
                const ggml_tensor * first = nullptr;
                for (const ggml_tensor * t : { l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps }) {
                    if (in_ram(t)) {
                        first = t;
                        break;
                    }
                }
                if (first == nullptr) {
                    continue;
                }
                if (prev != nullptr && prev->ne[2] == first->ne[2]) {
                    next_first[prev] = first;
                }
                prev = first;
            }
        }
        if (const char * pf = getenv("LLAMA_PREFETCH_EXPERTS"); pf && atoi(pf) > 0) {
            LLAMA_LOG_WARN("llama_stream_ahead: !!! stream ahead NOT USED: not together with LLAMA_PREFETCH_EXPERTS (0019), which it replaces\n");
            return false;
        }
        if (siblings.empty()) {
            LLAMA_LOG_WARN("llama_stream_ahead: !!! stream ahead NOT USED: no layer has two expert weights in RAM\n");
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        copier = ggml_backend_dev_init(dev, nullptr);
        if (!copier) {
            LLAMA_LOG_WARN("llama_stream_ahead: !!! stream ahead NOT USED: no second stream on %s\n", ggml_backend_dev_name(dev));
            return false;
        }
        int mib = 256;
        if (const char * v = getenv("LLAMA_MOE_STREAM_AHEAD_MIB"); v && *v) {
            mib = std::clamp(atoi(v), 1, 16384);
        }
        cap = (size_t) mib << 20;
        buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(copier), cap);
        if (!buf) {
            LLAMA_LOG_WARN("llama_stream_ahead: !!! stream ahead NOT USED: no room on %s for a %d MiB landing zone\n", ggml_backend_dev_name(dev), mib);
            return false;
        }
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        landing = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) cap);
        if (ggml_backend_tensor_alloc(buf, landing, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_WARN("llama_stream_ahead: !!! stream ahead NOT USED: the landing zone could not be placed\n");
            return false;
        }
        ggml_init_params vp = { 4*ggml_tensor_overhead(), nullptr, true };
        ctx_views.reset(ggml_init(vp));
        bool ev = true;
        for (int i = 0; i < 4; i++) {
            events.push_back(ggml_backend_event_new(dev));
            ev = ev && events.back() != nullptr;
        }
        if (const char * nx = getenv("LLAMA_MOE_STREAM_NEXT"); nx && atoi(nx) > 0) {
            int nmib = 256;
            if (const char * v = getenv("LLAMA_MOE_STREAM_NEXT_MIB"); v && *v) {
                nmib = std::clamp(atoi(v), 1, 16384);
            }
            if (const char * v = getenv("LLAMA_MOE_STREAM_NEXT_PCT"); v && *v) {
                next_pct = std::clamp(atoi(v), 1, 100);
            }
            cap_next = (size_t) nmib << 20;
            buf_next = next_first.empty() ? nullptr : ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(copier), cap_next);
            if (buf_next) {
                ggml_init_params np = { ggml_tensor_overhead(), nullptr, true };
                ctx_next = ggml_init(np);
                landing_next = ggml_new_tensor_1d(ctx_next, GGML_TYPE_I8, (int64_t) cap_next);
                if (ggml_backend_tensor_alloc(buf_next, landing_next, ggml_backend_buffer_get_base(buf_next)) != GGML_STATUS_SUCCESS) {
                    landing_next = nullptr;
                }
                next_read = ggml_backend_event_new(dev);
            }
            if (landing_next) {
                LLAMA_LOG_INFO("llama_stream_ahead: next layer on: when a layer picks at least %d%% of its experts, the next layer's first weight goes up into %d MiB while it computes\n",
                        next_pct, nmib);
            } else {
                LLAMA_LOG_WARN("llama_stream_ahead: !!! LLAMA_MOE_STREAM_NEXT NOT USED: %s\n", next_first.empty() ? "no two layers in a row with expert weights in RAM" : "no room for its zone");
            }
        }
        auto r = std::make_unique<llama_pinned_upload>();
        r->who = "llama_stream_ahead ring";
        if (r->init(copier)) {
            ring = std::move(r);
        }
        // a thread queues the copies, so the processor's copying overlaps the card's work; only with pinned memory and
        // events on a real card (the stand-in card of the tests runs the same steps in line)
        threaded = ev && ring && ring->pinned_mem;
        if (getenv("LLAMA_MOE_STREAM_AHEAD_TEST_THREAD")) {
            threaded = true; // tests: the thread's path on the stand-in card (no events: each job ends with a sync)
        }
        if (threaded) {
            th = std::thread([this] { loop(); });
        }
        LLAMA_LOG_INFO("llama_stream_ahead: on: a layer's other expert weights go up on a second stream into %d MiB of %s while one computes (%s)\n",
                mib, ggml_backend_dev_name(dev), threaded ? "queued by a thread" : "queued in line");
        return true;
    }

    void run(const job & jb) {
        staged_t * st = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            st = jb.next ? &staged_next[jb.w] : &staged[jb.w];
        }
        const size_t es = jb.w->nb[2];
        if (const char * lag = getenv("LLAMA_MOE_STREAM_AHEAD_TEST_LAG_US")) {
            std::this_thread::sleep_for(std::chrono::microseconds(atoi(lag))); // tests: the copies come late
        }
        if (jb.after) {
            ggml_backend_event_wait(copier, jb.after); // 0067: not over the next zone before the card's stream read it
        }
        for (size_t i = 0; i < jb.items.size(); i++) {
            const auto & [e, off] = jb.items[i];
            const uint8_t * from = i < jb.from.size() && jb.from[i] ? (const uint8_t *) jb.from[i] : (const uint8_t *) jb.w->data + (size_t) e*es;
            if (ring) {
                ring->upload(copier, jb.land, from, off, es);
            } else {
                ggml_backend_tensor_set_async(copier, jb.land, from, off, es);
            }
        }
        if (st->ready) {
            ggml_backend_event_record(st->ready, copier);
        } else {
            ggml_backend_synchronize(copier);
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            st->queued = true;
        }
        cv.notify_all();
    }

    void loop() {
        for (;;) {
            job jb;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop && q.empty()) {
                    return;
                }
                jb = std::move(q.front());
                q.pop_front();
            }
            run(jb);
        }
    }

    // a new layer's picks were read (so the card's stream is idle): the landing zone is free again
    void begin(const ggml_tensor * now = nullptr) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                for (auto & [w, st] : staged) {
                    if (!st.queued) {
                        return false;
                    }
                }
                for (auto & [w, st] : staged_next) {
                    if (!st.queued) {
                        return false;
                    }
                }
                return q.empty();
            });
        }
        ggml_backend_synchronize(copier);
        staged.clear();
        used = 0;
        ram_pending = false;
        // 0067: what went up for this layer while the one before computed is served from the next zone
        if (now != nullptr) {
            const auto it = staged_next.find(now);
            if (it != staged_next.end()) {
                staged[now] = std::move(it->second);
            }
        }
        staged_next.clear();
    }

    // 0067: copies from the RAM cache must be done before the MoE cache's next copy() call may replace its entries (what
    // was staged stays staged)
    void drain() {
        if (!ram_pending) {
            return;
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                for (auto & [w, st] : staged) {
                    if (!st.queued) {
                        return false;
                    }
                }
                for (auto & [w, st] : staged_next) {
                    if (!st.queued) {
                        return false;
                    }
                }
                return q.empty();
            });
        }
        ggml_backend_synchronize(copier);
        ram_pending = false;
    }

    // 0067: the source of expert e of w: the RAM cache's copy when it holds it (main thread only), else the map
    const void * source(const ggml_tensor * w, int64_t e, llama_moe_cache * cache) {
        const void * p = cache ? cache->ram_lookup(w, (int32_t) e) : nullptr;
        if (p) {
            n_from_ram++;
            from_ram_bytes += w->nb[2];
            ram_pending = true;
        }
        return p;
    }

    // after the first weight of a layer was handled: send its siblings' missing picked experts ahead
    void stage(ggml_backend_t backend, const ggml_tensor * w, const std::vector<bool> & picked, llama_moe_cache * cache) {
        stage_next(backend, w, picked, cache); // 0067
        const auto it = siblings.find(w);
        if (it == siblings.end()) {
            return;
        }
        bool any = false;
        for (const ggml_tensor * s : it->second) {
            if (staged.count(s) || (int64_t) picked.size() != s->ne[2]) {
                continue;
            }
            const size_t es = s->nb[2];
            job jb;
            jb.w = s;
            std::vector<int64_t> off(s->ne[2], -1);
            for (int64_t e = 0; e < s->ne[2]; e++) {
                if (!picked[e] || (cache && cache->holds(s, e))) {
                    continue;
                }
                const size_t at = GGML_PAD(used, 256);
                if (at + es > cap) {
                    n_full++;
                    break;
                }
                off[e] = (int64_t) at;
                used = at + es;
                jb.items.emplace_back(e, at);
                jb.from.push_back(source(s, e, cache));
            }
            jb.land = landing;
            if (jb.items.empty()) {
                continue;
            }
            staged_t st;
            st.off   = std::move(off);
            st.land  = landing;
            st.ready = events[next_event++ % events.size()];
            n_staged     += jb.items.size();
            staged_bytes += jb.items.size()*es;
            {
                std::lock_guard<std::mutex> lk(mu);
                staged[s] = std::move(st);
                if (threaded) {
                    q.push_back(std::move(jb));
                }
            }
            if (threaded) {
                cv.notify_all();
            } else {
                run(jb);
            }
            any = true;
        }
        if (any) {
            n_layers++;
        }
    }

    // 0067: a layer that picks most of its experts is a long read's: the next layer will pick most too, so its first
    // weight's experts the copy cache doesn't hold go up into the next zone now (one job, after the card's stream read
    // the zone's last use). A guess only decides what goes up early; what isn't there goes up as before, so the bytes
    // are the same.
    void stage_next(ggml_backend_t backend, const ggml_tensor * w, const std::vector<bool> & picked, llama_moe_cache * cache) {
        if (!landing_next) {
            return;
        }
        const auto it = next_first.find(w);
        if (it == next_first.end()) {
            return;
        }
        const ggml_tensor * nw = it->second;
        const int64_t n_picked = std::count(picked.begin(), picked.end(), true);
        if (n_picked*100 < (int64_t) picked.size()*next_pct || staged_next.count(nw)) {
            return;
        }
        const size_t es = nw->nb[2];
        job jb;
        jb.w    = nw;
        jb.land = landing_next;
        jb.next = true;
        std::vector<int64_t> off(nw->ne[2], -1);
        size_t at = 0;
        for (int64_t e = 0; e < nw->ne[2]; e++) {
            if (cache && cache->holds(nw, e)) {
                continue;
            }
            if (at + es > cap_next) {
                n_full++;
                break;
            }
            off[e] = (int64_t) at;
            jb.items.emplace_back(e, at);
            jb.from.push_back(source(nw, e, cache));
            at = GGML_PAD(at + es, 256);
        }
        if (jb.items.empty()) {
            return;
        }
        if (next_read_set) {
            if (next_read) {
                jb.after = next_read;
            } else {
                ggml_backend_synchronize(backend); // no events (the stand-in card): wait in line
            }
            next_read_set = false;
        }
        staged_t st;
        st.off   = std::move(off);
        st.land  = landing_next;
        st.ready = events[next_event++ % events.size()];
        n_next     += jb.items.size();
        next_bytes += jb.items.size()*es;
        n_next_layers++;
        {
            std::lock_guard<std::mutex> lk(mu);
            staged_next[nw] = std::move(st);
            if (threaded) {
                q.push_back(jb);
            }
        }
        if (threaded) {
            cv.notify_all();
        } else {
            run(jb);
        }
    }

    bool has(const ggml_tensor * w, int64_t e) {
        const auto it = staged.find(w);
        return it != staged.end() && e < (int64_t) it->second.off.size() && it->second.off[e] >= 0;
    }

    // experts a .. a+n-1 of w (all staged, one run in the landing zone) into dst on the card's stream
    void serve(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t a, int64_t n) {
        staged_t & st = staged[w];
        if (!st.waited) {
            const int64_t t0 = ggml_time_us();
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return st.queued; }); // ready is recorded before the card's stream waits for it
            }
            t_wait_us += ggml_time_us() - t0;
            if (st.ready) {
                ggml_backend_event_wait(backend, st.ready);
            }
            st.waited = true;
        }
        const size_t es = w->nb[2];
        ggml_reset(ctx_views.get());
        ggml_tensor * from = ggml_new_tensor_1d(ctx_views.get(), GGML_TYPE_I8, (int64_t) (n*es));
        ggml_tensor * to   = ggml_new_tensor_1d(ctx_views.get(), GGML_TYPE_I8, (int64_t) (n*es));
        from->buffer = st.land == landing_next ? buf_next : buf;
        from->data   = (char *) st.land->data + st.off[a];
        to->buffer   = dst->buffer;
        to->data     = (char *) dst->data + (size_t) a*es;
        ggml_backend_tensor_copy_async(backend, backend, from, to);
        // LLAMA_MOE_STREAM_AHEAD_VERIFY=1 (a check, slow): what landed on the card is read back and compared with RAM
        if (verify) {
            ggml_backend_synchronize(backend);
            std::vector<uint8_t> got(n*es);
            ggml_backend_tensor_get(to, got.data(), 0, got.size());
            for (int64_t k = 0; k < n; k++) {
                const uint8_t * want = (const uint8_t *) w->data + (size_t) (a + k)*es;
                if (memcmp(got.data() + (size_t) k*es, want, es) != 0) {
                    if (n_bad++ < 20) {
                        LLAMA_LOG_WARN("llama_stream_ahead: !!! VERIFY: expert %lld of %s landed wrong\n", (long long) (a + k), w->name);
                    }
                }
            }
            n_checked += n;
        }
        n_served     += n;
        served_bytes += n*es;
        if (st.land == landing_next) {
            n_next_served += n;
            if (next_read) {
                ggml_backend_event_record(next_read, backend); // 0067: the next zone may be filled again after this
            }
            next_read_set = true;
        }
    }
};

static void llama_stream_ahead_report(llama_stream_ahead * sa) {
    sa->report();
}

struct llama_expert_prefetch {
    struct slot {
        ggml_backend_buffer_t buf      = nullptr;
        ggml_context        * ctx      = nullptr;
        ggml_tensor         * staged   = nullptr; // the copy in the staging buffer
        const ggml_tensor   * of       = nullptr; // the RAM tensor it holds
        ggml_backend_event_t  ready    = nullptr; // the copy into the staging buffer finished
        ggml_backend_event_t  consumed = nullptr; // the move out of it finished
        bool                  pending  = false;   // consumed was recorded and not waited for yet
    };

    ggml_backend_t copier = nullptr;
    std::map<const ggml_tensor *, const ggml_tensor *> next_of;  // a RAM expert tensor -> the same kind in the next layer in RAM
    std::map<const ggml_tensor *, int>                 role_of;
    slot slots[4];
    uint64_t n_prefetched = 0, n_served = 0, bytes = 0;
    bool off = false;

    ~llama_expert_prefetch() {
        if (copier) {
            ggml_backend_synchronize(copier);
        }
        for (auto & s : slots) {
            if (s.ctx)      { ggml_free(s.ctx); }
            if (s.buf)      { ggml_backend_buffer_free(s.buf); }
            if (s.ready)    { ggml_backend_event_free(s.ready); }
            if (s.consumed) { ggml_backend_event_free(s.consumed); }
        }
        if (copier) {
            ggml_backend_free(copier);
        }
        if (n_prefetched > 0) {
            LLAMA_LOG_INFO("llama_expert_prefetch: %llu tensors copied ahead (%.2f MiB), %llu used\n", (unsigned long long) n_prefetched, bytes/1024.0/1024.0, (unsigned long long) n_served);
        }
    }

    static bool in_ram(const ggml_tensor * t) {
        return t && t->buffer && ggml_backend_buffer_is_host(t->buffer) && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }

    bool init(const llama_model & model, ggml_backend_t backend) {
        const ggml_tensor * last[4] = { nullptr, nullptr, nullptr, nullptr };
        size_t biggest[4] = { 0, 0, 0, 0 };
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            const ggml_tensor * ts[4] = { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps };
            for (int r = 0; r < 4; ++r) {
                if (!in_ram(ts[r])) {
                    continue;
                }
                role_of[ts[r]] = r;
                if (last[r]) {
                    next_of[last[r]] = ts[r];
                }
                last[r]    = ts[r];
                biggest[r] = std::max(biggest[r], ggml_nbytes(ts[r]));
            }
        }
        if (next_of.empty()) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        copier = ggml_backend_dev_init(dev, nullptr);
        if (!copier) {
            LLAMA_LOG_WARN("%s: !!! expert prefetch NOT USED: no second stream on %s\n", __func__, ggml_backend_dev_name(dev));
            return false;
        }
        size_t total = 0;
        for (int r = 0; r < 4; ++r) {
            if (biggest[r] == 0) {
                continue;
            }
            slot & s = slots[r];
            s.buf      = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(copier), biggest[r]);
            s.ready    = ggml_backend_event_new(dev);
            s.consumed = ggml_backend_event_new(dev);
            if (!s.buf || !s.ready || !s.consumed) {
                LLAMA_LOG_WARN("%s: !!! expert prefetch NOT USED: no room on %s for a %.2f MiB staging buffer (or no events)\n", __func__, ggml_backend_dev_name(dev), biggest[r]/1024.0/1024.0);
                return false;
            }
            total += biggest[r];
        }
        LLAMA_LOG_INFO("%s: expert prefetch on: %zu tensors in RAM, %.2f MiB of staging on %s\n", __func__, role_of.size(), total/1024.0/1024.0, ggml_backend_dev_name(dev));
        return true;
    }

    // the scheduler wants `src` on the card in `dst`: if it was copied ahead, move it there (inside the card's memory)
    bool serve(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
        auto it = role_of.find(src);
        if (it == role_of.end()) {
            return false;
        }
        slot & s = slots[it->second];
        if (s.of != src || !s.staged) {
            return false;
        }
        ggml_backend_event_wait(backend, s.ready);
        ggml_backend_tensor_copy_async(backend, backend, s.staged, dst); // on the card's own stream, after its earlier work with dst
        ggml_backend_event_record(s.consumed, backend);
        s.pending = true;
        n_served++;
        return true;
    }

    // `src` was just sent with `used` of its experts: copy the next layer's tensor of the same kind ahead
    void ahead(ggml_backend_t backend, const ggml_tensor * src, int64_t used) {
        GGML_UNUSED(backend);
        if (used * 2 < src->ne[2]) {
            return; // writing, or a small batch: the next layer will want only a few experts
        }
        auto nx = next_of.find(src);
        if (nx == next_of.end()) {
            return;
        }
        const ggml_tensor * t = nx->second;
        slot & s = slots[role_of[t]];
        if (s.of == t) {
            return; // already there
        }
        if (s.pending) {
            ggml_backend_event_wait(copier, s.consumed); // not over a staging buffer the card hasn't moved out yet
            s.pending = false;
        }
        if (s.ctx) {
            ggml_free(s.ctx);
        }
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        s.ctx    = ggml_init(ip);
        s.staged = ggml_dup_tensor(s.ctx, t);
        if (ggml_backend_tensor_alloc(s.buf, s.staged, ggml_backend_buffer_get_base(s.buf)) != GGML_STATUS_SUCCESS) {
            s.staged = nullptr;
            s.of     = nullptr;
            return;
        }
        ggml_backend_tensor_set_async(copier, s.staged, t->data, 0, ggml_nbytes(t));
        ggml_backend_event_record(s.ready, copier);
        s.of = t;
        n_prefetched++;
        bytes += ggml_nbytes(t);
    }
};

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // Lamplight 0067: what the second stream copies from the RAM cache is done before the cache may replace it
    if (lctx->stream_ahead && lctx->moe_cache && lctx->moe_cache->copies(src)) {
        lctx->stream_ahead->drain();
    }
    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    // Lamplight 0019: copied ahead while the layer before computed
    if (!lctx->expert_prefetch_tried) {
        lctx->expert_prefetch_tried = true;
        const char * on = getenv("LLAMA_PREFETCH_EXPERTS");
        if (on && atoi(on) > 0) {
            auto pf = std::make_unique<llama_expert_prefetch>();
            if (pf->init(lctx->model, backend)) {
                lctx->expert_prefetch = std::move(pf);
            }
        }
    }
    if (lctx->expert_prefetch && lctx->expert_prefetch->serve(backend, src, dst)) {
        return true;
    }

    // Lamplight 0057: uploads through the pinned ring
    if (!lctx->pinned_upload_tried) {
        lctx->pinned_upload_tried = true;
        const char * on = getenv("LLAMA_MOE_PINNED_UPLOAD");
        if (on && atoi(on) > 0) {
            auto pu = std::make_unique<llama_pinned_upload>();
            if (pu->init(backend)) {
                lctx->pinned_upload = std::move(pu);
            }
        }
    }
    auto upload_from = [&](const uint8_t * from, size_t offset, size_t size) {
        if (lctx->pinned_upload) {
            lctx->pinned_upload->upload(backend, dst, from, offset, size);
        } else {
            ggml_backend_tensor_set_async(backend, dst, from, offset, size);
        }
    };
    // Lamplight 0067: whole experts the RAM cache (0060) holds come from its copy (on this card's stream, which the
    // cache's next copy() call waits for), the rest from the brain file's map
    auto upload = [&](size_t offset, size_t size) {
        const size_t es = src->nb[2];
        llama_moe_cache * mc = lctx->moe_cache.get();
        if (!mc || es == 0 || offset % es != 0) {
            upload_from((const uint8_t *) src->data + offset, offset, size);
            return;
        }
        // Lamplight 0382: whole experts not in the RAM cache come from the drive tier when it is on (past the map)
        auto from_map = [&](size_t a, size_t n) {
            const size_t whole = n - n % es;
            if (whole > 0 && mc->drive_copy(backend, src, dst, a, whole)) {
                a += whole;
                n -= whole;
            }
            if (n > 0) {
                upload_from((const uint8_t *) src->data + a, a, n);
            }
        };
        size_t at = offset, run = offset; // [run, at): from the map, not sent yet
        for (; at + es <= offset + size; at += es) {
            const void * p = mc->ram_lookup(src, (int32_t) (at/es));
            if (!p) {
                continue;
            }
            if (run < at) {
                from_map(run, at - run);
            }
            upload_from((const uint8_t *) p, at, es);
            if (lctx->stream_ahead) {
                lctx->stream_ahead->n_from_ram++;
                lctx->stream_ahead->from_ram_bytes += es;
            }
            run = at + es;
        }
        if (run < offset + size) {
            from_map(run, offset + size - run);
        }
    };

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    // Lamplight 0151: with GGML_SCHED_WEIGHT_COPY_PER_SPLIT each pass has its own copy, so it takes only its own picks
    static const bool copy_per_split = [] {
        const char * v = getenv("GGML_SCHED_WEIGHT_COPY_PER_SPLIT");
        return v && atoi(v) > 0;
    }();
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP && !copy_per_split) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    // Lamplight 0059: the layer's other expert weights go up ahead on a second stream
    if (!lctx->stream_ahead_tried) {
        lctx->stream_ahead_tried = true;
        const char * on = getenv("LLAMA_MOE_STREAM_AHEAD");
        if (on && atoi(on) > 0) {
            auto sa = std::make_unique<llama_stream_ahead>();
            if (sa->init(lctx->model, backend)) {
                lctx->stream_ahead = std::move(sa);
            }
        }
    }
    llama_stream_ahead * ahead = lctx->stream_ahead.get();
    bool fresh = false;

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        fresh = true;
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }
    if (ahead && fresh) {
        ahead->begin(src); // the card's stream is idle (the picks were just read): the landing zone is free again
    }
    // experts a .. b-1 of src that the cache doesn't hold, plus pad bytes after b-1: from the landing zone what was sent
    // ahead, the rest up from RAM
    auto put = [&](int64_t a, int64_t b, size_t pad) {
        if (!ahead) {
            upload((size_t) a*expert_size, (size_t) (b - a)*expert_size + pad);
            return;
        }
        for (int64_t e = a; e < b; ) {
            int64_t n = 1;
            const bool st_e = ahead->has(src, e);
            while (e + n < b && ahead->has(src, e + n) == st_e) {
                n++;
            }
            if (st_e) {
                // consecutive experts sent ahead lie side by side in the landing zone only if sent in one go: check
                int64_t k = 1;
                for (; k <= n; k++) {
                    if (k == n || ahead->staged[src].off[e + k] != ahead->staged[src].off[e] + (int64_t) (k*expert_size)) {
                        break;
                    }
                }
                ahead->serve(backend, src, dst, e, k);
                n = k;
            } else {
                upload((size_t) e*expert_size, (size_t) n*expert_size);
            }
            e += n;
        }
        if (pad > 0) {
            upload((size_t) b*expert_size, pad);
        }
    };

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                put(next, e, 0);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            put(next, last + 1, padding);
        }
        GGML_UNUSED(offset);

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->drive_copy_flush(backend); // 0382: the drive reads queued for this layer copy
    }
    if (lctx->expert_prefetch) {
        lctx->expert_prefetch->ahead(backend, src, std::count(st.used.begin(), st.used.end(), true));
    }
    if (ahead && fresh) {
        ahead->stage(backend, src, st.used, lctx->moe_cache.get()); // while this weight computes, the layer's others go up
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.n_layer_physical();
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_last(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        // Lamplight 0121: a file cut short (a crash in the middle of a save, a full disk) or with bytes left over is
        // refused, so the caller reads the chat again; before, it stopped the whole engine here.
        if (nread > state_size || nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out != file.tell()) {
            LLAMA_LOG_ERROR("%s: sequence state file is cut short or has bytes left over (read %zu of %zu)\n", __func__, nread, state_size);
            return 0;
        }
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    // Lamplight 0486: with a tensor split this is held whole on each card
    auto add = [&ret](ggml_backend_buffer_type_t buft, size_t llama_memory_breakdown_data::* kind, size_t size) {
        const size_t n_cards = ggml_backend_meta_buft_n_cards(buft);
        for (size_t i = 0; i < n_cards; ++i) {
            ret[ggml_backend_meta_buft_card(buft, i)].*kind += size;
        }
        if (n_cards == 0) {
            ret[buft].*kind += size;
        }
    };
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    // Lamplight 0478: what an MTP guesser puts on the card beside its chat and working memory: the brain's hidden rows
    // (h_nextn, held by the brain's context) and the 1-bit draft head (0225). A measuring load makes neither, so its MTP
    // context counts both. Before, GUPPI's plan missed them (196 MiB for Qwen 4 35B at step 2048)
    if (buf_h_nextn_dev) {
        add(ggml_backend_buffer_get_type(buf_h_nextn_dev.get()), &llama_memory_breakdown_data::context, ggml_backend_buffer_get_size(buf_h_nextn_dev.get()));
    }
    // Lamplight 0486: the brain's layer inputs a DFlash or DSpark guesser reads on the card (layer_inp_dev_alloc). The brain
    // holds them, but only once the guesser runs, so a measuring load counts them with the guesser
    if (buf_layer_inp_dev) {
        add(ggml_backend_buffer_get_type(buf_layer_inp_dev.get()), &llama_memory_breakdown_data::context, ggml_backend_buffer_get_size(buf_layer_inp_dev.get()));
    } else if (model.no_alloc() && model.arch == LLM_ARCH_DFLASH && cparams.ctx_other) {
        const llama_model * other = llama_get_model(cparams.ctx_other);
        if (ggml_backend_dev_t dev = other->dev_output(); dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            add(ggml_backend_dev_buffer_type(dev), &llama_memory_breakdown_data::context,
                model.target_layer_ids.size()*other->hparams.n_embd_layer_inp()*sizeof(float)*cparams.ctx_other->get_cparams().n_batch);
        }
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        const ggml_tensor * w = model.output;
        const char * dh = getenv("LLAMA_DRAFT_HEAD");
        if (w && w->buffer && (model.output_sign != nullptr || (model.no_alloc() && !(dh && strcmp(dh, "full") == 0))) &&
                !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(w->buffer))) {
            add(ggml_backend_buffer_get_type(w->buffer), &llama_memory_breakdown_data::context, model.output_sign_size());
        }
        ggml_backend_dev_t dev = model.dev_output();
        // one trained head with its own chat memory reads the rows on the card (common_speculative, dev_rows)
        if (model.no_alloc() && dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                model.hparams.n_layer_nextn == 1 && model.arch != LLM_ARCH_GEMMA4_ASSISTANT) {
            add(ggml_backend_dev_buffer_type(dev), &llama_memory_breakdown_data::context,
                (size_t) model.hparams.n_embd_out()*sizeof(float)*(cparams.n_batch + cparams.n_seq_max));
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            add(buft, &llama_memory_breakdown_data::compute, backend_buf_exp_size[i]);
        }
    } else if (sched && !sched_child) { // Lamplight 0466: buffers shared with the main brain are counted there
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            add(buft, &llama_memory_breakdown_data::compute, ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            graph_slots_drop();
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }
    // Lamplight 0629: a header can name MTP layers whose weights were left out of the file; the MTP graph stopped the program there
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        bool found = false;
        for (uint32_t il = model->hparams.n_layer(); il < model->hparams.n_layer_all && !found; ++il) {
            found = model->layers[il].nextn.eh_proj != nullptr || model->layers[il].attn_norm != nullptr;
        }
        if (!found) {
            LLAMA_LOG_WARN("%s: context type MTP requested, the header names MTP layers, but their weights are not loaded\n", __func__);
            return nullptr;
        }
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        llama_load_mem_report("context made");
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

// Lamplight 0175: the live guard
llama_live_guard * llama_context::guard() {
    if (!llama_live_guard::enabled()) {
        return nullptr;
    }
    if (!live_guard) {
        std::vector<ggml_backend_dev_t> gpus;
        for (ggml_backend_t b : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(b);
            for (size_t i = 0; i < ggml_backend_meta_dev_n_cards(dev); ++i) { // Lamplight 0486: a tensor split, each of its cards
                gpus.push_back(ggml_backend_meta_dev_card(dev, i));
            }
            if (dev != nullptr && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                gpus.push_back(dev);
            }
        }
        live_guard = std::make_unique<llama_live_guard>(std::move(gpus), cparams.n_ubatch);
    }
    return live_guard.get();
}

void llama_live_guard_get(const llama_context * ctx, llama_live_guard_state * out) {
    memset(out, 0, sizeof(*out));
    out->min_free_mib = -1;
    out->spill_mib    = -1;
    out->away_mib     = -1;
    if (const llama_live_guard * g = ctx->guard_if_made()) {
        g->state(out);
    } else if (llama_live_guard::enabled()) {
        out->on = true;
    }
}

int64_t llama_live_guard_free_mib(llama_context * ctx) {
    llama_live_guard * g = ctx->guard();
    return g ? g->free_mib() : -1;
}

llama_moe_cache * llama_context::moe_cache_get() const {
    return moe_cache.get();
}

void llama_context::stream_ahead_drain() {
    if (stream_ahead) {
        stream_ahead->drain();
    }
}

// Lamplight 0634: see llama.h
bool llama_chat_room(llama_context * ctx, uint32_t n_tokens, bool shrink) {
    if (ctx == nullptr || !ctx->grow_on()) {
        return true;
    }
    try {
        return ctx->grow_room(n_tokens, shrink);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s while the chat memory changed its size\n", __func__, err.what());
        return false;
    }
}

uint32_t llama_chat_room_now(const llama_context * ctx) {
    return ctx->grow_cells();
}

llama_ram_cache_live llama_moe_ram_cache_resize(llama_context * ctx, int64_t mib) {
    llama_ram_cache_live r = {};
    llama_moe_cache * mc = ctx ? ctx->moe_cache_get() : nullptr;
    if (mc == nullptr) {
        return r;
    }
    if (mib < 0) {
        ctx->stream_ahead_drain(); // 0067: what it copies from the RAM cache is done
    }
    r.on = mc->ram_cache_resize(mib, &r.changed_mib, &r.now_mib, &r.max_mib);
    return r;
}

// Lamplight 0527: see llama.h
void llama_moe_focus_pause(llama_context * ctx, bool pause) {
    if (ctx) {
        ctx->moe_focus_pause(pause);
    }
}

llama_moe_focus_state llama_moe_focus_get(const llama_context * ctx) {
    llama_moe_focus_state r = {};
    if (const llama_moe_focus * f = ctx ? ctx->moe_focus_get() : nullptr) {
        const auto s = f->get_status();
        r = { true, s.learning, s.tokens, s.rounds, s.kept, s.streamed, s.stopped, s.loss };
    }
    return r;
}

// Lamplight 0423: see llama.h
llama_pin_live llama_pin_experts_live(llama_context * ctx, int64_t mib) {
    llama_pin_live r = {};
    if (ctx == nullptr) {
        return r;
    }
    llama_model & model = const_cast<llama_model &>(ctx->get_model());
    llama_moe_cache * mc = ctx->moe_cache_get();
    std::string why;
    auto quiet = [&] {
        ctx->synchronize();
        ctx->stream_ahead_drain();
        if (mc) {
            mc->host_experts_quiesce();
        }
    };
    // registered runs (0109): what is registered now and what was let go
    size_t rg_on = 0, rg_off = 0;
    int32_t rg_n = 0, rg_nr = 0;
    llama_ram_register_state(model, &rg_on, &rg_off, &rg_n, &rg_nr);
    auto mib_up = [](size_t b) { return (int64_t) ((b + (1u << 20) - 1) >> 20); };
    if (mib < 0) {
        const size_t want = (size_t) (-mib) << 20;
        size_t moved = 0;
        if (rg_on > 0 || model.pin_state().movable > 0) { // nothing that can move: no stand-down either
            quiet();
            if (mc) {
                mc->in_graph_pause(true); // before the move: its state comes back while the tables are still pinned
            }
        }
        if (rg_on > 0) {
            const size_t let = llama_ram_register_release(model, want);
            moved += let;
            if (let > 0) {
                LLAMA_LOG_INFO("%s: %.0f MiB of registered expert RAM let go, its pages can be dropped now\n", __func__, let/1048576.0);
            } else {
                why = "no registered run of ours to let go (the driver had them before us)";
            }
        }
        if (moved < want && model.pin_state().movable > 0) {
            const size_t m = model.pin_to_map(want - moved, why);
            moved += m;
            if (m > 0) {
                LLAMA_LOG_INFO("%s: %.0f MiB of expert tables moved onto the brain's file map, their own RAM given back\n", __func__, m/1048576.0);
            }
        }
        r.changed_mib = -mib_up(moved);
    } else if (mib > 0) {
        size_t back = 0;
        if (rg_nr > 0) {
            back = llama_ram_register_take(model, (size_t) mib << 20);
            if (back > 0) {
                LLAMA_LOG_INFO("%s: %.0f MiB of expert RAM registered again\n", __func__, back/1048576.0);
            } else {
                why = "the card refused to register the run again now";
            }
        } else {
            const bool swap = model.pin_swap_ready();
            if (swap) {
                quiet();
            }
            back = model.pin_take_back((size_t) mib << 20, swap, why);
            if (back > 0) {
                LLAMA_LOG_INFO("%s: %.0f MiB of expert tables home again in their own RAM\n", __func__, back/1048576.0);
            }
        }
        r.changed_mib = mib_up(back);
    }
    llama_ram_register_state(model, &rg_on, &rg_off, &rg_n, &rg_nr);
    const llama_model::pin_state_t st = model.pin_state();
    const bool on = st.on || rg_n > 0;
    if (!on && why.empty()) {
        why = "the brain was not loaded in pieces (LLAMA_PINNED_PIECES=1 with --load-mode none) and has no registered RAM";
    }
    if (on && st.n_mapped == 0 && !st.copying && rg_nr == 0 && mc) {
        mc->in_graph_pause(false);
    }
    r.on         = on;
    r.home_mib   = (int64_t) ((st.movable + rg_on) >> 20);
    r.stuck_mib  = (int64_t) ((st.home - st.movable) >> 20);
    r.mapped_mib = (int64_t) ((st.mapped + rg_off) >> 20);
    r.n_pieces   = st.n + rg_n;
    r.n_mapped   = st.n_mapped + rg_nr;
    r.copying    = st.copying;
    r.ready      = st.copying && model.pin_swap_ready();
    snprintf(r.why, sizeof(r.why), "%s", why.c_str());
    return r;
}

void llama_set_step_use(llama_context * ctx, uint32_t step) {
    ctx->step_use = step;
}

void llama_context::prefetch_prompt(const llama_token * tokens, int32_t n_tokens, int32_t i0) {
    llama_prompt_prefetch_start(prompt_prefetch, model, tokens, n_tokens, i0);
}

void llama_prefetch_prompt(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, int32_t i0) {
    ctx->prefetch_prompt(tokens, n_tokens, i0);
}

uint32_t llama_live_guard_margin_mib(const llama_context * ctx) {
    const llama_live_guard * g = ctx->guard_if_made();
    return g ? g->margin_mib() : (uint32_t) 512;
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_eval_callback(llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    ctx->set_eval_callback(cb_eval, cb_eval_user_data);
}

bool llama_set_eval_tap(llama_context * ctx, uint32_t what) {
    return ctx->set_eval_tap(what);
}

int64_t llama_get_eval_tap_hidden(llama_context * ctx) {
    return ctx->get_eval_tap_hidden();
}

void llama_set_keep_expert_ids(llama_context * ctx, bool keep) {
    ctx->set_keep_expert_ids(keep);
}

bool llama_set_keep_trace(llama_context * ctx, enum llama_keep_trace what) {
    return ctx->set_keep_trace(what);
}

void llama_set_input_sums(llama_context * ctx, const llama_input_sum * list, size_t n) {
    ctx->set_input_sums(list, n);
}

int32_t llama_get_kept_trace_values(llama_context * ctx, int32_t il, const float ** values, int32_t * k) {
    return ctx->get_kept_trace_values(il, values, k);
}

void llama_get_kept_trace_shape(llama_context * ctx, int32_t * n_width, int32_t * n_group) {
    ctx->get_kept_trace_shape(n_width, n_group);
}

int32_t llama_get_kept_expert_ids(llama_context * ctx, int32_t il, const int32_t ** ids, int32_t * k) {
    return ctx->get_kept_expert_ids(il, ids, k);
}

void llama_clear_kept_expert_ids(llama_context * ctx) {
    ctx->clear_kept_expert_ids();
}

void llama_get_tensors(llama_context * ctx, ggml_tensor * const * ts, void * const * dsts, const size_t * sizes, int32_t n) {
    ctx->get_tensors(ts, dsts, sizes, n);
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

// Lamplight 0271: the raw logits of output i, never the backend sampler's filtered list
float * llama_get_logits_raw_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_logits_ith(i);
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

// Lamplight 0193 (after Avalon 525aff21): the reservation a setting asked for since the last one, made now
bool llama_set_dfly_guesser(llama_context * ctx_tgt, const llama_model * model_dft) {
    return ctx_tgt->set_dfly_guesser(model_dft);
}

int32_t llama_model_dfly_n_draft_max(const llama_model * model) {
    return model->arch == LLM_ARCH_DFLY ? (int32_t) static_cast<const llama_model_dfly *>(model)->n_draft_max() : 0;
}

int32_t llama_dfly_draft(llama_context * ctx, const llama_seq_id * seq_ids, const llama_token * id_last, int32_t n_seqs,
        int32_t n_draft, llama_token * out, float * conf) {
    return ctx->dfly_draft(seq_ids, id_last, n_seqs, n_draft, out, conf);
}

void llama_reserve_pending(llama_context * ctx) {
    ctx->sched_reserve();
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

// Lamplight 0260: tree rounds
bool llama_tree_commit(llama_context * ctx, llama_seq_id seq_id, const int32_t * keep, int32_t n_keep) {
    llama_memory_t mem = llama_get_memory(ctx);
    return mem && mem->tree_commit(seq_id, keep, n_keep);
}

bool llama_tree_can_grow(const llama_context * ctx) {
    auto * mem = ctx->get_memory();
    return mem && mem->tree_can_grow();
}

const char * llama_tree_unsupported(const llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    return mem ? mem->tree_unsupported() : "no chat memory";
}

bool llama_tree_compact(llama_context * ctx, const int32_t * drop, int32_t n_drop) {
    return ctx->tree_compact(drop, n_drop);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

void llama_set_sampler_keep_logits(llama_context * ctx, llama_seq_id seq_id, bool keep) {
    ctx->set_sampler_keep_logits(seq_id, keep);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_sampling();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

bool llama_adapter_cvec_has_place(
        llama_context * ctx,
              int32_t   place) {
    return ctx->has_adapter_cvec_place(place);
}

int32_t llama_set_adapter_cvec_gate(
        llama_context * ctx,
          const float * dirs,
          const float * scales,
               size_t   n_place,
              int32_t   n_embd,
                 bool   gated) {
    bool res = ctx->set_adapter_cvec_gate(dirs, scales, n_place, n_embd, gated);

    return res ? 0 : -1;
}

// Lamplight 0440 refusal-gate-threshold
int32_t llama_set_adapter_cvec_gate_thresholds(
        llama_context * ctx,
          const float * thr,
               size_t   n_place,
                 bool   whole) {
    return ctx->set_adapter_cvec_gate_thresholds(thr, n_place, whole) ? 0 : -1;
}

int32_t llama_get_adapter_cvec_gate_stats(
        llama_context * ctx,
         llama_seq_id   seq_id,
              int64_t * n_tok,
              int64_t * n_open,
              int64_t * open_place,
                float * c_max,
               size_t   n_place) {
    return ctx->get_adapter_cvec_gate_stats(seq_id, n_tok, n_open, open_place, c_max, n_place);
}

void llama_reset_adapter_cvec_gate_stats(
        llama_context * ctx,
         llama_seq_id   seq_id) {
    ctx->reset_adapter_cvec_gate_stats(seq_id);
}

llama_pos llama_get_adapter_cvec_gate_first_open(
        llama_context * ctx,
         llama_seq_id   seq_id,
            llama_pos   from,
              int32_t * place) {
    return ctx->get_adapter_cvec_gate_first_open(seq_id, from, place);
}

// Lamplight 0449 refusal-gate-latch
void llama_set_adapter_cvec_gate_latch(
        llama_context * ctx,
                 bool   on) {
    ctx->set_adapter_cvec_gate_latch(on);
}

void llama_set_adapter_cvec_gate_seq_latched(
        llama_context * ctx,
         llama_seq_id   seq_id,
                 bool   latched) {
    ctx->set_adapter_cvec_gate_seq_latched(seq_id, latched);
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

int32_t llama_set_dials(
        llama_context * ctx,
        const struct llama_dial * dials,
               size_t   n) {
    bool res = ctx->set_dials(dials, n);

    return res ? 0 : -1;
}

int32_t llama_set_expert_mask(
        llama_context * ctx,
        const uint8_t * keep,
               size_t   len) {
    bool res = ctx->set_expert_mask(keep, len);

    return res ? 0 : -1;
}

int32_t llama_set_expert_used(
        llama_context * ctx,
        const int32_t * used,
               size_t   n) {
    return ctx->set_expert_used(used, n);
}

int32_t llama_get_expert_used(
        const llama_context * ctx,
                    int32_t   il) {
    return ctx->get_expert_used(il);
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

// Lamplight 0339: see ~llama_context (the rings must go before the backends they use)
void llama_context::free_upload_rings() {
    stream_ahead.reset();
    pinned_upload.reset();
}
