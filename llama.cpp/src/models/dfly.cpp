// Lamplight 0492 dfly21: the guesser that comes inside Hy4.1 flash (DFly 2.1), written from Tencent's recipe in vLLM
// (vllm/models/hy_v4, Apache-2.0). One graph gives all guesses of a block: the layers run once over
// [last word, mask, mask, ...], reading the main brain's cached keys, then a small head walks the block, each guess
// corrected by the one before it.

#include "models.h"

#include "llama-context.h"
#include "llama-dfly.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"

#include <algorithm>
#include <cmath>

void llama_model_dfly::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,     hparams.indexer_top_k);
    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,           hparams.dflash_block_size);

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false) || target_layer_ids.size() != hparams.n_layer()) {
        throw std::runtime_error("DFly needs one main brain layer in 'target_layers' for each of its layers");
    }
    if (hparams.dflash_block_size < 2) {
        throw std::runtime_error("DFly 'block_size' must be at least 2");
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dfly::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_head_l   = hparams.n_head(0);
    const int64_t n_head_k   = hparams.n_embd_head_k_mla();
    const int64_t n_head_v   = hparams.n_embd_head_v_mla();
    const int64_t n_rot_l    = hparams.n_rot();
    const int64_t n_lora_q   = hparams.n_lora_q;
    const int64_t n_lora_kv  = hparams.n_lora_kv;

    const ggml_tensor * down_meta  = ml->get_tensor_meta("corr.ffn_down.weight");
    const ggml_tensor * scale_meta = ml->get_tensor_meta("corr.slot_scale.weight");
    if (!down_meta || !scale_meta) {
        throw std::runtime_error("DFly without its word correction (corr.*) is not supported");
    }
    const int64_t n_ff_corr = down_meta->ne[0];
    const int64_t n_rank    = down_meta->ne[1];
    n_slots = (uint32_t) scale_meta->ne[0];

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    fusion_enorm   = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_ENORM,   "weight"), { n_embd }, 0);
    fusion_hnorm   = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_HNORM,   "weight"), { n_embd }, 0);
    fusion_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_EH_PROJ, "weight"), { 2*n_embd, n_embd }, 0);
    fusion_gate[0] = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE,    "weight"), { n_embd }, 0);
    fusion_gate[1] = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE1,   "weight"), { n_embd }, TENSOR_NOT_REQUIRED);
    fusion_gate[2] = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE2,   "weight"), { n_embd }, TENSOR_NOT_REQUIRED);

    corr_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_CORR_HNORM, "weight"), { n_embd }, 0);
    corr_enorm = create_tensor(tn(LLM_TENSOR_DFLY_CORR_ENORM, "weight"), { n_embd }, 0);
    corr_gate  = create_tensor(tn(LLM_TENSOR_DFLY_CORR_GATE,  "weight"), { 2*n_embd, n_ff_corr }, 0);
    corr_up    = create_tensor(tn(LLM_TENSOR_DFLY_CORR_UP,    "weight"), { 2*n_embd, n_ff_corr }, 0);
    corr_down  = create_tensor(tn(LLM_TENSOR_DFLY_CORR_DOWN,  "weight"), { n_ff_corr, n_rank }, 0);
    corr_out   = create_tensor(tn(LLM_TENSOR_DFLY_CORR_OUT,   "weight"), { n_rank, n_vocab }, 0);
    corr_scale = create_tensor(tn(LLM_TENSOR_DFLY_CORR_SCALE, "weight"), { n_slots }, 0);

    conf   = create_tensor(tn(LLM_TENSOR_DFLY_CONF, "weight"), { n_embd + n_rank, 1 }, TENSOR_NOT_REQUIRED);
    conf_b = create_tensor(tn(LLM_TENSOR_DFLY_CONF, "bias"),   { 1 }, conf ? 0 : TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), { n_head_l }, 0);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), { n_embd, n_lora_q }, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), { n_lora_q }, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), { n_lora_q, n_head_l*n_head_k }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, n_lora_kv + n_rot_l }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { n_lora_kv }, 0);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { n_head_k - n_rot_l, n_lora_kv, n_head_l }, 0);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { n_lora_kv, n_head_v, n_head_l }, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head_l*n_head_v, n_embd }, 0);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), { n_embd, n_head_l*n_head_v }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_dfly::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

const llama_kv_cache * llama_model_dfly::target_cache(llama_context * ctx_tgt) {
    const auto * mem = dynamic_cast<const llama_kv_cache_dsa_iswa *>(llama_get_memory(ctx_tgt));
    return mem ? mem->get_dsa()->get_mla() : nullptr;
}

const char * llama_model_dfly::check_target(llama_context * ctx_tgt) const {
    if (ctx_tgt == nullptr) {
        return "it runs only beside its main brain";
    }
    const llama_model & tgt = *llama_get_model(ctx_tgt);
    const auto & ht = tgt.hparams;

    if (tgt.arch != LLM_ARCH_HY_V4_FLASH) {
        return "the main brain is not Hy4 flash";
    }
    if (ht.n_embd != hparams.n_embd || ht.n_lora_kv != hparams.n_lora_kv || ht.n_rot() != hparams.n_rot() ||
            ht.n_embd_head_k_mla() != hparams.n_embd_head_k_mla() || tgt.vocab.n_tokens() != vocab.n_tokens()) {
        return "its sizes are not the main brain's";
    }
    if (ht.indexer_top_k != hparams.indexer_top_k) {
        return "its number of picked words is not the main brain's";
    }
    if (tgt.tok_embd == nullptr || tgt.output == nullptr ||
            ggml_is_trellis_type(tgt.tok_embd->type) || ggml_is_trellis_type(tgt.output->type)) {
        return "the main brain has no plain word table and output to share";
    }
    const llama_kv_cache * kv = target_cache(ctx_tgt);
    if (kv == nullptr || kv->get_n_stream() != 1) {
        return "the main brain's chat memory is of another kind";
    }
    for (const int32_t il : target_layer_ids) {
        if (il < 0 || il >= (int32_t) ht.n_layer() || ht.is_swa(il)) {
            return "it reads a main brain layer that has no indexer";
        }
        const ggml_tensor * k = kv->get_k_storage(il);
        if (k->ne[0] != (int64_t) (ht.n_lora_kv + ht.n_rot())) {
            return "the main brain's cached keys have another width";
        }
    }
    return nullptr;
}

namespace {

class llm_graph_input_dfly : public llm_graph_input_i {
public:
    llm_graph_input_dfly(const llama_dfly_step * step, uint32_t B, uint32_t W, uint32_t T) : step(step), B(B), W(W), T(T) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        GGML_ASSERT(step && step->B == B && step->W == W && step->T == T);

        ggml_backend_tensor_set(tokens, step->tokens.data(), 0, ggml_nbytes(tokens));
        ggml_backend_tensor_set(pos,    step->pos.data(),    0, ggml_nbytes(pos));
        ggml_backend_tensor_set(h,      step->h.data(),      0, ggml_nbytes(h));

        const uint32_t K = T - W;
        for (size_t il = 0; il < rows.size(); ++il) {
            ggml_backend_tensor_set(rows[il], step->rows[il].data(), 0, ggml_nbytes(rows[il]));

            // a query of the block sees its chat's rows and the block up to itself
            auto fill = [&](auto & buf, auto open, auto shut) {
                buf.assign((size_t) T*W*B, shut);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t n = step->n_rows[il][b];
                    for (uint32_t j = 0; j < W; ++j) {
                        auto * row = buf.data() + (size_t) T*(b*W + j);
                        std::fill(row,     row + n,         open);
                        std::fill(row + K, row + K + j + 1, open);
                    }
                }
                ggml_backend_tensor_set(mask[il], buf.data(), 0, ggml_nbytes(mask[il]));
            };
            if (mask[il]->type == GGML_TYPE_F16) {
                fill(buf_f16, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
            } else {
                fill(buf_f32, 0.0f, -INFINITY);
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        step = params.dfly;
        if (step == nullptr || step->B != B || step->W != W || step->T != T) {
            return false;
        }
        const auto & model = static_cast<const llama_model_dfly &>(*params.model);
        const llama_kv_cache * kv = llama_model_dfly::target_cache(params.cparams.ctx_other);
        for (size_t il = 0; il < storage.size(); ++il) {
            if (kv->get_k_storage(model.target_layer_ids[il]) != storage[il]) {
                return false;
            }
        }
        return true;
    }

    ggml_tensor * tokens = nullptr; // I32 [W*B]
    ggml_tensor * pos    = nullptr; // I32 [W*B]
    ggml_tensor * h      = nullptr; // F32 [n_embd, B]

    std::vector<ggml_tensor *> rows;    // I32 [K*B]
    std::vector<ggml_tensor *> mask;    // F16/F32 [T, W, 1, B]
    std::vector<ggml_tensor *> storage; // the main brain's cached keys the graph reads

private:
    const llama_dfly_step * step;
    const uint32_t B, W, T;

    std::vector<ggml_fp16_t> buf_f16;
    std::vector<float>       buf_f32;
};

} // namespace

llama_model_dfly::graph::graph(const llama_model & model_, const llm_graph_params & params) : llm_graph_context(params) {
    const auto & model = static_cast<const llama_model_dfly &>(model_);

    GGML_ASSERT(cparams.ctx_other != nullptr);
    const llama_model    & tgt  = *llama_get_model(cparams.ctx_other);
    const llama_cparams  & cpt  = cparams.ctx_other->get_cparams();
    const llama_kv_cache * kv   = target_cache(cparams.ctx_other);
    const llama_dfly_step * st  = params.dfly;

    // no step: the biggest one, for the working memory
    const uint32_t B = st ? st->B : cparams.n_seq_max;
    const uint32_t W = st ? st->W : model.n_draft_max();
    const uint32_t T = st ? st->T : llama_dfly_step::total(std::min(hparams.indexer_top_k, cpt.n_ctx), W);
    const uint32_t K = T - W;

    const int64_t n_head_l  = hparams.n_head(0);
    const int64_t n_head_k  = hparams.n_embd_head_k_mla();
    const int64_t n_rot_l   = hparams.n_rot();
    const int64_t n_nope    = n_head_k - n_rot_l;
    const int64_t n_lora_kv = hparams.n_lora_kv;
    const int64_t n_k       = n_lora_kv + n_rot_l;
    const int64_t n         = (int64_t) W*B;
    const float   kq_scale  = 1.0f/sqrtf(float(n_head_k));

    auto inp_own = std::make_unique<llm_graph_input_dfly>(st, B, W, T);
    auto * inp   = inp_own.get();
    res->add_input(std::move(inp_own));

    auto input = [&](ggml_tensor * t, const char * name, int il = -1) {
        ggml_set_input(t);
        cb(t, name, il);
        return t;
    };
    inp->tokens = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n), "dfly_tokens");
    inp->pos    = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n), "dfly_pos");
    inp->h      = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, B), "dfly_h");

    // the last word's embedding and the main brain's state go into the first places of the block
    ggml_tensor * cur;
    {
        ggml_tensor * embd = ggml_get_rows(ctx0, tgt.tok_embd, inp->tokens);
        cb(embd, "dfly_embd", -1);
        embd = ggml_reshape_3d(ctx0, embd, n_embd, W, B);

        ggml_tensor * anchor = ggml_cont(ctx0, ggml_view_2d(ctx0, embd, n_embd, B, embd->nb[2], 0));

        ggml_tensor * e = build_norm(anchor, model.fusion_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * h = build_norm(inp->h, model.fusion_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * fused = build_lora_mm(model.fusion_eh_proj, ggml_concat(ctx0, e, h, 0));
        fused = ggml_reshape_3d(ctx0, fused, n_embd, 1, B);
        cb(fused, "dfly_fused", -1);

        cur = nullptr;
        uint32_t s = 0;
        for (; s < 3 && s < W && model.fusion_gate[s]; ++s) {
            ggml_tensor * x = ggml_view_3d(ctx0, embd, n_embd, 1, B, embd->nb[1], embd->nb[2], s*embd->nb[1]);
            x = ggml_add(ctx0, ggml_mul(ctx0, fused, model.fusion_gate[s]), x);
            cur = cur ? ggml_concat(ctx0, cur, x, 1) : x;
        }
        if (s < W) {
            cur = ggml_concat(ctx0, cur, ggml_view_3d(ctx0, embd, n_embd, W - s, B, embd->nb[1], embd->nb[2], s*embd->nb[1]), 1);
        }
        cur = ggml_reshape_2d(ctx0, cur, n_embd, n);
        cb(cur, "dfly_inp", -1);
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer  = model.layers[il];
        const int    il_tgt = model.target_layer_ids[il];

        ggml_tensor * residual = cur;
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, cur, layer.wqkv_gate_s));

        // the main brain's rope: its cached keys are turned already. The block is words only, so with M-RoPE all of a
        // word's positions are the same and one is enough
        const llama_rope_params rp = tgt.get_rope_params(cpt, il_tgt);
        const bool mrope = tgt.hparams.use_mrope();
        auto rope = [&](ggml_tensor * x) {
            x = mrope ? hy_v4_flash_rope_to_neox(ctx0, x) : ggml_cont(ctx0, x);
            return ggml_rope_ext(ctx0, x, inp->pos, rp.factors, rp.n_rot, mrope ? LLAMA_ROPE_TYPE_NEOX : rp.type, rp.n_ctx_orig,
                    rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
        };

        ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q = build_lora_mm(layer.wq_b, qr);

        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_nope, n_head_l, n,
                ggml_row_size(q->type, n_head_k), ggml_row_size(q->type, n_head_k)*n_head_l, 0);
        ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot_l, n_head_l, n,
                ggml_row_size(q->type, n_head_k), ggml_row_size(q->type, n_head_k)*n_head_l, ggml_row_size(q->type, n_nope));
        q_pe = rope(q_pe);

        ggml_tensor * kv_pe = build_lora_mm(layer.wkv_a_mqa, cur);
        ggml_tensor * kv_c  = ggml_view_2d(ctx0, kv_pe, n_lora_kv, n, kv_pe->nb[1], 0);
        ggml_tensor * k_pe  = ggml_view_3d(ctx0, kv_pe, n_rot_l, 1, n, kv_pe->nb[1], kv_pe->nb[1], ggml_row_size(kv_pe->type, n_lora_kv));
        k_pe = rope(k_pe);
        kv_c = build_norm(kv_c, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

        q_nope = ggml_mul_mat(ctx0, layer.wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
        q = ggml_concat(ctx0, q_nope, q_pe, 0); // [n_k, n_head, W*B]
        cb(q, "Qcur", il);

        ggml_tensor * k_own = ggml_concat(ctx0, ggml_reshape_3d(ctx0, kv_c, n_lora_kv, 1, n), k_pe, 0);
        k_own = ggml_reshape_3d(ctx0, k_own, n_k, W, B);

        // the main brain's rows, gathered on the card they lie on
        ggml_tensor * store = kv->get_k_storage(il_tgt);
        inp->storage.push_back(store);
        inp->rows.push_back(input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) K*B), "dfly_rows", il));
        inp->mask.push_back(input(ggml_new_tensor_4d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, T, W, 1, B), "dfly_mask", il));

        ggml_tensor * k_tgt = ggml_get_rows(ctx0, ggml_view_2d(ctx0, store, store->ne[0], store->ne[1], store->nb[1], 0), inp->rows.back());
        cb(k_tgt, "dfly_k_tgt", il);
        if (store->buffer) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(store->buffer))) {
                    ggml_backend_sched_set_tensor_backend(sched, k_tgt, backend);
                    break;
                }
            }
        }
        k_tgt = ggml_reshape_3d(ctx0, k_tgt, n_k, K, B);

        ggml_tensor * k = ggml_concat(ctx0, k_tgt, k_own, 1);
        k = ggml_reshape_4d(ctx0, k, n_k, 1, T, B);
        cb(k, "Kcur", il);
        ggml_tensor * v = ggml_view_4d(ctx0, k, n_lora_kv, 1, T, B, k->nb[1], k->nb[2], k->nb[3], 0);

        cur = build_attn_mha(q, k, v, nullptr, inp->mask.back(), nullptr, layer.attn_sinks, layer.wv_b, 0, kq_scale, il);
        cur = ggml_mul(ctx0, cur, gate);
        cur = build_lora_mm(layer.wo, cur, layer.wo_s);
        if (layer.attn_post_norm) {
            cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        cb(cur, "attn_out", il);

        cur = ggml_add(ctx0, cur, residual);
        residual = cur;

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, layer.ffn_up_s,
                layer.ffn_gate, nullptr, layer.ffn_gate_s,
                layer.ffn_down, nullptr, layer.ffn_down_s,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // the main brain's output once for the whole block, then guess by guess: each one's correction needs the word before
    ggml_tensor * base = build_lora_mm(tgt.output, cur, tgt.output_s);
    cb(base, "dfly_base", -1);
    ggml_build_forward_expand(gf, base);

    ggml_tensor * hn = build_norm(cur, model.corr_hnorm, nullptr, LLM_NORM_RMS, -1);

    ggml_tensor * prev = ggml_cont(ctx0, ggml_view_2d(ctx0, inp->tokens, 1, B, W*inp->tokens->nb[0], 0));
    prev = ggml_reshape_1d(ctx0, prev, B);

    // slot s of every chat
    auto slot = [&](ggml_tensor * x, uint32_t s) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, x, x->ne[0], B, W*x->nb[1], s*x->nb[1]));
    };
    for (uint32_t s = 0; s < W; ++s) {
        ggml_tensor * e = ggml_get_rows(ctx0, tgt.tok_embd, prev);
        e = build_norm(e, model.corr_enorm, nullptr, LLM_NORM_RMS, -1);

        ggml_tensor * x = ggml_concat(ctx0, slot(hn, s), e, 0);
        x = ggml_mul(ctx0, ggml_silu(ctx0, build_lora_mm(model.corr_gate, x)), build_lora_mm(model.corr_up, x));
        ggml_tensor * low = build_lora_mm(model.corr_down, x);
        low = ggml_mul(ctx0, low, ggml_view_1d(ctx0, model.corr_scale, 1, s*model.corr_scale->nb[0]));
        cb(low, "dfly_low", s);

        ggml_tensor * logits = ggml_add(ctx0, slot(base, s), build_lora_mm(model.corr_out, low));
        cb(logits, "dfly_logits", s);

        prev = ggml_argmax(ctx0, logits);
        cb(prev, "dfly_guess", s);
        ggml_set_output(prev);
        ggml_build_forward_expand(gf, prev);
        res->t_dfly_guess.push_back(prev);

        if (model.conf) {
            ggml_tensor * c = build_lora_mm(model.conf, ggml_concat(ctx0, slot(cur, s), low, 0));
            c = ggml_sigmoid(ctx0, ggml_add(ctx0, c, model.conf_b));
            cb(c, "dfly_conf", s);
            ggml_set_output(c);
            ggml_build_forward_expand(gf, c);
            res->t_dfly_conf.push_back(c);
        }
    }
}
