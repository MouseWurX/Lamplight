// Lamplight 0176 qwen35-loop: Qwen3.5 with a looped core and a per-word pass router.
//
// Layers [0, core_start) run once, the core [core_start, core_end) runs up to max_passes times, the coda
// [core_end, n_layer) runs once on each word's final state. Pass 0 is the plain brain. Pass p >= 1 starts from a
// workspace entry (the core's input mixed with the last pass's state), and in each core layer a cross-pass mixer adds a
// message from the last pass's state, then the layer runs with a low-rank change whose rank gates belong to pass p.
// Full-attention layers in the core read the keys and values that pass 0 wrote (one shared memory, no extra cache);
// linear-attention layers keep one state per pass (extra cache slots past the physical layers).
//
// With LLAMA_LOOP_ROUTER=1, after each pass from min_passes on, a stop head on the word's state decides whether it
// runs again (stop chance above LLAMA_LOOP_STOP, 0.5 unless set). A word that stopped keeps its state and writes
// nothing into the later passes' linear states (beta 0, decay 0, conv input 0). Without it (the default) every word
// runs LLAMA_LOOP_PASSES passes (the file's loop.count unless set).
//
// The training side is kit2/train/loop_router.py (PyTorch): the same sums, checked word for word by
// lamplight/tests/qwen35-loop.py. Ideas: the gated workspace entry, cross-pass mixer and pass-gated LoRA follow the
// looped Qwen loop by its author (looped_qwen38.py, MLX), without the remaining-pass gates; per-word routing with a
// shared first-pass memory follows Mixture-of-Recursions (Bae et al., KAIST / Google DeepMind, 2025). The code is ours.
// In this first version every pass is computed for every word (stopped words are masked), so the router changes the
// answer but not the speed; skipping the work of stopped words is the next step.

#include "models.h"

#include <cmath>
#include <cstdlib>

namespace {

struct loop_env {
    bool  router = false;
    float stop   = 0.5f;
    int   passes = 0;
};

const loop_env & loop_env_get() {
    static const loop_env e = [] {
        loop_env r;
        if (const char * v = getenv("LLAMA_LOOP_ROUTER")) { r.router = atoi(v) != 0; }
        if (const char * v = getenv("LLAMA_LOOP_STOP"))   { r.stop   = (float) atof(v); }
        if (const char * v = getenv("LLAMA_LOOP_PASSES")) { r.passes = atoi(v); }
        return r;
    }();
    return e;
}

const char * const lora_names[llama_model_qwen35::graph::LOOP_LORA_COUNT] = {
    "attn_qkv", "ssm_beta", "ssm_alpha", "ssm_out", "attn_q", "attn_output", "ffn_up", "ffn_down",
};

} // namespace

int llama_model_qwen35_loop::slot_of(int il, int p) const {
    if (p == 0) {
        return il;
    }
    for (size_t i = 0; i < lin_core.size(); ++i) {
        if (lin_core[i] == il) {
            return n_phys + (int) ((p - 1)*lin_core.size() + i);
        }
    }
    GGML_ABORT("qwen35_loop: layer %d is not a linear core layer", il);
}

void llama_model_qwen35_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,      core_start);
    ml.get_key(LLM_KV_LOOP_END,        core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,      max_passes);
    ml.get_key(LLM_KV_LOOP_MIN_PASSES, min_passes, false);

    n_phys = hparams.n_layer_all;
    if (hparams.n_layer_nextn) {
        throw std::runtime_error("qwen35_loop: files with an MTP block are not supported yet (make the file without it)");
    }
    if (!core_start || core_start >= core_end || core_end >= (uint32_t) n_phys || max_passes < 2 || min_passes < 1 ||
        min_passes > max_passes) {
        throw std::runtime_error(format("qwen35_loop: invalid loop core [%u, %u) for %d layers, or passes %u..%u",
                core_start, core_end, n_phys, min_passes, max_passes));
    }

    lin_core.clear();
    for (uint32_t il = core_start; il < core_end; ++il) {
        if (hparams.is_recr(il)) {
            lin_core.push_back((int) il);
        }
    }
    const size_t n_slot = n_phys + (size_t) (max_passes - 1)*lin_core.size();
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen35_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }
    slot_phys.clear();
    for (uint32_t p = 1; p < max_passes; ++p) {
        slot_phys.insert(slot_phys.end(), lin_core.begin(), lin_core.end());
    }

    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_physical(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = true;
    }

    const auto & e = loop_env_get();
    LLAMA_LOG_INFO("%s: qwen35_loop: core [%u, %u) of %d layers, %u..%u passes, %zu extra state slots; %s\n", __func__,
            core_start, core_end, n_phys, min_passes, max_passes, n_slot - n_phys,
            e.router ? format("router on (stop chance above %.3f)", e.stop).c_str()
                     : format("router off, %d passes for every word", e.passes > 0 ? std::min<int>(e.passes, max_passes) : (int) max_passes).c_str());
}

void llama_model_qwen35_loop::load_arch_tensors(llama_model_loader & ml) {
    // the plain brain's tensors for the physical layers only
    const uint32_t n_all = hparams.n_layer_all;
    hparams.n_layer_all = n_phys;
    llama_model_qwen35::load_arch_tensors(ml);
    hparams.n_layer_all = n_all;

    const int64_t n_embd = hparams.n_embd;
    const int64_t slots  = max_passes - 1;
    auto rank_of = [&](const std::string & name, int dim) -> int64_t {
        const ggml_tensor * t = ml.get_tensor_meta(name.c_str());
        return t ? t->ne[dim] : 0;
    };

    entry_norm_s = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_S, "weight"), {n_embd}, 0);
    entry_norm_a = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_A, "weight"), {n_embd}, 0);
    const int64_t r_entry = rank_of(tn(LLM_TENSOR_LOOP_ENTRY_A, "weight"), 1);
    entry_a  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_A,  "weight"), {2*n_embd, r_entry}, 0);
    entry_b  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_B,  "weight"), {r_entry, n_embd}, 0);
    entry_gs = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GS, "weight"), {n_embd, slots}, 0);
    entry_gm = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_GM, "weight"), {n_embd, slots}, 0);
    router_w = create_tensor(tn(LLM_TENSOR_LOOP_ROUTER,   "weight"), {n_embd}, 0);
    router_b = create_tensor(tn(LLM_TENSOR_LOOP_ROUTER,   "bias"),   {(int64_t) max_passes}, 0);

    const int64_t key_dim   = hparams.ssm_d_state*hparams.ssm_n_group;
    const int64_t value_dim = hparams.ssm_d_inner;
    const int64_t n_v_heads = hparams.ssm_dt_rank;

    loop_layers.assign(core_end - core_start, {});
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        const int64_t r_mix = rank_of(tn(LLM_TENSOR_LOOP_MIX_A, "weight", il), 1);
        l.mix_norm  = create_tensor(tn(LLM_TENSOR_LOOP_MIX_NORM,  "weight", il), {n_embd}, 0);
        l.mix_a     = create_tensor(tn(LLM_TENSOR_LOOP_MIX_A,     "weight", il), {n_embd, r_mix}, 0);
        l.mix_b     = create_tensor(tn(LLM_TENSOR_LOOP_MIX_B,     "weight", il), {r_mix, n_embd}, 0);
        l.mix_gamma = create_tensor(tn(LLM_TENSOR_LOOP_MIX_GAMMA, "weight", il), {n_embd, slots}, 0);
        l.mix_kappa = create_tensor(tn(LLM_TENSOR_LOOP_MIX_KAPPA, "weight", il), {n_embd, slots}, 0);

        const int64_t n_q   = hparams.n_embd_head_k()*hparams.n_head(il);
        const int64_t n_ff  = hparams.n_ff(il);
        const bool    recr  = hparams.is_recr(il);
        // {n_in, n_out} of each target, 0 where this kind of layer has none
        const int64_t dims[graph::LOOP_LORA_COUNT][2] = {
            { recr ? n_embd : 0, key_dim*2 + value_dim }, // attn_qkv
            { recr ? n_embd : 0, n_v_heads },             // ssm_beta
            { recr ? n_embd : 0, n_v_heads },             // ssm_alpha
            { recr ? value_dim : 0, n_embd },             // ssm_out
            { recr ? 0 : n_embd, 2*n_q },                 // attn_q (query and gate)
            { recr ? 0 : n_q, n_embd },                   // attn_output
            { n_embd, n_ff },                             // ffn_up
            { n_ff, n_embd },                             // ffn_down
        };
        for (int t = 0; t < graph::LOOP_LORA_COUNT; ++t) {
            if (!dims[t][0]) {
                continue;
            }
            const int64_t r = rank_of(tn(LLM_TENSOR_LOOP_LORA_A, lora_names[t], il), 1);
            if (!r) {
                continue; // no change for this target
            }
            l.lo[t].a = create_tensor(tn(LLM_TENSOR_LOOP_LORA_A, lora_names[t], il), {dims[t][0], r}, 0);
            l.lo[t].b = create_tensor(tn(LLM_TENSOR_LOOP_LORA_B, lora_names[t], il), {r, dims[t][1]}, 0);
            l.lo[t].g = create_tensor(tn(LLM_TENSOR_LOOP_LORA_G, lora_names[t], il), {r, slots}, 0);
        }
    }
}

void llama_model_qwen35_loop::post_arch_tensors(llama_model_loader &) {
    for (int il = n_phys; il < (int) hparams.n_layer_all; ++il) {
        layers[il] = layers[layer_physical(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_qwen35_loop::graph::loop_lora(ggml_tensor * y, ggml_tensor * x, int target) const {
    if (lp_pass <= 0) {
        return y;
    }
    const auto & m  = static_cast<const llama_model_qwen35_loop &>(model);
    const auto & lo = m.loop_layers.at(lp_il - m.core_start).lo[target];
    if (!lo.a) {
        return y;
    }
    ggml_tensor * h = ggml_mul_mat(ctx0, lo.a, x);
    h = ggml_mul(ctx0, h, ggml_view_1d(ctx0, lo.g, lo.g->ne[0], (lp_pass - 1)*lo.g->nb[1]));
    ggml_tensor * d = ggml_mul_mat(ctx0, lo.b, h);
    return y ? ggml_add(ctx0, y, d) : d;
}

ggml_tensor * llama_model_qwen35_loop::graph::loop_mask(ggml_tensor * t, int rank) const {
    if (lp_pass <= 0 || lp_active == nullptr) {
        return t;
    }
    ggml_tensor * a = rank == 3 ? ggml_reshape_3d(ctx0, lp_active, 1, ubatch.n_seq_tokens, ubatch.n_seqs)
                                : ggml_reshape_4d(ctx0, lp_active, 1, 1, ubatch.n_seq_tokens, ubatch.n_seqs);
    return ggml_mul(ctx0, t, a);
}

ggml_tensor * llama_model_qwen35_loop::graph::build_loop_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const auto & layer = model.layers[il];

    // the query and its gate only: keys and values come from pass 0's cache
    auto qkv = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    ggml_tensor * Qcur_full = loop_lora(qkv.q, cur, LOOP_LORA_Q);
    if (!ggml_is_contiguous(Qcur_full)) {
        Qcur_full = ggml_cont(ctx0, Qcur_full);
    }
    cb(Qcur_full, "loop_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);

    Qcur = build_rope(Qcur, inp_pos, il);
    cb(Qcur, "loop_Qcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    cur = build_attn(inp, nullptr, nullptr, nullptr, Qcur, nullptr, nullptr, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "loop_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    ggml_tensor * out = build_lora_mm(layer.wo, cur, layer.wo_s);
    out = loop_lora(out, cur, LOOP_LORA_O);
    cb(out, "loop_attn_output", il);
    return out;
}

ggml_tensor * llama_model_qwen35_loop::graph::build_loop_ffn(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];
    GGML_ASSERT(layer.ffn_up && layer.ffn_gate && layer.ffn_down);
    ggml_tensor * up = loop_lora(build_lora_mm(layer.ffn_up, cur, layer.ffn_up_s), cur, LOOP_LORA_UP);
    ggml_tensor * g  = build_lora_mm(layer.ffn_gate, cur, layer.ffn_gate_s);
    ggml_tensor * h  = ggml_mul(ctx0, ggml_silu(ctx0, g), up);
    ggml_tensor * out = loop_lora(build_lora_mm(layer.ffn_down, h, layer.ffn_down_s), h, LOOP_LORA_DOWN);
    cb(out, "loop_ffn_out", il);
    return out;
}

llama_model_qwen35_loop::graph::graph(const llm_graph_params & params) : llama_model_qwen35::graph(params, no_build{}) {
    const auto & m   = static_cast<const llama_model_qwen35_loop &>(model);
    const auto & env = loop_env_get();
    const float  eps = hparams.f_norm_rms_eps;
    const int    n_passes  = env.passes > 0 ? std::min<int>(env.passes, m.max_passes) : (int) m.max_passes;
    const bool   router    = env.router;
    const float  stop      = std::min(std::max(env.stop, 1e-6f), 1.0f - 1e-6f);
    const float  stop_logit = logf(stop/(1.0f - stop));

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto column = [&](ggml_tensor * t, int i) {
        return ggml_view_1d(ctx0, t, t->ne[0], i*t->nb[1]);
    };

    // one decoder layer: weights of physical layer il, linear state in cache slot `slot`, pass `pass`
    auto layer = [&](ggml_tensor * x, int il, int slot, int pass, bool last) {
        lp_pass = pass;
        lp_il   = il;
        if (pass == 0) {
            res->t_layer_inp[il] = x;
        }
        ggml_tensor * inpSA = x;
        ggml_tensor * cur = build_norm(x, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, slot);
        } else if (pass == 0) {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        } else {
            cur = build_loop_attn(inp->get_attn(), cur, inp_pos, il);
        }
        if (last && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        cur = ggml_add(ctx0, cur, inpSA);
        ggml_tensor * ffn_residual = cur;
        cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cur = pass == 0 ? build_layer_ffn(cur, il) : build_loop_ffn(cur, il);
        cur = ggml_add(ctx0, cur, ffn_residual);
        if (pass == 0) {
            cur = build_cvec(cur, il);
        }
        cb(cur, pass == 0 ? "l_out" : "loop_l_out", il);
        lp_pass = 0;
        lp_il   = -1;
        return cur;
    };

    ggml_tensor * x = inpL;
    for (uint32_t il = 0; il < m.core_start; ++il) {
        x = layer(x, il, il, 0, false);
    }
    ggml_tensor * anchor = x;
    for (uint32_t il = m.core_start; il < m.core_end; ++il) {
        x = layer(x, il, il, 0, false);
    }
    ggml_tensor * state  = x;       // each word's state after its last pass
    ggml_tensor * active = nullptr; // [1, n_tokens], null while every word runs

    for (int p = 1; p < n_passes; ++p) {
        if (router && p >= (int) m.min_passes) {
            // stop chance after pass p-1 from the word's state: sigmoid(rms_norm(state) . w + b[p-1]) > stop
            ggml_tensor * logit = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, m.router_w, m.router_w->ne[0], 1),
                    ggml_rms_norm(ctx0, state, eps));
            logit = ggml_add(ctx0, logit, ggml_view_1d(ctx0, m.router_b, 1, (p - 1)*ggml_element_size(m.router_b)));
            cb(logit, "loop_stop_logit", p - 1);
            ggml_tensor * keep = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_scale_bias(ctx0, logit, 1.0f, -stop_logit)), -1.0f, 1.0f);
            active = active ? ggml_mul(ctx0, active, keep) : keep;
            cb(active, "loop_active", p);
        }

        // workspace entry: anchor + tanh(gs) (rms_match(norm_s(state), anchor) - anchor) + gm B A [norm_s(state); norm_a(anchor)]
        ggml_tensor * ns    = ggml_mul(ctx0, ggml_rms_norm(ctx0, state,  eps), m.entry_norm_s);
        ggml_tensor * na    = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, eps), m.entry_norm_a);
        ggml_tensor * rms_a = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, anchor)), 1.0f, 1e-6f));
        ggml_tensor * s_hat = ggml_mul(ctx0, ggml_rms_norm(ctx0, ns, 1e-6f), rms_a);
        ggml_tensor * delta = ggml_mul_mat(ctx0, m.entry_b, ggml_mul_mat(ctx0, m.entry_a, ggml_concat(ctx0, ns, na, 0)));
        x = ggml_add(ctx0, anchor, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), column(m.entry_gs, p - 1)));
        x = ggml_add(ctx0, x, ggml_mul(ctx0, delta, column(m.entry_gm, p - 1)));
        cb(x, "loop_entry", p);

        lp_active = active;
        for (uint32_t il = m.core_start; il < m.core_end; ++il) {
            const auto & l = m.loop_layers[il - m.core_start];
            // cross-pass mixer: x (1 + dkappa) + gamma B A norm(state)
            ggml_tensor * u = ggml_mul(ctx0, ggml_rms_norm(ctx0, state, eps), l.mix_norm);
            ggml_tensor * d = ggml_mul_mat(ctx0, l.mix_b, ggml_mul_mat(ctx0, l.mix_a, u));
            x = ggml_add(ctx0, ggml_mul(ctx0, x, column(l.mix_kappa, p - 1)), ggml_mul(ctx0, d, column(l.mix_gamma, p - 1)));
            x = layer(x, il, hparams.is_recr(il) ? m.slot_of(il, p) : (int) il, p, false);
        }
        lp_active = nullptr;

        // a word that stopped keeps its state: state (1 - a) + x a, exact for a in {0, 1}
        state = active ? ggml_add(ctx0, ggml_mul(ctx0, state, ggml_scale_bias(ctx0, active, -1.0f, 1.0f)), ggml_mul(ctx0, x, active)) : x;
        cb(state, "loop_state", p);
    }

    x = state;
    for (int il = m.core_end; il < m.n_phys; ++il) {
        x = layer(x, il, il, 0, il == m.n_phys - 1);
    }

    ggml_tensor * cur = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = model.trellis.bands.empty() ? build_lora_mm(model.output, cur, model.output_s) : build_trellis_bands(cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
