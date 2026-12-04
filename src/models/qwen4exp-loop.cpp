// Lamplight 0177 qwen4exp-loop: the looped Qwen3.8 Flash-Next (and, on day one, Qwen 4) core.
//
// A qwen4exp file with qwen4exp.loop.* keys runs its layers [loop.start, loop.end) (the core) up to loop.count times.
// Pass 0 is the plain core. Each later pass p starts from a workspace entry (the core's input, the anchor, mixed with
// the last pass's exit), and before each core layer a cross-pass mixer adds a message from the last pass's exit; the
// layer then runs with a low-rank change whose rank gates belong to (p, passes left). The coda (the layers after the
// core) runs once, with its own low-rank change on while the core loops. Every later pass has its own cache slots past
// the physical layers: keys, values and indexer keys for the QSA layers, conv and delta states for the linear ones,
// so a looped pass attends over its own pass of the earlier words, as in training.
//
// The sums follow the looped Flash-Next of alesha-pro/Looped-Qwen3.8-Flash-Next and alesha-pro/Strata (MIT) and its
// merged adapter from jasontitus/loopedqwen-next (MIT), version-3 layout: s_hat = norm_s(s) * rms(anchor),
// the mixer reads the last pass's exit, every core layer has a mixer. The code is ours; the file is made by
// lamplight/tools/loop_adapter_gguf.py. LLAMA_LOOP_PASSES sets the pass count (1 = the plain brain, bit for bit).

#include "models.h"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace {

const char * const site_names[llama_model_qwen4exp::LOOP_SITE_COUNT] = {
    "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp",
};

constexpr float LOOP_EPS = 1e-6f; // the adapter's own norms and RMS matches

} // namespace

int llama_model_qwen4exp::loop_passes() const {
    if (!looped()) {
        return 1;
    }
    static const int env = [] {
        const char * v = getenv("LLAMA_LOOP_PASSES");
        return v ? atoi(v) : 0;
    }();
    return env > 0 ? std::min<int>(env, (int) loop_count) : (int) loop_count;
}

namespace {
struct loop_cd_env {
    float omega = 0.0f;
    bool  first = false;
    bool  stream = false;
    bool  logits = false; // 0179
    bool  adapt  = false;
    bool  rms_off = false;
};
const loop_cd_env & loop_cd_env_get() {
    static const loop_cd_env e = [] {
        loop_cd_env r;
        if (const char * v = getenv("LLAMA_LOOP_CD"))     { r.omega  = (float) atof(v); }
        if (const char * v = getenv("LLAMA_LOOP_CD_REF")) { r.first  = std::string(v) == "first"; }
        if (const char * v = getenv("LLAMA_LOOP_CD_RMS")) { r.stream = std::string(v) == "stream"; r.rms_off = std::string(v) == "off"; }
        if (const char * v = getenv("LLAMA_LOOP_CD_MODE")) { r.logits = std::string(v) == "logits"; }
        if (const char * v = getenv("LLAMA_LOOP_CD_ADAPT")) { r.adapt = atoi(v) != 0; }
        return r;
    }();
    return e;
}
} // namespace

float llama_model_qwen4exp::loop_cd_omega()     const { return loop_cd_env_get().omega; }
bool  llama_model_qwen4exp::loop_cd_ref_first() const { return loop_cd_env_get().first; }
bool  llama_model_qwen4exp::loop_cd_rms_stream() const { return loop_cd_env_get().stream; }
bool  llama_model_qwen4exp::loop_cd_logits()     const { return loop_cd_env_get().omega != 0.0f && loop_cd_env_get().logits; }
bool  llama_model_qwen4exp::loop_cd_adapt()      const { return loop_cd_env_get().adapt; }
bool  llama_model_qwen4exp::loop_cd_rms_off()    const { return loop_cd_env_get().rms_off; }

void llama_model_qwen4exp::load_loop_hparams(llama_model_loader & ml) {
    loop_count = 0;
    if (!ml.get_key(LLM_KV_LOOP_COUNT, loop_count, false) || loop_count == 0) {
        loop_count = 0;
        return;
    }
    ml.get_key(LLM_KV_LOOP_START, loop_start);
    ml.get_key(LLM_KV_LOOP_END,   loop_end);
    loop_slot = UINT32_MAX;
    ml.get_key(LLM_KV_LOOP_TRAINED_SLOT, loop_slot, false);

    n_phys = (int) hparams.n_layer_all;
    if (hparams.n_layer_nextn) {
        throw std::runtime_error("qwen4exp loop: files with an MTP block are not supported (make the file without it)");
    }
    if (!loop_start || loop_start >= loop_end || loop_end >= (uint32_t) n_phys || loop_count < 2) {
        throw std::runtime_error(format("qwen4exp loop: invalid core [%u, %u) for %d layers, or %u passes",
                loop_start, loop_end, n_phys, loop_count));
    }
    for (uint32_t il = 0; il < (uint32_t) n_phys; ++il) {
        if (hparams.is_ple(il) && il >= loop_start && il < loop_end) {
            throw std::runtime_error("qwen4exp loop: the n-gram (PLE) layer can't be in the looped core");
        }
    }
    loop_slot = std::min<uint32_t>(loop_slot, loop_count - 2);

    const size_t n_core = loop_end - loop_start;
    size_t n_slot = n_phys + (size_t) (loop_count - 1)*n_core;
    loop_ref_base = 0;
    if (loop_cd_logits()) {
        for (uint32_t il = loop_end; il < (uint32_t) n_phys; ++il) {
            if (hparams.is_ple(il)) {
                throw std::runtime_error("qwen4exp loop: LoopCD-Logits can't read out twice through an n-gram (PLE) layer");
            }
        }
        loop_ref_base = (int) n_slot;
        n_slot += n_phys - loop_end;
    }
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen4exp loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }
    // every later pass's core layers get their own cache slots, set up like the physical layer they run
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_physical(il);
        hparams.n_head_arr[il]           = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]        = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]             = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]         = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il]    = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]          = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]         = hparams.is_recr_impl[p];
        hparams.dsv4_compress_ratios[il] = hparams.dsv4_compress_ratios[p];
    }

    if (loop_cd_omega() != 0.0f) {
        if (loop_cd_logits()) {
            LLAMA_LOG_WARN("%s: qwen4exp loop: LoopCD on, logits (LLAMA_LOOP_CD=%.3f%s, reference the %s pass, %d readout slots)\n", __func__,
                    loop_cd_omega(), loop_cd_adapt() ? " adaptive" : "", loop_cd_ref_first() ? "first" : "last but one", n_phys - (int) loop_end);
        } else {
            LLAMA_LOG_WARN("%s: qwen4exp loop: LoopCD on (LLAMA_LOOP_CD=%.3f, reference the %s pass, RMS matched %s)\n", __func__,
                    loop_cd_omega(), loop_cd_ref_first() ? "first" : "last but one",
                    loop_cd_rms_off() ? "off" : loop_cd_rms_stream() ? "per stream" : "over all streams");
        }
    }
    const char * env = getenv("LLAMA_LOOP_PASSES");
    // a warning, so llama-server's default log shows it: the pass count changes the words, and a rental checks this line
    LLAMA_LOG_WARN("%s: qwen4exp loop: core [%u, %u) of %d layers, up to %u passes (%zu extra cache slots), %d passes now%s\n",
            __func__, loop_start, loop_end, n_phys, loop_count, n_slot - n_phys, loop_passes(),
            env ? " (LLAMA_LOOP_PASSES)" : "");
}

void llama_model_qwen4exp::load_loop_tensors(llama_model_loader & ml) {
    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hd     = hc*n_embd;
    const int64_t slots  = loop_count - 1;
    // a gate table may hold more trained slots than this file runs: read only the first ones would need a view, so the
    // tool writes exactly loop_count - 1 rows
    auto dim_of = [&](const std::string & name, int dim) -> int64_t {
        const ggml_tensor * t = ml.get_tensor_meta(name.c_str());
        return t ? t->ne[dim] : 0;
    };
    auto gate = [&](llm_tensor t, int il, int64_t n) {
        loop_gate g;
        g.p = create_tensor(tn(t, "weight", il), { n, slots }, 0);
        g.r = create_tensor(tn(t, "rem",    il), { n, slots }, 0);
        return g;
    };

    entry_norm_s = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_S, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
    entry_norm_a = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM_A, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
    const int64_t r_entry = dim_of(tn(LLM_TENSOR_LOOP_ENTRY_A, "weight"), 1);
    entry_a  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_A, "weight"), { 2*hd, r_entry }, 0);
    entry_b  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_B, "weight"), { r_entry, hd }, 0);
    entry_gs = gate(LLM_TENSOR_LOOP_ENTRY_GS, -1, hd);
    entry_gm = gate(LLM_TENSOR_LOOP_ENTRY_GM, -1, hd);

    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t key_dim    = head_k_dim*hparams.ssm_n_group;
    const int64_t value_dim  = hparams.ssm_d_state*hparams.ssm_dt_rank;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : hparams.n_ff();

    // the coda layers with a change follow the core without a gap
    loop_coda = 0;
    while (loop_end + loop_coda < (uint32_t) n_phys) {
        bool any = false;
        for (int s = 0; s < LOOP_SITE_COUNT && !any; ++s) {
            any = ml.get_tensor_meta(tn(LLM_TENSOR_LOOP_LORA_A, site_names[s], loop_end + loop_coda).str().c_str()) != nullptr;
        }
        if (!any) {
            break;
        }
        loop_coda++;
    }

    loop_layers.assign(loop_end - loop_start + loop_coda, {});
    for (uint32_t il = loop_start; il < loop_end + loop_coda; ++il) {
        auto & l = loop_layers[il - loop_start];
        const bool core = il < loop_end;
        if (core) {
            const int64_t r_mix = dim_of(tn(LLM_TENSOR_LOOP_MIX_A, "weight", il), 1);
            if (r_mix) {
                l.mix_norm  = create_tensor(tn(LLM_TENSOR_LOOP_MIX_NORM, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
                l.mix_a     = create_tensor(tn(LLM_TENSOR_LOOP_MIX_A,    "weight", il), { hd, r_mix }, 0);
                l.mix_b     = create_tensor(tn(LLM_TENSOR_LOOP_MIX_B,    "weight", il), { r_mix, hd }, 0);
                l.mix_gamma = gate(LLM_TENSOR_LOOP_MIX_GAMMA, il, hd);
                l.mix_kappa = gate(LLM_TENSOR_LOOP_MIX_KAPPA, il, hd);
            }
        }

        const bool    recr = hparams.is_recr(il);
        const int64_t n_q  = hparams.n_embd_head_k()*hparams.n_head(il);
        const int64_t n_kv = hparams.n_embd_head_k()*hparams.n_head_kv(il);
        // {n_in, n_out} of each site, 0 where this kind of layer has none
        const int64_t dims[LOOP_SITE_COUNT][2] = {
            { recr ? n_embd : 0,    key_dim*2 + value_dim }, // attn_qkv
            { recr ? n_embd : 0,    value_dim },             // attn_gate (z)
            { recr ? n_embd : 0,    n_v_heads },             // ssm_beta
            { recr ? n_embd : 0,    n_v_heads },             // ssm_alpha
            { recr ? value_dim : 0, n_embd },                // ssm_out
            { recr ? 0 : n_embd,    2*n_q },                 // attn_q (query and gate)
            { recr ? 0 : n_embd,    n_kv },                  // attn_k
            { recr ? 0 : n_embd,    n_kv },                  // attn_v
            { recr ? 0 : n_q,       n_embd },                // attn_output
            { n_embd,               n_ff_shexp },            // ffn_gate_shexp
            { n_embd,               n_ff_shexp },            // ffn_up_shexp
            { n_ff_shexp,           n_embd },                // ffn_down_shexp
            { n_embd,               hparams.n_expert },      // ffn_gate_inp (the router)
        };
        for (int s = 0; s < LOOP_SITE_COUNT; ++s) {
            const int64_t r = dim_of(tn(LLM_TENSOR_LOOP_LORA_A, site_names[s], il), 1);
            if (!r) {
                continue; // no change for this site
            }
            if (!dims[s][0]) {
                throw std::runtime_error(format("qwen4exp loop: layer %u has a change for %s, which it doesn't have", il, site_names[s]));
            }
            l.lo[s].a = create_tensor(tn(LLM_TENSOR_LOOP_LORA_A, site_names[s], il), { dims[s][0], r }, 0);
            l.lo[s].b = create_tensor(tn(LLM_TENSOR_LOOP_LORA_B, site_names[s], il), { r, dims[s][1] }, 0);
            if (core) {
                const std::string rem = std::string(site_names[s]) + ".rem";
                l.lo[s].gp = create_tensor(tn(LLM_TENSOR_LOOP_LORA_G, site_names[s], il), { r, slots }, 0);
                l.lo[s].gr = create_tensor(tn(LLM_TENSOR_LOOP_LORA_G, rem.c_str(), il), { r, slots }, 0);
            }
        }
    }
}

void llama_model_qwen4exp::post_arch_tensors(llama_model_loader &) {
    if (!looped()) {
        return;
    }
    // share the physical weights, each cache slot keeps its own keys, values and states
    for (int il = n_phys; il < (int) hparams.n_layer_all; ++il) {
        layers[il] = layers[layer_physical(il)];
    }
}

// a gate's row for the pass being built: base + pass gate + remaining-pass gate
ggml_tensor * llama_model_qwen4exp::graph::loop_gate_row(const loop_gate & g) const {
    ggml_tensor * p = ggml_view_1d(ctx0, g.p, g.p->ne[0], lp_p*g.p->nb[1]);
    ggml_tensor * r = ggml_view_1d(ctx0, g.r, g.r->ne[0], lp_r*g.r->nb[1]);
    return ggml_add(ctx0, p, r);
}

const llama_model_qwen4exp::loop_lora * llama_model_qwen4exp::graph::loop_site(int site) const {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    if (!m.looped() || lp_il < 0) {
        return nullptr;
    }
    const bool core = lp_il >= (int) m.loop_start && lp_il < (int) m.loop_end;
    if ((core && lp_pass == 0) || (!core && !lp_coda) || lp_il - (int) m.loop_start >= (int) m.loop_layers.size()) {
        return nullptr;
    }
    const auto & lo = m.loop_layers[lp_il - m.loop_start].lo[site];
    return lo.a ? &lo : nullptr;
}

ggml_tensor * llama_model_qwen4exp::graph::loop_delta(ggml_tensor * x, int site) const {
    const loop_lora * plo = loop_site(site);
    if (!plo) {
        return nullptr;
    }
    const auto & lo = *plo;
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }
    x = ggml_reshape_2d(ctx0, x, x->ne[0], ggml_nelements(x)/x->ne[0]);
    ggml_tensor * h = ggml_mul_mat(ctx0, lo.a, x); // [rank, T]
    if (lo.gp) {
        ggml_tensor * gp = ggml_view_1d(ctx0, lo.gp, lo.gp->ne[0], lp_p*lo.gp->nb[1]);
        ggml_tensor * gr = ggml_view_1d(ctx0, lo.gr, lo.gr->ne[0], lp_r*lo.gr->nb[1]);
        h = ggml_mul(ctx0, h, ggml_add(ctx0, gp, gr));
    }
    ggml_tensor * d = ggml_mul_mat(ctx0, lo.b, h); // [n_out, T]
    cb(d, (std::string("loop_d_") + site_names[site]).c_str(), lp_il);
    return d;
}

ggml_tensor * llama_model_qwen4exp::graph::stream_rms(ggml_tensor * x, float eps) const {
    ggml_tensor * ms = ggml_mean(ctx0, ggml_sqr(ctx0, x)); // [1, hc, T]
    return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ms, 1.0f, eps));
}

// x_p = a + tanh(gs) (s_hat - a) + gm (B A [norm_s(s) ; norm_a(a)]), s_hat = norm_s(s) rms(a), per hc stream
ggml_tensor * llama_model_qwen4exp::graph::build_loop_entry(ggml_tensor * anchor, ggml_tensor * s_prev) const {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    const int64_t n_embd = anchor->ne[0];
    const int64_t hc     = anchor->ne[1];
    const int64_t T      = anchor->ne[2];

    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, LOOP_EPS), m.entry_norm_a);
    ggml_tensor * ns = ggml_mul(ctx0, ggml_rms_norm(ctx0, s_prev, LOOP_EPS), m.entry_norm_s);
    ggml_tensor * s_hat = ggml_mul(ctx0, ns, stream_rms(anchor, LOOP_EPS));

    ggml_tensor * cat = ggml_concat(ctx0, ggml_reshape_2d(ctx0, ns, n_embd*hc, T), ggml_reshape_2d(ctx0, na, n_embd*hc, T), 0);
    ggml_tensor * delta = ggml_mul_mat(ctx0, m.entry_b, ggml_mul_mat(ctx0, m.entry_a, cat));
    delta = ggml_reshape_3d(ctx0, delta, n_embd, hc, T);

    ggml_tensor * gs = ggml_reshape_2d(ctx0, ggml_tanh(ctx0, loop_gate_row(m.entry_gs)), n_embd, hc);
    ggml_tensor * gm = ggml_reshape_2d(ctx0, loop_gate_row(m.entry_gm), n_embd, hc);

    ggml_tensor * out = ggml_add(ctx0, anchor, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), gs));
    return ggml_add(ctx0, out, ggml_mul(ctx0, delta, gm));
}

// x + kappa x + gamma (B A norm(m)), per hc stream; m is the last pass's exit
ggml_tensor * llama_model_qwen4exp::graph::build_loop_mix(ggml_tensor * x, ggml_tensor * m_prev, int il) const {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    const auto & l = m.loop_layers[il - m.loop_start];
    if (!l.mix_a) {
        return x;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];

    ggml_tensor * u = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, LOOP_EPS), l.mix_norm);
    ggml_tensor * delta = ggml_mul_mat(ctx0, l.mix_b, ggml_mul_mat(ctx0, l.mix_a, ggml_reshape_2d(ctx0, u, n_embd*hc, T)));
    delta = ggml_reshape_3d(ctx0, delta, n_embd, hc, T);

    ggml_tensor * g  = ggml_reshape_2d(ctx0, loop_gate_row(l.mix_gamma), n_embd, hc);
    ggml_tensor * dk = ggml_reshape_2d(ctx0, loop_gate_row(l.mix_kappa), n_embd, hc);
    ggml_tensor * out = ggml_add(ctx0, x, ggml_mul(ctx0, x, dk));
    out = ggml_add(ctx0, out, ggml_mul(ctx0, delta, g));
    cb(out, "loop_mix", il);
    return out;
}

// Lamplight 0178 LoopCD (arXiv 2610.02185, as the looped Flash-Next serves it): c = s + omega (s - ref), scaled back to
// s's RMS, over all hc streams of a word (global) or each stream (stream). A nudge, not lossless: Bob's Turbo only.
ggml_tensor * llama_model_qwen4exp::graph::build_loop_cd(ggml_tensor * s_last, ggml_tensor * s_ref) const {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    const float omega = m.loop_cd_omega();
    if (omega == 0.0f || m.loop_cd_logits()) {
        return nullptr;
    }
    const int64_t n_embd = s_last->ne[0];
    const int64_t hc     = s_last->ne[1];
    const int64_t T      = s_last->ne[2];
    ggml_tensor * c = ggml_add(ctx0, s_last, ggml_scale(ctx0, ggml_sub(ctx0, s_last, s_ref), omega));
    if (m.loop_cd_rms_off()) {
        cb(c, "loop_cd", -1);
        return c;
    }
    ggml_tensor * x = s_last;
    if (!m.loop_cd_rms_stream()) {
        c = ggml_reshape_3d(ctx0, c, n_embd*hc, 1, T);
        x = ggml_reshape_3d(ctx0, x, n_embd*hc, 1, T);
    }
    c = ggml_mul(ctx0, c, ggml_div(ctx0, stream_rms(x, LOOP_EPS), stream_rms(c, LOOP_EPS)));
    c = ggml_reshape_3d(ctx0, c, n_embd, hc, T);
    cb(c, "loop_cd", -1);
    return c;
}

// Lamplight 0179 LoopCD-Logits (arXiv 2610.02185, eq. 3 and 4): z' = z_T + omega (z_T - z_ref) on raw logits; with
// LLAMA_LOOP_CD_ADAPT=1 omega is scaled per word by 1 - (p1 - p2), the gap between the two likeliest words of softmax(z_T)
ggml_tensor * llama_model_qwen4exp::graph::build_loop_cd_logits(ggml_tensor * z_last, ggml_tensor * z_ref) const {
    const auto & m = static_cast<const llama_model_qwen4exp &>(model);
    ggml_tensor * d = ggml_sub(ctx0, z_last, z_ref);
    if (m.loop_cd_adapt()) {
        const int64_t n_vocab = z_last->ne[0];
        const int64_t n_rows  = z_last->ne[1];
        ggml_tensor * p   = ggml_soft_max(ctx0, z_last);
        ggml_tensor * top = ggml_argsort_top_k(ctx0, p, 2);                                     // [2, n_rows]
        ggml_tensor * v   = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, p, 1, n_vocab, n_rows), top); // [1, 2, n_rows]
        ggml_tensor * v1  = ggml_view_3d(ctx0, v, 1, 1, n_rows, v->nb[1], v->nb[2], 0);
        ggml_tensor * v2  = ggml_view_3d(ctx0, v, 1, 1, n_rows, v->nb[1], v->nb[2], v->nb[1]);
        ggml_tensor * gap = ggml_abs(ctx0, ggml_sub(ctx0, v1, v2));                             // p1 - p2
        ggml_tensor * w   = ggml_scale_bias(ctx0, gap, -m.loop_cd_omega(), m.loop_cd_omega());  // omega (1 - gap)
        d = ggml_mul(ctx0, d, ggml_reshape_2d(ctx0, w, 1, n_rows));
    } else {
        d = ggml_scale(ctx0, d, m.loop_cd_omega());
    }
    ggml_tensor * z = ggml_add(ctx0, z_last, d);
    cb(z, "loop_cd_logits", -1);
    return z;
}
