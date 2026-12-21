// Lamplight 0403-0405 check: the flash attention backward pass (ggml_flash_attn_ext_back, through
// ggml_build_backward_expand) against the non-flash path (mul_mat + soft_max_ext + mul_mat, whose backward ggml had
// already, run on the processor), on one backend, for a top-k sparse mask like NemoChonk's (the lightning indexer picks top_k keys per
// query, MQA with one K/V head) and for dense causal, GQA, ALiBi, softcap and sinks cases.
// Loss = sum(out * go) for a random go, so dL/dout = go. Writes q, k, v, mask, go and both paths' gradients to
// <outdir>/<case>-<backend>.bin for fa-back.py, which checks them against PyTorch in double.
// Builds against ggml only:   fa-back-check <backend name, e.g. CPU, Vulkan0, CUDA0> <outdir>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct fa_case {
    const char * name;
    int64_t D, DV, NQ, NKV, H, HK, S;
    int64_t top_k;      // 0: causal only
    float max_bias, softcap;
    bool sinks;         // the non-flash path is skipped (soft_max_ext's backward has no sinks)
    bool f16_kv;        // K and V in f16 (the flash path only)
};

static const fa_case cases[] = {
    { "nemochonk-topk",  64,  64, 48,  48, 8, 1, 1, 16, 0.0f,  0.0f, false, false },
    { "nemochonk-topk2", 128, 128, 40, 40, 4, 1, 2, 8,  0.0f,  0.0f, false, false },
    // head sizes the CUDA forward flash attention has kernels for (64, 128; K and V the same size)
    { "dense-gqa",       64,  64, 24,  24, 4, 2, 1, 0,  0.0f,  0.0f, false, false },
    { "dense-prefix",    64,  64, 12,  30, 2, 2, 1, 0,  0.0f,  0.0f, false, false },
    // the CUDA forward has logit softcap kernels for head sizes 128 and 256 only (64 aborts with no device code)
    { "alibi-softcap",   128, 128, 20, 20, 4, 4, 1, 6,  8.0f, 30.0f, false, false },
    { "sinks-topk",      64,  64, 20,  20, 4, 1, 1, 5,  0.0f,  0.0f, true,  false },
    { "topk-f16kv",      64,  64, 32,  32, 4, 1, 1, 8,  0.0f,  0.0f, false, true  },
};

static void write_arr(FILE * f, const std::vector<float> & a) {
    const int64_t n = a.size();
    fwrite(&n, sizeof(n), 1, f);
    fwrite(a.data(), sizeof(float), a.size(), f);
}

static std::vector<float> get_f32(ggml_tensor * t) {
    std::vector<float> out(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        for (size_t i = 0; i < h.size(); ++i) out[i] = ggml_fp16_to_fp32(h[i]);
    }
    return out;
}

static void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<ggml_fp16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = ggml_fp32_to_fp16(v[i]);
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
}

// set when a run stopped because the backend lacks one of the graph's ops (a skip, not a failure)
static bool unsupported = false;

// one run: flash (true) or non-flash (false); returns the gradients of q, k and v
static bool run(ggml_backend_t backend, const fa_case & c, bool flash,
        const std::vector<float> & qd, const std::vector<float> & kd, const std::vector<float> & vd,
        const std::vector<float> & md, const std::vector<float> & gd, const std::vector<float> & sd,
        std::vector<float> grads[3], std::vector<float> & out_d) {
    ggml_init_params ip = { 256*ggml_tensor_overhead() + 4*ggml_graph_overhead_custom(4096, true), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const ggml_type kvt = c.f16_kv ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D,  c.NQ,  c.H,  c.S);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kvt,           c.D,  c.NKV, c.HK, c.S);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kvt,           c.DV, c.NKV, c.HK, c.S);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.NKV, c.NQ, 1, c.S);
    ggml_tensor * go = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.DV, c.H, c.NQ, c.S);
    ggml_tensor * sinks = c.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H) : nullptr;
    ggml_set_param(q);
    ggml_set_param(k);
    ggml_set_param(v);
    const float scale = 1.0f/sqrtf((float) c.D);

    ggml_tensor * out;
    if (flash) {
        out = ggml_flash_attn_ext(ctx, q, k, v, m, scale, c.max_bias, c.softcap);
        if (sinks) {
            ggml_flash_attn_ext_add_sinks(out, sinks);
        }
    } else {
        // K and V repeated to every query head first (head h reads K/V head h/(H/HK), as flash attention does):
        // the mul_mat backward's broadcast over dim 3 (two streams) comes with the main backward patch (0397)
        const int64_t rr = c.H/c.HK;
        ggml_tensor * kr = ggml_reshape_4d(ctx, ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, k, c.D*c.NKV, 1, c.HK, c.S), c.D*c.NKV, rr, c.HK, c.S), c.D, c.NKV, c.H, c.S);
        ggml_tensor * vr = ggml_reshape_4d(ctx, ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, v, c.DV*c.NKV, 1, c.HK, c.S), c.DV*c.NKV, rr, c.HK, c.S), c.DV, c.NKV, c.H, c.S);
        ggml_tensor * kq = ggml_mul_mat(ctx, kr, q);                       // [NKV, NQ, H, S]
        float sm_scale = scale;
        if (c.softcap != 0.0f) {
            kq = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, kq, scale/c.softcap)), c.softcap);
            sm_scale = 1.0f;
        }
        kq = ggml_soft_max_ext(ctx, kq, m, sm_scale, c.max_bias);
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, vr, 1, 0, 2, 3)); // [NKV, DV, H, S]
        ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                     // [DV, NQ, H, S]
        out = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));          // [DV, H, NQ, S]
    }
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, out, go));
    ggml_set_loss(loss);

    ggml_cgraph * gb = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gb, loss);
    ggml_build_backward_expand(ctx, gb, nullptr);
    // a param's grad can be a strided view (the last backward node), so read each one through a cont
    ggml_tensor * gc[3];
    {
        ggml_tensor * ps[3] = { q, k, v };
        for (int i = 0; i < 3; ++i) {
            gc[i] = ggml_cont(ctx, ggml_graph_get_grad(gb, ps[i]));
            ggml_build_forward_expand(gb, gc[i]);
        }
    }

    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gb, i))) {
            fprintf(stderr, "%s: %s not supported on %s\n", c.name, ggml_op_desc(ggml_graph_node(gb, i)), ggml_backend_name(backend));
            ggml_free(ctx);
            unsupported = true;
            return false;
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    set_f32(q, qd); set_f32(k, kd); set_f32(v, vd); set_f32(m, md); set_f32(go, gd);
    if (sinks) set_f32(sinks, sd);
    ggml_graph_reset(gb);
    if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: compute failed\n", c.name);
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        grads[i] = get_f32(gc[i]);
    }
    out_d = get_f32(out);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <backend name> <outdir>\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(argv[1], nullptr);
    if (!backend) {
        fprintf(stderr, "no backend %s\n", argv[1]);
        return 2;
    }
    // the non-flash path always runs on the processor (its backward needs ops the cards may not have yet)
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    int fails = 0;
    for (const fa_case & c : cases) {
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        auto rnd = [&](int64_t n, float s) { std::vector<float> a(n); for (auto & x : a) x = s*u(gen); return a; };
        std::vector<float> qd = rnd(c.D*c.NQ*c.H*c.S, 2.0f), kd = rnd(c.D*c.NKV*c.HK*c.S, 2.0f);
        std::vector<float> vd = rnd(c.DV*c.NKV*c.HK*c.S, 1.0f), gd = rnd(c.DV*c.H*c.NQ*c.S, 1.0f), sd = rnd(c.H, 1.0f);
        if (c.f16_kv) {
            for (auto & x : kd) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
            for (auto & x : vd) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
        }
        // mask: causal with the queries at the end of the keys; with top_k, top_k random open keys per query
        // (the query's own key always among them, as the indexer's top-k always holds it in practice)
        std::vector<float> md(c.NKV*c.NQ*c.S, -INFINITY);
        for (int64_t s = 0; s < c.S; ++s) {
            for (int64_t i = 0; i < c.NQ; ++i) {
                const int64_t self = c.NKV - c.NQ + i;
                std::vector<int64_t> open;
                for (int64_t j = 0; j < self; ++j) open.push_back(j);
                if (c.top_k > 0) {
                    std::shuffle(open.begin(), open.end(), gen);
                    open.resize(std::min<size_t>(open.size(), c.top_k - 1));
                }
                open.push_back(self);
                for (int64_t j : open) {
                    md[(s*c.NQ + i)*c.NKV + j] = c.max_bias > 0.0f ? -float(self - j) : 0.0f;
                }
            }
        }
        std::vector<float> gf[3], gn[3], of, on;
        unsupported = false;
        if (!run(backend, c, true, qd, kd, vd, md, gd, sd, gf, of)) {
            if (unsupported) {
                printf("%-16s %-8s skip: not supported on this backend\n", c.name, argv[1]);
            } else {
                fails++;
            }
            continue;
        }
        const bool nonflash = !c.sinks && !c.f16_kv && c.softcap == 0.0f; // ggml has no tanh backward yet
        if (nonflash && !run(cpu, c, false, qd, kd, vd, md, gd, sd, gn, on)) { fails++; continue; }

        double worst = 0.0;
        if (nonflash) {
            for (int i = 0; i < 3; ++i) {
                double num = 0, den = 0;
                for (size_t e = 0; e < gf[i].size(); ++e) { num += (gf[i][e]-gn[i][e])*(gf[i][e]-gn[i][e]); den += gn[i][e]*gn[i][e]; }
                worst = std::max(worst, sqrt(num/std::max(den, 1e-30)));
            }
        }
        const bool ok = !nonflash || worst < 1e-3;
        fails += !ok;
        printf("%-16s %-8s flash vs non-flash grads: %s (worst rel err %.2e)\n", c.name, argv[1], nonflash ? (ok ? "PASS" : "FAIL") : "skip", worst);

        const std::string path = std::string(argv[2]) + "/" + c.name + "-" + argv[1] + ".bin";
        FILE * f = fopen(path.c_str(), "wb");
        const int64_t hdr[] = { c.D, c.DV, c.NQ, c.NKV, c.H, c.HK, c.S, c.sinks ? 1 : 0 };
        fwrite(hdr, sizeof(hdr), 1, f);
        const float fh[] = { 1.0f/sqrtf((float) c.D), c.max_bias, c.softcap };
        fwrite(fh, sizeof(fh), 1, f);
        write_arr(f, qd); write_arr(f, kd); write_arr(f, vd); write_arr(f, md); write_arr(f, gd); write_arr(f, sd);
        write_arr(f, of);
        for (int i = 0; i < 3; ++i) write_arr(f, gf[i]);
        fclose(f);
    }
    printf(fails ? "%d FAILED\n" : "ALL PASS\n", fails);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    return fails ? 1 : 0;
}
