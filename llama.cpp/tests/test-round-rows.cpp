// Lamplight 0243: rounds of 1..16 rows give every row the same bits as decoding it alone.
//
// Port of FLYX's exact rounds (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors): a speculative round
// verifies up to 16 drafted tokens at once, and greedy decoding only keeps its words when each row's logits are the
// bits the same token would get on its own. This test runs MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT with n = 1..16
// rows on a device and compares row r against the same row computed alone.
//
// usage: test-round-rows [device name, e.g. Vulkan0] [--exact] [-v]
//   --exact  sets GGML_VK_EXACT_ROUNDS=1 and GGML_CUDA_EXACT_ROUNDS=1 (Lamplight 0552) first and fails on any differing bit
//   --only TEXT  runs only the cases whose name holds TEXT (mul_mat-iq3_xxs-6656, mul_mat_id-q4_K, flash_attn-q8_0)
//   without --exact the differences are only counted (upstream's paths are not row-count independent)
// With no device given, the first GPU is used; with none, the test is skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static bool g_verbose = false;
static std::string g_only; // --only TEXT: run the cases whose name holds TEXT

static bool wanted(const std::string & name) {
    return g_only.empty() || name.find(g_only) != std::string::npos;
}

struct runner {
    ggml_backend_t backend;

    // builds a graph with make(), uploads inputs via set(), returns the output's floats
    template <class Make, class Set>
    std::vector<float> run(Make make, Set set) {
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * out = make(ctx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        set();
        ggml_backend_graph_compute(backend, gf);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
};

static int compare_rows(const char * what, int n, const std::vector<float> & round, const std::vector<std::vector<float>> & alone, size_t row_len) {
    int bad = 0;
    for (int r = 0; r < n; ++r) {
        const float * a = round.data() + r * row_len;
        const float * b = alone[r].data();
        size_t diff = 0;
        double max_abs = 0.0;
        for (size_t i = 0; i < row_len; ++i) {
            if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                ++diff;
                max_abs = std::max(max_abs, (double)std::fabs(a[i] - b[i]));
            }
        }
        if (diff) {
            ++bad;
            if (g_verbose) {
                printf("    %s n=%d row %d: %zu of %zu values differ (max %.3g)\n", what, n, r, diff, row_len, max_abs);
            }
        }
    }
    return bad;
}

static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & w, int64_t rows, int64_t k) {
    std::vector<uint8_t> q(ggml_row_size(type, k) * rows);
    if (type == GGML_TYPE_F32) {
        memcpy(q.data(), w.data(), q.size());
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t *) q.data(), rows * k);
    } else {
        // a flat importance matrix, so that iq2 and iq1 (which need one) are tested too
        const std::vector<float> imatrix(k, 1.0f);
        ggml_quantize_chunk(type, w.data(), q.data(), 0, rows, k, ggml_quantize_requires_imatrix(type) ? imatrix.data() : nullptr);
    }
    return q;
}

// MUL_MAT: W [k, m] (type) x X [k, n] f32
static int test_mul_mat(runner & R, ggml_type type, int64_t m, int64_t k, std::mt19937 & rng) {
    if (!wanted(std::string("mul_mat-") + ggml_type_name(type) + "-" + std::to_string(k))) {
        return 0;
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w(m * k), x(16 * k);
    for (auto & v : w) v = nd(rng) * 0.05f;
    for (auto & v : x) v = nd(rng);
    const std::vector<uint8_t> wq = quantize(type, w, m, k);

    auto run_n = [&](int n, int first) {
        ggml_tensor * W = nullptr, * X = nullptr;
        return R.run([&](ggml_context * ctx) {
            W = ggml_new_tensor_2d(ctx, type, k, m);
            X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            return ggml_mul_mat(ctx, W, X);
        }, [&]() {
            ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
            ggml_backend_tensor_set(X, x.data() + first * k, 0, n * k * sizeof(float));
        });
    };

    std::vector<std::vector<float>> alone(16);
    for (int r = 0; r < 16; ++r) alone[r] = run_n(1, r);
    int bad_rounds = 0;
    for (int n = 2; n <= 16; ++n) {
        const int bad = compare_rows("mul_mat", n, run_n(n, 0), alone, m);
        bad_rounds += bad != 0;
    }
    if (g_verbose) {
        printf("    mul_mat row 0 alone starts %.9g %.9g (which kernel ran shows here)\n", alone[0][0], alone[0][1]);
    }
    printf("  MUL_MAT     %-8s m=%lld k=%lld: %s (%d of 15 round sizes differ)\n", ggml_type_name(type),
           (long long) m, (long long) k, bad_rounds ? "DIFFERS" : "exact", bad_rounds);
    return bad_rounds;
}

// MUL_MAT_ID: experts W [k, m, E] x X [k, 1, n] picked by ids [used, n]
static int test_mul_mat_id(runner & R, ggml_type type, int64_t m, int64_t k, std::mt19937 & rng) {
    if (!wanted(std::string("mul_mat_id-") + ggml_type_name(type))) {
        return 0;
    }
    const int E = 4, used = 2;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w(m * k * E), x(16 * k);
    for (auto & v : w) v = nd(rng) * 0.05f;
    for (auto & v : x) v = nd(rng);
    const std::vector<uint8_t> wq = quantize(type, w, m * E, k);
    std::vector<int32_t> ids(16 * used);
    for (int t = 0; t < 16; ++t) {
        ids[t * used + 0] = t % E;
        ids[t * used + 1] = (t / E + t + 1) % E;
    }

    auto run_n = [&](int n, int first) {
        ggml_tensor * W = nullptr, * X = nullptr, * I = nullptr;
        return R.run([&](ggml_context * ctx) {
            W = ggml_new_tensor_3d(ctx, type, k, m, E);
            X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n);
            I = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, n);
            return ggml_mul_mat_id(ctx, W, X, I);
        }, [&]() {
            ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
            ggml_backend_tensor_set(X, x.data() + first * k, 0, n * k * sizeof(float));
            ggml_backend_tensor_set(I, ids.data() + first * used, 0, n * used * sizeof(int32_t));
        });
    };

    std::vector<std::vector<float>> alone(16);
    for (int r = 0; r < 16; ++r) alone[r] = run_n(1, r);
    int bad_rounds = 0;
    for (int n = 2; n <= 16; ++n) {
        bad_rounds += compare_rows("mul_mat_id", n, run_n(n, 0), alone, m * used) != 0;
    }
    printf("  MUL_MAT_ID  %-8s m=%lld k=%lld: %s (%d of 15 round sizes differ)\n", ggml_type_name(type),
           (long long) m, (long long) k, bad_rounds ? "DIFFERS" : "exact", bad_rounds);
    return bad_rounds;
}

// FLASH_ATTN_EXT: n query tokens at positions p0.. over a cache of KV positions, causal mask
// short_kv: a token alone sees a cache view 256 positions shorter than the round's (llama.cpp pads n_kv to 256, so a
// round that crosses a padding step sees one more step than its first token would alone)
static int test_flash_attn(runner & R, int64_t D, int64_t H, int64_t Hkv, int64_t KV, ggml_type kv_type, std::mt19937 & rng, bool short_kv = false) {
    if (!wanted(std::string("flash_attn-") + ggml_type_name(kv_type) + "-" + std::to_string(D) + "-" + std::to_string(KV))) {
        return 0;
    }
    const int64_t p0 = short_kv ? KV - 256 - 16 - 37 : KV - 16 - 37; // the round's first position; the rest is masked
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q(16 * H * D), kf(KV * Hkv * D), vf(KV * Hkv * D);
    for (auto & v : q) v = nd(rng);
    for (auto & v : kf) v = nd(rng);
    for (auto & v : vf) v = nd(rng);
    const std::vector<uint8_t> kq = quantize(kv_type, kf, KV * Hkv, D);
    const std::vector<uint8_t> vq = quantize(kv_type, vf, KV * Hkv, D);
    const float scale = 1.0f / std::sqrt((float) D);

    auto run_n = [&](int n, int first) {
        // q laid out [D, n, H] (token-major per head as llama.cpp's permuted q is [D, H, n] viewed; keep it simple)
        std::vector<float> qn(D * n * H);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < H; ++h)
                memcpy(&qn[(h * n + t) * D], &q[((first + t) * H + h) * D], D * sizeof(float));
        const int64_t n_pad = n;
        const int64_t kv = (short_kv && n == 1) ? KV - 256 : KV;
        std::vector<ggml_fp16_t> mask(kv * n_pad, ggml_fp32_to_fp16(-INFINITY));
        for (int t = 0; t < n; ++t)
            for (int64_t j = 0; j <= p0 + first + t; ++j)
                mask[t * kv + j] = ggml_fp32_to_fp16(0.0f);
        ggml_tensor * Q = nullptr, * K = nullptr, * V = nullptr, * M = nullptr;
        return R.run([&](ggml_context * ctx) {
            Q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n, H);
            K = ggml_new_tensor_3d(ctx, kv_type, D, KV, Hkv);
            V = ggml_new_tensor_3d(ctx, kv_type, D, KV, Hkv);
            M = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, n_pad);
            if (kv != KV) { // the first kv positions of each head, as llama.cpp's cache view
                K = ggml_view_3d(ctx, K, D, kv, Hkv, K->nb[1], K->nb[2], 0);
                V = ggml_view_3d(ctx, V, D, kv, Hkv, V->nb[1], V->nb[2], 0);
            }
            return ggml_flash_attn_ext(ctx, Q, K, V, M, scale, 0.0f, 0.0f); // [D, H, n]
        }, [&]() {
            ggml_backend_tensor_set(Q, qn.data(), 0, qn.size() * sizeof(float));
            ggml_backend_tensor_set(K->view_src ? K->view_src : K, kq.data(), 0, kq.size());
            ggml_backend_tensor_set(V->view_src ? V->view_src : V, vq.data(), 0, vq.size());
            ggml_backend_tensor_set(M, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        });
    };

    std::vector<std::vector<float>> alone(16);
    for (int r = 0; r < 16; ++r) alone[r] = run_n(1, r);
    int bad_rounds = 0;
    for (int n = 2; n <= 16; ++n) {
        bad_rounds += compare_rows("flash_attn", n, run_n(n, 0), alone, D * H) != 0;
    }
    printf("  FLASH_ATTN  %-8s D=%lld H=%lld/%lld KV=%lld%s: %s (%d of 15 round sizes differ)\n", ggml_type_name(kv_type),
           (long long) D, (long long) H, (long long) Hkv, (long long) KV, short_kv ? " (alone: 256 shorter)" : "", bad_rounds ? "DIFFERS" : "exact", bad_rounds);
    return bad_rounds;
}

int main(int argc, char ** argv) {
    const char * dev_name = nullptr;
    bool exact = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--exact") {
            exact = true;
        } else if (a == "-v") {
            g_verbose = true;
        } else if (a == "--only" && i + 1 < argc) {
            g_only = argv[++i];
        } else {
            dev_name = argv[i];
        }
    }
    if (exact) {
#ifdef _WIN32
        _putenv_s("GGML_VK_EXACT_ROUNDS", "1");
        _putenv_s("GGML_CUDA_EXACT_ROUNDS", "1");
#else
        setenv("GGML_VK_EXACT_ROUNDS", "1", 1);
        setenv("GGML_CUDA_EXACT_ROUNDS", "1", 1);
#endif
    }

    ggml_backend_load_all();
    ggml_backend_t backend = dev_name ? ggml_backend_init_by_name(dev_name, nullptr)
                                      : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        printf("test-round-rows: no %s device, skipped\n", dev_name ? dev_name : "GPU");
        return 0;
    }
    printf("test-round-rows on %s%s\n", ggml_backend_name(backend), exact ? " (exact rounds)" : "");

    runner R = { backend };
    std::mt19937 rng(1234);
    int bad = 0;
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                                GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS,
                                GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                                GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M };
    for (ggml_type t : types) {
        bad += test_mul_mat(R, t, 256, 2048, rng);
    }
    // Lamplight 0553: inputs wider than 4096 take 8-bit activations (MMVQ) on NVIDIA through Vulkan (6656: Muse Glimmer)
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                         GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                         GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M }) {
        bad += test_mul_mat(R, t, 128, 6656, rng);
    }
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_XXS }) {
        bad += test_mul_mat_id(R, t, 128, 1024, rng);
    }
    bad += test_flash_attn(R, 128, 8, 2, 512, GGML_TYPE_F16, rng);  // grouped-query (Qwen-style)
    bad += test_flash_attn(R, 128, 4, 4, 512, GGML_TYPE_F16, rng);  // one head per K/V head
    bad += test_flash_attn(R, 128, 8, 2, 512, GGML_TYPE_Q8_0, rng); // quantized cache
    bad += test_flash_attn(R, 128, 8, 2, 1280, GGML_TYPE_F16, rng, true); // a round one cache padding step longer
    bad += test_flash_attn(R, 128, 4, 4, 1280, GGML_TYPE_F16, rng, true);
    bad += test_flash_attn(R, 256, 24, 4, 2048, GGML_TYPE_F16, rng);  // Lamplight 0552: the 27B's full-attention layers
    bad += test_flash_attn(R, 256, 24, 4, 2048, GGML_TYPE_F16, rng, true); // Lamplight 0552: past 16 K/V tiles, one step longer
    bad += test_flash_attn(R, 128, 8, 2, 4096, GGML_TYPE_F16, rng, true);
    bad += test_flash_attn(R, 128, 32, 2, 2048, GGML_TYPE_F16, rng, true); // Lamplight 0553: Muse Glimmer's shape
    bad += test_flash_attn(R, 128, 32, 2, 2048, GGML_TYPE_Q8_0, rng, true);

    ggml_backend_free(backend);
    ggml_quantize_free();
    if (exact && bad) {
        printf("test-round-rows: FAILED (%d checks differ with exact rounds on)\n", bad);
        return 1;
    }
    printf("test-round-rows: %s\n", exact ? "OK, every row exact" : "done (counts only; pass --exact to require exactness)");
    return 0;
}
