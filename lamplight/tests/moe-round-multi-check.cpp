// Lamplight 0152 check: with LLAMA_MOE_CPU_ROUND_MULTI=1 the expert cache's processor part (an expert product marked
// for the card's rounding, op_params[0] = 1) works four input rows at a time. Its numbers must match the one-row path
// bit for bit, for Q2_K to Q6_K, any number of rows per expert (1 to 33, so the leftover rows take the old path), 1
// and 4 threads. Then a speed line per type: a 64-word read through 8 experts, old path against new.
// Builds against ggml only:   moe-round-multi-check
// Prints one line per check, PASS or FAIL, then ALL PASS or N FAILED.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
static void check(const char * name, bool ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    fails += !ok;
}

static void set_multi(bool on) {
#ifdef _WIN32
    _putenv_s("LLAMA_MOE_CPU_ROUND_MULTI", on ? "1" : "0");
#else
    setenv("LLAMA_MOE_CPU_ROUND_MULTI", on ? "1" : "0", 1);
#endif
}

// y[n_ff, n_used, n_tok] = mul_mat_id(w[n_embd, n_ff, n_exp], x[n_embd, n_used, n_tok], ids[n_used, n_tok]), marked
static std::vector<float> run(ggml_type t, const std::vector<uint8_t> & wq, const std::vector<float> & x, const std::vector<int32_t> & ids,
                              int n_embd, int n_ff, int n_exp, int n_used, int n_tok, int threads, int reps, double * ms) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, t, n_embd, n_ff, n_exp);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tok);
    ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, b, id);
    const int32_t one = 1;
    memcpy(y->op_params, &one, sizeof(one));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!be) { printf("FAIL no CPU backend found beside this program\n"); exit(1); }
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads) set_threads(be, threads);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));
    ggml_backend_tensor_set(id, ids.data(), 0, ids.size()*sizeof(int32_t));
    ggml_backend_graph_compute(be, gf); // warm
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(be, gf);
    const auto t1 = std::chrono::steady_clock::now();
    if (ms) *ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, out.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return out;
}

static std::vector<uint8_t> quant(ggml_type t, int n_embd, int rows, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f((size_t) n_embd*rows);
    for (auto & v : f) v = nd(rng) * (1.0f + 0.5f*(float)(rng() % 4));
    std::vector<uint8_t> q(ggml_row_size(t, n_embd)*rows);
    ggml_quantize_chunk(t, f.data(), q.data(), 0, rows, n_embd, nullptr);
    return q;
}

int main(int argc, char ** argv) {
    const bool speed = !(argc > 1 && strcmp(argv[1], "--no-speed") == 0);
    ggml_backend_load_all();
    const ggml_type types[] = { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K };
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (ggml_type t : types) {
        const int n_embd = 1024, n_ff = 96, n_exp = 4, n_used = 2;
        const auto wq = quant(t, n_embd, n_ff*n_exp, rng);
        for (int n_tok : { 1, 2, 3, 4, 5, 7, 8, 9, 16, 33 }) {
            std::vector<float> x((size_t) n_embd*n_used*n_tok);
            for (auto & v : x) v = nd(rng);
            std::vector<int32_t> ids((size_t) n_used*n_tok);
            for (int i = 0; i < n_tok; ++i) { ids[i*n_used] = 0; ids[i*n_used + 1] = 1 + (int)(rng() % (n_exp - 1)); }
            for (int th : { 1, 4 }) {
                set_multi(false);
                const auto a = run(t, wq, x, ids, n_embd, n_ff, n_exp, n_used, n_tok, th, 0, nullptr);
                set_multi(true);
                const auto b = run(t, wq, x, ids, n_embd, n_ff, n_exp, n_used, n_tok, th, 0, nullptr);
                char name[128];
                snprintf(name, sizeof(name), "%s %d words %d threads: same bits as the one-row path", ggml_type_name(t), n_tok, th);
                check(name, a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
            }
        }
    }
    set_multi(false);
    if (speed) {
        // a long read's slice: 64 words, 8 experts of 8 used, so every expert sees 64 rows
        const int n_embd = 2048, n_ff = 768, n_exp = 8, n_used = 8, n_tok = 64, th = 4;
        for (ggml_type t : types) {
            const auto wq = quant(t, n_embd, n_ff*n_exp, rng);
            std::vector<float> x((size_t) n_embd*n_used*n_tok);
            for (auto & v : x) v = nd(rng);
            std::vector<int32_t> ids((size_t) n_used*n_tok);
            for (int i = 0; i < n_tok; ++i) for (int e = 0; e < n_used; ++e) ids[i*n_used + e] = e;
            // the best of 5 tries of 10 runs each, the two paths taking turns, so a busy machine skews both alike
            double ma = 1e30, mb = 1e30;
            for (int k = 0; k < 5; ++k) {
                double m = 0;
                set_multi(false);
                run(t, wq, x, ids, n_embd, n_ff, n_exp, n_used, n_tok, th, 10, &m); if (m < ma) ma = m;
                set_multi(true);
                run(t, wq, x, ids, n_embd, n_ff, n_exp, n_used, n_tok, th, 10, &m); if (m < mb) mb = m;
            }
            set_multi(false);
            printf("SPEED %s 64 words x 8 experts, %d threads: one-row %.2f ms, four-row %.2f ms (%.2fx)\n", ggml_type_name(t), th, ma, mb, ma/mb);
        }
    }
    if (fails) printf("%d FAILED\n", fails); else printf("ALL PASS\n");
    return fails ? 1 : 0;
}
