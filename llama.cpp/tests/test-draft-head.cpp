// Lamplight 0225: the two-stage draft head (llm_graph_context::build_draft_head) against the full head, on the
// processor: the same ops (Q1_0 rough scores, top_k, get_rows, batched mul_mat, scale_bias, set_rows), random
// heads of a real vocabulary's size and hidden rows that point at a token (like a trained head's rows do).
// Checks: (1) every candidate's score equals the full head's score of that token, (2) non-candidates are -1e30,
// (3) the full head's best token is among the candidates for most rows.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    const int E = 512, V = 151936, T = 4, K = 256;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W((size_t) E * V), H((size_t) E * T);
    for (auto & x : W) x = nd(rng) * 0.05f;
    // each row: a token's head row scaled up plus noise, so it has a clear best token (as trained hidden states do)
    for (int t = 0; t < T; ++t) {
        const int tok = (int) (rng() % V);
        for (int e = 0; e < E; ++e) H[(size_t) t * E + e] = W[(size_t) tok * E + e] * 6.0f + nd(rng) * 0.3f;
    }
    ggml_init_params ip = { (size_t) 1 << 30, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, V);
    ggml_tensor * ws = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, E, V);
    ggml_tensor * h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, W.data(), w->data, 0, V, E, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q1_0, W.data(), ws->data, 0, V, E, nullptr);
    memcpy(h->data, H.data(), H.size() * sizeof(float));

    ggml_tensor * full  = ggml_mul_mat(ctx, w, h);
    ggml_tensor * rough = ggml_mul_mat(ctx, ws, h);
    ggml_tensor * cand  = ggml_top_k(ctx, rough, K);
    ggml_tensor * rows  = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w, ggml_reshape_1d(ctx, cand, (int64_t) K * T)), E, K, T);
    ggml_tensor * exact = ggml_mul_mat(ctx, rows, ggml_reshape_3d(ctx, h, E, 1, T));
    ggml_tensor * base  = ggml_scale_bias(ctx, rough, 0.0f, -1e30f);
    ggml_tensor * out   = ggml_set_rows(ctx, ggml_reshape_3d(ctx, base, 1, V, T), ggml_reshape_3d(ctx, exact, 1, K, T), cand);
    out = ggml_reshape_2d(ctx, out, V, T);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, full);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    int fails = 0, found = 0;
    for (int t = 0; t < T; ++t) {
        const float * f = (const float *) full->data + (size_t) t * V;
        const float * o = (const float *) out->data + (size_t) t * V;
        const int * c = (const int *) ((const char *) cand->data + t * cand->nb[1]);
        int best = 0, best_o = 0, n_cand = 0;
        for (int v = 0; v < V; ++v) {
            if (f[v] > f[best]) best = v;
            if (o[v] > o[best_o]) best_o = v;
            if (o[v] > -1e29f) n_cand++;
        }
        float max_d = 0.0f;
        for (int k = 0; k < K; ++k) {
            // a candidate's exact score: the head's rows (dequantized) times the float row; the full head rounds the
            // row to 8 bits first (Q8_0 x Q8_0), so they agree to that rounding, not bit for bit
            max_d = std::max(max_d, std::fabs(o[c[k]] - f[c[k]]));
        }
        if (max_d > 0.05f) fails++;
        printf("row %d: largest candidate score difference from the full head %.4f\n", t, max_d);
        if (n_cand != K) fails++;
        const bool in = best_o == best;
        found += in;
        printf("row %d: full best %d (%.3f), two-stage best %d, %d candidates %s\n", t, best, f[best], best_o, n_cand, in ? "same" : "DIFFERENT");
    }
    if (found < T) fails++;
    printf(fails ? "FAILED %d\n" : "all passed\n", fails);
    ggml_free(ctx);
    return fails;
}
