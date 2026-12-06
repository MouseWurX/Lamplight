// Lamplight 0218 test: IQ2 quantizing with the neighbour cache (llama.cpp #31910) gives the same bytes, faster.
// Quantizes seeded weight rows (normal and heavy-tailed, with an importance matrix, and without one where the type allows) to IQ2_XXS, IQ2_XS
// and IQ2_S (IQ2_M uses the IQ2_S rows), and prints one hash per case and the time taken. Build it against two
// checkouts (with and without 0218) and compare: the hashes must match. lamplight/tests/iq2-quantize-cache.sh does that.
//   iq2-quantize-cache [rows] [cols]   (default 512 x 4096)
#include "ggml.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char ** argv) {
    const int64_t rows = argc > 1 ? atoll(argv[1]) : 512;
    const int64_t cols = argc > 2 ? atoll(argv[2]) : 4096;
    const ggml_type types[] = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S };
    double total_ms = 0;
    for (int dist = 0; dist < 2; ++dist) {
        std::mt19937 rng(1234 + dist);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        std::student_t_distribution<float> td(3.0f);
        std::vector<float> x(rows*cols);
        for (auto & v : x) v = dist == 0 ? nd(rng) : 0.01f*td(rng);
        std::vector<float> imat(cols);
        std::uniform_real_distribution<float> ud(0.01f, 4.0f);
        for (auto & v : imat) v = ud(rng)*ud(rng);
        for (int use_imat = 0; use_imat < 2; ++use_imat) {
            for (ggml_type t : types) {
                if (!use_imat && ggml_quantize_requires_imatrix(t)) continue; // IQ2_XXS and IQ2_XS need one
                ggml_quantize_init(t);
                std::vector<uint8_t> out(ggml_row_size(t, cols)*rows);
                const auto t0 = std::chrono::steady_clock::now();
                ggml_quantize_chunk(t, x.data(), out.data(), 0, rows, cols, use_imat ? imat.data() : nullptr);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                total_ms += ms;
                printf("%-8s %-7s %-6s hash %016llx  %8.1f ms\n", ggml_type_name(t), dist ? "t3" : "normal",
                       use_imat ? "imat" : "plain", (unsigned long long) fnv1a(out.data(), out.size()), ms);
            }
        }
    }
    printf("total %.1f ms\n", total_ms);
    ggml_quantize_free();
    return 0;
}
