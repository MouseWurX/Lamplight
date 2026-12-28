// Lamplight 0624 check: how exact are products of float weights on a card? Weights in F32, F16 and BF16, inputs that need all of
// their 24 bits, dense and per expert, few and many columns, inputs in place and strided; the reference is worked out in double.
//   float-mul-f32-step <device name> <largest error allowed, relative; 0 = only print>
// The key is read once per process, so float-mul-f32.py runs this twice (GGML_FLOAT_MUL_F32=0 and 1).
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct c_case { ggml_type type; int64_t k, n, cols; int64_t n_as, used; bool strided; };

static double run(ggml_backend_t backend, const c_case & c) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    const bool experts = c.n_as > 0;
    const int64_t n_as = experts ? c.n_as : 1, used = experts ? c.used : 1;
    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), c.type, c.k, c.n, n_as);
    // dense: [k, cols]; experts: [k, used, cols]. Strided: every row is followed by an unused one.
    const int64_t gap = c.strided ? 2 : 1;
    ggml_tensor * x_all = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.k*gap, used, c.cols);
    ggml_tensor * x = experts ?
        ggml_view_3d(ctx.get(), x_all, c.k, used, c.cols, x_all->nb[1], x_all->nb[2], 0) :
        ggml_view_2d(ctx.get(), x_all, c.k, c.cols, x_all->nb[2], 0);
    ggml_tensor * ids = experts ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, c.cols) : nullptr;
    ggml_tensor * y = experts ? ggml_mul_mat_id(ctx.get(), w, x, ids) : ggml_mul_mat(ctx.get(), w, x);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    if (!ggml_backend_supports_op(backend, y)) {
        return -1.0;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return -2.0;
    }

    std::mt19937 rng(17);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> wf(c.k*c.n*n_as), xf(ggml_nelements(x_all));
    for (float & v : wf) { v = dist(rng); }
    for (float & v : xf) { v = dist(rng); }
    if (c.type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(w, wf.data(), 0, ggml_nbytes(w));
    } else {
        std::vector<uint8_t> q(ggml_nbytes(w));
        ggml_quantize_chunk(c.type, wf.data(), q.data(), 0, c.n*n_as, c.k, nullptr);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
        for (int64_t i = 0; i < (int64_t) wf.size(); i++) { // the weights as stored
            wf[i] = c.type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *) q.data())[i]) : ggml_bf16_to_fp32(((ggml_bf16_t *) q.data())[i]);
        }
    }
    ggml_backend_tensor_set(x_all, xf.data(), 0, ggml_nbytes(x_all));
    std::vector<int32_t> pick(used*c.cols);
    for (int64_t t = 0; t < c.cols; t++) {
        for (int64_t u = 0; u < used; u++) { pick[t*used + u] = experts ? int32_t((t*3 + u*5 + t/7) % n_as) : 0; }
    }
    if (ids) {
        ggml_backend_tensor_set(ids, pick.data(), 0, ggml_nbytes(ids));
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return -3.0;
    }
    std::vector<float> got(ggml_nelements(y));
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));

    double err = 0.0, all = 0.0;
    for (int64_t t = 0; t < c.cols; t++) {
        for (int64_t u = 0; u < used; u++) {
            const float * a = wf.data() + pick[t*used + u]*c.k*c.n;
            const float * b = xf.data() + (t*used + u)*c.k*gap;
            for (int64_t j = 0; j < c.n; j++) {
                double s = 0.0;
                for (int64_t i = 0; i < c.k; i++) { s += (double) a[j*c.k + i]*b[i]; }
                const double d = got[(t*used + u)*c.n + j] - s;
                err += d*d; all += s*s;
            }
        }
    }
    return std::sqrt(err/all);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <device name> <largest relative error, 0 = only print>\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(argv[1]);
    if (!dev) {
        fprintf(stderr, "no device %s\n", argv[1]);
        return 1;
    }
    const double bar = atof(argv[2]);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    int bad = 0, n = 0;
    double worst = 0.0;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        double worst_type = 0.0;
        for (int64_t k : { 256, 100 }) {
            for (int64_t cols : { 1, 3, 8, 16, 40, 200, 600 }) {
                for (int kind = 0; kind < 4; kind++) {
                    const bool experts = kind >= 2;
                    const c_case c = { type, k, 96, cols, experts ? 8 : 0, 2, kind % 2 == 1 };
                    const double e = run(backend.get(), c);
                    if (e == -1.0) {
                        printf("SKIP %s k %d cols %d kind %d: not supported\n", ggml_type_name(type), (int) k, (int) cols, kind);
                        continue;
                    }
                    n++;
                    worst_type = std::max(worst_type, e);
                    if (e < 0.0 || !std::isfinite(e) || (bar > 0.0 && e > bar)) {
                        printf("FAIL %s k %d cols %d %s%s: error %.2e\n", ggml_type_name(type), (int) k, (int) cols,
                            experts ? "experts" : "dense", c.strided ? ", strided inputs" : "", e);
                        bad++;
                    }
                }
            }
        }
        printf("%s weights: largest relative error %.2e\n", ggml_type_name(type), worst_type);
        worst = std::max(worst, worst_type);
    }
    printf("%s: %d products, %d over the bar, largest error %.2e\n", bad ? "FAIL" : "PASS", n, bad, worst);
    return bad ? 2 : 0;
}
