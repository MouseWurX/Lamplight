// Lamplight 0304: WickBook v1 on the CPU (ggml.h, ggml_wickbook_mul_mat). The reference the other backends are
// checked against: every input column is turned once (x' = H128 (sign * x)), then each row's indices are decoded once
// into whole-number book entries and multiplied with every column.
#include "wickbook.h"
#include "vec.h"

#include <cstring>

static constexpr int64_t WB_TILE = GGML_WICKBOOK_TILE;

size_t ggml_compute_forward_wickbook_work_size(const ggml_tensor * dst, int n_tasks) {
    if (dst->src[6] != nullptr) {
        // Lamplight 0309: experts. Every pick's turned column, one decoded row a thread, and the picks sorted by expert
        const int64_t K = dst->src[1]->ne[0], E = dst->op_params[1];
        const int64_t P = ggml_nelements(dst->src[6]);
        return sizeof(float) * (P*K + (size_t) n_tasks * (K + 16)) + sizeof(int32_t) * (P + 3*E + 4) + 128;
    }
    const int64_t K = dst->src[5]->ne[0];
    const int64_t T = ggml_nrows(dst->src[1]);
    // the turned columns, then one decoded row a thread (each padded to a cache line)
    return sizeof(float) * (T*K + (size_t) n_tasks * (K + 16)) + 64;
}

// row n of the rotated weight as whole numbers (book entries), without the scales
static void wb_decode_row(const uint8_t * idx, const int8_t * book, const int32_t * meta, int64_t K, int64_t n, float * out) {
    const int32_t * m = meta + 4*(n / WB_TILE);
    const int dim = m[0] & 0xff, bits = (m[0] >> 8) & 0xff;
    const int8_t  * E   = book + m[1];
    const uint8_t * row = idx + (int64_t) (uint32_t) m[2] + (n % WB_TILE) * ((K / dim) * bits / 8);
    const uint32_t mask = (1u << bits) - 1;
    const int64_t nj = K / dim;
    // every 8 indices fill exactly `bits` bytes, so each group of 8 starts on a byte
    for (int64_t g = 0; g < nj / 8; g++) {
        const uint8_t * q = row + g*bits;
        uint8_t buf[16] = {0};
        memcpy(buf, q, bits);
        uint64_t lo, hi;
        memcpy(&lo, buf, 8);
        memcpy(&hi, buf + 8, 8);
        for (int i = 0; i < 8; i++) {
            const int p = i*bits;
            uint64_t v = p < 64 ? lo >> p : 0;
            if (p > 0 && p < 64) {
                v |= hi << (64 - p);
            } else if (p >= 64) {
                v = hi >> (p - 64);
            }
            const uint32_t e = (uint32_t) v & mask;
            float * o = out + (g*8 + i)*dim;
            for (int d = 0; d < dim; d++) {
                o[d] = (float) E[e*dim + d];
            }
        }
    }
}

// Lamplight 0309: WickBook experts (ggml_wickbook_mul_mat_id). Each pick's column is turned with its expert's signs,
// the picks are sorted by expert, and each expert's rows are decoded once and multiplied with that expert's picks.
static void wickbook_id(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * idx  = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * book = dst->src[2];
    const ggml_tensor * meta = dst->src[3];
    const ggml_tensor * rs   = dst->src[4];
    const ggml_tensor * sign = dst->src[5];
    const ggml_tensor * ids  = dst->src[6];

    const int ith = params->ith, nth = params->nth;
    const int64_t K = x->ne[0], N = dst->op_params[0], E = dst->op_params[1];
    const int64_t n_used = ids->ne[0], T = ids->ne[1], P = n_used * T;
    const int64_t n_tiles = (N + WB_TILE - 1) / WB_TILE;
    const int64_t nb = (N + 15) / 16;

    float * xr  = (float *) params->wdata;
    float * row = xr + P*K + (size_t) ith * (K + 16);
    int32_t * order = (int32_t *) (xr + P*K + (size_t) nth * (K + 16));  // P picks, by expert
    int32_t * start = order + P;                                          // E + 1: each expert's first pick in order
    int32_t * act   = start + E + 1;                                      // the experts with picks
    int32_t * n_act = act + E;                                            // how many

    const int8_t * sg = (const int8_t *) sign->data;
    auto expert_of = [&](int64_t p) {
        const int32_t e = *(const int32_t *) ((const char *) ids->data + (p % n_used)*ids->nb[0] + (p / n_used)*ids->nb[1]);
        GGML_ASSERT(e >= 0 && e < E);
        return e;
    };
    for (int64_t p = ith; p < P; p += nth) {
        const int64_t u = p % n_used, t = p / n_used;
        const int32_t e = expert_of(p);
        const float * xs = (const float *) ((const char *) x->data + (x->ne[1] == 1 ? 0 : u)*x->nb[1] + t*x->nb[2]);
        float * xo = xr + p*K;
        const int8_t * se = sg + e*K;
        for (int64_t k = 0; k < K; k++) {
            xo[k] = se[k] < 0 ? -xs[k] : xs[k];
        }
        ggml_wickbook_fwht(xo, K);
    }
    if (ith == 0) {
        for (int64_t e = 0; e <= E; e++) {
            start[e] = 0;
        }
        for (int64_t p = 0; p < P; p++) {
            start[expert_of(p) + 1]++;
        }
        for (int64_t e = 0; e < E; e++) {
            start[e + 1] += start[e];
        }
        for (int64_t e = 0; e < E; e++) {
            act[e] = start[e];  // the next free place, for the fill below
        }
        for (int64_t p = 0; p < P; p++) {
            order[act[expert_of(p)]++] = (int32_t) p;
        }
        int32_t na = 0;
        for (int64_t e = 0; e < E; e++) {
            if (start[e + 1] > start[e]) {
                act[na++] = (int32_t) e;
            }
        }
        *n_act = na;
    }
    ggml_barrier(params->threadpool);

    const int32_t na = *n_act;
    const uint8_t     * ib = (const uint8_t *) idx->data;
    const int8_t      * bk = (const int8_t *) book->data;
    const int32_t     * mt = (const int32_t *) meta->data;
    const ggml_fp16_t * rv = (const ggml_fp16_t *) rs->data;
    const int64_t n_units = (int64_t) na * nb;
    for (int64_t w = ith; w < n_units; w += nth) {
        const int64_t a = w / nb, b = w % nb;
        const int32_t e = act[a];
        const int32_t * me = mt + 4*n_tiles*e;
        for (int64_t n = b*16; n < N && n < b*16 + 16; n++) {
            wb_decode_row(ib, bk, me, K, n, row);
            float c;
            memcpy(&c, &me[4*(n / WB_TILE) + 3], sizeof(c));
            const float s = c * GGML_CPU_FP16_TO_FP32(rv[e*N + n]);
            for (int32_t i = start[e]; i < start[e + 1]; i++) {
                const int64_t p = order[i];
                float sum = 0.0f;
                ggml_vec_dot_f32((int) K, &sum, 0, row, 0, xr + p*K, 0, 1);
                *(float *) ((char *) dst->data + (p % n_used)*dst->nb[1] + (p / n_used)*dst->nb[2] + n*sizeof(float)) = sum * s;
            }
        }
    }
}

void ggml_compute_forward_wickbook(const ggml_compute_params * params, ggml_tensor * dst) {
    if (dst->src[6] != nullptr) {
        wickbook_id(params, dst);
        return;
    }
    const ggml_tensor * idx  = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * book = dst->src[2];
    const ggml_tensor * meta = dst->src[3];
    const ggml_tensor * rs   = dst->src[4];
    const ggml_tensor * sign = dst->src[5];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int ith = params->ith, nth = params->nth;
    const int64_t K = sign->ne[0], N = rs->ne[0];
    const int64_t T = ggml_nrows(x);

    float * xr  = (float *) params->wdata;
    float * row = xr + T*K + (size_t) ith * (K + 16);

    // the turned columns
    const int8_t * sg = (const int8_t *) sign->data;
    for (int64_t t = ith; t < T; t += nth) {
        const float * xs = (const float *) ((const char *) x->data + t*x->nb[1]);
        float * xo = xr + t*K;
        for (int64_t k = 0; k < K; k++) {
            xo[k] = sg[k] < 0 ? -xs[k] : xs[k];
        }
        ggml_wickbook_fwht(xo, K);
    }
    ggml_barrier(params->threadpool);

    // the rows, in blocks of 16 handed out in turn
    const uint8_t     * ib = (const uint8_t *) idx->data;
    const int8_t      * bk = (const int8_t *) book->data;
    const int32_t     * mt = (const int32_t *) meta->data;
    const ggml_fp16_t * rv = (const ggml_fp16_t *) rs->data;
    float * y = (float *) dst->data;
    const int64_t nb = (N + 15) / 16;
    for (int64_t b = ith; b < nb; b += nth) {
        for (int64_t n = b*16; n < N && n < b*16 + 16; n++) {
            wb_decode_row(ib, bk, mt, K, n, row);
            float c;
            memcpy(&c, &mt[4*(n / WB_TILE) + 3], sizeof(c));
            const float s = c * GGML_CPU_FP16_TO_FP32(rv[n]);
            for (int64_t t = 0; t < T; t++) {
                float sum = 0.0f;
                ggml_vec_dot_f32((int) K, &sum, 0, row, 0, xr + t*K, 0, 1);
                y[t*N + n] = sum * s;
            }
        }
    }
}
