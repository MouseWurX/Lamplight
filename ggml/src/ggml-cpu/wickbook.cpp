// Lamplight 0304: WickBook v1 on the CPU (ggml.h, ggml_wickbook_mul_mat). The reference the other backends are
// checked against: every input column is turned once (x' = H128 (sign * x)), then each row's indices are decoded once
// into whole-number book entries and multiplied with every column.
#include "wickbook.h"
#include "vec.h"

#include <cstring>

static constexpr int64_t WB_TILE = GGML_WICKBOOK_TILE;

size_t ggml_compute_forward_wickbook_work_size(const ggml_tensor * dst, int n_tasks) {
    if (ggml_get_op_params_i32(dst, 0) == 1) {
        return 0;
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

void ggml_compute_forward_wickbook(const ggml_compute_params * params, ggml_tensor * dst) {
    const int mode = ggml_get_op_params_i32(dst, 0);  // 0 turn + product, 1 the turn alone, 2 the product of a turned input
    if (mode == 1) {
        const ggml_tensor * x = dst->src[1];
        const int8_t * sg = (const int8_t *) dst->src[5]->data;
        const int64_t K = dst->src[5]->ne[0];
        for (int64_t t = params->ith; t < ggml_nrows(x); t += params->nth) {
            const float * xs = (const float *) ((const char *) x->data + t*x->nb[1]);
            float * xo = (float *) dst->data + t*K;
            for (int64_t k = 0; k < K; k++) {
                xo[k] = sg[k] < 0 ? -xs[k] : xs[k];
            }
            ggml_wickbook_fwht(xo, K);
        }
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
        if (mode == 2) {
            memcpy(xo, xs, K*sizeof(float));
            continue;
        }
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
