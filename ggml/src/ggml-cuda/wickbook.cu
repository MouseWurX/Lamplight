// Lamplight 0304: a WickBook-coded linear on CUDA (ggml.h, ggml_wickbook_mul_mat; the Models project's FORMAT.md v1).
// The input is turned once (x' = H128 (sign * x) / sqrt(128), wb_rotate). Then:
//  - up to 8 tokens (one word at a time, short drafts): wb_mv, a decode GEMV. A block takes 32 rows of one 128-row tile,
//    with the tile's book in shared memory; each warp takes a row at a time and its lanes take groups of 8 indices
//    (`bits` bytes each, byte-aligned).
//  - longer batches (prompts): the rows are decoded in chunks to whole-number f16 (exact: the entries are -127..127) and
//    multiplied by x' in f16 with cuBLAS (f32 sums), or (LAMPLIGHT_WICKBOOK_CUDA_MM=q8) to q8_0 with d = 1 (exact) and
//    multiplied with MMQ, which rounds x' to q8_1 as for every quantized MUL_MAT; then each row is scaled.
// LAMPLIGHT_WICKBOOK_CUDA_MM_MIN (default 9): the fewest tokens for the second path.
#include "wickbook.cuh"
#include "mmq.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

static constexpr int WB_TILE = GGML_WICKBOOK_TILE;
static constexpr int WB_ROWS = 32;   // rows a wb_mv block
static constexpr int WB_TT   = 8;    // the most tokens a wb_mv block takes

struct wb_tile {
    int dim, bits, boff, ioff;
    float scale;
};

static __device__ __forceinline__ wb_tile wb_read_tile(const int32_t * meta, int tile) {
    const int32_t * m = meta + 4 * tile;
    wb_tile t;
    t.dim   = m[0] & 0xff;
    t.bits  = (m[0] >> 8) & 0xff;
    t.boff  = m[1];
    t.ioff  = m[2];
    t.scale = __int_as_float(m[3]);
    return t;
}

// a group of 8 indices: `bits` (<= 12) bytes from byte a of idx, as a 96-bit little-endian value; reads only the
// aligned 32-bit words the group touches (base is the tensor's start, 4-byte aligned in a CUDA buffer)
static __device__ __forceinline__ void wb_group(const uint8_t * base, int64_t a, int bits, uint32_t & q0, uint32_t & q1, uint32_t & q2) {
    const uint32_t * w = (const uint32_t *) (base + (a & ~(int64_t) 3));
    const int s = (int) (a & 3) * 8;
    const int nw = ((int) (a & 3) + bits + 3) >> 2;
    const uint32_t w0 = w[0];
    const uint32_t w1 = nw > 1 ? w[1] : 0u;
    const uint32_t w2 = nw > 2 ? w[2] : 0u;
    const uint32_t w3 = nw > 3 ? w[3] : 0u;
    q0 = s ? __funnelshift_r(w0, w1, s) : w0;
    q1 = s ? __funnelshift_r(w1, w2, s) : w1;
    q2 = s ? __funnelshift_r(w2, w3, s) : w2;
}

static __device__ __forceinline__ uint32_t wb_index(uint32_t q0, uint32_t q1, uint32_t q2, int i, int bits) {
    const int pos = i * bits, wi = pos >> 5, sh = pos & 31;
    const uint32_t lo = wi == 0 ? q0 : wi == 1 ? q1 : q2;
    const uint32_t hi = wi == 0 ? q1 : q2;
    return __funnelshift_r(lo, hi, sh) & ((1u << bits) - 1u);
}

// x'[t][k] = H128 (sign * x[first + t]) / sqrt(128), one block of 128 inputs a block of 128 threads
static __global__ void wb_rotate(const float * __restrict__ x, int64_t x_stride, const int8_t * __restrict__ sign,
                                 float * __restrict__ out, half * __restrict__ out_h, int K, int64_t first) {
    __shared__ float v[WB_TILE];
    const int i = threadIdx.x;
    const int k = blockIdx.x * WB_TILE + i;
    const int64_t t = blockIdx.y;
    const float xv = x[(first + t) * x_stride + k];
    v[i] = sign[k] < 0 ? -xv : xv;
#pragma unroll
    for (int h = 1; h < WB_TILE; h *= 2) {
        __syncthreads();
        const int j = i ^ h;
        const float a = v[i], b = v[j];
        __syncthreads();
        v[i] = (i & h) ? b - a : a + b;
    }
    __syncthreads();
    const float r = v[i] * 0.08838834764831845f;
    if (out) {
        out[t * K + k] = r;
    }
    if (out_h) {
        out_h[t * K + k] = __float2half(r);
    }
}

template <int TT>
static __global__ void wb_mv(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book, const int32_t * __restrict__ meta,
                             const half * __restrict__ rs, const float * __restrict__ xr, float * __restrict__ dst,
                             int K, int N, int T) {
    __shared__ uint32_t bk[4096];
    const int row0 = blockIdx.x * WB_ROWS;
    const int t0 = blockIdx.y * TT;
    const wb_tile tl = wb_read_tile(meta, row0 / WB_TILE);
    const int nwords = ((1 << tl.bits) * tl.dim) >> 2;
    const uint32_t * bw = (const uint32_t *) (book + tl.boff);  // books start on multiples of 256 bytes
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        bk[i] = bw[i];
    }
    __syncthreads();

    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int nwarps = blockDim.x / WARP_SIZE;
    const int ngroups = K / (8 * tl.dim);
    const int64_t rowbytes = (int64_t) (K / tl.dim) * tl.bits / 8;
    const int nt = min(TT, T - t0);

    for (int r = row0 + warp; r < min(row0 + WB_ROWS, N); r += nwarps) {
        const int64_t rowstart = (int64_t) tl.ioff + (int64_t) (r % WB_TILE) * rowbytes;
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc[t] = 0.0f;
        }
        for (int g = lane; g < ngroups; g += WARP_SIZE) {
            uint32_t q0, q1, q2;
            wb_group(idx, rowstart + (int64_t) g * tl.bits, tl.bits, q0, q1, q2);
            const int xb = g * 8 * tl.dim;
            if (tl.dim == 4) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t e = wb_index(q0, q1, q2, i, tl.bits);
                    const int ew = (int) bk[e];
                    const float e0 = (float) (int8_t) (ew), e1 = (float) (int8_t) (ew >> 8);
                    const float e2 = (float) (int8_t) (ew >> 16), e3 = (float) (int8_t) (ew >> 24);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < nt) {
                            const float4 xv = *(const float4 *) (xr + (int64_t) (t0 + t) * K + xb + i * 4);
                            acc[t] += e0 * xv.x + e1 * xv.y + e2 * xv.z + e3 * xv.w;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t e = wb_index(q0, q1, q2, i, tl.bits);
                    const int ew = (int) (bk[e >> 1] >> ((e & 1) * 16));
                    const float e0 = (float) (int8_t) (ew), e1 = (float) (int8_t) (ew >> 8);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < nt) {
                            const float2 xv = *(const float2 *) (xr + (int64_t) (t0 + t) * K + xb + i * 2);
                            acc[t] += e0 * xv.x + e1 * xv.y;
                        }
                    }
                }
            }
        }
        const float scale = tl.scale * __half2float(rs[r]);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_reduce_sum(acc[t]);
            if (lane == 0 && t < nt) {
                dst[(int64_t) (t0 + t) * N + r] = s * scale;
            }
        }
    }
}

// rows [n0, n0 + nc) as whole-number f16 (row-major, K a row) or q8_0 with d = 1
template <bool Q8>
static __global__ void wb_decode(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book, const int32_t * __restrict__ meta,
                                 void * __restrict__ out, int K, int n0) {
    const int r = blockIdx.y;                       // row within the chunk
    const int n = n0 + r;
    const wb_tile tl = wb_read_tile(meta, n / WB_TILE);
    const int ngroups = K / (8 * tl.dim);
    const int64_t rowstart = (int64_t) tl.ioff + (int64_t) (n % WB_TILE) * ((int64_t) (K / tl.dim) * tl.bits / 8);
    const int8_t * E = book + tl.boff;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < ngroups; g += gridDim.x * blockDim.x) {
        uint32_t q0, q1, q2;
        wb_group(idx, rowstart + (int64_t) g * tl.bits, tl.bits, q0, q1, q2);
        const int k0 = g * 8 * tl.dim;  // 32 (dim 4) or 16 (dim 2) values
        int8_t v[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t e = wb_index(q0, q1, q2, i, tl.bits);
            if (tl.dim == 4) {
                const int ew = *(const int *) (E + 4 * e);
                v[4*i + 0] = (int8_t) ew; v[4*i + 1] = (int8_t) (ew >> 8);
                v[4*i + 2] = (int8_t) (ew >> 16); v[4*i + 3] = (int8_t) (ew >> 24);
            } else {
                v[2*i + 0] = E[2 * e]; v[2*i + 1] = E[2 * e + 1];
            }
        }
        const int nv = 8 * tl.dim;
        if (Q8) {
            block_q8_0 * q = (block_q8_0 *) out + ((int64_t) r * K + k0) / QK8_0;
            const int off = k0 % QK8_0;
            if (off == 0) {
                q->d = __float2half(1.0f);
            }
            for (int j = 0; j < nv; ++j) {
                q->qs[off + j] = v[j];
            }
        } else {
            half * o = (half *) out + (int64_t) r * K + k0;
            for (int j = 0; j < nv; ++j) {
                o[j] = __int2half_rn(v[j]);
            }
        }
    }
}

// dst[t][n] *= book scale * row scale
static __global__ void wb_scale_rows(float * __restrict__ dst, const int32_t * __restrict__ meta, const half * __restrict__ rs,
                                     int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }
    const int64_t t = blockIdx.y;
    dst[t * N + n] *= __int_as_float(meta[4 * (n / WB_TILE) + 3]) * __half2float(rs[n]);
}

bool ggml_cuda_wickbook_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[1];
    const int64_t K = op->src[5]->ne[0], N = op->src[4]->ne[0];
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           K % WB_TILE == 0 && K <= INT_MAX / 2 && N <= INT_MAX / 2;
}

static int wb_mm_min() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MM_MIN");
        const int n = e ? atoi(e) : 9;
        return n >= 1 ? n : 9;
    }();
    return v;
}

static bool wb_mm_q8() {
    static const bool v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MM");
        return e != nullptr && strcmp(e, "q8") == 0;
    }();
    return v;
}

void ggml_cuda_op_wickbook(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * idx  = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * book = dst->src[2];
    const ggml_tensor * meta = dst->src[3];
    const ggml_tensor * rs   = dst->src[4];
    const ggml_tensor * sign = dst->src[5];
    cudaStream_t st = ctx.stream();

    const int K = (int) sign->ne[0], N = (int) rs->ne[0];
    const int64_t T = ggml_nrows(x);
    const uint8_t * q  = (const uint8_t *) idx->data;
    const int8_t  * bk = (const int8_t *) book->data;
    const int32_t * mt = (const int32_t *) meta->data;
    const half    * rv = (const half *) rs->data;
    float * y = (float *) dst->data;
    GGML_ASSERT(((uintptr_t) q & 3) == 0 && ((uintptr_t) bk & 3) == 0);

    const bool mm = T >= wb_mm_min();
    const bool q8 = mm && wb_mm_q8();
    const int64_t Tc = std::min<int64_t>(T, mm ? 1024 : 65528);  // grid y limits

    ggml_cuda_pool_alloc<float> XR(ctx.pool());
    ggml_cuda_pool_alloc<half> XH(ctx.pool()), W(ctx.pool());
    ggml_cuda_pool_alloc<char> Q(ctx.pool());
    int rows_chunk = 0;
    const size_t q8_row = (size_t) (K / QK8_0) * sizeof(block_q8_0);
    const size_t q8_pad = ggml_row_size(GGML_TYPE_Q8_0, MATRIX_ROW_PADDING);  // MMQ may read this far past the last row
    if (!mm || q8) {
        XR.alloc((size_t) Tc * K);
    }
    if (mm && !q8) {
        XH.alloc((size_t) Tc * K);
        rows_chunk = (int) std::min<int64_t>({(int64_t) N, 65408, std::max<int64_t>(128, ((64ll << 20) / (2ll * K)) / 128 * 128)});
        W.alloc((size_t) rows_chunk * K);
    }
    if (q8) {
        rows_chunk = (int) std::min<int64_t>({(int64_t) N, 65408, std::max<int64_t>(128, (int64_t) ((128ull << 20) / q8_row) / 128 * 128)});
        Q.alloc((size_t) rows_chunk * q8_row + q8_pad);
        CUDA_CHECK(cudaMemsetAsync(Q.ptr + (size_t) rows_chunk * q8_row, 0, q8_pad, st));
    }

    for (int64_t first = 0; first < T; first += Tc) {
        const int64_t tc = std::min(Tc, T - first);
        float * yt = y + first * N;
        wb_rotate<<<dim3(K / WB_TILE, (unsigned) tc), WB_TILE, 0, st>>>((const float *) x->data, K, (const int8_t *) sign->data,
                (mm && !q8) ? nullptr : XR.ptr, (mm && !q8) ? XH.ptr : nullptr, K, first);
        if (!mm) {
            const int nb = (int) ((tc + WB_TT - 1) / WB_TT);
            if (tc == 1) {
                wb_mv<1><<<dim3((N + WB_ROWS - 1) / WB_ROWS, 1), 256, 0, st>>>(q, bk, mt, rv, XR.ptr, yt, K, N, 1);
            } else {
                wb_mv<WB_TT><<<dim3((N + WB_ROWS - 1) / WB_ROWS, nb), 256, 0, st>>>(q, bk, mt, rv, XR.ptr, yt, K, N, (int) tc);
            }
            continue;
        }
        for (int n0 = 0; n0 < N; n0 += rows_chunk) {
            const int nc = std::min(rows_chunk, N - n0);
            const int threads = 64;
            const int ngroups_max = K / 16;  // dim 2
            const dim3 grid((ngroups_max + threads - 1) / threads, nc);
            if (q8) {
                wb_decode<true><<<grid, threads, 0, st>>>(q, bk, mt, Q.ptr, K, n0);
                ggml_tensor qw = {}, xf = {}, yb = {};
                qw.type = GGML_TYPE_Q8_0;
                qw.buffer = idx->buffer;
                qw.ne[0] = K; qw.ne[1] = nc; qw.ne[2] = qw.ne[3] = 1;
                qw.nb[0] = sizeof(block_q8_0); qw.nb[1] = q8_row; qw.nb[2] = qw.nb[3] = q8_row * nc;
                qw.data = Q.ptr;
                xf.type = GGML_TYPE_F32;
                xf.buffer = idx->buffer;
                xf.ne[0] = K; xf.ne[1] = tc; xf.ne[2] = xf.ne[3] = 1;
                xf.nb[0] = sizeof(float); xf.nb[1] = (size_t) K * sizeof(float); xf.nb[2] = xf.nb[3] = xf.nb[1] * tc;
                xf.data = XR.ptr;
                yb.type = GGML_TYPE_F32;
                yb.op = GGML_OP_MUL_MAT;
                yb.buffer = idx->buffer;
                yb.ne[0] = nc; yb.ne[1] = tc; yb.ne[2] = yb.ne[3] = 1;
                yb.nb[0] = sizeof(float); yb.nb[1] = (size_t) N * sizeof(float); yb.nb[2] = yb.nb[3] = yb.nb[1] * tc;
                yb.data = yt + n0;
                yb.src[0] = &qw;
                yb.src[1] = &xf;
                ggml_cuda_mul_mat_q(ctx, &qw, &xf, nullptr, &yb);
            } else {
                wb_decode<false><<<grid, threads, 0, st>>>(q, bk, mt, W.ptr, K, n0);
                const float alpha = 1.0f, beta = 0.0f;
                cublasHandle_t h = ctx.cublas_handle();
                CUBLAS_CHECK(cublasSetStream(h, st));
                // y[t][n0 + r] = sum_k W[r][k] x'[t][k]: column-major C (nc x tc, ld N) = W^T (K x nc)^T X (K x tc)
                CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, nc, (int) tc, K, &alpha, W.ptr, CUDA_R_16F, K,
                                          XH.ptr, CUDA_R_16F, K, &beta, yt + n0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
            }
        }
        wb_scale_rows<<<dim3((N + 255) / 256, (unsigned) tc), 256, 0, st>>>(yt, mt, rv, N);
    }
}
