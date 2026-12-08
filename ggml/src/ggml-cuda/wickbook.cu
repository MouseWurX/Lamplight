// Lamplight 0304: a WickBook-coded linear on CUDA (ggml.h, ggml_wickbook_mul_mat; the Models project's FORMAT.md v1).
// The input is turned once (x' = H128 (sign * x) / sqrt(128), wb_rotate). Then:
//  - up to 8 tokens (one word at a time, short drafts): wb_mv2, a decode GEMV (see there): 8 warps on 16-64 rows of one
//    tile, lanes on input slots with x' in registers, the book in shared memory, entries made floats without I2F.
//    LAMPLIGHT_WICKBOOK_CUDA_MV=v1 runs the first version (wb_mv); LAMPLIGHT_WICKBOOK_CUDA_MV_ROWS=2|4|8 sets rows a warp.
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
static constexpr int WB_ROWS = 64;   // rows a wb_mv block (8 warps, 8 rows each)
static constexpr int WB_TT   = 4;    // the most tokens a wb_mv block takes (2-8 tokens: blocks of 4)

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

// The first GEMV (LAMPLIGHT_WICKBOOK_CUDA_MV=v1). A block (8 warps) takes WB_ROWS rows of one tile and TT tokens: the tile's book goes to shared memory once,
// and x' goes there CH values (a token) at a time, laid out so that a warp's 32 lanes, each on its own group of 8
// indices, read consecutive words for the same index (no bank conflicts). Each warp keeps WB_ROWS / 8 rows' sums in
// registers through all of K, so x' is read from memory once a block, not once a row.
template <int TT, int CH>
static __global__ void __launch_bounds__(256) wb_mv(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book,
        const int32_t * __restrict__ meta, const half * __restrict__ rs, const float * __restrict__ xr, float * __restrict__ dst,
        int K, int N, int T) {
    constexpr int RW = WB_ROWS / 8;  // rows a warp
    __shared__ uint32_t bk[4096];
    __shared__ float xs[TT * CH];
    const int row0 = blockIdx.x * WB_ROWS;
    const int t0 = blockIdx.y * TT;
    const wb_tile tl = wb_read_tile(meta, row0 / WB_TILE);
    const int nwords = ((1 << tl.bits) * tl.dim) >> 2;
    const uint32_t * bw = (const uint32_t *) (book + tl.boff);  // books start on multiples of 256 bytes
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        bk[i] = bw[i];
    }
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int gw = 8 * tl.dim;                                   // inputs a group
    const int64_t rowbytes = (int64_t) (K / tl.dim) * tl.bits / 8;
    const int nt = min(TT, T - t0);

    float acc[RW][TT];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kc = 0; kc < K; kc += CH) {
        const int ch = min(CH, K - kc);   // a multiple of 128
        const int gch = ch / gw;          // groups this round
        __syncthreads();
        // x'[t][kc + g*gw + i*dim + d] -> xs[((t*8 + i)*gch + g)*dim + d]
        for (int e = threadIdx.x; e < TT * ch; e += blockDim.x) {
            const int t = e / ch, k = e % ch;
            const int g = k / gw, w = k % gw, i = w / tl.dim, d = w % tl.dim;
            xs[((t * 8 + i) * gch + g) * tl.dim + d] = t < nt ? xr[(int64_t) (t0 + t) * K + kc + k] : 0.0f;
        }
        __syncthreads();
        const int64_t gbase = kc / gw;  // the round's first group in a row
#pragma unroll
        for (int rr = 0; rr < RW; ++rr) {
            const int r = row0 + warp * RW + rr;
            if (r >= N) {
                break;
            }
            const int64_t rowstart = (int64_t) tl.ioff + (int64_t) (r % WB_TILE) * rowbytes;
            for (int g = lane; g < gch; g += WARP_SIZE) {
                uint32_t q0, q1, q2;
                wb_group(idx, rowstart + (gbase + g) * tl.bits, tl.bits, q0, q1, q2);
                if (tl.dim == 4) {
                    const float4 * x4 = (const float4 *) xs;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int ew = (int) bk[wb_index(q0, q1, q2, i, tl.bits)];
                        const float e0 = (float) (int8_t) (ew), e1 = (float) (int8_t) (ew >> 8);
                        const float e2 = (float) (int8_t) (ew >> 16), e3 = (float) (int8_t) (ew >> 24);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            const float4 xv = x4[(t * 8 + i) * gch + g];
                            acc[rr][t] += e0 * xv.x + e1 * xv.y + e2 * xv.z + e3 * xv.w;
                        }
                    }
                } else {
                    const float2 * x2 = (const float2 *) xs;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t e = wb_index(q0, q1, q2, i, tl.bits);
                        const int ew = (int) (bk[e >> 1] >> ((e & 1) * 16));
                        const float e0 = (float) (int8_t) (ew), e1 = (float) (int8_t) (ew >> 8);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            const float2 xv = x2[(t * 8 + i) * gch + g];
                            acc[rr][t] += e0 * xv.x + e1 * xv.y;
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int rr = 0; rr < RW; ++rr) {
        const int r = row0 + warp * RW + rr;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_reduce_sum(acc[rr][t]);
            if (lane == 0 && r < N && t < nt) {
                dst[(int64_t) (t0 + t) * N + r] = s * tl.scale * __half2float(rs[r]);
            }
        }
    }
}

// up to 48 bits of a row's index stream from bit pos; reads only the 32-bit words the field touches, so never past the
// last byte (a row starts on 4 bytes: a row is K / dim * bits / 8 bytes, a multiple of 4 * bits)
static __device__ __forceinline__ uint64_t wb_field(const uint32_t * __restrict__ rp, int64_t pos, int nb) {
    const int64_t w = pos >> 5;
    const int sh = (int) (pos & 31);
    const int nw = (sh + nb + 31) >> 5;
    const uint32_t a = rp[w];
    const uint32_t b = nw > 1 ? rp[w + 1] : 0u;
    const uint32_t c = nw > 2 ? rp[w + 2] : 0u;
    const uint64_t v = ((uint64_t) __funnelshift_r(b, c, sh) << 32) | __funnelshift_r(a, b, sh);
    return v & ((1ull << nb) - 1ull);
}

// an entry byte as a float without I2F (a quarter-rate op): the book is kept with each byte xor 0x80, the byte goes into the
// low bits of 2^23 (0x4B000000) and 2^23 + 128 comes off; exact
static __device__ __forceinline__ float wb_f(uint32_t ewx, uint32_t sel) {
    return __int_as_float(__byte_perm(ewx, 0x4B000000u, sel)) - 8388736.0f;
}

// The GEMV, version 2 (the default; LAMPLIGHT_WICKBOOK_CUDA_MV=v1 runs wb_mv above). A block (8 warps) takes 8 * RW rows
// of one tile and TT tokens; a warp takes RW rows. Lanes sit on input slots, not on groups: lane l takes inputs
// kb + 4l .. kb + 4l + 3 (one entry of 4, or two of 2) for every row, so its x' (a float4 a token) is read once, coalesced,
// and held in registers across the warp's rows; its index bits come from the same one or two words of each row. U slots
// of 128 inputs a round, so U * RW index reads are in flight a lane. Sums: a lane's own, then across the warp.
template <int DIM, int TT, int RW, int U>
static __device__ __forceinline__ void wb_mv2_body(const uint32_t * __restrict__ bk, const uint32_t * __restrict__ rp0, int64_t rowwords,
        int bits, const float * __restrict__ xr, int K, int nt, int nr, int lane, float (&acc)[RW][TT]) {
    constexpr int PER = 4 / DIM;  // entries a lane a slot
    const int nb = PER * bits;
    const uint32_t mask = (1u << bits) - 1u;
    for (int kb = 0; kb < K; kb += 128 * U) {
        uint32_t f[U][RW];
        float4 xv[U][TT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kpos = kb + u * 128 + 4 * lane;
            const bool ok = kb + u * 128 < K;
            const int64_t pos = (int64_t) (kpos / DIM) * bits;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                f[u][r] = ok && r < nr ? (uint32_t) wb_field(rp0 + r * rowwords, pos, nb) : 0u;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                xv[u][t] = ok && t < nt ? *(const float4 *) (xr + (int64_t) t * K + kpos) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                float e0, e1, e2, e3;
                if (DIM == 4) {
                    const uint32_t ew = bk[f[u][r]];
                    e0 = wb_f(ew, 0x7440); e1 = wb_f(ew, 0x7441); e2 = wb_f(ew, 0x7442); e3 = wb_f(ew, 0x7443);
                } else {
                    const uint32_t ia = f[u][r] & mask, ib = f[u][r] >> bits;
                    const uint32_t wa = bk[ia >> 1], wbb = bk[ib >> 1];
                    const uint32_t sa = 0x7440 | ((ia & 1) * 2), sb = 0x7440 | ((ib & 1) * 2);
                    e0 = wb_f(wa, sa); e1 = wb_f(wa, sa + 1); e2 = wb_f(wbb, sb); e3 = wb_f(wbb, sb + 1);
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x = xv[u][t];
                    acc[r][t] += e0 * x.x + e1 * x.y + e2 * x.z + e3 * x.w;
                }
            }
        }
    }
}

template <int TT, int RW, int U>
static __global__ void __launch_bounds__(256) wb_mv2(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book,
        const int32_t * __restrict__ meta, const half * __restrict__ rs, const float * __restrict__ xr, float * __restrict__ dst,
        int K, int N, int T) {
    static_assert(WB_TILE % (8 * RW) == 0, "a block's rows lie in one tile");
    __shared__ uint32_t bk[4096];
    const int row0 = blockIdx.x * (8 * RW);
    const int t0 = blockIdx.y * TT;
    const wb_tile tl = wb_read_tile(meta, row0 / WB_TILE);
    const int nwords = ((1 << tl.bits) * tl.dim) >> 2;
    const uint32_t * bw = (const uint32_t *) (book + tl.boff);  // books start on multiples of 256 bytes
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        bk[i] = bw[i] ^ 0x80808080u;
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int rbeg = row0 + warp * RW;
    const int nr = min(RW, N - rbeg);
    if (nr <= 0) {
        return;
    }
    const int nt = min(TT, T - t0);
    const int64_t rowwords = (int64_t) (K / tl.dim) * tl.bits / 32;
    const uint32_t * rp0 = (const uint32_t *) (idx + tl.ioff) + (int64_t) (rbeg % WB_TILE) * rowwords;
    const float * x0 = xr + (int64_t) t0 * K;

    float acc[RW][TT];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    if (tl.dim == 4) {
        wb_mv2_body<4, TT, RW, U>(bk, rp0, rowwords, tl.bits, x0, K, nt, nr, lane, acc);
    } else {
        wb_mv2_body<2, TT, RW, U>(bk, rp0, rowwords, tl.bits, x0, K, nt, nr, lane, acc);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_reduce_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) {
                dst[(int64_t) (t0 + t) * N + rbeg + r] = s * tl.scale * __half2float(rs[rbeg + r]);
            }
        }
    }
}

// rows [n0, n0 + nc) as whole-number f16 (row-major, K a row) or q8_0 with d = 1: a thread a run of 8 inputs of a row
// (2 entries of 4 or 4 of 2), so neighbouring threads write neighbouring 16 bytes (f16) or 8 bytes (q8_0)
template <bool Q8>
static __global__ void wb_decode(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book, const int32_t * __restrict__ meta,
                                 void * __restrict__ out, int K, int n0, int nc) {
    const int per = K / 8;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) nc * per) {
        return;
    }
    const int r = (int) (i / per);
    const int k0 = (int) (i % per) * 8;
    const int n = n0 + r;
    const wb_tile tl = wb_read_tile(meta, n / WB_TILE);
    const int64_t rowwords = (int64_t) (K / tl.dim) * tl.bits / 32;
    const uint32_t * rp = (const uint32_t *) (idx + tl.ioff) + (int64_t) (n % WB_TILE) * rowwords;
    const int8_t * E = book + tl.boff;
    const uint32_t mask = (1u << tl.bits) - 1u;
    uint32_t u[2];  // the 8 values, little-endian bytes
    if (tl.dim == 4) {
        const uint64_t f = wb_field(rp, (int64_t) (k0 / 4) * tl.bits, 2 * tl.bits);
        u[0] = *(const uint32_t *) (E + 4 * (uint32_t) (f & mask));
        u[1] = *(const uint32_t *) (E + 4 * (uint32_t) ((f >> tl.bits) & mask));
    } else {
        const uint64_t f = wb_field(rp, (int64_t) (k0 / 2) * tl.bits, 4 * tl.bits);
        uint32_t h[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            h[m] = *(const uint16_t *) (E + 2 * (uint32_t) ((f >> (m * tl.bits)) & mask));
        }
        u[0] = h[0] | (h[1] << 16);
        u[1] = h[2] | (h[3] << 16);
    }
    if (Q8) {
        block_q8_0 * q = (block_q8_0 *) out + ((int64_t) r * K + k0) / QK8_0;
        const int off = k0 % QK8_0;
        if (off == 0) {
            q->d = __float2half(1.0f);
        }
        uint16_t * o = (uint16_t *) (q->qs + off);  // 2-byte aligned (a block is 34 bytes)
        o[0] = (uint16_t) u[0]; o[1] = (uint16_t) (u[0] >> 16);
        o[2] = (uint16_t) u[1]; o[3] = (uint16_t) (u[1] >> 16);
    } else {
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t s = u[m / 2] >> (16 * (m % 2));
            const half2 hv = __halves2half2(__int2half_rn((int8_t) s), __int2half_rn((int8_t) (s >> 8)));
            w[m] = *(const uint32_t *) &hv;
        }
        *(uint4 *) ((half *) out + (int64_t) r * K + k0) = make_uint4(w[0], w[1], w[2], w[3]);  // K % 128 == 0: 16-byte aligned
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

// LAMPLIGHT_WICKBOOK_CUDA_MV=v1: the first GEMV (wb_mv), for comparison
static bool wb_mv_v1() {
    static const bool v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MV");
        return e != nullptr && strcmp(e, "v1") == 0;
    }();
    return v;
}

// rows a warp in wb_mv2: the most of 8, 4, 2 that still gives 2 blocks a multiprocessor (tall, narrow weights get more,
// smaller blocks); LAMPLIGHT_WICKBOOK_CUDA_MV_ROWS (2, 4 or 8) sets it
static int wb_mv_rows(int N, int nsm) {
    static const int forced = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MV_ROWS");
        const int n = e ? atoi(e) : 0;
        return n == 2 || n == 4 || n == 8 ? n : 0;
    }();
    if (forced) {
        return forced;
    }
    for (int rw = 8; rw > 2; rw /= 2) {
        if ((N + 8 * rw - 1) / (8 * rw) >= 2 * nsm) {
            return rw;
        }
    }
    return 2;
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
            if (wb_mv_v1()) {
                const int nb = (int) ((tc + WB_TT - 1) / WB_TT);
                if (tc == 1) {
                    wb_mv<1, 2048><<<dim3((N + WB_ROWS - 1) / WB_ROWS, 1), 256, 0, st>>>(q, bk, mt, rv, XR.ptr, yt, K, N, 1);
                } else {
                    wb_mv<WB_TT, 1024><<<dim3((N + WB_ROWS - 1) / WB_ROWS, nb), 256, 0, st>>>(q, bk, mt, rv, XR.ptr, yt, K, N, (int) tc);
                }
            } else {
                const int rw = wb_mv_rows(N, ggml_cuda_info().devices[ctx.device].nsm);
                const int tt = tc == 1 ? 1 : tc == 2 ? 2 : tc <= 4 ? 4 : 8;
                const dim3 grid((N + 8 * rw - 1) / (8 * rw), (unsigned) ((tc + tt - 1) / tt));
#define WB_MV2(TT_, RW_, U_) wb_mv2<TT_, RW_, U_><<<grid, 256, 0, st>>>(q, bk, mt, rv, XR.ptr, yt, K, N, (int) tc)
#define WB_MV2_RW(TT_, U_) if (rw == 8) { WB_MV2(TT_, 8, U_); } else if (rw == 4) { WB_MV2(TT_, 4, U_); } else { WB_MV2(TT_, 2, U_); }
                switch (tt) {
                    case 1:  WB_MV2_RW(1, 2); break;
                    case 2:  WB_MV2_RW(2, 2); break;
                    case 4:  WB_MV2_RW(4, 1); break;
                    default: WB_MV2_RW(8, 1); break;
                }
#undef WB_MV2_RW
#undef WB_MV2
            }
            continue;
        }
        for (int n0 = 0; n0 < N; n0 += rows_chunk) {
            const int nc = std::min(rows_chunk, N - n0);
            const int threads = 256;
            const unsigned grid = (unsigned) (((int64_t) nc * (K / 8) + threads - 1) / threads);
            if (q8) {
                wb_decode<true><<<grid, threads, 0, st>>>(q, bk, mt, Q.ptr, K, n0, nc);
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
                wb_decode<false><<<grid, threads, 0, st>>>(q, bk, mt, W.ptr, K, n0, nc);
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
