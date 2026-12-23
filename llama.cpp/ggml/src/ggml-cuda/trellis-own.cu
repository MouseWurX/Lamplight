// Lamplight 0139 (NariQ trellis, nariq/FORMAT.md): GGML_OP_TRELLIS without libtrellis, for every CUDA card.
// libtrellis needs sm_80+ (and is built for those archs only); RTX 20 / GTX 16 / GTX 10 cards and shapes libtrellis
// refuses run here instead. The same steps as the Vulkan backend (vulkan-shaders/trellis_*.comp):
//   input side: gather pin, times pre, the side's butterflies per run in shared memory, then the Paley cross (kind 2)
//   product: a decode GEMV for short batches; for long ones the coded values (whole numbers -126..126) decoded exactly
//            into q8_0 blocks (scale 1), the per-16 scale onto the input, and llama.cpp's own int8 product (MMQ, which
//            rounds the input to q8_1 as it does for every quantized weight); where MMQ is not used, f16 and cuBLAS
//   output side: the Paley cross^T, the butterflies, times post, then the gather pout
// y = gather_pout(post * T_rows^T(W^ T_cols(pre * gather_pin(x))))
#include "trellis.cuh"
#include "mmq.cuh"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// the side shape: a side of n entries in `shards` slices of len, a slice m runs of run; output slices may fuse parts
struct trl_side {
    int kind;
    int n, len, run, m, shards, nparts;
    int parts[GGML_TRELLIS_MAX_PARTS];
    uint32_t res[3];  // quadratic residues mod m - 1
};

bool trl_pow2(int v) {
    return v > 0 && (v & (v - 1)) == 0;
}

bool trl_make_side(int n, int kind, int block, int shards, const int32_t * parts, int nparts, trl_side & s) {
    s = {};
    s.kind = kind;
    s.n = n;
    s.len = n;
    s.run = n;
    s.m = 1;
    s.shards = 1;
    if (kind == 1) {
        s.len = block;
        s.run = block;
        s.shards = n / block;
    } else if (kind == 2) {
        s.len = n / shards;
        s.m = ggml_trellis_hadfull_m(s.len);
        if (s.m == 0) {
            return false;
        }
        s.run = s.len / s.m;
        s.shards = shards;
        s.nparts = nparts;
        for (int i = 0; i < nparts; ++i) {
            s.parts[i] = parts[i];
        }
        const uint32_t q = s.m - 1;
        for (uint32_t i = 1; i < q; ++i) {
            const uint32_t r = (i * i) % q;
            s.res[r >> 5] |= 1u << (r & 31);
        }
    }
    return true;
}

__device__ __forceinline__ int trl_stored(const trl_side & s, int l, int r) {
    if (s.nparts == 0) {
        return r * s.len + l;
    }
    int start = 0;
    for (int i = 0; i < s.nparts; ++i) {
        const int shard = s.parts[i] / s.shards;
        if (l < shard || i + 1 == s.nparts) {
            return start + r * shard + l;
        }
        l -= shard;
        start += s.parts[i];
    }
    return start;
}

// the input rows of x: token c at x + (c % ne1) nb1 + (c / ne1 % ne2) nb2 + (c / (ne1 ne2)) nb3 (floats)
struct trl_x {
    const float * x;
    int64_t nb1, nb2, nb3;
    int64_t ne1, ne2;
    __device__ __forceinline__ const float * row(int64_t c) const {
        return x + (c % ne1) * nb1 + (c / ne1 % ne2) * nb2 + (c / (ne1 * ne2)) * nb3;
    }
};

// in: scratch[t][i] = x[first + t][pin ? pin[i] : i] * pre[i]
__global__ void trl_in(const trl_x x, int64_t first, const float * pre, const int32_t * pin, float * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (i < n) {
        dst[t * n + i] = x.row(first + t)[pin ? pin[i] : i] * pre[i];
    }
}

// out: dst[first + t][i] = z[t][j] * post[j], j = pout ? pout[i] : i
__global__ void trl_out(const float * z, const float * post, const int32_t * pout, float * dst, int64_t first, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (i < n) {
        const int j = pout ? pout[i] : i;
        dst[(first + t) * n + i] = z[t * n + j] * post[j];
    }
}

// the butterflies of one run in shared memory, one block per (slice * m + run, token); from_x reads x (gather, pre)
// instead of src; post multiplies after; final writes dst row first + t instead of out row t
__global__ void trl_runs(const trl_side s, const trl_x x, int64_t first, bool from_x, const float * v, const int32_t * g,
                         const float * src, float * out, bool post, bool final, float scale) {
    extern __shared__ float sh[];
    const int L = s.run;
    const int slice = blockIdx.x / s.m;
    const int base = (blockIdx.x % s.m) * L;
    const int64_t t = blockIdx.y;
    const float * xr = from_x ? x.row(first + t) : nullptr;
    for (int e = threadIdx.x; e < L; e += blockDim.x) {
        const int idx = trl_stored(s, base + e, slice);
        sh[e] = from_x ? xr[g ? g[idx] : idx] * v[idx] : src[t * s.n + idx];
    }
    __syncthreads();
    for (int h = 1; h < L; h *= 2) {
        for (int j = threadIdx.x; j < L / 2; j += blockDim.x) {
            const int i = (j / h) * (2 * h) + j % h;
            const float a = sh[i], b = sh[i + h];
            sh[i] = a + b;
            sh[i + h] = a - b;
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < L; e += blockDim.x) {
        const int idx = trl_stored(s, base + e, slice);
        float r = sh[e] * scale;
        if (post) {
            r *= v[idx];
        }
        out[(final ? first + t : t) * s.n + idx] = r;
    }
}

// H_m (H^T for inverse) across the m runs of each slice; one thread per (entry, slice, token)
__global__ void trl_cross(const trl_side s, bool inverse, const float * src, float * dst, float scale) {
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    const int slice = blockIdx.y;
    const int64_t t = blockIdx.z;
    if (l >= s.len) {
        return;
    }
    const int a = l / s.run, j = l % s.run;
    const int q = s.m - 1;
    float sum = 0.0f;
    for (int b = 0; b < s.m; ++b) {
        const int r = inverse ? b : a, c = inverse ? a : b;
        const int d = (c + q - r) % q;
        const bool plus = r == c || r == 0 || (c != 0 && ((s.res[d >> 5] >> (d & 31)) & 1));
        const float xv = src[t * s.n + trl_stored(s, b * s.run + j, slice)];
        sum += plus ? xv : -xv;
    }
    dst[t * s.n + trl_stored(s, l, slice)] = sum * scale;
}

// the four 6-bit fields summed by one dp4a where the card has it
__device__ __forceinline__ float trl_value(uint32_t state) {
    const uint32_t h = state * 0x83DCD12Du;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP)
    return (float) __dp4a((int) ((h >> 2) & 0x3f3f3f3fu), 0x01010101, -126);
#else
    return (float) ((int) ((((h >> 2) & 0x3f3f3f3fu) * 0x01010101u) >> 24) - 126);
#endif
}

// the 16-bit window at bit o of hi:lo: the top half of (hi:lo << o), one funnel shift
__device__ __forceinline__ uint32_t trl_state(uint32_t hi, uint32_t lo, uint32_t o) {
#if !defined(GGML_USE_HIP)
    return __funnelshift_l(lo, hi, o) >> 16;
#else
    return (o <= 16u ? (hi >> (16u - o)) : ((hi << (o - 16u)) | (lo >> (48u - o)))) & 0xFFFFu;
#endif
}

// lane a (0..31) of a tile: ring positions 8 a .. 8 a + 7, i.e. rows a / 4 + 8 (j / 4), columns 2 (a % 4) + j % 2 + 8 (j / 2 % 2)
template <int BITS>
__device__ __forceinline__ void trl_decode8(const uint32_t * __restrict__ tile, int lane, float (&v)[8]) {
    constexpr uint32_t NW = 8 * BITS, TOTAL = 256 * BITS;
    const uint32_t start = ((8u * lane + 1u) * BITS + TOTAL - 16u) % TOTAL;
    const uint32_t w = start >> 5, o = start & 31u;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = tile[(w + i) % NW];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t oj = o + j * BITS;
        const uint32_t wi = oj >> 5;
        v[j] = trl_value(trl_state(q[wi], q[wi + 1], oj & 31u));
    }
}

// y[t][16 J + r] = sum_k W^[16 J + r][k] a[t][k] for NT tokens; one block of 128 threads per tile row J
template <int BITS, int NT>
__global__ void __launch_bounds__(128) trl_mv(const uint32_t * __restrict__ q, const half * __restrict__ s16,
                                              const float * __restrict__ a, float * __restrict__ y, int K, int N, int T) {
    const int J = blockIdx.x;
    const int t0 = blockIdx.y * NT;
    const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
    const int c = 2 * (lane & 3);
    const int kt = K / 16;
    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = acc1[t] = 0.0f;
    }
    for (int i = g; i < kt; i += 4) {
        float v[8];
        trl_decode8<BITS>(q + ((int64_t) J * kt + i) * (8 * BITS), lane, v);
        const float s = __half2float(s16[i]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < T) {
                const float * xb = a + (int64_t) (t0 + t) * K + 16 * i + c;
                const float x0 = xb[0], x1 = xb[1], x8 = xb[8], x9 = xb[9];
                acc0[t] += s * (v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9);
                acc1[t] += s * (v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9);
            }
        }
    }
    // the 4 lanes of a row within a warp, then the 4 warps through shared memory
    __shared__ float red[NT][4][32];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0[t], s1 = acc1[t];
        s0 += __shfl_xor_sync(0xffffffff, s0, 1);
        s0 += __shfl_xor_sync(0xffffffff, s0, 2);
        s1 += __shfl_xor_sync(0xffffffff, s1, 1);
        s1 += __shfl_xor_sync(0xffffffff, s1, 2);
        if ((lane & 3) == 0) {
            red[t][g][lane >> 2] = s0;
            red[t][g][(lane >> 2) + 8] = s1;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NT * 16; e += 128) {
        const int t = e / 16, row = e % 16;
        if (t0 + t < T) {
            y[(int64_t) (t0 + t) * N + 16 * J + row] = red[t][0][row] + red[t][1][row] + red[t][2][row] + red[t][3][row];
        }
    }
}

// trl_mv with 8 warps a block and each tile's words read by the warp in one coalesced load (lane l holds word l), the
// 4 words a lane needs then come by shuffle instead of 4 scattered loads; two tiles in flight per warp
// (widths 5 and 6 have 40 and 48 words a tile: lane l holds words l and l + 32)
template <int BITS>
__device__ __forceinline__ void trl_decode8_shfl(uint32_t word, uint32_t word_hi, int lane, float (&v)[8]) {
    constexpr uint32_t NW = 8 * BITS, TOTAL = 256 * BITS;
    const uint32_t start = ((8u * lane + 1u) * BITS + TOTAL - 16u) % TOTAL;
    const uint32_t w = start >> 5, o = start & 31u;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t src = w + i;
        src = src >= NW ? src - NW : src;
        const uint32_t lo = __shfl_sync(0xffffffffu, word, (int) (src & 31u));
        if constexpr (NW > 32) {
            const uint32_t hi = __shfl_sync(0xffffffffu, word_hi, (int) (src & 31u));
            q[i] = src >= 32u ? hi : lo;
        } else {
            q[i] = lo;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t oj = o + j * BITS;
        const uint32_t wi = oj >> 5;
        v[j] = trl_value(trl_state(q[wi], q[wi + 1], oj & 31u));
    }
}

template <int BITS, int NT>
__global__ void __launch_bounds__(256) trl_mv2(const uint32_t * __restrict__ q, const half * __restrict__ s16,
                                               const float * __restrict__ a, float * __restrict__ y, int K, int N, int T) {
    constexpr int NW = 8 * BITS, G = 8;
    const int J = blockIdx.x;
    const int t0 = blockIdx.y * NT;
    const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
    const int c = 2 * (lane & 3);
    const int kt = K / 16;
    const uint32_t * qrow = q + (int64_t) J * kt * NW;
    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = acc1[t] = 0.0f;
    }
    auto load = [&](int i, uint32_t & lo, uint32_t & hi) {
        const uint32_t * t = qrow + (int64_t) i * NW;
        lo = lane < NW ? t[lane] : 0u;
        hi = NW > 32 && lane + 32 < NW ? t[lane + 32] : 0u;
    };
    auto tile = [&](int i, uint32_t word, uint32_t word_hi) {
        float v[8];
        trl_decode8_shfl<BITS>(word, word_hi, lane, v);
        const float s = __half2float(s16[i]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < T) {
                const float * xb = a + (int64_t) (t0 + t) * K + 16 * i + c;
                const float x0 = xb[0], x1 = xb[1], x8 = xb[8], x9 = xb[9];
                acc0[t] += s * (v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9);
                acc1[t] += s * (v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9);
            }
        }
    };
    int i = g;
    for (; i + G < kt; i += 2 * G) {
        uint32_t a0, b0, a1, b1;
        load(i, a0, b0);
        load(i + G, a1, b1);
        tile(i, a0, b0);
        tile(i + G, a1, b1);
    }
    if (i < kt) {
        uint32_t a0, b0;
        load(i, a0, b0);
        tile(i, a0, b0);
    }
    __shared__ float red[NT][G][16];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0[t], s1 = acc1[t];
        s0 += __shfl_xor_sync(0xffffffff, s0, 1);
        s0 += __shfl_xor_sync(0xffffffff, s0, 2);
        s1 += __shfl_xor_sync(0xffffffff, s1, 1);
        s1 += __shfl_xor_sync(0xffffffff, s1, 2);
        if ((lane & 3) == 0) {
            red[t][g][lane >> 2] = s0;
            red[t][g][(lane >> 2) + 8] = s1;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NT * 16; e += 256) {
        const int t = e / 16, row = e % 16;
        if (t0 + t < T) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < G; ++k) {
                sum += red[t][k][row];
            }
            y[(int64_t) (t0 + t) * N + 16 * J + row] = sum;
        }
    }
}

// W^ rows [16 J0, 16 (J0 + gridDim.y)) unscaled to f16 (rows x K): 8 tiles per block of 256 through shared memory, as
// trl_dequant_q8, so each row's 128 values are written as one run
template <int BITS>
__global__ void __launch_bounds__(256) trl_dequant(const uint32_t * __restrict__ q, half * __restrict__ w, int K, int J0) {
    __shared__ half tile_v[16][128];
    const int kt = K / 16;
    const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
    const int i0 = blockIdx.x * 8;
    const int J = blockIdx.y;
    const int nt = min(8, kt - i0);
    if (g < nt) {
        float v[8];
        trl_decode8<BITS>(q + ((int64_t) (J0 + J) * kt + i0 + g) * (8 * BITS), lane, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = lane / 4 + 8 * (j / 4);
            const int c = 16 * g + 2 * (lane % 4) + j % 2 + 8 * (j / 2 % 2);
            tile_v[r][c] = __float2half(v[j]);
        }
    }
    __syncthreads();
    const int ncols = 16 * nt;
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int r = e / ncols, c = e % ncols;
        w[((int64_t) 16 * J + r) * K + 16 * i0 + c] = tile_v[r][c];
    }
}

// W^ rows [16 J0, 16 (J0 + gridDim.y)) unscaled into q8_0 blocks (d = 1; the values are whole numbers in -126..126).
// A block of 8 warps takes 8 tiles of one tile row (16 rows x 128 inputs): each warp decodes a tile into shared memory,
// then the block writes each row's 4 q8_0 blocks (136 bytes) as one contiguous run (writing straight from the decode
// scatters single bytes over 16 rows, which ran at ~1/8 of the memory speed on the first card run)
template <int BITS>
__global__ void __launch_bounds__(256) trl_dequant_q8(const uint32_t * __restrict__ q, block_q8_0 * __restrict__ w, int K, int J0) {
    __shared__ int8_t tile_v[16][128];
    const int kt = K / 16, kb = K / 32;
    const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
    const int i0 = blockIdx.x * 8;
    const int J = blockIdx.y;
    const int nt = min(8, kt - i0);  // even: K is a multiple of 32
    if (g < nt) {
        float v[8];
        trl_decode8<BITS>(q + ((int64_t) (J0 + J) * kt + i0 + g) * (8 * BITS), lane, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = lane / 4 + 8 * (j / 4);
            const int c = 16 * g + 2 * (lane % 4) + j % 2 + 8 * (j / 2 % 2);
            tile_v[r][c] = (int8_t) (int) v[j];
        }
    }
    __syncthreads();
    // a row's run is nt / 2 blocks of 34 bytes, 4-byte aligned (rows are kb * 34 bytes with kb even, runs start at
    // multiples of 136): written as 32-bit words, each packed from 4 bytes (d = f16 1.0 = 0x3C00, little-endian)
    const int nwords = (nt / 2) * (int) sizeof(block_q8_0) / 4;
    for (int e = threadIdx.x; e < 16 * nwords; e += 256) {
        const int r = e / nwords, wd = e - r * nwords;
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int off = 4 * wd + b;
            const int blk = off / 34, bo = off - 34 * blk;
            const uint32_t byte = bo == 0 ? 0x00u : bo == 1 ? 0x3Cu : (uint32_t) (uint8_t) tile_v[r][32 * blk + bo - 2];
            word |= byte << (8 * b);
        }
        ((uint32_t *) (w + ((int64_t) 16 * J + r) * kb + i0 / 2))[wd] = word;
    }
}

// ---- the fused long-batch product (sm_80+): decode inside an int8 tensor-core GEMM ----------------------------------
// y[t][n] = sum_k W^[n][k] (a[t][k] s16[k / 16]). The input is scaled and rounded to int8 in blocks of 32 (one float
// scale each, as MMQ's q8_1); the coded weights are decoded straight into shared memory as int8 (exact: whole numbers
// -126..126) and multiplied with mma.sync m16n8k32 s8, so no decoded copy of the weight ever goes to memory.
// A block: 128 rows (8 tile rows) x TRL_FN tokens, 8 warps as 4 (rows) x 2 (tokens), each warp 32 rows x TRL_FN / 2
// tokens; K walks in chunks of 128 (8 tiles a tile row). Split-K over gridDim.z adds into y (zeroed first).

constexpr int TRL_FM = 128, TRL_FN = 128, TRL_FK = 128;
constexpr int TRL_FS = TRL_FK + 16;  // shared row stride in bytes: 144 keeps the fragment loads free of bank conflicts

// xq[t][k] = round(a[t][k] s16[k / 16] / d), d = max |.| / 127 per 32 entries; one warp per 32 entries
__global__ void trl_quant_q8(const float * __restrict__ a, const half * __restrict__ s16, int8_t * __restrict__ xq,
                             float * __restrict__ xd, int K, int nb) {
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // this warp's block of 32
    const int64_t t = blockIdx.y;
    if (kb >= nb) {
        return;
    }
    const int k = 32 * kb + lane;
    const float v = a[t * K + k] * __half2float(s16[k / 16]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    const float d = m / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    xq[t * K + k] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) {
        xd[t * nb + kb] = d;
    }
}

#if !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TRL_FUSED_ARCH 1
#endif

template <int BITS>
__global__ void __launch_bounds__(256) trl_fused_mm(const uint32_t * __restrict__ q, const int8_t * __restrict__ xq,
                                                    const float * __restrict__ xd, float * __restrict__ y,
                                                    int K, int N, int T, int chunks_per_split) {
#ifdef TRL_FUSED_ARCH
    __shared__ __align__(16) int8_t Ws[TRL_FM * TRL_FS];
    __shared__ __align__(16) int8_t Xs[TRL_FN * TRL_FS];
    __shared__ float Xd[TRL_FN][TRL_FK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp & 3, wn = warp >> 2;     // warp tile: rows 32 wm .., tokens (TRL_FN / 2) wn ..
    const int gid = lane >> 2, tig = lane & 3;
    const int kt = K / 16, nb = K / 32;
    const int row0 = blockIdx.x * TRL_FM;
    const int tok0 = blockIdx.y * TRL_FN;
    const int nchunks = (K + TRL_FK - 1) / TRL_FK;
    const int c0 = blockIdx.z * chunks_per_split, c1 = min(nchunks, c0 + chunks_per_split);
    constexpr int NT8 = TRL_FN / 2 / 8;          // n8 tiles a warp
    float acc[2][NT8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    for (int ch = c0; ch < c1; ++ch) {
        const int k0 = ch * TRL_FK;
        // decode: 8 tile rows x 8 tiles, one tile a warp at a time (lane: 8 values)
        for (int tt = warp; tt < 64; tt += 8) {
            const int J = row0 / 16 + tt / 8, i = k0 / 16 + tt % 8;
            float v[8];
            const bool ok = 16 * J < N && i < kt;
            if (ok) {
                trl_decode8<BITS>(q + ((int64_t) J * kt + i) * (8 * BITS), lane, v);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 16 * (tt / 8) + lane / 4 + 8 * (j / 4);
                const int c = 16 * (tt % 8) + 2 * (lane % 4) + j % 2 + 8 * (j / 2 % 2);
                Ws[r * TRL_FS + c] = ok ? (int8_t) (int) v[j] : (int8_t) 0;
            }
        }
        // the input: TRL_FN tokens x 128 bytes, 16 bytes a thread a step; and its scales
        for (int e = threadIdx.x; e < TRL_FN * (TRL_FK / 16); e += 256) {
            const int tk = e / (TRL_FK / 16), part = e % (TRL_FK / 16);
            const int t = tok0 + tk, k = k0 + 16 * part;
            int4 v = make_int4(0, 0, 0, 0);
            if (t < T && k < K) {
                v = *(const int4 *) (xq + (int64_t) t * K + k);
            }
            *(int4 *) (Xs + tk * TRL_FS + 16 * part) = v;
        }
        for (int e = threadIdx.x; e < TRL_FN * (TRL_FK / 32); e += 256) {
            const int tk = e / (TRL_FK / 32), kb = e % (TRL_FK / 32);
            const int t = tok0 + tk, b = k0 / 32 + kb;
            Xd[tk][kb] = t < T && b < nb ? xd[(int64_t) t * nb + b] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < TRL_FK / 32; ++ks) {
            uint32_t A[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = 32 * wm + 16 * mt + gid;
                const int8_t * base = Ws + 32 * ks + 4 * tig;
                A[mt][0] = *(const uint32_t *) (base + r * TRL_FS);
                A[mt][1] = *(const uint32_t *) (base + (r + 8) * TRL_FS);
                A[mt][2] = *(const uint32_t *) (base + r * TRL_FS + 16);
                A[mt][3] = *(const uint32_t *) (base + (r + 8) * TRL_FS + 16);
            }
#pragma unroll
            for (int nt = 0; nt < NT8; ++nt) {
                const int tk = (TRL_FN / 2) * wn + 8 * nt + gid;
                const int8_t * bb = Xs + tk * TRL_FS + 32 * ks + 4 * tig;
                const uint32_t B0 = *(const uint32_t *) bb, B1 = *(const uint32_t *) (bb + 16);
                // the scales of this k32 step for the two tokens of this lane's C entries
                const int tc = (TRL_FN / 2) * wn + 8 * nt + 2 * tig;
                const float d0 = Xd[tc][ks], d1 = Xd[tc + 1][ks];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c[4] = {0, 0, 0, 0};
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                                 : "r"(A[mt][0]), "r"(A[mt][1]), "r"(A[mt][2]), "r"(A[mt][3]), "r"(B0), "r"(B1));
                    acc[mt][nt][0] += d0 * (float) c[0];
                    acc[mt][nt][1] += d1 * (float) c[1];
                    acc[mt][nt][2] += d0 * (float) c[2];
                    acc[mt][nt][3] += d1 * (float) c[3];
                }
            }
        }
        __syncthreads();
    }
    // C entries: c0 (row gid, token 2 tig), c1 (gid, 2 tig + 1), c2 (gid + 8, 2 tig), c3 (gid + 8, 2 tig + 1)
    const bool split = gridDim.z > 1;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = row0 + 32 * wm + 16 * mt + gid + 8 * (e / 2);
                const int t = tok0 + (TRL_FN / 2) * wn + 8 * nt + 2 * tig + (e % 2);
                if (n < N && t < T) {
                    float * o = y + (int64_t) t * N + n;
                    if (split) {
                        atomicAdd(o, acc[mt][nt][e]);
                    } else {
                        *o = acc[mt][nt][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, xq, xd, y, K, N, T, chunks_per_split);
    NO_DEVICE_CODE;
#endif
}


// ---- the fused product, second form (Lamplight 0139, run 6b: the first lost to libtrellis) ---------------------------
// One block: 128 rows x 256 tokens, 8 warps as 4 (rows, 32 each) x 2 (tokens, 128 each), so each decoded K chunk
// serves 256 tokens (the first form: 128). The input is rounded to int8 with one scale per 128 entries (a K chunk; the
// rht128 side mixes exactly within those), so each chunk's four k32 steps accumulate in int32 and are scaled once
// (the first form scaled after every mma). The decode writes 16-bit pairs. Dynamic shared memory: 58 KB.
constexpr int TRL_GM = 128, TRL_GN = 256, TRL_GK = 128, TRL_GS = TRL_GK + 16;
constexpr size_t TRL_G_SMEM = (size_t) (TRL_GM + TRL_GN) * TRL_GS + (size_t) TRL_GN * sizeof(float);

// xq[t][k] = round(a[t][k] s16[k / 16] / d), d = max |.| / 127 per 128 entries; one warp per 128 entries
__global__ void trl_quant_q8_128(const float * __restrict__ a, const half * __restrict__ s16, int8_t * __restrict__ xq,
                                 float * __restrict__ xd, int K, int nb) {
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int64_t t = blockIdx.y;
    if (kb >= nb) {
        return;
    }
    const int k = 128 * kb + 4 * lane;
    const float4 x = *(const float4 *) (a + t * K + k);
    const float sc0 = __half2float(s16[k / 16]);  // 4 entries share their 16-block
    const float v0 = x.x * sc0, v1 = x.y * sc0, v2 = x.z * sc0, v3 = x.w * sc0;
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    const float d = m / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    char4 q;
    q.x = (signed char) __float2int_rn(v0 * id);
    q.y = (signed char) __float2int_rn(v1 * id);
    q.z = (signed char) __float2int_rn(v2 * id);
    q.w = (signed char) __float2int_rn(v3 * id);
    *(char4 *) (xq + t * K + k) = q;
    if (lane == 0) {
        xd[t * nb + kb] = d;
    }
}

template <int BITS>
__global__ void __launch_bounds__(256) trl_fused2_mm(const uint32_t * __restrict__ q, const int8_t * __restrict__ xq,
                                                     const float * __restrict__ xd, float * __restrict__ y,
                                                     int K, int N, int T, int chunks_per_split) {
#ifdef TRL_FUSED_ARCH
    extern __shared__ __align__(16) int8_t trl_g_smem[];
    int8_t * Ws = trl_g_smem;
    int8_t * Xs = Ws + TRL_GM * TRL_GS;
    float * Xd = (float *) (Xs + TRL_GN * TRL_GS);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp & 3, wn = warp >> 2;     // rows 32 wm .., tokens 128 wn ..
    const int gid = lane >> 2, tig = lane & 3;
    const int kt = K / 16, nb = K / TRL_GK;
    const int row0 = blockIdx.x * TRL_GM;
    const int tok0 = blockIdx.y * TRL_GN;
    const int c0 = blockIdx.z * chunks_per_split, c1 = min(nb, c0 + chunks_per_split);
    constexpr int NT8 = 16;                      // n8 tiles a warp (128 tokens)
    float acc[2][NT8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    for (int ch = c0; ch < c1; ++ch) {
        const int k0 = ch * TRL_GK;
        // decode: 8 tile rows x 8 tiles, 8 a warp; lane a's values pair up as (r, c), (r, c + 8), (r + 8, c), (r + 8, c + 8)
        for (int tt = warp; tt < 64; tt += 8) {
            const int J = row0 / 16 + tt / 8, i = k0 / 16 + tt % 8;
            float v[8];
            const bool ok = 16 * J < N;
            if (ok) {
                trl_decode8<BITS>(q + ((int64_t) J * kt + i) * (8 * BITS), lane, v);
            }
            const int r = 16 * (tt / 8) + lane / 4, c = 16 * (tt % 8) + 2 * (lane % 4);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int rr = r + 8 * (p / 2), cc = c + 8 * (p % 2);
                const int lo = ok ? (int) v[2 * p] : 0, hi = ok ? (int) v[2 * p + 1] : 0;
                *(uint16_t *) (Ws + rr * TRL_GS + cc) = (uint16_t) ((lo & 0xFF) | ((hi & 0xFF) << 8));
            }
        }
        // the input: 256 tokens x 128 bytes, 16 bytes a thread a step; and each token's scale for this chunk
        for (int e = threadIdx.x; e < TRL_GN * (TRL_GK / 16); e += 256) {
            const int tk = e / (TRL_GK / 16), part = e % (TRL_GK / 16);
            const int t = tok0 + tk;
            int4 v = make_int4(0, 0, 0, 0);
            if (t < T) {
                v = *(const int4 *) (xq + (int64_t) t * K + k0 + 16 * part);
            }
            *(int4 *) (Xs + tk * TRL_GS + 16 * part) = v;
        }
        for (int e = threadIdx.x; e < TRL_GN; e += 256) {
            const int t = tok0 + e;
            Xd[e] = t < T ? xd[(int64_t) t * nb + ch] : 0.0f;
        }
        __syncthreads();
        // token tile by token tile: the four k32 steps summed in int32 and scaled once (weight fragments re-read from
        // shared memory for each token tile)
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            int ci[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            const int tk = 128 * wn + 8 * nt + gid;
#pragma unroll
            for (int ks = 0; ks < TRL_GK / 32; ++ks) {
                const int8_t * bb = Xs + tk * TRL_GS + 32 * ks + 4 * tig;
                const uint32_t B0 = *(const uint32_t *) bb, B1 = *(const uint32_t *) (bb + 16);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = 32 * wm + 16 * mt + gid;
                    const int8_t * base = Ws + 32 * ks + 4 * tig;
                    const uint32_t A0 = *(const uint32_t *) (base + r * TRL_GS);
                    const uint32_t A1 = *(const uint32_t *) (base + (r + 8) * TRL_GS);
                    const uint32_t A2 = *(const uint32_t *) (base + r * TRL_GS + 16);
                    const uint32_t A3 = *(const uint32_t *) (base + (r + 8) * TRL_GS + 16);
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                 : "+r"(ci[mt][0]), "+r"(ci[mt][1]), "+r"(ci[mt][2]), "+r"(ci[mt][3])
                                 : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1));
                }
            }
            const int tc = 128 * wn + 8 * nt + 2 * tig;
            const float d0 = Xd[tc], d1 = Xd[tc + 1];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                acc[mt][nt][0] += d0 * (float) ci[mt][0];
                acc[mt][nt][1] += d1 * (float) ci[mt][1];
                acc[mt][nt][2] += d0 * (float) ci[mt][2];
                acc[mt][nt][3] += d1 * (float) ci[mt][3];
            }
        }
        __syncthreads();
    }
    const bool split = gridDim.z > 1;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = row0 + 32 * wm + 16 * mt + gid + 8 * (e / 2);
                const int t = tok0 + 128 * wn + 8 * nt + 2 * tig + (e % 2);
                if (n < N && t < T) {
                    float * o = y + (int64_t) t * N + n;
                    if (split) {
                        atomicAdd(o, acc[mt][nt][e]);
                    } else {
                        *o = acc[mt][nt][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, xq, xd, y, K, N, T, chunks_per_split);
    NO_DEVICE_CODE;
#endif
}

// f[t][k] = a[t][k] * s16[k / 16]: the per-16 scale onto the input of the int8 product
__global__ void trl_scale_f32(const float * a, const half * s16, float * f, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (k < K) {
        f[t * K + k] = a[t * K + k] * __half2float(s16[k / 16]);
    }
}

// h[t][k] = half(a[t][k] * s16[k / 16]): the per-16 scale onto the input of the f16 product
__global__ void trl_scale_half(const float * a, const half * s16, half * h, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (k < K) {
        h[t * K + k] = __float2half(a[t * K + k] * __half2float(s16[k / 16]));
    }
}

// the GEMV: 2 (trl_mv2, the default) or 1 (the first one), LAMPLIGHT_TRELLIS_CUDA_MV, for comparisons
int trl_mv_kind() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_MV");
        return e && atoi(e) == 1 ? 1 : 2;
    }();
    return v;
}

template <int BITS>
void trl_mv_launch(const uint32_t * q, const half * s16, const float * a, float * y, int K, int N, int T, cudaStream_t st) {
    if (trl_mv_kind() == 2) {
        const dim3 b(256);
        if (T == 1) {
            trl_mv2<BITS, 1><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
        } else if (T == 2) {
            trl_mv2<BITS, 2><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
        } else if (T <= 4) {
            trl_mv2<BITS, 4><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
        } else {
            trl_mv2<BITS, 8><<<dim3(N / 16, (T + 7) / 8), b, 0, st>>>(q, s16, a, y, K, N, T);
        }
        return;
    }
    const dim3 b(128);
    if (T == 1) {
        trl_mv<BITS, 1><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
    } else if (T == 2) {
        trl_mv<BITS, 2><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
    } else if (T <= 4) {
        trl_mv<BITS, 4><<<dim3(N / 16, 1), b, 0, st>>>(q, s16, a, y, K, N, T);
    } else {
        trl_mv<BITS, 8><<<dim3(N / 16, (T + 7) / 8), b, 0, st>>>(q, s16, a, y, K, N, T);
    }
}

void trl_mv_any(int bits, const uint32_t * q, const half * s16, const float * a, float * y, int K, int N, int T, cudaStream_t st) {
    switch (bits) {
        case 1: trl_mv_launch<1>(q, s16, a, y, K, N, T, st); break;
        case 2: trl_mv_launch<2>(q, s16, a, y, K, N, T, st); break;
        case 3: trl_mv_launch<3>(q, s16, a, y, K, N, T, st); break;
        case 4: trl_mv_launch<4>(q, s16, a, y, K, N, T, st); break;
        case 5: trl_mv_launch<5>(q, s16, a, y, K, N, T, st); break;
        default: trl_mv_launch<6>(q, s16, a, y, K, N, T, st); break;
    }
}

void trl_dequant_any(int bits, const uint32_t * q, half * w, int K, int J0, int nJ, cudaStream_t st) {
    const dim3 grid((K / 16 + 7) / 8, nJ);
    switch (bits) {
        case 1: trl_dequant<1><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 2: trl_dequant<2><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 3: trl_dequant<3><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 4: trl_dequant<4><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 5: trl_dequant<5><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        default: trl_dequant<6><<<grid, 256, 0, st>>>(q, w, K, J0); break;
    }
}

void trl_dequant_q8_any(int bits, const uint32_t * q, block_q8_0 * w, int K, int J0, int nJ, cudaStream_t st) {
    const dim3 grid((K / 16 + 7) / 8, nJ);
    switch (bits) {
        case 1: trl_dequant_q8<1><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 2: trl_dequant_q8<2><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 3: trl_dequant_q8<3><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 4: trl_dequant_q8<4><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        case 5: trl_dequant_q8<5><<<grid, 256, 0, st>>>(q, w, K, J0); break;
        default: trl_dequant_q8<6><<<grid, 256, 0, st>>>(q, w, K, J0); break;
    }
}

void trl_fused_any(int bits, const uint32_t * q, const int8_t * xq, const float * xd, float * y, int K, int N, int T,
                   int nsm, cudaStream_t st) {
    const int nchunks = (K + TRL_FK - 1) / TRL_FK;
    const int gx = (N + TRL_FM - 1) / TRL_FM, gy = (T + TRL_FN - 1) / TRL_FN;
    // split K until there are about two blocks an SM, keeping at least 8 chunks a split
    int splits = std::max(1, std::min((2 * nsm + gx * gy - 1) / (gx * gy), nchunks / 8));
    const int per = (nchunks + splits - 1) / splits;
    splits = (nchunks + per - 1) / per;
    if (splits > 1) {
        CUDA_CHECK(cudaMemsetAsync(y, 0, (size_t) T * N * sizeof(float), st));
    }
    const dim3 grid(gx, gy, splits);
    switch (bits) {
        case 1: trl_fused_mm<1><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
        case 2: trl_fused_mm<2><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
        case 3: trl_fused_mm<3><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
        case 4: trl_fused_mm<4><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
        case 5: trl_fused_mm<5><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
        default: trl_fused_mm<6><<<grid, 256, 0, st>>>(q, xq, xd, y, K, N, T, per); break;
    }
}

// which fused product (LAMPLIGHT_TRELLIS_CUDA_FUSED_KIND): 2 (default, when K is a multiple of 128) or 1 (the first)
int trl_fused_kind(int K) {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_FUSED_KIND");
        return e && atoi(e) == 1 ? 1 : 2;
    }();
    return v == 2 && K % TRL_GK == 0 ? 2 : 1;
}

template <int BITS>
void trl_fused2_launch(dim3 grid, const uint32_t * q, const int8_t * xq, const float * xd, float * y, int K, int N, int T,
                       int per, cudaStream_t st) {
    static bool attr[GGML_CUDA_MAX_DEVICES] = {};  // the attribute is per function and device
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!attr[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(trl_fused2_mm<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) TRL_G_SMEM));
        attr[dev] = true;
    }
    trl_fused2_mm<BITS><<<grid, 256, TRL_G_SMEM, st>>>(q, xq, xd, y, K, N, T, per);
}

void trl_fused2_any(int bits, const uint32_t * q, const int8_t * xq, const float * xd, float * y, int K, int N, int T,
                    int nsm, cudaStream_t st) {
    const int nchunks = K / TRL_GK;
    const int gx = (N + TRL_GM - 1) / TRL_GM, gy = (T + TRL_GN - 1) / TRL_GN;
    // split K until there is about one block an SM, keeping at least 8 chunks a split
    int splits = std::max(1, std::min((nsm + gx * gy - 1) / (gx * gy), nchunks / 8));
    const int per = (nchunks + splits - 1) / splits;
    splits = (nchunks + per - 1) / per;
    if (splits > 1) {
        CUDA_CHECK(cudaMemsetAsync(y, 0, (size_t) T * N * sizeof(float), st));
    }
    const dim3 grid(gx, gy, splits);
    switch (bits) {
        case 1: trl_fused2_launch<1>(grid, q, xq, xd, y, K, N, T, per, st); break;
        case 2: trl_fused2_launch<2>(grid, q, xq, xd, y, K, N, T, per, st); break;
        case 3: trl_fused2_launch<3>(grid, q, xq, xd, y, K, N, T, per, st); break;
        case 4: trl_fused2_launch<4>(grid, q, xq, xd, y, K, N, T, per, st); break;
        case 5: trl_fused2_launch<5>(grid, q, xq, xd, y, K, N, T, per, st); break;
        default: trl_fused2_launch<6>(grid, q, xq, xd, y, K, N, T, per, st); break;
    }
}

// from this many tokens the fused product on sm_80+ (LAMPLIGHT_TRELLIS_CUDA_FUSED_MIN; 0 or unset: off). Off by default:
// RTX 4090, run 6: 289-344 us at 128 tokens and 1043-1290 at 512, against libtrellis's 183-220 and 680-787 (each
// 128-token block decodes the whole weight again)
int trl_fused_min() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_FUSED_MIN");
        return e ? atoi(e) : 0;
    }();
    return v;
}

// from this many tokens the int8 product (LAMPLIGHT_TRELLIS_CUDA_Q8_MIN). Default: never where libtrellis runs (RTX
// 4090, run 5: libtrellis 192-232 us at 128 tokens and 720-865 us at 512, the int8 path 445-507 and 1050-1170), else
// 16 (our GEMV redoes the decode for each 8 tokens: 75-143 us at 4 tokens, the int8 path ~335-380 at 1 and 1056-1165
// at 512)
int trl_q8_min(bool lib) {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_Q8_MIN");
        return e ? atoi(e) : -1;
    }();
    return v >= 0 ? v : (lib ? INT_MAX : 16);
}

// for timing the parts only (wrong answers): LAMPLIGHT_TRELLIS_CUDA_PROFILE=nodecode (1) skips the q8_0 decode,
// =nomul (2) skips MMQ
int trl_profile() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_PROFILE");
        if (!e) {
            return 0;
        }
        const std::string s(e);
        return s == "nodecode" ? 1 : s == "nomul" ? 2 : 0;
    }();
    return v;
}

int trl_mm_min() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA_MM_MIN");
        return e ? atoi(e) : 32;
    }();
    return v;
}

}  // namespace

bool ggml_cuda_trellis_use_lib(int cc, const ggml_tensor * op) {
    static const bool force_own = [] {
        const char * e = getenv("LAMPLIGHT_TRELLIS_CUDA");
        return e != nullptr && std::string(e) == "own";
    }();
    return !force_own && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && ggml_cuda_trellis_supported(op);
}

// the fused product: NVIDIA sm_80+ (built for this card's arch), K a multiple of 32, from trl_fused_min() tokens
static bool trl_fused(int cc, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const int64_t T = ggml_nrows(op->src[1]);
    const int m = trl_fused_min();
    return m > 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && w->ne[0] % 32 == 0 && T >= m && T <= INT32_MAX;
}

bool ggml_cuda_trellis_q8(int cc, const ggml_tensor * op, bool lib) {
    if (trl_fused(cc, op)) {
        return true;  // (the own path, through the fused product)
    }
    const ggml_tensor * w = op->src[0];
    const int64_t T = ggml_nrows(op->src[1]);
    return w->ne[0] % 32 == 0 && T >= trl_q8_min(lib) && w->buffer != nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, cc, T, 0);
}

bool ggml_cuda_trellis_own_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int32_t * d = (const int32_t *) op->op_params;
    if (!w || !x || !ggml_is_trellis_type(w->type) || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != w->ne[0] || op->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || w->ne[0] > (1 << 24) || w->ne[1] > (1 << 24) || ggml_nrows(x) > (1 << 24) ||
        d[6] < 0 || d[6] > GGML_TRELLIS_MAX_PARTS || !ggml_trellis_desc_supported(w->ne[0], w->ne[1], d, 7 + d[6])) {
        return false;
    }
    for (int i = 1; i < 4; ++i) {
        if (x->nb[i] % sizeof(float)) {
            return false;
        }
    }
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_I32 };
    const int64_t sizes[] = { w->ne[0] / 16, w->ne[0], w->ne[1], w->ne[0], w->ne[1] };
    for (int i = 0; i < 5; ++i) {
        const ggml_tensor * t = op->src[i + 2];
        if (!t) {
            if (i < 3) {
                return false;
            }
            continue;
        }
        if (t->type != types[i] || !ggml_is_contiguous(t) || ggml_nelements(t) != sizes[i]) {
            return false;
        }
    }
    trl_side rows, cols;
    if (!trl_make_side((int) w->ne[1], d[0], d[1], d[2], d + 7, d[6], rows) ||
        !trl_make_side((int) w->ne[0], d[3], d[4], d[5], nullptr, 0, cols)) {
        return false;
    }
    // a run's butterflies in 48 KiB of shared memory; the grid's y and z hold slices and tokens
    for (const trl_side * s : { &rows, &cols }) {
        if (s->kind != 0 && (!trl_pow2(s->run) || s->run > 8192 || s->shards > 65535)) {
            return false;
        }
    }
    return w->ne[1] / 16 <= INT32_MAX;
}

void ggml_cuda_op_trellis_own(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const half * s16         = (const half *) dst->src[2]->data;
    const float * pre        = (const float *) dst->src[3]->data;
    const float * post       = (const float *) dst->src[4]->data;
    const int32_t * pin      = dst->src[5] ? (const int32_t *) dst->src[5]->data : nullptr;
    const int32_t * pout     = dst->src[6] ? (const int32_t *) dst->src[6]->data : nullptr;
    const int32_t * d        = (const int32_t *) dst->op_params;
    const uint32_t * q       = (const uint32_t *) w->data;
    float * out              = (float *) dst->data;
    cudaStream_t st          = ctx.stream();

    const int K = (int) w->ne[0], N = (int) w->ne[1];
    const int64_t T = ggml_nrows(x);
    const int bits = (int) w->type - (int) GGML_TYPE_TRL1 + 1;
    trl_side rows, cols;
    GGML_ASSERT(trl_make_side(N, d[0], d[1], d[2], d + 7, d[6], rows) && trl_make_side(K, d[3], d[4], d[5], nullptr, 0, cols));
    const trl_x xr = { (const float *) x->data, (int64_t) (x->nb[1] / 4), (int64_t) (x->nb[2] / 4), (int64_t) (x->nb[3] / 4),
                       x->ne[1], x->ne[2] };

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool fused = trl_fused(cc, dst);
    const bool q8 = !fused && ggml_cuda_trellis_q8(cc, dst, ggml_cuda_trellis_use_lib(cc, dst));
    const bool mm = !fused && !q8 && T >= trl_mm_min();
    const int64_t Tc = std::min<int64_t>(T, (mm || q8 || fused) ? 1024 : 65535);
    ggml_cuda_pool_alloc<int8_t> XQ(ctx.pool());
    ggml_cuda_pool_alloc<float> XD(ctx.pool());
    if (fused) {
        XQ.alloc((size_t) Tc * K);
        XD.alloc((size_t) Tc * (K / 32));
    }
    ggml_cuda_pool_alloc<float> A(ctx.pool(), (size_t) Tc * K), A2(ctx.pool(), (size_t) Tc * K);
    ggml_cuda_pool_alloc<float> B(ctx.pool(), (size_t) Tc * N), B2(ctx.pool(), (size_t) Tc * N);
    ggml_cuda_pool_alloc<half> W(ctx.pool()), H(ctx.pool());
    ggml_cuda_pool_alloc<char> Q(ctx.pool());
    ggml_cuda_pool_alloc<float> F(ctx.pool());
    int rows_chunk = 0;
    const size_t q8_row = (size_t) (K / 32) * sizeof(block_q8_0);
    const size_t q8_pad = ggml_row_size(GGML_TYPE_Q8_0, MATRIX_ROW_PADDING);  // MMQ may read this far past the last row
    if (q8) {
        rows_chunk = (int) std::min<int64_t>(N, std::max<int64_t>(16, (int64_t) ((128ull << 20) / q8_row) / 16 * 16));
        Q.alloc((size_t) rows_chunk * q8_row + q8_pad);
        F.alloc((size_t) Tc * K);
        CUDA_CHECK(cudaMemsetAsync(Q.ptr + (size_t) rows_chunk * q8_row, 0, q8_pad, st));
    }
    if (mm) {
        rows_chunk = (int) std::min<int64_t>(N, std::max<int64_t>(16, ((64ll << 20) / (2ll * K)) / 16 * 16));
        W.alloc((size_t) rows_chunk * K);
        H.alloc((size_t) Tc * K);
    }

    auto runs = [&](const trl_side & s, int64_t tc, int64_t first, bool from_x, const float * v, const int32_t * g,
                    const float * src, float * o, bool p, bool final) {
        const int threads = std::max(1, std::min(s.run / 2, 256));
        const float scale = (float) std::pow((double) s.run, -0.5);
        trl_runs<<<dim3(s.shards * s.m, (unsigned) tc), threads, s.run * sizeof(float), st>>>(s, xr, first, from_x, v, g, src, o, p, final, scale);
    };
    auto cross = [&](const trl_side & s, int64_t tc, bool inverse, const float * src, float * o) {
        trl_cross<<<dim3((s.len + 255) / 256, s.shards, (unsigned) tc), 256, 0, st>>>(s, inverse, src, o, (float) std::pow((double) s.m, -0.5));
    };

    for (int64_t first = 0; first < T; first += Tc) {
        const int64_t tc = std::min(Tc, T - first);

        // input side
        float * in = A.ptr;
        if (cols.kind == 0) {
            trl_in<<<dim3((K + 255) / 256, (unsigned) tc), 256, 0, st>>>(xr, first, pre, pin, A.ptr, K);
        } else {
            runs(cols, tc, first, true, pre, pin, nullptr, A.ptr, false, false);
            if (cols.m > 1) {
                cross(cols, tc, false, A.ptr, A2.ptr);
                in = A2.ptr;
            }
        }

        // product
        if (fused) {
            const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
            if (trl_fused_kind(K) == 2) {
                trl_quant_q8_128<<<dim3((K / TRL_GK + 7) / 8, (unsigned) tc), 256, 0, st>>>(in, s16, XQ.ptr, XD.ptr, K, K / TRL_GK);
                trl_fused2_any(bits, q, XQ.ptr, XD.ptr, B.ptr, K, N, (int) tc, nsm, st);
            } else {
                trl_quant_q8<<<dim3((K / 32 + 7) / 8, (unsigned) tc), 256, 0, st>>>(in, s16, XQ.ptr, XD.ptr, K, K / 32);
                trl_fused_any(bits, q, XQ.ptr, XD.ptr, B.ptr, K, N, (int) tc, nsm, st);
            }
        } else if (q8) {
            trl_scale_f32<<<dim3((K + 255) / 256, (unsigned) tc), 256, 0, st>>>(in, s16, F.ptr, K);
            for (int n0 = 0; n0 < N; n0 += rows_chunk) {
                const int nc = std::min(rows_chunk, N - n0);
                if (trl_profile() != 1) {
                    trl_dequant_q8_any(bits, q, (block_q8_0 *) Q.ptr, K, n0 / 16, nc / 16, st);
                }
                if (trl_profile() == 2) {
                    continue;
                }
                // MMQ on views: the q8_0 rows (in the coded weight's buffer's name, so MMQ clears no padding of
                // its own), the scaled input, and rows n0 .. n0 + nc of B
                ggml_tensor qw = {}, xf = {}, yb = {};
                qw.type = GGML_TYPE_Q8_0;
                qw.buffer = w->buffer;
                qw.ne[0] = K; qw.ne[1] = nc; qw.ne[2] = qw.ne[3] = 1;
                qw.nb[0] = sizeof(block_q8_0); qw.nb[1] = q8_row; qw.nb[2] = qw.nb[3] = q8_row * nc;
                qw.data = Q.ptr;
                xf.type = GGML_TYPE_F32;
                xf.buffer = w->buffer;
                xf.ne[0] = K; xf.ne[1] = tc; xf.ne[2] = xf.ne[3] = 1;
                xf.nb[0] = sizeof(float); xf.nb[1] = (size_t) K * sizeof(float); xf.nb[2] = xf.nb[3] = xf.nb[1] * tc;
                xf.data = F.ptr;
                yb.type = GGML_TYPE_F32;
                yb.op = GGML_OP_MUL_MAT;
                yb.buffer = w->buffer;
                yb.ne[0] = nc; yb.ne[1] = tc; yb.ne[2] = yb.ne[3] = 1;
                yb.nb[0] = sizeof(float); yb.nb[1] = (size_t) N * sizeof(float); yb.nb[2] = yb.nb[3] = yb.nb[1] * tc;
                yb.data = B.ptr + n0;
                yb.src[0] = &qw;
                yb.src[1] = &xf;
                ggml_cuda_mul_mat_q(ctx, &qw, &xf, nullptr, &yb);
            }
        } else if (mm) {
            trl_scale_half<<<dim3((K + 255) / 256, (unsigned) tc), 256, 0, st>>>(in, s16, H.ptr, K);
            const float alpha = 1.0f, beta = 0.0f;
            cublasHandle_t h = ctx.cublas_handle();
            CUBLAS_CHECK(cublasSetStream(h, st));
            for (int n0 = 0; n0 < N; n0 += rows_chunk) {
                const int nc = std::min(rows_chunk, N - n0);
                trl_dequant_any(bits, q, W.ptr, K, n0 / 16, nc / 16, st);
                // B[t][n0 + r] = sum_k W[r][k] H[t][k]: column-major C (nc x tc, ld N) = W^T (K x nc)^T H (K x tc)
                CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, nc, (int) tc, K, &alpha, W.ptr, CUDA_R_16F, K,
                                          H.ptr, CUDA_R_16F, K, &beta, B.ptr + n0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
            }
        } else {
            trl_mv_any(bits, q, s16, in, B.ptr, K, N, (int) tc, st);
        }

        // output side
        float * z = B.ptr;
        if (rows.kind != 0) {
            if (rows.m > 1) {
                cross(rows, tc, true, B.ptr, B2.ptr);
                z = B2.ptr;
            }
            if (pout) {
                runs(rows, tc, first, false, post, nullptr, z, z, false, false);
            } else {
                runs(rows, tc, first, false, post, nullptr, z, out, true, true);
            }
        }
        if (rows.kind == 0 || pout) {
            trl_out<<<dim3((N + 255) / 256, (unsigned) tc), 256, 0, st>>>(z, post, pout, out, first, N);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// Lamplight 0139: coded experts (ggml_trellis_mul_mat_id, src[7] = ids). The picks are read back to the host (as the
// mul_mat_id fallback does: no CUDA graph for this node), the rows of x gathered in expert order, each used expert's
// slice run as an ordinary 2D product on its rows (op2d: libtrellis or the own kernels), the outputs scattered back.
static __global__ void trl_id_gather(const char * __restrict__ x, const int32_t * __restrict__ ent, float * __restrict__ xg,
                                     int K, int n_used, int64_t n_x, size_t nb1, size_t nb2) {
    const int r = blockIdx.x;
    const int e = ent[r];
    const int64_t t = e / n_used, i1 = e % n_used;
    const float * src = (const float *) (x + (i1 % n_x) * nb1 + t * nb2);
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        xg[(size_t) r * K + j] = src[j];
    }
}

static __global__ void trl_id_scatter(const float * __restrict__ yg, const int32_t * __restrict__ ent, char * __restrict__ y,
                                      int N, int n_used, size_t nb1, size_t nb2) {
    const int r = blockIdx.x;
    const int e = ent[r];
    const int64_t t = e / n_used, i1 = e % n_used;
    float * d = (float *) (y + i1 * nb1 + t * nb2);
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        d[j] = yg[(size_t) r * N + j];
    }
}

void ggml_cuda_op_trellis_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                             void (*op2d)(ggml_backend_cuda_context &, ggml_tensor *)) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * s16  = dst->src[2];
    const ggml_tensor * pre  = dst->src[3];
    const ggml_tensor * post = dst->src[4];
    const ggml_tensor * ids  = dst->src[7];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    const int64_t K = w->ne[0], N = w->ne[1], E = w->ne[2];
    const int64_t n_used = ids->ne[0], T = ids->ne[1], R = n_used * T, n_x = x->ne[1];
    GGML_ASSERT(R < INT_MAX);
    cudaStream_t stream = ctx.stream();

    std::vector<int32_t> picks((size_t) R);
    CUDA_CHECK(cudaMemcpy2DAsync(picks.data(), n_used * sizeof(int32_t), ids->data, ids->nb[1], n_used * sizeof(int32_t), T,
                                 cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> cnt((size_t) E + 1, 0), ent((size_t) R);
    for (int64_t r = 0; r < R; ++r) {
        GGML_ASSERT(picks[r] >= 0 && picks[r] < E);
        cnt[picks[r] + 1]++;
    }
    for (int64_t e = 0; e < E; ++e) {
        cnt[e + 1] += cnt[e];
    }
    {
        std::vector<int32_t> fill(cnt.begin(), cnt.end() - 1);
        for (int64_t r = 0; r < R; ++r) {
            ent[fill[picks[r]]++] = (int32_t) r;  // r = t n_used + i1
        }
    }

    ggml_cuda_pool_alloc<int32_t> dent(ctx.pool(), R);
    ggml_cuda_pool_alloc<float>   xg(ctx.pool(), (size_t) K * R);
    ggml_cuda_pool_alloc<float>   yg(ctx.pool(), (size_t) N * R);
    CUDA_CHECK(cudaMemcpyAsync(dent.ptr, ent.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    trl_id_gather<<<(unsigned) R, 256, 0, stream>>>((const char *) x->data, dent.ptr, xg.ptr, (int) K, (int) n_used, n_x,
                                                    x->nb[1], x->nb[2]);
    CUDA_CHECK(cudaGetLastError());

    const size_t wbytes = ggml_row_size(w->type, K) * (size_t) N;
    for (int64_t e = 0; e < E; ++e) {
        const int64_t c = cnt[e + 1] - cnt[e];
        if (c == 0) {
            continue;
        }
        // expert e as an ordinary 2D product: views of its slice, its sides and its rows
        ggml_tensor we = *w, se = *s16, pe = *pre, qe = *post, xe = *x, de = *dst;
        we.data = (char *) w->data + e * wbytes;
        we.ne[2] = 1;
        we.nb[3] = we.nb[2] = wbytes;
        se.data = (char *) s16->data + e * s16->nb[1];
        pe.data = (char *) pre->data + e * pre->nb[1];
        qe.data = (char *) post->data + e * post->nb[1];
        se.ne[1] = pe.ne[1] = qe.ne[1] = 1;
        se.nb[2] = se.nb[3] = se.nb[1];
        pe.nb[2] = pe.nb[3] = pe.nb[1];
        qe.nb[2] = qe.nb[3] = qe.nb[1];
        xe.data = xg.ptr + (size_t) cnt[e] * K;
        xe.ne[1] = c;
        xe.ne[2] = xe.ne[3] = 1;
        xe.nb[1] = K * sizeof(float);
        xe.nb[2] = xe.nb[3] = c * xe.nb[1];
        xe.view_src = nullptr;
        de.data = yg.ptr + (size_t) cnt[e] * N;
        de.ne[0] = N;
        de.ne[1] = c;
        de.ne[2] = de.ne[3] = 1;
        de.nb[1] = N * sizeof(float);
        de.nb[2] = de.nb[3] = c * de.nb[1];
        de.src[0] = &we;
        de.src[1] = &xe;
        de.src[2] = &se;
        de.src[3] = &pe;
        de.src[4] = &qe;
        de.src[5] = de.src[6] = de.src[7] = nullptr;
        op2d(ctx, &de);
    }
    trl_id_scatter<<<(unsigned) R, 256, 0, stream>>>(yg.ptr, dent.ptr, (char *) dst->data, (int) N, (int) n_used,
                                                     dst->nb[1], dst->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_trellis_id_supported(int cc, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1], * ids = op->src[7];
    if (op->src[5] != nullptr || op->src[6] != nullptr || ids->type != GGML_TYPE_I32 || x->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || !ggml_is_contiguous(op)) {
        return false;
    }
    // as one expert's 2D product on all the picked rows
    ggml_tensor we = *w, xe = *x, se = *op->src[2], pe = *op->src[3], qe = *op->src[4], de = *op;
    const int64_t R = ids->ne[0] * ids->ne[1];
    we.ne[2] = 1;
    se.ne[1] = pe.ne[1] = qe.ne[1] = 1;
    xe.ne[1] = R;
    xe.ne[2] = 1;
    xe.nb[1] = xe.ne[0] * sizeof(float);
    xe.nb[2] = xe.nb[3] = R * xe.nb[1];
    de.ne[1] = R;
    de.ne[2] = 1;
    de.nb[2] = de.nb[3] = R * de.nb[1];
    de.src[0] = &we;
    de.src[1] = &xe;
    de.src[2] = &se;
    de.src[3] = &pe;
    de.src[4] = &qe;
    de.src[7] = nullptr;
    return ggml_cuda_trellis_use_lib(cc, &de) || ggml_cuda_trellis_own_supported(&de);
}
