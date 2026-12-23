// SPDX-License-Identifier: Apache-2.0
// Copyright Nari Labs (gemm.cu, which this file is derived from); changes Copyright MouseWurX (Lamplight 0139)
//
// tq_gemm_i8 / tq_gemm_i8_experts: tq_gemm's prefill product on int8 tensor cores, for dense coded matrices and for
// coded MoE experts. Added by Lamplight; not part of Nari Labs' libtrellis.
//
// Why: tq_gemm multiplies fp16 fragments with fp32 accumulation (mma m16n8k16 f32.f16.f16.f32), which GeForce cards
// (sm_86, sm_89, sm_120 consumer parts) run at half their fp16 rate, a quarter of their int8 rate. The codebook values
// are whole numbers (v in -126..126), so v + 126 is an exact unsigned byte, and mma m16n8k32 s32.u8.s8.s32 multiplies
// it with int8 activations at the full int8 rate:
//   1. Prologue (one CTA per row): u = x * pre, the optional 128-point Hadamard, u *= s16 (as tq_gemm); then one
//      scale per row, xs = max |u| / 127, q = round(u / xs) in -127..127, S = sum q; q stored in the m16n8k32 B
//      fragment order ([128-block][row group][k-tile pair][lane][2 words], the 16 bytes of a token's k-tile in
//      tq::frag_pos order, so lane 4 g + q loads its b0, b1 as one 8-byte pair).
//   2. GEMM, tq_gemm's structure unchanged (cp.async stages of code words and activations, each warp decoding its
//      tile once per k-tile straight into its A fragment, the next decode issued before this one's products), but the
//      fragment holds the bytes s = v + 126 (one dp4a: the four masked digits times 64 put 256 s in bits 8-15) and
//      one int8 mma covers two k-tiles. Sums are exact int32 (|sum| <= K 252 127).
//   3. Epilogue: y = (sum - 126 S) xs, then tq_gemm's optional output Hadamard and post.
// The input rounding (8 bits a value with one scale per row, against tq_gemm's 11-bit fp16 mantissa) is the only
// change of result; the activations are rotated (Hadamard input sides), so the per-row scale costs little.
//
// Experts: rows are the (token, slot) pairs of the picks ids [n_used, T]; a sort kernel on the card groups them by
// expert (each expert's run padded to 8 rows), lists each expert's row tiles, and the GEMM runs every tile of every
// expert in one launch (CTAs past the tile list return). No host synchronisation, so the node can sit in a CUDA graph.
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <type_traits>

#include "common.cuh"

namespace {

size_t align256(size_t b) { return (b + 255) / 256 * 256; }

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 256 (v + 126) of one state, in bits 8-15: the four 6-bit digits, each times 4 in its byte (mask), times 64 (dp4a)
__device__ __forceinline__ uint32_t s256(uint32_t st, uint32_t mult) {
    return __dp4a((st * mult) & 0xFCFCFCFCu, 0x40404040u, 0u);
}

// A lane's 8 values of a tile as bytes v + 126: p[0] = output g, inputs 2q, 2q + 1, 2q + 8, 2q + 9; p[1] = output g + 8
template <int K>
__device__ __forceinline__ void decode_u8(const uint32_t (&w)[2 * tq::Plan<K>::ANCH], const tq::Plan<K>& plan,
                                          uint32_t mult, uint32_t& p0, uint32_t& p1) {
    uint32_t r[tq::Plan<K>::ANCH];
    tq::anchors<K>(w, plan, r);
    const uint32_t f0 = s256(tq::state<K, 0>(r), mult), f1 = s256(tq::state<K, 1>(r), mult);
    const uint32_t f2 = s256(tq::state<K, 2>(r), mult), f3 = s256(tq::state<K, 3>(r), mult);
    const uint32_t f4 = s256(tq::state<K, 4>(r), mult), f5 = s256(tq::state<K, 5>(r), mult);
    const uint32_t f6 = s256(tq::state<K, 6>(r), mult), f7 = s256(tq::state<K, 7>(r), mult);
    p0 = __byte_perm(__byte_perm(f0, f1, 0x0051), __byte_perm(f2, f3, 0x0051), 0x5410);
    p1 = __byte_perm(__byte_perm(f4, f5, 0x0051), __byte_perm(f6, f7, 0x0051), 0x5410);
}

// ---- prologue -----------------------------------------------------------------------------------------------------

constexpr int PRO_SMEM = 48 * 1024 - 256;

struct Pro {
    const float* x;
    int64_t x_stride;      // dense: floats between rows
    int K;
    const float* pre;      // [K] (experts: [K] per expert at pre_stride)
    int had;               // fused input side: 0 none, 1 128-point, 2 64-point (Lamplight 0410)
    const __half* s16;     // [K / 16] (experts: per expert at s16_stride)
    uint32_t* xq;          // [ceil(K / 128)][groups][4][32][2] words (K % 128 == 64: the last block's first 2 pairs)
    float* xs;             // [rows_p] scales
    int* xsum;             // [rows_p] sums of q
    int groups;
    int buf;
    // experts (rmap != nullptr): padded row t holds pick rmap[t] = token n_used + slot (-1: padding) of expert rexp[t]
    const int* rmap;
    const int* rexp;
    int n_used, n_x;
    int64_t x_slot, x_tok;  // floats
    int64_t pre_stride, s16_stride;
    // direct (few picks): no sort; pick r is padded row 8 r and tile r, set up here
    int direct, n_expert;
    const int32_t* ids;
    int64_t ids_stride;
    int* wmap;
    int* wexp;
    int* tile_e;
    int* tile_g0;
    int* tile_ng;
    // the GEMM's split arrival counters, zeroed here (the GEMM's last split of a tile reduces it)
    int* counters;
    int n_counters;
};

__global__ void __launch_bounds__(256) prologue_i8(const Pro a) {
    if (a.counters != nullptr)
        for (int i = blockIdx.x * 256 + threadIdx.x; i < a.n_counters; i += gridDim.x * 256) a.counters[i] = 0;
    extern __shared__ __align__(16) unsigned char psm[];
    __shared__ float wmax[8];
    __shared__ int wsum[8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, K = a.K, nb = (K + 127) / 128;
    const float* xr;
    const float* pre = a.pre;
    const __half* s16 = a.s16;
    int t = blockIdx.x, de = -1;
    if (a.direct) {
        const int r = blockIdx.x;
        int e = a.ids[(int64_t)(r / a.n_used) * a.ids_stride + r % a.n_used];
        if (e >= a.n_expert) e = -1;
        t = 8 * r;
        if (threadIdx.x < 8) {
            a.wmap[t + threadIdx.x] = threadIdx.x == 0 && e >= 0 ? r : -1;
            a.wexp[t + threadIdx.x] = e;
        }
        if (threadIdx.x == 0) {
            a.tile_e[r] = e;  // a pick outside the experts: -1 or past them, dropped below
            a.tile_g0[r] = r;
            a.tile_ng[r] = 1;
        }
        if (e < 0) return;
        de = e;
    }
    if (a.rmap != nullptr) {
        const int r = a.direct ? blockIdx.x : a.rmap[t];
        if (r < 0) return;  // padding: never stored
        const int e = a.direct ? de : a.rexp[t];
        const int tok = r / a.n_used, slot = r % a.n_used;
        xr = a.x + (int64_t)tok * a.x_tok + (int64_t)(a.n_x == 1 ? 0 : slot) * a.x_slot;
        if (pre != nullptr) pre += (int64_t)e * a.pre_stride;
        if (s16 != nullptr) s16 += (int64_t)e * a.s16_stride;
    } else {
        xr = a.x + (int64_t)t * a.x_stride;
    }
    float* rowbuf = reinterpret_cast<float*>(psm);
    signed char* sq = reinterpret_cast<signed char*>(psm + (a.buf ? (size_t)K * 4 : 0));
    auto build = [&](int blk, float (&v)[4]) {
        const int k0 = 128 * blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = k0 + lane + 32 * i;
            v[i] = k < K ? xr[k] : 0.f;  // K % 128 == 64: the last block's second half is none of the row
            if (pre != nullptr && k < K) v[i] *= __ldg(pre + k);
        }
        tq::hadamard_side(v, lane, a.had);  // 64-point: the halves stay apart, so the empty one changes nothing
        if (s16 != nullptr)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (k0 + lane + 32 * i < K) v[i] *= __half2float(s16[(k0 + lane + 32 * i) / 16]);
    };
    float mx = 0.f;
    for (int blk = warp; blk < nb; blk += 8) {
        float v[4];
        build(blk, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            mx = fmaxf(mx, fabsf(v[i]));
            if (a.buf && 128 * blk + lane + 32 * i < K) rowbuf[128 * blk + lane + 32 * i] = v[i];
        }
    }
    mx = tq::warp_max(mx);
    if (lane == 0) wmax[warp] = mx;
    __syncthreads();
    mx = wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, wmax[w]);
    const bool ok = mx > 0.f && mx <= 3.0e38f;
    const float inv = ok ? 127.f / mx : 0.f;
    int sum = 0;
    for (int blk = warp; blk < nb; blk += 8) {
        float v[4];
        if (a.buf) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = 128 * blk + lane + 32 * i < K ? rowbuf[128 * blk + lane + 32 * i] : 0.f;
        } else {
            build(blk, v);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (128 * blk + lane + 32 * i >= K) continue;
            const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
            sum += q;
            sq[128 * blk + lane + 32 * i] = (signed char)q;
        }
    }
#pragma unroll
    for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) wsum[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += wsum[w];
        a.xsum[t] = s;
        a.xs[t] = ok ? mx / 127.f : 0.f;
    }
    // the row's K / 4 words: word (blk, pair p, q, which) holds inputs 2q, 2q + 1, 2q + 8, 2q + 9 of k-tile 2p + which
    const int g = t % 8;
    uint32_t* dst = a.xq + (size_t)(t / 8) * 256 + 2 * (4 * g);
    const size_t xstep = (size_t)a.groups * 256;
    for (int wi = threadIdx.x; wi < K / 4; wi += 256) {
        const int blk = wi / 32, wb = wi % 32, p = wb / 8, q = (wb % 8) / 2, which = wb % 2;
        const int k = 128 * blk + 16 * (2 * p + which) + 2 * q;
        const uint32_t b0 = (unsigned char)sq[k], b1 = (unsigned char)sq[k + 1];
        const uint32_t b2 = (unsigned char)sq[k + 8], b3 = (unsigned char)sq[k + 9];
        dst[blk * xstep + p * 64 + 2 * q + which] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// ---- experts: sort the picks on the card --------------------------------------------------------------------------

struct Sort {
    const int32_t* ids;
    int64_t ids_stride;  // elements between tokens
    int n_used, T, E;
    int TT;              // rows per GEMM tile
    int rows_p;          // padded rows in the workspace
    int max_tiles;
    int* rmap;
    int* rexp;
    int* tile_e;         // [max_tiles]: expert, or -1
    int* tile_g0;        // first row group
    int* tile_ng;        // row groups present
    int* status;         // 1 when a pick is outside 0..E-1 (those rows are dropped)
};

constexpr int SORT_MAX_E = 4096;

__global__ void __launch_bounds__(1024) sort_k(const Sort a) {
    __shared__ int cnt[SORT_MAX_E];
    __shared__ int fill[SORT_MAX_E];
    const int R = a.n_used * a.T;
    for (int e = threadIdx.x; e < a.E; e += blockDim.x) cnt[e] = 0;
    for (int p = threadIdx.x; p < a.rows_p; p += blockDim.x) a.rmap[p] = -1;
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int e = a.ids[(int64_t)(r / a.n_used) * a.ids_stride + r % a.n_used];
        if (e >= 0 && e < a.E) atomicAdd(&cnt[e], 1);
        else atomicExch(a.status, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int off = 0, tile = 0;
        for (int e = 0; e < a.E; ++e) {
            const int c = cnt[e];
            fill[e] = off;
            for (int r0 = 0; r0 < c; r0 += a.TT) {
                a.tile_e[tile] = e;
                a.tile_g0[tile] = (off + r0) / 8;
                a.tile_ng[tile] = (min(a.TT, c - r0) + 7) / 8;
                ++tile;
            }
            off += (c + 7) / 8 * 8;
        }
        for (; tile < a.max_tiles; ++tile) a.tile_e[tile] = -1;
    }
    __syncthreads();
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int e = a.ids[(int64_t)(r / a.n_used) * a.ids_stride + r % a.n_used];
        if (e < 0 || e >= a.E) continue;
        const int p = atomicAdd(&fill[e], 1);
        a.rmap[p] = r;
        a.rexp[p] = e;
    }
}

// ---- GEMM -----------------------------------------------------------------------------------------------------------

constexpr int W5 = 8;
constexpr int RED5 = 132;
constexpr int SMEM_SM = 102400;
constexpr int SMEM_CTA = 101376 - 64;

template <int K, int TT, int CK, int CPS>
struct Tile8 {
    static constexpr int WORDS = 8 * K;
    static constexpr int CODE_W = W5 * CK * WORDS;
    static constexpr int STAGE = CODE_W + TT / 8 * CK * 32;  // + activations [group][pair][64]
    static constexpr int STAGE_BYTES = STAGE * 4;
    static constexpr int fit() {
        for (int s = 4; s >= 2; --s)
            if (CPS * ((s * STAGE_BYTES + 255) / 256 * 256 + 1024) <= SMEM_SM && s * STAGE_BYTES <= SMEM_CTA) return s;
        return 2;
    }
    static constexpr int S = fit();
    static constexpr int SMEM = S * STAGE_BYTES > 32 * RED5 * 4 ? S * STAGE_BYTES : 32 * RED5 * 4;
    static_assert(SMEM <= SMEM_CTA, "stages");
};

struct P8 {
    const uint32_t* codes;
    int kt, nt;
    int64_t sk, sn;
    const uint32_t* xq;
    const float* xs;
    const int* xsum;
    int rows, groups;  // dense: rows; experts: padded rows
    int kb, splits;
    float* part;
    uint32_t mult;
    const float* post;
    int had;  // fused output side: 0 none, 1 128-point, 2 64-point (Lamplight 0410)
    float* out;
    int64_t out_stride;
    // experts
    const int* tile_e;
    const int* tile_g0;
    const int* tile_ng;
    const int* rmap;
    const int* rexp;
    int64_t expert_words;  // code words between experts
    int64_t post_stride;
    int* counters;  // [tiles][column blocks] split arrivals (nullptr: reduce8 launch)
};

__device__ __forceinline__ int arrive8(int* counter) {  // gpu-scope acquire-release add: the previous count
    int prev;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
    return prev;
}

__device__ __forceinline__ void row_scales8(const float* post, int had, int o0, int nv, float (&scale)[4]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int o = lane + 32 * m;
        scale[m] = (had == 1 ? 0.08838834764831845f : had == 2 ? 0.125f : 1.f) *
                   (post != nullptr && o < nv ? __ldg(post + o0 + o) : 1.f);
    }
}

// v: the row's 128 sums less 126 S; the optional Hadamard, the scales, the store to output row `orow`
__device__ __forceinline__ void finish8(const P8& a, float (&v)[4], const float (&scale)[4], int t, int64_t orow, int o0,
                                        int nv) {
    const int lane = threadIdx.x % 32;
    if (a.had == 1) tq::hadamard128(v, lane);
    else if (a.had == 2) tq::hadamard64(v, lane);  // N % 128 == 64: the last block's second half is never stored
    const float sc = __ldg(a.xs + t);
#pragma unroll
    for (int m = 0; m < 4; ++m)
        if (lane + 32 * m < nv) a.out[orow * a.out_stride + o0 + lane + 32 * m] = v[m] * scale[m] * sc;
}

__global__ void __launch_bounds__(256) reduce8(const P8 a) {
    const int lane = threadIdx.x % 32, cbs = (a.nt + W5 - 1) / W5;
    const int64_t item = (int64_t)blockIdx.x * 8 + threadIdx.x / 32;
    if (item >= (int64_t)a.rows * cbs) return;
    const int t = static_cast<int>(item / cbs), o0 = static_cast<int>(item % cbs) * 128;
    int64_t orow = t;
    const float* post = a.post;
    if (a.rmap != nullptr) {
        const int r = a.rmap[t];
        if (r < 0) return;
        orow = r;
        if (post != nullptr) post += (int64_t)a.rexp[t] * a.post_stride;
    }
    const int n = a.nt * 16, nv = min(128, n - o0);
    const size_t step = (size_t)a.rows * n;
    const float off = 126.f * (float)__ldg(a.xsum + t);
    float v[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int o = lane + 32 * m;
        float sum = 0.f;
        if (o < nv) {
            const float* p = a.part + (size_t)t * n + o0 + o;
            for (int s = 0; s < a.splits; ++s) sum += __ldcg(p + s * step);
        }
        v[m] = sum - off;
    }
    float scale[4];
    row_scales8(post, a.had, o0, nv, scale);
    finish8(a, v, scale, t, orow, o0, nv);
}

template <int K, int TT, int CK, int CPS>
__global__ void __launch_bounds__(32 * W5, CPS) gemm8_k(const P8 a) {
    using T8 = Tile8<K, TT, CK, CPS>;
    constexpr int WORDS = T8::WORDS, CODE_W = T8::CODE_W, STAGE = T8::STAGE, S = T8::S;
    constexpr int GT = TT / 8, CP = CK / 2;
    extern __shared__ __align__(16) uint32_t sm[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tb = blockIdx.x, cb = blockIdx.y, split = blockIdx.z, j0 = cb * W5;
    int g0 = tb * GT, rg = min(GT, a.groups - g0);
    const uint32_t* codes = a.codes;
    const float* post = a.post;
    if (a.tile_e != nullptr) {
        const int e = a.tile_e[tb];
        if (e < 0) return;
        g0 = a.tile_g0[tb];
        rg = a.tile_ng[tb];
        codes += (int64_t)e * a.expert_words;
        if (post != nullptr) post += (int64_t)e * a.post_stride;
    }
    const bool active = j0 + warp < a.nt;
    const int c0 = split * a.kb / CK, nch = min(a.kb, a.kt - split * a.kb) / CK;
    constexpr int UT = CK * WORDS / 4, UC = W5 * UT, NC = (UC + 32 * W5 - 1) / (32 * W5);
    constexpr int UA = CK * 8, NA = GT * UA / (32 * W5);
    static_assert(GT * UA % (32 * W5) == 0 && (CK == 4 || CK == 8), "stage copies");
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t* csrc[NC];
    uint32_t cdst[NC];
    bool cok[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int u = threadIdx.x + 32 * W5 * i, w = u / UT, uu = u % UT, d = uu / (2 * K), word = 4 * (uu % (2 * K));
        cok[i] = u < UC && j0 + w < a.nt;
        csrc[i] = codes + ((int64_t)d * a.sk + (int64_t)(j0 + w) * a.sn) * WORDS + word;
        cdst[i] = base + 4 * (w * CK * WORDS + 4 * uu);
    }
    const int64_t cstep = (int64_t)CK * a.sk * WORDS;
    int asrc[NA];
    uint32_t adst[NA];
    bool aok[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int u = threadIdx.x + 32 * W5 * i, r = u / UA, w = u % UA;
        aok[i] = r < rg;
        asrc[i] = (g0 + r) * 256 + 4 * w;
        adst[i] = base + 4 * (CODE_W + r * CK * 32 + 4 * w);
    }
    const size_t xstep = (size_t)a.groups * 256;
    auto issue = [&](int cl, int st) {
        const int c = c0 + cl;
        const uint32_t off = 4u * STAGE * st;
#pragma unroll
        for (int i = 0; i < NC; ++i)
            if (cok[i]) tq::cp16s(cdst[i] + off, csrc[i] + c * cstep);
        const uint32_t* xc = a.xq + (size_t)(c * CK / 8) * xstep + (c * CK % 8) * 32;
#pragma unroll
        for (int i = 0; i < NA; ++i)
            if (aok[i]) tq::cp16s(adst[i] + off, xc + asrc[i]);
    };
#pragma unroll 1
    for (int s = 0; s < S - 1; ++s) {
        if (s < nch) issue(s, s);
        tq::cp_commit();
    }
    const tq::Plan<K> plan(lane);
    int acc[GT][4];
#pragma unroll
    for (int r = 0; r < GT; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][e] = 0;
    auto kloop = [&](auto full) {
        constexpr bool FULL = decltype(full)::value;
        auto dec = [&](const uint32_t* tw, int d, uint32_t& p0, uint32_t& p1) {
            uint32_t w[2 * tq::Plan<K>::ANCH];
#pragma unroll
            for (int x = 0; x < tq::Plan<K>::ANCH; ++x) {
                w[2 * x] = tw[d * WORDS + plan.lo[x]];
                w[2 * x + 1] = tw[d * WORDS + plan.hi[x]];
            }
            decode_u8<K>(w, plan, a.mult, p0, p1);
        };
#pragma unroll 1
        for (int c = 0, cur = 0, next = S - 1; c < nch; ++c) {
            tq::cp_wait<S - 2>();
            __syncthreads();
            if (c + S - 1 < nch) issue(c + S - 1, next);
            tq::cp_commit();
            const uint32_t* st = sm + cur * STAGE;
            cur = cur + 1 == S ? 0 : cur + 1;
            next = next + 1 == S ? 0 : next + 1;
            if (!active) continue;
            const uint32_t* tw = st + warp * CK * WORDS;
            const uint2* xb = reinterpret_cast<const uint2*>(st + CODE_W) + lane;
            uint32_t af[4];
            dec(tw, 0, af[0], af[1]);
            dec(tw, 1, af[2], af[3]);
#pragma unroll
            for (int pp = 0; pp < CP; ++pp) {
                uint32_t an[4];
                if (pp + 1 < CP) {
                    dec(tw, 2 * pp + 2, an[0], an[1]);
                    dec(tw, 2 * pp + 3, an[2], an[3]);
                }
#pragma unroll
                for (int r = 0; r < GT; ++r)
                    if (FULL || r < rg) {
                        const uint2 bb = xb[(r * CP + pp) * 32];
                        mma_u8s8(acc[r], af, bb.x, bb.y);
                    }
                if (pp + 1 < CP) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) af[e] = an[e];
                }
            }
        }
    };
    if (rg == GT) kloop(std::true_type{});
    else kloop(std::false_type{});
    tq::cp_wait<0>();
    const int n = a.nt * 16, o0 = cb * 128, nv = min(128, n - o0);
    float scale[4];
    row_scales8(post, a.had, o0, nv, scale);
    const bool split_out = a.splits > 1;
    float* part = split_out ? a.part + (size_t)split * a.rows * n + o0 : nullptr;
    float* red = reinterpret_cast<float*>(sm);
    const int t0 = g0 * 8, nrows = rg * 8;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < TT / 32; ++p) {
#pragma unroll
        for (int r = 0; r < GT; ++r) {
            if (r / 4 != p) continue;
            const int tl = (r % 4) * 8 + 2 * (lane & 3), ol = warp * 16 + (lane >> 2);
            // the offset 126 S per token, in exact integers, unless the splits' reduction takes it
            int o0s = 0, o1s = 0;
            if (!split_out && r < rg) {
                o0s = 126 * __ldg(a.xsum + t0 + 8 * r + 2 * (lane & 3));
                o1s = 126 * __ldg(a.xsum + t0 + 8 * r + 2 * (lane & 3) + 1);
            }
            red[tl * RED5 + ol] = (float)(acc[r][0] - o0s);
            red[(tl + 1) * RED5 + ol] = (float)(acc[r][1] - o1s);
            red[tl * RED5 + ol + 8] = (float)(acc[r][2] - o0s);
            red[(tl + 1) * RED5 + ol + 8] = (float)(acc[r][3] - o1s);
        }
        __syncthreads();
        for (int tl = warp; tl < 32; tl += W5) {
            const int tr = p * 32 + tl;
            if (tr >= nrows) break;
            const int t = t0 + tr;
            if (t >= a.rows) break;
            int64_t orow = t;
            if (a.rmap != nullptr) {
                const int rr = a.rmap[t];
                if (rr < 0) continue;
                orow = rr;
            }
            float v[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) v[m] = red[tl * RED5 + lane + 32 * m];
            if (part != nullptr) {
#pragma unroll
                for (int m = 0; m < 4; ++m)
                    if (lane + 32 * m < nv) part[(size_t)t * n + lane + 32 * m] = v[m];
            } else {
                finish8(a, v, scale, t, orow, o0, nv);
            }
        }
        __syncthreads();
    }
    if (!split_out || a.counters == nullptr) return;
    // the last split of this (tile, column block) to arrive sums the splits in split order (as libtrellis' GEMV:
    // no reliance on dispatch order, no reduce launch); the barrier above orders the partial stores before the release
    __shared__ int last;
    if (threadIdx.x == 0) {
        __threadfence();
        last = arrive8(a.counters + (size_t)tb * gridDim.y + cb) == a.splits - 1;
    }
    __syncthreads();
    if (!last) return;
    const size_t step = (size_t)a.rows * n;
    for (int tr = warp; tr < nrows; tr += W5) {
        const int t = t0 + tr;
        if (t >= a.rows) break;
        int64_t orow = t;
        if (a.rmap != nullptr) {
            const int rr = a.rmap[t];
            if (rr < 0) continue;
            orow = rr;
        }
        const float off = 126.f * (float)__ldg(a.xsum + t);
        float v[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int o = lane + 32 * m;
            float sum = 0.f;
            if (o < nv) {
                const float* p = a.part + (size_t)t * n + o0 + o;
                for (int s2 = 0; s2 < a.splits; ++s2) sum += __ldcg(p + s2 * step);
            }
            v[m] = sum - off;
        }
        finish8(a, v, scale, t, orow, o0, nv);
    }
}

// T64X4 (Lamplight 0410): 64 rows, 4 k-tiles a chunk, for K % 128 == 64 (chunks of 8 k-tiles would end past K)
enum Tiling { T64X8 = 0, T128X8 = 1, T128X4 = 2, T64X4 = 3 };

template <int K, int TT, int CK, int CPS>
cudaError_t launch_t(const P8& a, int tiles, cudaStream_t s) {
    using T8 = Tile8<K, TT, CK, CPS>;
    static std::atomic<bool> configured[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaError_t e = cudaFuncSetAttribute(gemm8_k<K, TT, CK, CPS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             T8::SMEM);
        if (e == cudaSuccess)
            e = cudaFuncSetAttribute(gemm8_k<K, TT, CK, CPS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e != cudaSuccess) return e;
        configured[dev].store(true, std::memory_order_release);
    }
    const dim3 grid(tiles, (a.nt + W5 - 1) / W5, a.splits);
    gemm8_k<K, TT, CK, CPS><<<grid, dim3(32 * W5), T8::SMEM, s>>>(a);
    if (a.splits > 1 && a.counters == nullptr) {
        const int64_t items = (int64_t)a.rows * ((a.nt + W5 - 1) / W5);
        reduce8<<<(unsigned)((items + 7) / 8), 256, 0, s>>>(a);
    }
    return cudaGetLastError();
}

int tile_rows(int tiling) { return tiling == T64X8 || tiling == T64X4 ? 64 : 128; }

template <int K>
cudaError_t launch_k(const P8& a, int tiling, int tiles, cudaStream_t s) {
    if (tiling == T128X4) return launch_t<K, 128, 4, 2>(a, tiles, s);
    if (tiling == T128X8) return launch_t<K, 128, 8, 1>(a, tiles, s);
    if (tiling == T64X4) return launch_t<K, 64, 4, 2>(a, tiles, s);
    return launch_t<K, 64, 8, 2>(a, tiles, s);
}

// tq_gemm's choice (fitted there on 188 SMs for its kernel; the same trade of rows per CTA against CTAs per SM)
// extra: tiles beyond the rows' own (experts: one partial tile an expert used)
int pick_tiling(int rows, int nt, int splits, int extra = 0) {
    const int cbs = (nt + W5 - 1) / W5, sms = tq::device_sms();
    const int c128 = cbs * ((rows + 127) / 128 + extra) * splits, c64 = cbs * ((rows + 63) / 64 + extra) * splits;
    auto load = [&](int ctas, float pair, float single) {
        const int n = (ctas + sms - 1) / sms;
        return (float)(n / 2) * pair + (float)(n % 2) * single;
    };
    const float t_c8 = (float)((c128 + sms - 1) / sms), t_x2 = load(c128, 1.8f, 1.03f), t_64 = load(c64, 1.1f, 0.6f);
    if (t_64 < t_x2 && t_64 < t_c8) return T64X8;
    return t_c8 < t_x2 ? T128X8 : T128X4;
}

constexpr int MAX_SPLITS = 16;

// rows: the rows that carry work (experts: the picks), for the split choice
int split_count(int kt, int nt, int rows, int* kb, int extra = 0) {
    const int64_t base = (int64_t)((nt + W5 - 1) / W5) * ((rows + 63) / 64 + extra);
    // about fill CTAs an SM in all (run 9: 2, as tq_gemm, left one CTA an SM at 33-128 rows); LAMPLIGHT_TRELLIS_I8_FILL for tests
    static const int fill = [] {
        const char* e = getenv("LAMPLIGHT_TRELLIS_I8_FILL");
        const int v = e ? atoi(e) : 4;
        return v >= 1 && v <= 16 ? v : 4;
    }();
    int s = (int)std::min<int64_t>(MAX_SPLITS, fill * tq::device_sms() / base);
    s = std::min(s, kt / 32);
    if (s < 1) s = 1;
    *kb = ((kt + s - 1) / s + 7) / 8 * 8;
    return (kt + *kb - 1) / *kb;
}

struct Layout {
    size_t xq, xs, xsum, rmap, rexp, tile_e, tile_g0, tile_ng, status, part, counters, total;
    int kb, splits, rows_p, groups, max_tiles, tiling, direct, n_counters;
};

constexpr int DIRECT_MAX = 32;  // picks

// LAMPLIGHT_TRELLIS_I8_FUSED_SUM=1: the splits summed by the last split of each tile instead of a reduce launch
// (run 11: no gain anywhere, and 17408 -> 5120 at 128 tokens 129-138 us against 96-106, one block summing 16 splits)
bool fused_sum() {
    static const bool v = [] {
        const char* e = getenv("LAMPLIGHT_TRELLIS_I8_FUSED_SUM");
        return e != nullptr && atoi(e) == 1;
    }();
    return v;
}

// LAMPLIGHT_TRELLIS_I8_OLD=1 (tests): run 10's plan, experts tiled and split as if their picks were one dense block
// (run 11: 64 tokens 104-114 us that way, 54-63 by tiles)
bool old_plan() {
    static const bool v = [] {
        const char* e = getenv("LAMPLIGHT_TRELLIS_I8_OLD");
        return e != nullptr && atoi(e) == 1;
    }();
    return v;
}

// R rows (experts: picks), E experts (0: dense)
Layout layout(int K, int N, int R, int E) {
    Layout l;
    const int used = E ? std::min(E, R) : 0;
    // run 10: 512 picks of 64 experts (about 8 each) planned as one block of 512 rows took 128-row tiles at one CTA an
    // SM and 10 splits; each expert's partial tile counts too
    const int extra = old_plan() ? 0 : used;
    l.splits = split_count(K / 16, N / 16, R, &l.kb, extra);
    l.direct = E > 0 && R <= DIRECT_MAX;
    if (l.direct) {
        // every pick its own tile of one row: no sort launch (run 9: 1-4 tokens were launch-bound)
        l.rows_p = 8 * R;
        l.tiling = T64X8;
        l.max_tiles = R;
    } else if (E == 0) {
        l.rows_p = (R + 7) / 8 * 8;
        l.tiling = pick_tiling(R, N / 16, l.splits);
        l.max_tiles = (R + tile_rows(l.tiling) - 1) / tile_rows(l.tiling);
    } else {
        l.rows_p = (R + 7 * used + 7) / 8 * 8;
        l.tiling = pick_tiling(R, N / 16, l.splits, extra);
        l.max_tiles = (R + tile_rows(l.tiling) - 1) / tile_rows(l.tiling) + used;
    }
    if (K % 128) l.tiling = tile_rows(l.tiling) == 64 ? T64X4 : T128X4;  // Lamplight 0410: chunks of 4 k-tiles
    l.groups = l.rows_p / 8;
    size_t o = 0;
    auto take = [&](size_t bytes) {
        const size_t at = o;
        o += align256(bytes);
        return at;
    };
    l.xq = take((size_t)((K + 127) / 128) * l.groups * 1024);
    l.xs = take((size_t)l.rows_p * 4);
    l.xsum = take((size_t)l.rows_p * 4);
    l.rmap = E ? take((size_t)l.rows_p * 4) : 0;
    l.rexp = E ? take((size_t)l.rows_p * 4) : 0;
    l.tile_e = E ? take((size_t)l.max_tiles * 4) : 0;
    l.tile_g0 = E ? take((size_t)l.max_tiles * 4) : 0;
    l.tile_ng = E ? take((size_t)l.max_tiles * 4) : 0;
    l.status = E ? take(4) : 0;
    l.part = l.splits > 1 ? take((size_t)l.splits * l.rows_p * N * 4) : o;
    l.n_counters = l.splits > 1 && fused_sum() ? l.max_tiles * ((N / 16 + W5 - 1) / W5) : 0;
    l.counters = l.n_counters ? take((size_t)l.n_counters * 4) : o;
    l.total = o;
    return l;
}

int run(const tq_matrix* m, const float* x, int64_t x_stride, int R, float* out, int64_t out_stride, const float* pre,
        const float* post, int flags, const tq_experts* ex, void* ws, size_t ws_bytes, cudaStream_t s) {
    if (tq::device_cc() < 80) return tq::fail(TQ_E_ARCH, "tq_gemm_i8: needs sm_80 or newer (mma.sync m16n8k32 int8)");
    if ((m->N / 16 + W5 - 1) / W5 > 65535) return tq::fail(TQ_E_ARG, "tq_gemm_i8: N above 8,388,480");
    const int E = ex ? ex->n_expert : 0;
    if (E > SORT_MAX_E) return tq::fail(TQ_E_ARG, "tq_gemm_i8_experts: more than 4096 experts");
    const Layout l = layout(m->K, m->N, R, E);
    if (ws == nullptr || ws_bytes < l.total || reinterpret_cast<uintptr_t>(ws) % 256)
        return tq::fail(TQ_E_WORKSPACE, "tq_gemm_i8: workspace smaller than tq_gemm_i8_workspace_bytes");
    char* w = static_cast<char*>(ws);
    const int K = m->K;
    int* rmap = E ? reinterpret_cast<int*>(w + l.rmap) : nullptr;
    int* rexp = E ? reinterpret_cast<int*>(w + l.rexp) : nullptr;
    if (E && !l.direct) {
        Sort so;
        so.ids = ex->ids, so.ids_stride = ex->ids_stride, so.n_used = ex->n_used, so.T = ex->T, so.E = E;
        so.TT = tile_rows(l.tiling), so.rows_p = l.rows_p, so.max_tiles = l.max_tiles;
        so.rmap = rmap, so.rexp = rexp;
        so.tile_e = reinterpret_cast<int*>(w + l.tile_e);
        so.tile_g0 = reinterpret_cast<int*>(w + l.tile_g0);
        so.tile_ng = reinterpret_cast<int*>(w + l.tile_ng);
        so.status = reinterpret_cast<int*>(w + l.status);
        sort_k<<<1, 1024, 0, s>>>(so);
        if (cudaError_t e = cudaGetLastError()) return tq::check(e, "tq_gemm_i8 sort launch");
    }
    Pro p;
    p.x = x, p.x_stride = x_stride, p.K = K, p.pre = pre, p.had = (flags & TQ_HAD128_IN) ? 1 : (flags & TQ_HAD64_IN) ? 2 : 0;
    p.s16 = static_cast<const __half*>(m->block_scale);
    p.xq = reinterpret_cast<uint32_t*>(w + l.xq);
    p.xs = reinterpret_cast<float*>(w + l.xs);
    p.xsum = reinterpret_cast<int*>(w + l.xsum);
    p.groups = l.groups;
    p.buf = (size_t)K * 5 <= (size_t)PRO_SMEM ? 1 : 0;
    p.rmap = rmap, p.rexp = rexp;
    p.n_used = ex ? ex->n_used : 1, p.n_x = ex ? ex->n_x : 1;
    p.x_slot = ex ? ex->x_slot_stride : 0, p.x_tok = ex ? ex->x_tok_stride : 0;
    p.pre_stride = ex ? ex->pre_stride : 0, p.s16_stride = ex ? ex->s16_stride : 0;
    p.direct = l.direct, p.n_expert = E;
    p.ids = ex ? ex->ids : nullptr, p.ids_stride = ex ? ex->ids_stride : 0;
    p.wmap = rmap, p.wexp = rexp;
    p.tile_e = E ? reinterpret_cast<int*>(w + l.tile_e) : nullptr;
    p.tile_g0 = E ? reinterpret_cast<int*>(w + l.tile_g0) : nullptr;
    p.tile_ng = E ? reinterpret_cast<int*>(w + l.tile_ng) : nullptr;
    p.counters = l.n_counters ? reinterpret_cast<int*>(w + l.counters) : nullptr;
    p.n_counters = l.n_counters;
    const size_t psm = (p.buf ? (size_t)K * 4 : 0) + (size_t)K;
    if (psm > 48 * 1024) return tq::fail(TQ_E_ARG, "tq_gemm_i8: K above 49,152");
    // dense rows past R (to the group's 8) are never stored; the GEMM's last group reads their bytes and drops them
    prologue_i8<<<l.direct ? R : E ? l.rows_p : R, 256, psm, s>>>(p);
    if (cudaError_t e = cudaGetLastError()) return tq::check(e, "tq_gemm_i8 prologue launch");
    P8 a;
    a.codes = static_cast<const uint32_t*>(m->codes);
    a.kt = K / 16, a.nt = m->N / 16, a.sk = m->tile_stride_k, a.sn = m->tile_stride_n;
    a.xq = p.xq, a.xs = p.xs, a.xsum = p.xsum;
    a.rows = E ? l.rows_p : R, a.groups = l.groups;
    a.kb = l.kb, a.splits = l.splits, a.part = reinterpret_cast<float*>(w + l.part);
    a.mult = m->mult, a.post = post, a.had = (flags & TQ_HAD128_OUT) ? 1 : (flags & TQ_HAD64_OUT) ? 2 : 0;
    a.out = out, a.out_stride = out_stride;
    a.tile_e = E ? reinterpret_cast<const int*>(w + l.tile_e) : nullptr;
    a.tile_g0 = E ? reinterpret_cast<const int*>(w + l.tile_g0) : nullptr;
    a.tile_ng = E ? reinterpret_cast<const int*>(w + l.tile_ng) : nullptr;
    a.rmap = rmap, a.rexp = rexp;
    a.expert_words = ex ? ex->expert_words : 0, a.post_stride = ex ? ex->post_stride : 0;
    a.counters = l.n_counters ? reinterpret_cast<int*>(w + l.counters) : nullptr;
    cudaError_t e;
    switch (m->bits) {
        case 1: e = launch_k<1>(a, l.tiling, l.max_tiles, s); break;
        case 2: e = launch_k<2>(a, l.tiling, l.max_tiles, s); break;
        case 3: e = launch_k<3>(a, l.tiling, l.max_tiles, s); break;
        case 4: e = launch_k<4>(a, l.tiling, l.max_tiles, s); break;
        case 5: e = launch_k<5>(a, l.tiling, l.max_tiles, s); break;
        default: e = launch_k<6>(a, l.tiling, l.max_tiles, s); break;
    }
    return tq::check(e, "tq_gemm_i8 launch");
}

// Lamplight 0410: one fused side each way, each dividing its dimension
int check_sides(const tq_matrix* m, int flags, const char* fn) {
    char msg[160];
    const char* bad = nullptr;
    if ((flags & TQ_HAD128_IN) && (flags & TQ_HAD64_IN)) bad = "one input side (TQ_HAD128_IN or TQ_HAD64_IN)";
    else if ((flags & TQ_HAD128_OUT) && (flags & TQ_HAD64_OUT)) bad = "one output side (TQ_HAD128_OUT or TQ_HAD64_OUT)";
    else if ((flags & TQ_HAD128_IN) && m->K % 128) bad = "TQ_HAD128_IN needs K % 128 == 0";
    else if ((flags & TQ_HAD128_OUT) && m->N % 128) bad = "TQ_HAD128_OUT needs N % 128 == 0";
    else if ((flags & TQ_HAD64_OUT) && m->N % 64) bad = "TQ_HAD64_OUT needs N % 64 == 0";
    if (bad == nullptr) return 0;
    snprintf(msg, sizeof msg, "%s: %s", fn, bad);
    return tq::fail(TQ_E_ARG, msg);
}

}  // namespace

extern "C" {
size_t tq_gemm_i8_workspace_bytes(int K, int N, int rows, int n_expert) {
    if (K <= 0 || N <= 0 || K % 64 || N % 16 || rows < 1 || n_expert < 0) return 0;
    return layout(K, N, rows, n_expert).total;
}

int tq_gemm_i8(const tq_matrix* m, const float* x, int64_t x_stride, int rows, float* out, int64_t out_stride,
               const float* pre, const float* post, int flags, void* ws, size_t ws_bytes, void* stream) {
    if (int e = tq::check_matrix(m, 64, "tq_gemm_i8")) return e;
    if (int e = check_sides(m, flags, "tq_gemm_i8")) return e;
    if (rows < 1 || x == nullptr || out == nullptr || x_stride < m->K || out_stride < m->N)
        return tq::fail(TQ_E_ARG, "tq_gemm_i8: rows >= 1, x and out with strides >= K and N");
    return run(m, x, x_stride, rows, out, out_stride, pre, post, flags, nullptr, ws, ws_bytes,
               static_cast<cudaStream_t>(stream));
}

int tq_gemm_i8_experts(const tq_matrix* m, const float* x, const tq_experts* ex, float* out, const float* pre,
                       const float* post, int flags, void* ws, size_t ws_bytes, void* stream) {
    if (int e = tq::check_matrix(m, 64, "tq_gemm_i8_experts")) return e;
    if (int e = check_sides(m, flags, "tq_gemm_i8_experts")) return e;
    if (ex == nullptr || ex->ids == nullptr || ex->n_used < 1 || ex->T < 1 || ex->n_expert < 1 || x == nullptr ||
        out == nullptr || (int64_t)ex->n_used * ex->T > (1 << 30))
        return tq::fail(TQ_E_ARG, "tq_gemm_i8_experts: picks, x and out");
    return run(m, x, 0, ex->n_used * ex->T, out, m->N, pre, post, flags, ex, ws, ws_bytes,
               static_cast<cudaStream_t>(stream));
}
}
