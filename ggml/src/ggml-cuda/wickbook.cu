// Lamplight 0304: a WickBook-coded linear on CUDA (ggml.h, ggml_wickbook_mul_mat; the Models project's FORMAT.md v1).
// The input is turned once (x' = H128 (sign * x) / sqrt(128), wb_rotate). Then:
//  - up to 8 tokens (one word at a time, short drafts): wb_mv3, the int8 GEMV (see there; the default);
//    LAMPLIGHT_WICKBOOK_CUDA_MV=v1 runs wb_mv, the first decode GEMV, =v2 wb_mv2 (lanes on input slots, x' in registers;
//    slower than v1 on an A40), LAMPLIGHT_WICKBOOK_CUDA_MV_ROWS=2|4|8 its rows a warp.
//  - longer batches (prompts): on NVIDIA sm_80+ wb_mmq, int8 tensor cores fed straight from the indices (see there; the
//    default); elsewhere, or with LAMPLIGHT_WICKBOOK_CUDA_MM=f16, the rows are decoded in chunks to whole-number f16
//    (exact: the entries are -127..127) and multiplied by x' in f16 with cuBLAS (f32 sums), or (=q8) to q8_0 with d = 1
//    and multiplied with MMQ, which rounds x' to q8_1 as for every quantized MUL_MAT; then each row is scaled.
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
    float r = xv;   // sign == nullptr: the input is turned already (ggml_wickbook_mul_mat_turned)
    if (sign) {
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
        r = v[i] * 0.08838834764831845f;
    }
    if (out) {
        out[t * K + k] = r;
    }
    if (out_h) {
        out_h[t * K + k] = __float2half(r);
    }
}

// The GEMV (the default). A block (8 warps) takes WB_ROWS rows of one tile and TT tokens: the tile's book goes to shared memory once,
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

// The GEMV, version 2 (LAMPLIGHT_WICKBOOK_CUDA_MV=v2; slower than wb_mv on an A40). A block (8 warps) takes 8 * RW rows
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

// ---- the fused int8 product for long batches (LAMPLIGHT_WICKBOOK_CUDA_MM=mmq; NVIDIA sm_80+) -------------------------
// No decoded copy of the weight: each warp builds its mma A fragments straight from the index stream. A 4-value entry
// is 4 int8 bytes, i.e. exactly one A register (no arithmetic at all past the index and the book lookup); a 2-value
// entry pair is one byte_perm. The input x' is rounded to int8 with one scale per 128 values a token (wb_rotate_q8),
// each 128-value chunk sums exactly in int32 over 4 mma steps and is scaled once.
// Because a sum over k does not care about order, the k order inside a 32-step is chosen to suit the stream: lane
// (g, q) of a warp takes values 32q .. 32q + 31 of each 128-chunk for its two rows (g and g + 8), which is one group of
// 8 indices (4-value books) or two (2-value books), `bits` bytes each, contiguous in the row's stream. Step s's
// registers: a0 / a2 = values 32q + 8s .. + 3 / 32q + 8s + 4 .. + 7 of row g, a1 / a3 the same of row g + 8; so the B
// fragment of token n is b0 / b1 = x'q[n][32q + 8s .. + 3] / [.. + 4 .. + 7], 8 contiguous bytes, and a lane's 4
// steps are its 32 contiguous bytes of the token (two 16-byte shared loads).
// A block: 128 rows (one tile, one book in shared memory) x BN tokens; 8 warps of 16 rows, each over all BN tokens.
// The input chunks (BN x 128 bytes + BN scales) come in by cp.async, two stages; each lane's next index groups are
// loaded into registers while this chunk multiplies.
constexpr int WB_QS = 128 + 16;  // shared row stride of an input chunk (conflict-free 16-byte loads)

static size_t wb_mmq_smem(int bn) {
    return 4096 * sizeof(uint32_t) + 2 * ((size_t) bn * WB_QS + (size_t) bn * sizeof(float));
}

// x'q[t][k] = round(x'[t][k] / d), d = max |x'| / 127 over each 128 (x' = H128 (sign x) / sqrt(128), as wb_rotate)
static __global__ void wb_rotate_q8(const float * __restrict__ x, int64_t x_stride, const int8_t * __restrict__ sign,
                                    int8_t * __restrict__ xq, float * __restrict__ xd, int K, int64_t first) {
    __shared__ float v[WB_TILE];
    __shared__ float wm[WB_TILE / WARP_SIZE];
    const int i = threadIdx.x;
    const int k = blockIdx.x * WB_TILE + i;
    const int64_t t = blockIdx.y;
    const float xv = x[(first + t) * x_stride + k];
    float r = xv;   // sign == nullptr: the input is turned already
    if (sign) {
        v[i] = sign[k] < 0 ? -xv : xv;
#pragma unroll
        for (int h = 1; h < WB_TILE; h *= 2) {
            __syncthreads();
            const int j = i ^ h;
            const float a = v[i], b = v[j];
            __syncthreads();
            v[i] = (i & h) ? b - a : a + b;
        }
        r = v[i] * 0.08838834764831845f;
    }
    float m = warp_reduce_max(fabsf(r));
    if (i % WARP_SIZE == 0) {
        wm[i / WARP_SIZE] = m;
    }
    __syncthreads();
    m = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    const float d = m / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    xq[t * K + k] = (int8_t) __float2int_rn(r * id);
    if (i == 0) {
        xd[t * (K / WB_TILE) + blockIdx.x] = d;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define WB_MMQ_ARCH 1
#endif

#ifdef WB_MMQ_ARCH
static __device__ __forceinline__ void wb_cp16(void * smem, const void * gmem) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(gmem));
}

// two 2-value entries as one register: bytes (ea's two, eb's two)
static __device__ __forceinline__ uint32_t wb_pair(const uint32_t * bk, uint32_t ea, uint32_t eb) {
    return __byte_perm(bk[ea >> 1], bk[eb >> 1], ((ea & 1) ? 0x0032u : 0x0010u) | ((eb & 1) ? 0x7600u : 0x5400u));
}

// a lane's 16 A registers of one chunk (4 steps x a0..a3) from its rows' index groups q[row][group][3]
template <int DIM>
static __device__ __forceinline__ void wb_frag(const uint32_t * bk, const uint32_t (&q)[2][4 / DIM][3], int bits, uint32_t (&A)[4][4]) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // h: row g (a0, a2) or g + 8 (a1, a3)
            if (DIM == 4) {
                A[s][h]     = bk[wb_index(q[h][0][0], q[h][0][1], q[h][0][2], 2 * s,     bits)];
                A[s][h + 2] = bk[wb_index(q[h][0][0], q[h][0][1], q[h][0][2], 2 * s + 1, bits)];
            } else {
                const int g = s >> 1, i = 4 * (s & 1);
                const uint32_t * w = q[h][g];
                A[s][h]     = wb_pair(bk, wb_index(w[0], w[1], w[2], i,     bits), wb_index(w[0], w[1], w[2], i + 1, bits));
                A[s][h + 2] = wb_pair(bk, wb_index(w[0], w[1], w[2], i + 2, bits), wb_index(w[0], w[1], w[2], i + 3, bits));
            }
        }
    }
}

template <int DIM>
static __device__ __forceinline__ void wb_groups(const uint8_t * idx, const int64_t (&rowstart)[2], const bool (&ok)[2], int c,
                                                 int tig, int bits, uint32_t (&q)[2][4 / DIM][3]) {
    constexpr int G = 4 / DIM;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (ok[h]) {
                // chunk c of the row: 128 / DIM indices, G * 4 groups of 8; this lane's are groups G * tig + g
                const int64_t a = rowstart[h] + ((int64_t) c * 4 * G + G * tig + g) * bits;
                wb_group(idx, a, bits, q[h][g][0], q[h][g][1], q[h][g][2]);
            } else {
                q[h][g][0] = q[h][g][1] = q[h][g][2] = 0u;
            }
        }
    }
}

template <int DIM, int BN>
static __device__ __forceinline__ void wb_mmq_body(const uint8_t * __restrict__ idx, const uint32_t * bk, int bits,
        const int64_t (&rowstart)[2], const bool (&ok)[2], const int8_t * __restrict__ xq, const float * __restrict__ xd,
        int8_t * Xs, float * Xd, int K, int T, int tok0, float (&acc)[BN / 8][4]) {
    constexpr int NT8 = BN / 8;
    const int lane = threadIdx.x % WARP_SIZE;
    const int gid = lane >> 2, tig = lane & 3;
    const int nc = K / WB_TILE;
    // stage loader: the chunk's BN x 128 input bytes (16 a copy) and BN scales
    auto load = [&](int c, int st) {
        int8_t * xs = Xs + st * (BN * WB_QS);
        for (int e = threadIdx.x; e < BN * 8; e += blockDim.x) {
            const int tk = e >> 3, part = e & 7;
            const int t = min(tok0 + tk, T - 1);  // past the last token: a copy of it, never stored
            wb_cp16(xs + tk * WB_QS + 16 * part, xq + (int64_t) t * K + (int64_t) c * WB_TILE + 16 * part);
        }
        for (int e = threadIdx.x; e < BN; e += blockDim.x) {
            Xd[st * BN + e] = tok0 + e < T ? xd[(int64_t) (tok0 + e) * nc + c] : 0.0f;
        }
        asm volatile("cp.async.commit_group;");
    };
    uint32_t q[2][4 / DIM][3], qn[2][4 / DIM][3];
    wb_groups<DIM>(idx, rowstart, ok, 0, tig, bits, q);
    load(0, 0);
    for (int c = 0; c < nc; ++c) {
        const int st = c & 1;
        if (c + 1 < nc) {
            load(c + 1, st ^ 1);
            wb_groups<DIM>(idx, rowstart, ok, c + 1, tig, bits, qn);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        uint32_t A[4][4];
        wb_frag<DIM>(bk, q, bits, A);
        const int8_t * xs = Xs + st * (BN * WB_QS);
        const float * xdd = Xd + st * BN;
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
            const int8_t * b = xs + (8 * nt + gid) * WB_QS + 32 * tig;
            const uint4 B0 = *(const uint4 *) b, B1 = *(const uint4 *) (b + 16);
            const uint32_t Bw[8] = {B0.x, B0.y, B0.z, B0.w, B1.x, B1.y, B1.z, B1.w};
            int ci[4] = {0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                             : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3])
                             : "r"(A[s][0]), "r"(A[s][1]), "r"(A[s][2]), "r"(A[s][3]), "r"(Bw[2 * s]), "r"(Bw[2 * s + 1]));
            }
            const float2 d = *(const float2 *) (xdd + 8 * nt + 2 * tig);
            // |ci| <= 128 * 127 * 127 < 2^22: int to float by the 1.5 * 2^23 trick (no quarter-rate I2F)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float f = __int_as_float(ci[e] + 0x4B400000) - 12582912.0f;
                acc[nt][e] += (e & 1 ? d.y : d.x) * f;
            }
        }
        __syncthreads();  // the stage is refilled next round
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int g = 0; g < 4 / DIM; ++g)
#pragma unroll
                for (int w = 0; w < 3; ++w) q[h][g][w] = qn[h][g][w];
    }
}
#endif // WB_MMQ_ARCH

template <int BN>
static __global__ void __launch_bounds__(256) wb_mmq(const uint8_t * __restrict__ idx, const int8_t * __restrict__ book,
        const int32_t * __restrict__ meta, const half * __restrict__ rs, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ dst, int K, int N, int T) {
#ifdef WB_MMQ_ARCH
    extern __shared__ __align__(16) uint32_t wb_smem[];
    uint32_t * bk = wb_smem;
    int8_t * Xs = (int8_t *) (bk + 4096);
    float * Xd = (float *) (Xs + 2 * BN * WB_QS);
    const int tok0 = blockIdx.x * BN;   // token tiles fastest: blocks running together share a row tile's indices in L2
    const int row0 = blockIdx.y * WB_TILE;
    const wb_tile tl = wb_read_tile(meta, row0 / WB_TILE);
    const int nwords = ((1 << tl.bits) * tl.dim) >> 2;
    const uint32_t * bw = (const uint32_t *) (book + tl.boff);
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        bk[i] = bw[i];
    }
    // (the first stage's barrier orders these writes before any lookup)
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int gid = lane >> 2, tig = lane & 3;
    const int64_t rowbytes = (int64_t) (K / tl.dim) * tl.bits / 8;
    int64_t rowstart[2];
    bool ok[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = 16 * warp + gid + 8 * h;  // row within the tile
        ok[h] = row0 + r < N;
        rowstart[h] = (int64_t) tl.ioff + (int64_t) r * rowbytes;
    }
    float acc[BN / 8][4];
#pragma unroll
    for (int a = 0; a < BN / 8; ++a)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[a][e] = 0.0f;
    if (tl.dim == 4) {
        wb_mmq_body<4, BN>(idx, bk, tl.bits, rowstart, ok, xq, xd, Xs, Xd, K, T, tok0, acc);
    } else {
        wb_mmq_body<2, BN>(idx, bk, tl.bits, rowstart, ok, xq, xd, Xs, Xd, K, T, tok0, acc);
    }
    float sc[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = row0 + 16 * warp + gid + 8 * h;
        sc[h] = ok[h] ? tl.scale * __half2float(rs[n]) : 0.0f;
    }
#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int h = e >> 1;
            const int n = row0 + 16 * warp + gid + 8 * h;
            const int t = tok0 + 8 * nt + 2 * tig + (e & 1);
            if (ok[h] && t < T) {
                dst[(int64_t) t * N + n] = acc[nt][e] * sc[h];
            }
        }
    }
#else
    GGML_UNUSED_VARS(idx, book, meta, rs, xq, xd, dst, K, N, T);
    NO_DEVICE_CODE;
#endif
}

template <int BN>
static void wb_mmq_launch(const uint8_t * q, const int8_t * bk, const int32_t * mt, const half * rv, const int8_t * xq,
                          const float * xd, float * y, int K, int N, int T, cudaStream_t st) {
    static bool attr[GGML_CUDA_MAX_DEVICES] = {};  // per function and device
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!attr[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(wb_mmq<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) wb_mmq_smem(BN)));
        attr[dev] = true;
    }
    const dim3 grid((T + BN - 1) / BN, (N + WB_TILE - 1) / WB_TILE);
    wb_mmq<BN><<<grid, 256, wb_mmq_smem(BN), st>>>(q, bk, mt, rv, xq, xd, y, K, N, T);
}

// ---- GEMV version 3 (the default; LAMPLIGHT_WICKBOOK_CUDA_MV=v1 / v2 for the older ones) ---------------------------
// The Models project's plan for 8-bit indices (SPEED.md): the input is rounded to int8 once (wb_rotate_q8, one scale per
// 128 values a token, as the prompt product), each lane reads 16 index bytes of a row at a time (one 16-byte load, the
// warp's 32 lanes a contiguous 512 bytes), looks each index up in the tile's book in shared memory and multiplies with
// dp4a; each 16-byte chunk (64 values of a 4-value book, 32 of a 2-value book, inside one 128) sums exactly in int32 and
// is scaled once. A warp takes R rows of one tile, so the input bytes a lane loads serve all R rows. Tiles with other
// widths take the same kernel a group of 8 indices at a time (correct, not tuned: only 8-bit widths need to be fast).
// up to WB_PARTS parts that read the same input go in one launch (q/k/v, gate/up: ggml_cuda_op_wickbook_group); block
// x of the grid belongs to the part p with first[p] <= x < first[p + 1]
constexpr int WB_PARTS = 4;
struct wb_parts {
    int n;
    int first[WB_PARTS + 1];
    const uint8_t * idx[WB_PARTS];
    const int8_t  * book[WB_PARTS];
    const int32_t * meta[WB_PARTS];
    const half    * rs[WB_PARTS];
    const int8_t  * xq[WB_PARTS];
    const float   * xd[WB_PARTS];
    float         * dst[WB_PARTS];
    int             N[WB_PARTS];
};

template <int TT, int R>
static __global__ void __launch_bounds__(256) wb_mv3(const wb_parts P, int K, int T) {
    __shared__ uint32_t bk[4096];
    int pi = 0;
#pragma unroll
    for (int j = 1; j < WB_PARTS; ++j) {
        pi += j < P.n && (int) blockIdx.x >= P.first[j];
    }
    const uint8_t * __restrict__ idx  = P.idx[pi];
    const int8_t  * __restrict__ book = P.book[pi];
    const int32_t * __restrict__ meta = P.meta[pi];
    const half    * __restrict__ rs   = P.rs[pi];
    const int8_t  * __restrict__ xq   = P.xq[pi];
    const float   * __restrict__ xd   = P.xd[pi];
    float         * __restrict__ dst  = P.dst[pi];
    const int N = P.N[pi];
    const int row0 = ((int) blockIdx.x - P.first[pi]) * (8 * R);
    const int t0 = blockIdx.y * TT;
    const wb_tile tl = wb_read_tile(meta, row0 / WB_TILE);
    const int nwords = ((1 << tl.bits) * tl.dim) >> 2;
    const uint32_t * bw = (const uint32_t *) (book + tl.boff);
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
        bk[i] = bw[i];
    }
    __syncthreads();
    const uint16_t * bh = (const uint16_t *) bk;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int rbase = row0 + warp * R;
    if (rbase >= N) {
        return;
    }
    const int64_t rowbytes = (int64_t) (K / tl.dim) * tl.bits / 8;
    const int nt = min(TT, T - t0);
    const int KB = K / WB_TILE;
    int64_t rstart[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = rbase + r < N ? rbase + r : rbase;  // rows past the end read a real row; never written
        rstart[r] = (int64_t) tl.ioff + (int64_t) (n % WB_TILE) * rowbytes;
    }
    float acc[R][TT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;

    if (tl.bits == 8) {
        const int cw = 16 * tl.dim;  // values a 16-byte chunk
        const int nch = K / cw;
        for (int c = lane; c < nch; c += WARP_SIZE) {
            uint4 q[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[r] = *(const uint4 *) (idx + rstart[r] + (int64_t) c * 16);
            }
            const int k0 = c * cw;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int64_t tok = t0 + (t < nt ? t : 0);
                const int4 * xt = (const int4 *) (xq + tok * K + k0);
                const float s = xd[tok * KB + k0 / WB_TILE];
                int sum[R];
#pragma unroll
                for (int r = 0; r < R; ++r) sum[r] = 0;
                if (tl.dim == 4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int4 xv = xt[j];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t w = (&q[r].x)[j];
                            sum[r] = ggml_cuda_dp4a((int) bk[w & 0xff], xv.x, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) bk[(w >> 8) & 0xff], xv.y, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) bk[(w >> 16) & 0xff], xv.z, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) bk[w >> 24], xv.w, sum[r]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int4 xv = xt[j];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t w0 = (&q[r].x)[2 * j], w1 = (&q[r].x)[2 * j + 1];
                            sum[r] = ggml_cuda_dp4a((int) (bh[w0 & 0xff] | ((uint32_t) bh[(w0 >> 8) & 0xff] << 16)), xv.x, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) (bh[(w0 >> 16) & 0xff] | ((uint32_t) bh[w0 >> 24] << 16)), xv.y, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) (bh[w1 & 0xff] | ((uint32_t) bh[(w1 >> 8) & 0xff] << 16)), xv.z, sum[r]);
                            sum[r] = ggml_cuda_dp4a((int) (bh[(w1 >> 16) & 0xff] | ((uint32_t) bh[w1 >> 24] << 16)), xv.w, sum[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][t] += s * (float) sum[r];
                }
            }
        }
    } else {
        const int gw = 8 * tl.dim;
        const int ng = K / gw;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            for (int g = lane; g < ng; g += WARP_SIZE) {
                uint32_t q0, q1, q2;
                wb_group(idx, rstart[r] + (int64_t) g * tl.bits, tl.bits, q0, q1, q2);
                const int k0 = g * gw;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const int64_t tok = t0 + (t < nt ? t : 0);
                    const int * xt = (const int *) (xq + tok * K + k0);
                    int sum = 0;
                    if (tl.dim == 4) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            sum = ggml_cuda_dp4a((int) bk[wb_index(q0, q1, q2, i, tl.bits)], xt[i], sum);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; i += 2) {
                            const uint32_t w = bh[wb_index(q0, q1, q2, i, tl.bits)] |
                                               ((uint32_t) bh[wb_index(q0, q1, q2, i + 1, tl.bits)] << 16);
                            sum = ggml_cuda_dp4a((int) w, xt[i / 2], sum);
                        }
                    }
                    acc[r][t] += xd[tok * KB + k0 / WB_TILE] * (float) sum;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = rbase + r;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float v = warp_reduce_sum(acc[r][t]);
            if (lane == 0 && n < N && t < nt) {
                dst[(int64_t) (t0 + t) * N + n] = v * tl.scale * __half2float(rs[n]);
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
    if (ggml_get_op_params_i32(op, 0) == 1) {  // the turn alone
        return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(op) && op->src[5]->ne[0] % WB_TILE == 0 &&
               ggml_nrows(x) <= 65535;
    }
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

// the GEMV: wb_mv3 (the int8 GEMV) by default since the Dec 8 stand-in on an RTX PRO 6000 Blackwell (a 4B's d4b8
// copy writes 313.5 tok/s against 97.8 with the first; one product at 5120 x 17408 / 17408 x 5120: 12.5 / 18.1 us);
// LAMPLIGHT_WICKBOOK_CUDA_MV=v1 runs the first (wb_mv), =v2 wb_mv2 (slower than the first on an A40)
static const char * wb_mv_key() {
    static const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MV");
    return e ? e : "";
}
static bool wb_mv_v1() {
    return strcmp(wb_mv_key(), "v1") == 0;
}
static bool wb_mv_v3() {
    return strcmp(wb_mv_key(), "v1") != 0 && strcmp(wb_mv_key(), "v2") != 0;
}

// rows a warp in wb_mv3: 4, 2 or 1, the most that still gives 2 blocks a multiprocessor
static int wb_mv3_rows(int N, int nsm) {
    for (int r = 4; r > 1; r /= 2) {
        if ((N + 8 * r - 1) / (8 * r) >= 2 * nsm) {
            return r;
        }
    }
    return 1;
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

// LAMPLIGHT_WICKBOOK_CUDA_MM: unset or mmq = the fused int8 product (wb_mmq) on NVIDIA sm_80+, the default since the
// Models project's A40 run (Dec 7: a 4B's prompts 0.96x stock IQ2_XXS against 0.80x for the f16 path, KLD 0.00008 against
// its F32 twin, same words); other cards, and f16 = decode to f16 + cuBLAS (the default before); q8 = decode to q8_0 + MMQ
static int wb_mm_mode() {
    static const int v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_MM");
        return e == nullptr ? 2 : strcmp(e, "q8") == 0 ? 1 : strcmp(e, "f16") == 0 ? 0 : 2;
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
    const int mode = ggml_get_op_params_i32(dst, 0);  // 0 turn + product, 1 the turn alone, 2 the product of a turned input
    if (mode == 1) {
        const int K1 = (int) sign->ne[0];
        wb_rotate<<<dim3(K1 / WB_TILE, (unsigned) ggml_nrows(x)), WB_TILE, 0, st>>>((const float *) x->data, K1,
                (const int8_t *) sign->data, (float *) dst->data, nullptr, K1, 0);
        return;
    }
    const int8_t * sg = mode == 2 ? nullptr : (const int8_t *) sign->data;  // nullptr: the rotate kernels only copy

    const int K = (int) sign->ne[0], N = (int) rs->ne[0];
    const int64_t T = ggml_nrows(x);
    const uint8_t * q  = (const uint8_t *) idx->data;
    const int8_t  * bk = (const int8_t *) book->data;
    const int32_t * mt = (const int32_t *) meta->data;
    const half    * rv = (const half *) rs->data;
    float * y = (float *) dst->data;
    GGML_ASSERT(((uintptr_t) q & 3) == 0 && ((uintptr_t) bk & 3) == 0);

    const bool mm = T >= wb_mm_min();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool fused = mm && wb_mm_mode() == 2 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
    const bool q8 = mm && !fused && wb_mm_mode() == 1;
    const int64_t Tc = std::min<int64_t>(T, mm ? (fused ? 65536 : 1024) : 65528);  // grid y limits

    if (!mm && wb_mv_v3()) {
        ggml_cuda_pool_alloc<int8_t> XQ(ctx.pool(), (size_t) Tc * K);
        ggml_cuda_pool_alloc<float> XD(ctx.pool(), (size_t) Tc * (K / WB_TILE));
        const int r = wb_mv3_rows(N, ggml_cuda_info().devices[ctx.device].nsm);
        for (int64_t first = 0; first < T; first += Tc) {
            const int tc = (int) std::min(Tc, T - first);
            float * yt = y + first * N;
            wb_rotate_q8<<<dim3(K / WB_TILE, (unsigned) tc), WB_TILE, 0, st>>>((const float *) x->data, K,
                    sg, XQ.ptr, XD.ptr, K, first);
            const int tt = tc == 1 ? 1 : tc == 2 ? 2 : tc <= 4 ? 4 : 8;
            const dim3 grid((N + 8 * r - 1) / (8 * r), (unsigned) ((tc + tt - 1) / tt));
            wb_parts P = {};
            P.n = 1; P.first[0] = 0; P.first[1] = (int) grid.x;
            P.idx[0] = q; P.book[0] = bk; P.meta[0] = mt; P.rs[0] = rv; P.xq[0] = XQ.ptr; P.xd[0] = XD.ptr; P.dst[0] = yt; P.N[0] = N;
#define WB_MV3(TT_, R_) wb_mv3<TT_, R_><<<grid, 256, 0, st>>>(P, K, tc)
#define WB_MV3_R(TT_) if (r == 4) { WB_MV3(TT_, 4); } else if (r == 2) { WB_MV3(TT_, 2); } else { WB_MV3(TT_, 1); }
            switch (tt) {
                case 1:  WB_MV3_R(1); break;
                case 2:  WB_MV3_R(2); break;
                case 4:  WB_MV3_R(4); break;
                default: WB_MV3_R(8); break;
            }
#undef WB_MV3_R
#undef WB_MV3
        }
        return;
    }

    if (fused) {
        ggml_cuda_pool_alloc<int8_t> XQ(ctx.pool(), (size_t) Tc * K);
        ggml_cuda_pool_alloc<float> XD(ctx.pool(), (size_t) Tc * (K / WB_TILE));
        for (int64_t first = 0; first < T; first += Tc) {
            const int tc = (int) std::min(Tc, T - first);
            float * yt = y + first * N;
            wb_rotate_q8<<<dim3(K / WB_TILE, (unsigned) tc), WB_TILE, 0, st>>>((const float *) x->data, K,
                    sg, XQ.ptr, XD.ptr, K, first);
            if (tc <= 32) {
                wb_mmq_launch<32>(q, bk, mt, rv, XQ.ptr, XD.ptr, yt, K, N, tc, st);
            } else if (tc <= 64) {
                wb_mmq_launch<64>(q, bk, mt, rv, XQ.ptr, XD.ptr, yt, K, N, tc, st);
            } else {
                wb_mmq_launch<128>(q, bk, mt, rv, XQ.ptr, XD.ptr, yt, K, N, tc, st);
            }
        }
        return;
    }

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
        wb_rotate<<<dim3(K / WB_TILE, (unsigned) tc), WB_TILE, 0, st>>>((const float *) x->data, K, sg,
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

// ---- consecutive coded linears of one input in one launch (q/k/v, gate/up; ggml-cuda.cu's fusion pass) ---------------
// The same int8 GEMV as one part (wb_mv3); the input is turned once per distinct sign tensor (the loader gives parts with
// byte-identical signs one tensor), so shared-sign files turn it once a group. Only where the GEMV runs (below
// LAMPLIGHT_WICKBOOK_CUDA_MM_MIN tokens, the default GEMV); LAMPLIGHT_WICKBOOK_CUDA_GROUP=1 turns it on (off until a card
// shows the gain). The sums are the same as one part at a time (the same lanes add the same chunks in the same order).
static bool wb_group_on() {
    static const bool v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_GROUP");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

static bool wb_groupable(const ggml_tensor * t) {
    return t->op == GGML_OP_WICKBOOK && ggml_get_op_params_i32(t, 0) == 0 && ggml_nrows(t->src[1]) < wb_mm_min() &&
           wb_mv_v3();
}

int ggml_cuda_wickbook_group(const ggml_cgraph * cgraph, int i, int * members) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (!wb_group_on() || !wb_groupable(a)) {
        return 1;
    }
    int n = 1;
    members[0] = i;
    for (int j = i + 1; j < cgraph->n_nodes && n < WB_PARTS; ++j) {
        const ggml_tensor * b = cgraph->nodes[j];
        if (ggml_is_empty(b) || b->op == GGML_OP_RESHAPE || b->op == GGML_OP_VIEW || b->op == GGML_OP_PERMUTE ||
            b->op == GGML_OP_TRANSPOSE || b->op == GGML_OP_NONE) {
            continue;  // views compute nothing
        }
        if (!wb_groupable(b) || (b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || b->src[1] != a->src[1] ||
            b->src[5]->ne[0] != a->src[5]->ne[0]) {
            break;
        }
        members[n++] = j;
    }
    // no output may overlap the input
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * d = cgraph->nodes[members[m]], * x = a->src[1];
        const char * d0 = (const char *) d->data, * x0 = (const char *) x->data;
        if (d0 < x0 + ggml_nbytes(x) && x0 < d0 + ggml_nbytes(d)) {
            return 1;
        }
    }
    return n;
}

void ggml_cuda_op_wickbook_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n) {
    GGML_ASSERT(n >= 1 && n <= WB_PARTS);
    cudaStream_t st = ctx.stream();
    const ggml_tensor * x = nodes[0]->src[1];
    const int K = (int) nodes[0]->src[5]->ne[0];
    const int T = (int) ggml_nrows(x);
    // one turned copy a distinct sign tensor
    ggml_cuda_pool_alloc<int8_t> XQ(ctx.pool(), (size_t) n * T * K);
    ggml_cuda_pool_alloc<float> XD(ctx.pool(), (size_t) n * T * (K / WB_TILE));
    int copy_of[WB_PARTS];
    int ncopy = 0;
    for (int m = 0; m < n; ++m) {
        copy_of[m] = -1;
        for (int c = 0; c < m; ++c) {
            if (nodes[c]->src[5]->data == nodes[m]->src[5]->data) {
                copy_of[m] = copy_of[c];
                break;
            }
        }
        if (copy_of[m] < 0) {
            copy_of[m] = ncopy++;
            wb_rotate_q8<<<dim3(K / WB_TILE, (unsigned) T), WB_TILE, 0, st>>>((const float *) x->data, K,
                    (const int8_t *) nodes[m]->src[5]->data, XQ.ptr + (size_t) copy_of[m] * T * K,
                    XD.ptr + (size_t) copy_of[m] * T * (K / WB_TILE), K, 0);
        }
    }
    int rows = 0;
    for (int m = 0; m < n; ++m) {
        rows += (int) nodes[m]->src[4]->ne[0];
    }
    const int r = wb_mv3_rows(rows, ggml_cuda_info().devices[ctx.device].nsm);
    wb_parts P = {};
    P.n = n;
    int blocks = 0;
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * d = nodes[m];
        P.first[m] = blocks;
        P.idx[m]  = (const uint8_t *) d->src[0]->data;
        P.book[m] = (const int8_t *) d->src[2]->data;
        P.meta[m] = (const int32_t *) d->src[3]->data;
        P.rs[m]   = (const half *) d->src[4]->data;
        P.xq[m]   = XQ.ptr + (size_t) copy_of[m] * T * K;
        P.xd[m]   = XD.ptr + (size_t) copy_of[m] * T * (K / WB_TILE);
        P.dst[m]  = (float *) d->data;
        P.N[m]    = (int) d->src[4]->ne[0];
        blocks += (P.N[m] + 8 * r - 1) / (8 * r);
    }
    P.first[n] = blocks;
    const int tt = T == 1 ? 1 : T == 2 ? 2 : T <= 4 ? 4 : 8;
    const dim3 grid((unsigned) blocks, (unsigned) ((T + tt - 1) / tt));
#define WB_MV3(TT_, R_) wb_mv3<TT_, R_><<<grid, 256, 0, st>>>(P, K, T)
#define WB_MV3_R(TT_) if (r == 4) { WB_MV3(TT_, 4); } else if (r == 2) { WB_MV3(TT_, 2); } else { WB_MV3(TT_, 1); }
    switch (tt) {
        case 1:  WB_MV3_R(1); break;
        case 2:  WB_MV3_R(2); break;
        case 4:  WB_MV3_R(4); break;
        default: WB_MV3_R(8); break;
    }
#undef WB_MV3_R
#undef WB_MV3
}
