// Lamplight 0232 flyx-rounds: the glue between ggml-cuda.cu and FLYX's rounds on GGML block weights.
//
// From FLYX (enwove/flyx f9098de, backends/cuda/kernels/gemm_blocks.cu; Copyright 2026 The flyx Authors,
// Apache-2.0): blocks_layout, blocks_supported, blocks_pack, blocks_unpack and the round staging kernel
// k_stage_q8_round_fast (with load_four and pack_q8_four), as FLYX has them.  Lamplight's own: the ggml type map,
// the device unpack kernel (FLYX keeps a scalar host copy instead), the scratch layout and round().
#include "lamplight_blocks.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gemm_blocks_types.cuh"
#include "gemm_internal.h"
#include "launch.h"

namespace flyx::cuda {

// ---- block layouts (gemm_blocks.cu) ----------------------------------------------------------------------
BlockLayout blocks_layout(int dtype) {
  switch (dtype) {
#define X(F) \
  case F::kDtype: return {F::kValues, F::kBytes, F::kStride, F::kScales};
    FLYX_BLOCK_TYPES(X)
#undef X
    default: return {0, 0, 0, 0};
  }
}

bool blocks_supported(int dtype, int K) {
  const BlockLayout l = blocks_layout(dtype);
  return l.values != 0 && K > 0 && K % l.values == 0;
}

namespace {
[[noreturn]] void unsupported(const char* what, int dtype) {
  std::fprintf(stderr, "flyx-cuda: %s on dtype %d, which is not a GGML block type the kernels take\n", what, dtype);
  std::abort();
}
struct FilePlanes { int skip, s0, s1; bool head; };
FilePlanes file_planes(int dtype) {
  switch (dtype) {
#define X(F) \
  case F::kDtype: return {F::kSkip, F::kS0, F::kS1, kHeadInScales<F>};
    FLYX_BLOCK_TYPES(X)
#undef X
    default: unsupported("blocks_pack", dtype);
  }
  return {};
}
}  // namespace

void blocks_pack(int dtype, const uint8_t* file, size_t n, uint8_t* payload, uint16_t* scales) {
  const auto [skip, s0, s1, head] = file_planes(dtype);
  const BlockLayout l = blocks_layout(dtype);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t* b = file + i * size_t(l.bytes);
    uint8_t* p = payload + i * size_t(l.stride);
    uint16_t* s = scales + i * size_t(l.scales);
    if (dtype == FLYX_DT_GGML_IQ4_XS) {  // the codes lane-major (FIQ4_XS)
      for (int G = 0; G < 8; ++G)
        for (int j = 0; j < 16; ++j) p[FIQ4_XS::lane_major(G, j)] = b[skip + 16 * G + j];
    } else if (dtype == FLYX_DT_GGML_Q6_K) {  // the low bits' four rows pair-major (k_pair_major), the rest as is
      std::memcpy(p, b, size_t(l.stride));
      for (int c = 0; c < 4; ++c)
        for (int j = 0; j < 32; ++j) p[size_t(k_pair_major(c, j))] = b[offsetof(block_q6_K, ql) + size_t(32 * c + j)];
    } else {
      const size_t kept = size_t(std::min(l.stride, l.bytes - skip));
      std::memcpy(p, b + skip, kept);
      std::memset(p + kept, 0, size_t(l.stride) - kept);  // IQ3_S, Q3_K: 108 bytes in 112
    }
    if (head) {  // the block's head: its scales and their bits (kHeadInScales)
      std::memcpy(s, b + s0, 2 * size_t(l.scales));
      continue;
    }
    if (dtype == FLYX_DT_GGML_IQ1_M) {  // the block's scale, a nibble in the top of each of its four scale words
      uint16_t w[4];
      std::memcpy(w, b + offsetof(block_iq1_m, scales), 8);
      s[0] = uint16_t((w[0] >> 12) | ((w[1] >> 8) & 0x00f0) | ((w[2] >> 4) & 0x0f00) | (w[3] & 0xf000));
      continue;
    }
    if (dtype == FLYX_DT_GGML_MXFP4) {  // E8M0 scale stored as exact bfloat16 (high 16 bits of GGML_E8M0_TO_FP32_HALF)
      const uint8_t e = b[0];
      const uint32_t fbits = e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
      s[0] = uint16_t(fbits >> 16);
      continue;
    }
    std::memcpy(s, b + s0, 2);
    if (s1 >= 0) std::memcpy(s + 1, b + s1, 2);
  }
}

void blocks_unpack(int dtype, const uint8_t* payload, const uint16_t* scales, size_t n, uint8_t* file) {
  const auto [skip, s0, s1, head] = file_planes(dtype);
  const auto l = blocks_layout(dtype);
  for (size_t i = 0; i < n; ++i) {
    auto* b = file + i * l.bytes;
    const auto* p = payload + i * l.stride;
    const auto* s = scales + i * l.scales;
    if (dtype == FLYX_DT_GGML_IQ4_XS) {
      for (int g = 0; g < 8; ++g)
        for (int j = 0; j < 16; ++j) b[skip + 16 * g + j] = p[FIQ4_XS::lane_major(g, j)];
    } else if (dtype == FLYX_DT_GGML_Q6_K) {
      std::memcpy(b, p, size_t(l.stride));
      for (int c = 0; c < 4; ++c)
        for (int j = 0; j < 32; ++j) b[offsetof(block_q6_K, ql) + 32 * c + j] = p[k_pair_major(c, j)];
    } else {
      std::memcpy(b + skip, p, size_t(std::min(l.stride, l.bytes - skip)));
    }
    if (head) std::memcpy(b + s0, s, size_t(l.scales) * 2);
    else if (dtype == FLYX_DT_GGML_MXFP4) b[0] = s[0] < 128 ? uint8_t(s[0] == 64) : uint8_t((s[0] >> 7) + 1);
    else if (dtype != FLYX_DT_GGML_IQ1_M) {
      std::memcpy(b + s0, s, 2);
      if (s1 >= 0) std::memcpy(b + s1, s + 1, 2);
    }
  }
}

namespace {

// ---- the device unpack (Lamplight) ----------------------------------------------------------------------------
// Byte j of a block in ggml's layout from its payload p and its scales s, as blocks_unpack writes it.
template <class F>
__host__ __device__ __forceinline__ uint8_t file_byte(const uint8_t* p, const uint8_t* s, int j) {
  constexpr int skip = F::kSkip, s0 = F::kS0, s1 = F::kS1;
  if constexpr (kHeadInScales<F>) {  // IQ4_XS: the head in the scales plane, the codes lane-major
    if (j >= s0 && j < s0 + 2 * F::kScales) return s[j - s0];
    const int c = j - skip;
    return p[FIQ4_XS::lane_major(c / 16, c % 16)];
  } else if constexpr (F::kDtype == FLYX_DT_GGML_MXFP4) {
    if (j == 0) {
      const uint32_t v = uint32_t(s[0]) | uint32_t(s[1]) << 8;
      return v < 128 ? uint8_t(v == 64) : uint8_t((v >> 7) + 1);
    }
    return p[j - skip];
  } else if constexpr (F::kDtype == FLYX_DT_GGML_IQ1_M) {
    return p[j - skip];
  } else {
    if (s0 >= 0 && j >= s0 && j < s0 + 2) return s[j - s0];
    if (s1 >= 0 && j >= s1 && j < s1 + 2) return s[2 + j - s1];
    if constexpr (F::kDtype == FLYX_DT_GGML_Q6_K) {
      if (j < 128) return p[k_pair_major(j / 32, j % 32)];  // ql (offset 0)
      return p[j];
    }
    return p[j - skip];
  }
}

template <class F>
__global__ void k_unpack_blocks(const uint8_t* __restrict__ P, const uint8_t* __restrict__ S, size_t n,
                                uint8_t* __restrict__ out) {
  const size_t total = n * size_t(F::kBytes);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    const size_t b = i / F::kBytes;
    const int j = int(i - b * F::kBytes);
    out[i] = file_byte<F>(P + b * F::kStride, S + b * 2 * F::kScales, j);
  }
}

// ---- the round's rows in 8 bits (gemm_blocks.cu) -----------------------------------------------------------
template <bool FLOATS>
__device__ __forceinline__ float4 load_four(const void* x, size_t at, bool aligned4) {
  if constexpr (FLOATS) {
    const float* xf = static_cast<const float*>(x) + at;
    if (aligned4) return *reinterpret_cast<const float4*>(xf);
    const float2 a = *reinterpret_cast<const float2*>(xf);
    const float2 b = *reinterpret_cast<const float2*>(xf + 2);
    return make_float4(a.x, a.y, b.x, b.y);
  } else {
    const bf16* xb = static_cast<const bf16*>(x) + at;
    float2 a, b;
    if (aligned4) {
      const uint2 u = *reinterpret_cast<const uint2*>(xb);
      a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    } else {
      a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xb));
      b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xb + 2));
    }
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
__device__ __forceinline__ uint32_t pack_q8_four(int p0, int p1, int p2, int p3) {
  return uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
         (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
}

// 1..16 rows with inputs in 8 bits, for the rounds' kernel (gemm_blocks_round.cu): each row rounded as above, its
// integers where round_q8_at puts them, d [rows][K / 32], and d times the sum of each 16 integers [rows][K / 16]
// (what a sub-group's minimum takes of a row; the prefill kernel computes the same products itself).  A warp a
// group of 32, kStageGroups groups a block of threads: a round's few rows still fill the GPU.
constexpr int kStageGroups = 4;
template <bool FLOATS>
__global__ void __launch_bounds__(32) k_stage_q8_round_fast(const void* x, int ldx, int K, int8_t* q, float* d,
                                                            float* sums) {
  pdl_trigger();
  const int r = blockIdx.y, lane = threadIdx.x, sub = lane & 7, units = K / 32;
  const int grp = blockIdx.x * kStageGroups + (lane >> 3);
  const bool aligned4 = (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & (FLOATS ? 15u : 7u)) == 0;
  pdl_wait();
  const float4 v = grp < units ? load_four<FLOATS>(x, size_t(r) * ldx + 32 * grp + 4 * sub, aligned4)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float dg = m / 127.f;
  const bool ok = grp < units && dg > 0.f && dg <= 3.402823466e38f;
  const int p0 = ok ? __float2int_rn(v.x / dg) : 0;
  const int p1 = ok ? __float2int_rn(v.y / dg) : 0;
  const int p2 = ok ? __float2int_rn(v.z / dg) : 0;
  const int p3 = ok ? __float2int_rn(v.w / dg) : 0;
  int s = (p0 + p1) + (p2 + p3);  // the sum of the half-group's 16 (4 lanes)
#pragma unroll
  for (int o = 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (grp < units) {
    const int half = sub >> 2;
    reinterpret_cast<uint32_t*>(q + size_t(r) * K + round_q8_at(grp, units, half))[sub & 3] =
        pack_q8_four(p0, p1, p2, p3);
    if (!(sub & 3)) sums[(size_t(r) * units + grp) * 2 + half] = dg * float(s);
    if (!sub) d[size_t(r) * units + grp] = dg;
  }
}

// FLYX's split kernel's sums and counters (launch.cu: kRoundPartsColumns).
constexpr int kRoundPartsColumns = 36864;

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

}  // namespace
}  // namespace flyx::cuda

namespace lamplight_flyx {

using namespace flyx::cuda;

int dtype_of(int t) {
  switch (t) {
    case 2:  return FLYX_DT_GGML_Q4_0;
    case 3:  return FLYX_DT_GGML_Q4_1;
    case 6:  return FLYX_DT_GGML_Q5_0;
    case 7:  return FLYX_DT_GGML_Q5_1;
    case 8:  return FLYX_DT_GGML_Q8_0;
    case 10: return FLYX_DT_GGML_Q2_K;
    case 11: return FLYX_DT_GGML_Q3_K;
    case 12: return FLYX_DT_GGML_Q4_K;
    case 13: return FLYX_DT_GGML_Q5_K;
    case 14: return FLYX_DT_GGML_Q6_K;
    case 16: return FLYX_DT_GGML_IQ2_XXS;
    case 17: return FLYX_DT_GGML_IQ2_XS;
    case 18: return FLYX_DT_GGML_IQ3_XXS;
    case 19: return FLYX_DT_GGML_IQ1_S;
    case 20: return FLYX_DT_GGML_IQ4_NL;
    case 21: return FLYX_DT_GGML_IQ3_S;
    case 22: return FLYX_DT_GGML_IQ2_S;
    case 23: return FLYX_DT_GGML_IQ4_XS;
    case 29: return FLYX_DT_GGML_IQ1_M;
    case 39: return FLYX_DT_GGML_MXFP4;
    case 42: return FLYX_DT_GGML_Q2_0;
    default: return -1;
  }
}

bool supported(int ggml_type, int64_t K) {
  const int dt = dtype_of(ggml_type);
  return dt >= 0 && K > 0 && K <= INT32_MAX && blocks_supported(dt, int(K));
}

int file_block_bytes(int ggml_type) { return blocks_layout(dtype_of(ggml_type)).bytes; }
int block_values(int ggml_type) { return blocks_layout(dtype_of(ggml_type)).values; }
int payload_bytes(int ggml_type) { return blocks_layout(dtype_of(ggml_type)).stride; }
int scale_bytes(int ggml_type) { return 2 * blocks_layout(dtype_of(ggml_type)).scales; }

size_t scales_offset(int ggml_type, size_t n_blocks) {
  const BlockLayout l = blocks_layout(dtype_of(ggml_type));
  return (n_blocks * size_t(l.stride) + 15) / 16 * 16;
}

size_t packed_bytes(int ggml_type, size_t n_blocks) {
  const BlockLayout l = blocks_layout(dtype_of(ggml_type));
  return scales_offset(ggml_type, n_blocks) + n_blocks * 2 * size_t(l.scales);
}

void pack(int ggml_type, const void * file, size_t n_blocks, void * payload, void * scales) {
  blocks_pack(dtype_of(ggml_type), static_cast<const uint8_t *>(file), n_blocks, static_cast<uint8_t *>(payload),
              static_cast<uint16_t *>(scales));
}

void unpack(int ggml_type, const void * payload, const void * scales, size_t n_blocks, void * file) {
  blocks_unpack(dtype_of(ggml_type), static_cast<const uint8_t *>(payload), static_cast<const uint16_t *>(scales),
                n_blocks, static_cast<uint8_t *>(file));
}

void unpack_device(int ggml_type, const void * payload, const void * scales, size_t n_blocks, void * file,
                   cudaStream_t st) {
    const int dt = dtype_of(ggml_type);
    switch (dt) {
#define X(F)                                                                                                    \
    case F::kDtype: {                                                                                           \
        const size_t total = n_blocks * size_t(F::kBytes);                                                      \
        const int grid = int(std::min<size_t>((total + 255) / 256, 65536));                                     \
        k_unpack_blocks<F><<<grid, 256, 0, st>>>(static_cast<const uint8_t *>(payload),                         \
                                                 static_cast<const uint8_t *>(scales), n_blocks,                \
                                                 static_cast<uint8_t *>(file));                                 \
        return;                                                                                                 \
    }
        FLYX_BLOCK_TYPES(X)
#undef X
        default: break;
    }
    std::fprintf(stderr, "lamplight flyx-rounds: no unpack for ggml type %d\n", ggml_type);
    std::abort();
}

DeviceInfo init_device(const char * device_name, int cc) {
    (void) block_tables();  // the decoders' tables: cudaMalloc, never inside a graph capture
    DeviceInfo info;
    info.code_arch = compiled_arch();
    info.tuning = gemm_tuning_auto(device_name, cc, info.code_arch);
    info.pdl = gemm_tuning_pdl(info.tuning);
    info.table = gemm_tuning_name(info.tuning);
    return info;
}

size_t round_q8_bytes(int rows, int64_t K) {
    const size_t r = size_t(rows), k = size_t(K);
    return align256(r * k) + align256(r * (k / 32) * 4) + align256(r * (k / 16) * 4);
}
void round_q8_planes(void * q8, int rows, int64_t K, int8_t ** q, float ** d, float ** sums) {
    uint8_t * base = static_cast<uint8_t *>(q8);
    const size_t r = size_t(rows), k = size_t(K);
    *q = reinterpret_cast<int8_t *>(base);
    *d = reinterpret_cast<float *>(base + align256(r * k));
    *sums = reinterpret_cast<float *>(base + align256(r * k) + align256(r * (k / 32) * 4));
}
size_t split_parts_floats() { return size_t(4) * 16 * kRoundPartsColumns; }
size_t split_count_ints() { return size_t(kRoundPartsColumns / 8); }

namespace {
void check_round(const RoundArgs & a) {
    const int dt = dtype_of(a.ggml_type);
    if (dt < 0 || a.rows < 1 || a.rows > 16 || a.K % 32 || (a.ldx & 1) || a.ldx > INT32_MAX || a.ldy > INT32_MAX) {
        std::fprintf(stderr, "lamplight flyx-rounds: a round it does not take (type %d, rows %d, K %d)\n",
                     a.ggml_type, a.rows, a.K);
        std::abort();
    }
}
// The scratch's three parts (round_q8_bytes): q8 at 0, the scales, the sums.
Scratch carve(const RoundArgs & a) {
    uint8_t * base = static_cast<uint8_t *>(a.q8);
    const size_t r = size_t(a.rows), k = size_t(a.K);
    Scratch sc;
    sc.q8 = reinterpret_cast<int8_t *>(base);
    sc.q8_scale = reinterpret_cast<float *>(base + align256(r * k));
    sc.q8_sums = reinterpret_cast<float *>(base + align256(r * k) + align256(r * (k / 32) * 4));
    sc.q8_round_cap = r * k;
    sc.round_parts = a.split_parts;
    sc.round_parts_cap = a.split_parts ? split_parts_floats() : 0;
    sc.round_count = a.split_count;
    sc.round_count_cap = a.split_count ? split_count_ints() : 0;
    return sc;
}
}  // namespace

void round_stage(const RoundArgs & a) {
    check_round(a);
    const Scratch sc = carve(a);
    KernelOptions o;
    o.tuning = a.tuning;
    o.pdl = a.pdl;
    Launch L;
    L.st = a.st;
    L.scratch = &sc;
    L.opt = &o;
    launch_dependent(k_stage_q8_round_fast<true>, dim3((a.K / 32 + kStageGroups - 1) / kStageGroups, a.rows), dim3(32),
                     L, static_cast<const void *>(a.x), int(a.ldx), a.K, sc.q8, sc.q8_scale, sc.q8_sums);
}

void round_gemm(const RoundArgs & a) {
    check_round(a);
    const Scratch sc = carve(a);
    KernelOptions o;
    o.tuning = a.tuning;
    o.pdl = a.pdl;
    Launch L;
    L.st = a.st;
    L.scratch = &sc;
    L.opt = &o;
    BlockMat W;
    W.data = static_cast<const uint8_t *>(a.payload);
    W.scales = static_cast<const uint16_t *>(a.scales);
    W.dtype = dtype_of(a.ggml_type);
    W.rows = a.N;
    W.q8 = true;
    gemm_blocks_round_q8(W, a.K, a.y, int(a.ldy), a.rows, false, L);
}

void round(const RoundArgs & a) {
    round_stage(a);
    round_gemm(a);
}

}  // namespace lamplight_flyx

// ---- a host check: pack/unpack round trip, and the device unpack's byte map against blocks_unpack (Lamplight 0232).
// Build by hand: nvcc --expt-relaxed-constexpr -DFLYX_TUNE_CANDIDATES=0 -DLAMPLIGHT_FLYX_PACK_TEST -arch=sm_86
// lamplight_blocks.cu <the other flyx/*.cu objects> -o flyx-pack-test (no card needed).
#ifdef LAMPLIGHT_FLYX_PACK_TEST
#include <random>
#include <vector>
int main() {
    using namespace flyx::cuda;
    std::mt19937 rng(1234);
    int failures = 0;
    for (int t = 0; t < 64; ++t) {
        const int dt = lamplight_flyx::dtype_of(t);
        if (dt < 0) continue;
        const BlockLayout l = blocks_layout(dt);
        const size_t n = 37;
        std::vector<uint8_t> file(n * l.bytes), payload(n * l.stride), back(n * l.bytes), dev(n * l.bytes);
        std::vector<uint16_t> scales(n * l.scales);
        for (auto & b : file) b = uint8_t(rng());
        if (dt == FLYX_DT_GGML_MXFP4) for (size_t i = 0; i < n; ++i) file[i * l.bytes] = uint8_t(rng() % 255);
        blocks_pack(dt, file.data(), n, payload.data(), scales.data());
        blocks_unpack(dt, payload.data(), scales.data(), n, back.data());
        for (size_t b = 0; b < n; ++b)
            for (int j = 0; j < l.bytes; ++j) {
                uint8_t v = 0;
                switch (dt) {
#define X(F) case F::kDtype: v = file_byte<F>(payload.data() + b * F::kStride, reinterpret_cast<const uint8_t *>(scales.data()) + b * 2 * F::kScales, j); break;
                    FLYX_BLOCK_TYPES(X)
#undef X
                }
                dev[b * l.bytes + j] = v;
            }
        // IQ1_M: unpack leaves the scale nibbles in the payload (the scales plane is derived): every byte comes back
        const bool round_trip = file == back, same = back == dev;
        std::printf("ggml type %2d (flyx %d): %zu blocks, round trip %s, device unpack %s\n", t, dt, n,
                    round_trip ? "ok" : "FAILED", same ? "ok" : "FAILED");
        failures += !round_trip + !same;
    }
    return failures ? 1 : 0;
}
#endif
