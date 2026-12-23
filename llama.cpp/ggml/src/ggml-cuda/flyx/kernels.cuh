// Lamplight 0232: the part of FLYX's kernels.cuh (backends/cuda/kernels/kernels.cuh, enwove/flyx f9098de,
// Copyright 2026 The flyx Authors, Apache-2.0) that its rounds on GGML block weights use, cut down for Lamplight:
// the launch, its scratch and options, the block weights and the dtype numbers of flyx/backend_abi.h.  The other
// files in this folder are FLYX's own with their include paths changed (and the changes LAMPLIGHT.md lists).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

#include "block_layout.h"

// flyx/backend_abi.h: the GGML block types' dtype numbers (not ggml's own type numbers; lamplight-blocks.cu maps them).
typedef enum {
  FLYX_DT_GGML_Q4_0 = 10, FLYX_DT_GGML_Q4_1 = 11, FLYX_DT_GGML_Q5_0 = 12, FLYX_DT_GGML_Q5_1 = 13,
  FLYX_DT_GGML_Q8_0 = 14,
  FLYX_DT_GGML_Q2_K = 15, FLYX_DT_GGML_Q3_K = 16, FLYX_DT_GGML_Q4_K = 17, FLYX_DT_GGML_Q5_K = 18,
  FLYX_DT_GGML_Q6_K = 19,
  FLYX_DT_GGML_IQ2_XXS = 20, FLYX_DT_GGML_IQ2_XS = 21, FLYX_DT_GGML_IQ2_S = 22,
  FLYX_DT_GGML_IQ3_XXS = 23, FLYX_DT_GGML_IQ3_S = 24,
  FLYX_DT_GGML_IQ1_S = 25, FLYX_DT_GGML_IQ1_M = 26,
  FLYX_DT_GGML_IQ4_NL = 27, FLYX_DT_GGML_IQ4_XS = 28,
  FLYX_DT_GGML_NVFP4 = 29,
  FLYX_DT_GGML_MXFP4 = 30,
  FLYX_DT_GGML_Q2_0 = 31
} flyx_dtype;

namespace flyx::cuda {

using bf16 = __nv_bfloat16;

// The options the rounds read (FLYX's KernelOptions has many more).
struct KernelOptions {
  int tuning = -1;          // GEMM tuning table (gemm_tuning_for), -1 = the defaults
  bool pdl = false;         // programmatic dependent launch (launch_dependent)
  bool stacks = false;      // a stack's runs in one launch: not wired in Lamplight 0232
  bool round_glu = false;   // a round's SwiGLU in its gate|up GEMM: not wired in Lamplight 0232
  bool side_stream = false; // narrow GEMMs on a side stream: not wired in Lamplight 0232
  int act_group = 32;       // the staging kernels' 8-bit scale covers this many values
  int act_fp4 = 0;          // measurement only (FLYX): 0
};

// Device scratch of a round's GEMMs (FLYX's Scratch, the fields the rounds use).
struct Scratch {
  // The rows with inputs in 8 bits: int8 [rows][K] laid out by round_q8_at, a scale per 32 [rows][K / 32], the
  // scale times the sum of each 16 integers [rows][K / 16]; q8_round_cap values.
  int8_t* q8 = nullptr;
  float* q8_scale = nullptr;
  float* q8_sums = nullptr;
  size_t q8_round_cap = 0;
  // A round's GEMM whose streams are split among blocks of threads (k_round_blocks_split): each set's sums a tile of 8
  // columns (round_parts_cap floats), and a counter per tile (round_count_cap), zero between launches.
  float* round_parts = nullptr;
  size_t round_parts_cap = 0;
  int* round_count = nullptr;
  size_t round_count_cap = 0;
  // A round's SwiGLU in its gate|up GEMM (not wired in Lamplight 0232).
  int8_t* q8_glu = nullptr;
  float* q8_glu_scale = nullptr;
  float* q8_glu_sums = nullptr;
};

// A round's gate|up rows gu [rows][ld] whose GEMM also writes silu(gate) * up in 8 bits (not wired in 0232).
struct RoundGlu {
  const float* gu;
  int ld, I;
};
struct SideStream {
  cudaStream_t st = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
};
constexpr int kSideColumns = 2048;

// Where a launch runs and what it may use.
struct Launch {
  cudaStream_t st = nullptr;
  const Scratch* scratch = nullptr;
  const KernelOptions* opt = nullptr;
  const RoundGlu* glu = nullptr;
  const SideStream* side = nullptr;
};
const KernelOptions& opts(const Launch& L);
bool sm90_or_newer();
int compiled_arch();

// A [rows, K] weight of a GGML block type (flyx_dtype): per block its payload (the file's block without the
// binary16 scales that lead or trail it, so its fields are aligned) and those scales in a plane of their own.
struct BlockMat {
  const uint8_t* data = nullptr;     // [rows * K / values] payloads
  const uint16_t* scales = nullptr;  // their binary16 scales
  int dtype = 0;
  int rows = 0;
  bool q8 = true;                    // every pass takes its inputs in 8 bits (FLYX_ACT_Q8)
};

bool blocks_supported(int dtype, int K);
void blocks_pack(int dtype, const uint8_t* file, size_t n, uint8_t* payload, uint16_t* scales);

// Rounds (1..16 rows) with inputs in 8 bits.
void gemm_blocks_round_q8(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
void gemm_blocks_round_q8_kernel(int kernel, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                                 const Launch& L);
bool gemm_blocks_round_warps_takes(int dtype);
struct BlocksRoundConfig {
  int rows, columns, ahead, warps, staged, parts;
};
extern const BlocksRoundConfig kBlocksRoundConfigs[];
extern const int kBlocksRoundConfigCount;
void gemm_blocks_round_q8_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                              const Launch& L);
bool gemm_blocks_round_cfg_compiled(int dtype, int cfg);
bool gemm_blocks_round_kernel_compiled(int dtype, int kernel, int rows);
bool gemm_blocks_round_glu_compiled(int dtype, int cfg);
bool gemm_blocks_round_stack_compiled(const int* dtype, int n);
bool gemm_blocks_round_q8_stack_cfg(int cfg, const BlockMat* W, int n, int K, float* y, int ldy, int rows,
                                    bool accumulate, const Launch& L);
int gemm_blocks_round_default(int tuning, int dtype, int N, int rows);
int gemm_blocks_round_default_kernel(int tuning, int dtype, int N, int rows);

// The GPU's tuning table (variants/<arch>/tables/<sku>.toml): by its name, else by the loaded code's architecture,
// else -1 (the defaults).
int gemm_tuning_auto(const char* device_name, int device_cc, int code_cc);
bool gemm_tuning_pdl(int tuning);
const char* gemm_tuning_name(int tuning);

}  // namespace flyx::cuda
