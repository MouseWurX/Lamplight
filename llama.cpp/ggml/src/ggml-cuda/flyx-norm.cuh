// Lamplight 0234 flyx-norm-q8: a residual add, its RMS norm times the norm weight, and the 8-bit rows FLYX's rounds
// read, in one kernel (after FLYX's k_rmsnorm_q8, enwove/flyx, Apache-2.0).
#pragma once

#include "common.cuh"

// Whether flyx_add_rms_norm_q8 takes rows of ncols values (the block sizes ggml's own vectorized RMS norm uses, so
// the sums run in the same order and the outputs are the same bits).
bool ggml_cuda_flyx_norm_q8_takes(int64_t ncols);

// add_dst = a + b; mul_dst = rms_norm(add_dst, eps) * w (w one row of ncols); q, d, sums: mul_dst's rows in 8 bits
// as FLYX's k_stage_q8_round_fast writes them (q [rows][ncols] by round_q8_at, d [rows][ncols/32], sums
// [rows][ncols/16]). Rows contiguous, every pointer 16-byte aligned, ncols % 32 == 0.
void ggml_cuda_flyx_add_rms_norm_q8(const float * a, const float * b, float * add_dst, const float * w, float * mul_dst,
                                    int ncols, int nrows, float eps, int8_t * q, float * d, float * sums,
                                    cudaStream_t stream);

// Lamplight 0283 flyx-glu-q8: dst = silu(x) * g (rows of ncols, x and g rows ldx and ldg floats apart, dst contiguous),
// as unary.cu's SWIGLU, and dst's rows in 8 bits as flyx_add_rms_norm_q8 writes them. ncols % 32 == 0, 16-byte aligned.
bool ggml_cuda_flyx_glu_q8_takes(int64_t ncols);
void ggml_cuda_flyx_swiglu_q8(const float * x, const float * g, float * dst, int ncols, int nrows, int64_t ldx, int64_t ldg,
                              int8_t * q, float * d, float * sums, cudaStream_t stream);
