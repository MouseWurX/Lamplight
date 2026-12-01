#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

// Lamplight 0128 (upstream #32500): GGML_CUDA_FUSE_MROPE=1 (off unless set) lets RMS_NORM + MUL + ROPE fuse for
// M-RoPE and interleaved M-RoPE brains (Qwen 3.5 / 3.6) and uses upstream's tuned block sizes. Changes the summing
// order, so words may differ: a Turbo key until Bob's held-out jobs say it does no harm.
static inline bool ggml_cuda_fuse_mrope_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_MROPE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
