#pragma once

// Lamplight 0401: CUDA backward of the linear-attention ops

#include "common.cuh"

bool ggml_cuda_linattn_back_supported(const ggml_tensor * op);
void ggml_cuda_op_linattn_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
