#pragma once

#include "common.cuh"

// Lamplight 0304: GGML_OP_WICKBOOK (ggml_wickbook_mul_mat), a WickBook-coded linear
bool ggml_cuda_wickbook_supported(const ggml_tensor * op);
void ggml_cuda_op_wickbook(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
