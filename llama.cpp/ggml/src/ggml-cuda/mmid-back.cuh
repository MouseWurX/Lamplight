#pragma once
#include "common.cuh"

// Lamplight 0406: GGML_OP_MUL_MAT_ID_BACK, the gradient of ggml_mul_mat_id for its input b
void ggml_cuda_op_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_mul_mat_id_back_supported(const ggml_tensor * op);
