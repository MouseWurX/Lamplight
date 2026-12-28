#pragma once
#include "common.cuh"

// Lamplight 0625: GGML_OP_ADD_GRAM (ggml_add_gram), the sums of x x^T of a matrix's inputs
void ggml_cuda_op_add_gram(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_add_gram_supported(const ggml_tensor * op);
