#pragma once

#include "common.cuh"

// Lamplight 0304: GGML_OP_WICKBOOK (ggml_wickbook_mul_mat), a WickBook-coded linear
bool ggml_cuda_wickbook_supported(const ggml_tensor * op);
void ggml_cuda_op_wickbook(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// Lamplight 0309: WickBook experts (ggml_wickbook_mul_mat_id: GGML_OP_WICKBOOK with src[6], wickbook-id.cu)
bool ggml_cuda_wickbook_id_supported(const ggml_tensor * op);
bool ggml_cuda_wickbook_id_host(); // LAMPLIGHT_WICKBOOK_CUDA_EXPERTS=host: the read-back path (no CUDA graph)
void ggml_cuda_op_wickbook_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
