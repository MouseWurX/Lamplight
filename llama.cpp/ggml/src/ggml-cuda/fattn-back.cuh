#include "common.cuh"

// Lamplight 0403: backward pass of flash attention (ggml_flash_attn_ext_back)
void ggml_cuda_flash_attn_ext_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flash_attn_ext_back_supported(const ggml_tensor * dst);
