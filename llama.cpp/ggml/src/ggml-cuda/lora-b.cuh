#pragma once
#include "common.cuh"

// the longest inner size (the LoRA's rank) the few-column kernel takes
#define LORA_B_MAX_RANK 64

// Lamplight 0599: what a LoRA's B product is followed by when the whole tail runs in one kernel
struct ggml_cuda_lora_tail {
    float               scale = 1.0f;
    const ggml_tensor * mask  = nullptr; // [1, n_expert_used, n_tokens], or none
    const ggml_tensor * base  = nullptr; // what the LoRA is added to
    ggml_tensor       * dst   = nullptr; // the ADD
};

// whether ggml_cuda_op_lora_b can run this MUL_MAT / MUL_MAT_ID: a float weight with few columns
bool ggml_cuda_lora_b_supported(const ggml_tensor * mm);

// Lamplight 0598: b * y for few columns, one thread per output number, any number of tokens, no host sync.
// With a tail: base + scale*(b*y)*mask, rounded step by step as the separate kernels round it
void ggml_cuda_op_lora_b(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const ggml_cuda_lora_tail * tail);
