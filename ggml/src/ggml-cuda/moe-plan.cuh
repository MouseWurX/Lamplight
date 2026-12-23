#pragma once

#include "common.cuh"

// Lamplight 0366: internal ops (custom ops without a function, see GGML_INTERNAL_OP_PARAMS): the MoE cache's lookup
// and fill inside the graph (see ggml-moe-plan.h)
bool ggml_cuda_internal_op_supported(const ggml_tensor * op);
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
