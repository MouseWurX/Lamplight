#pragma once

#include "common.cuh"

#include <vector>

// Lamplight 0366: internal ops (custom ops without a function, see GGML_INTERNAL_OP_PARAMS): the MoE cache's lookup
// and fill inside the graph (see ggml-moe-plan.h)
bool ggml_cuda_internal_op_supported(const ggml_tensor * op);
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Lamplight 0533 moe-fill-async: off unless GGML_CUDA_MOE_FILL_ASYNC=1. The copies of the missing experts run on a stream of
// their own, next to the nodes that don't read them (after upstream llama.cpp's internal-ops.cu, #34267 and #35512, MIT):
// - a node waits only for the copies of the banks it reads, not for all copies of the layer;
// - the gate + up kernel of a one-token batch runs twice, first the cached experts (while the others arrive), then the
//   copied ones. Each expert's rows come from the same kernel as in one pass, so they are the same bit for bit;
// - a shared expert that no kernel fuses with the routed ones is computed first (ggml_cuda_moe_fill_hoist).
struct ggml_cuda_moe_async {
    struct open_fill {
        const ggml_tensor * node; // the fill
        cudaEvent_t         done; // recorded after its copy
    };
    cudaStream_t             stream = nullptr;
    cudaEvent_t              fork   = nullptr;
    std::vector<cudaEvent_t> events; // one for each copy that can be open
    std::vector<open_fill>   open;   // copies the main stream did not wait for yet
    bool                     split = false; // the next gate + up kernel waits for its copies itself (ggml_cuda_moe_async_miss)

    ~ggml_cuda_moe_async();
};

bool ggml_cuda_moe_async_on();

// the main stream waits for the copies that node reads or overwrites, for all of them if node is NULL
void ggml_cuda_moe_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// the same for the copies to two banks (gate may be NULL)
void ggml_cuda_moe_async_join_banks(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate);

// true if node reads or overwrites a bank or a list with an open copy
bool ggml_cuda_moe_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// for each expert of ids (one token): the expert that is being copied to its slot, or -1 if it was cached.
// NULL if ids are not the slots of an open copy
const int32_t * ggml_cuda_moe_async_miss(const ggml_backend_cuda_context & ctx, const ggml_tensor * ids);

bool ggml_cuda_is_moe_fill(const ggml_tensor * node);
