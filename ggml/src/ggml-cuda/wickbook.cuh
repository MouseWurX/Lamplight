#pragma once

#include "common.cuh"

// Lamplight 0304: GGML_OP_WICKBOOK (ggml_wickbook_mul_mat), a WickBook-coded linear
bool ggml_cuda_wickbook_supported(const ggml_tensor * op);
void ggml_cuda_op_wickbook(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// consecutive coded linears of one input (q/k/v, gate/up) in one launch: how many from node i (their node indices in
// members, views between them skipped), and the run
int ggml_cuda_wickbook_group(const ggml_cgraph * cgraph, int i, int * members);
void ggml_cuda_op_wickbook_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
