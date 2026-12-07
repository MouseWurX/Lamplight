#pragma once

#include "common.h"

// Lamplight 0304: the CPU WickBook op (GGML_OP_WICKBOOK, ggml_wickbook_mul_mat)

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_wickbook(const struct ggml_compute_params * params, struct ggml_tensor * dst);
size_t ggml_compute_forward_wickbook_work_size(const struct ggml_tensor * dst, int n_tasks);

#ifdef __cplusplus
}
#endif
