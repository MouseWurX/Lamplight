#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Lamplight 0434: max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Lamplight 0434: max. src1 columns of an MMVQ group (writing and guess-ahead rounds), wider batches run each MUL_MAT alone.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Lamplight 0552: rows one MMVQ launch may take with every row's bits those of a one-row launch
int ggml_cuda_mmvq_exact_cols(enum ggml_type type, int cc, int64_t ncols_x, int64_t max_cols);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Lamplight 0434: n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

#define MMVQ_MAX_MOE_SUM_EXPERTS 16 // Lamplight 0436: max. experts per token of the kernel below, one warp each.

// Lamplight 0436: mm is the down projection of an expert layer (MUL_MAT_ID in the MMVQ path, 2 or more tokens); writes the sum over its
// experts times their routing weights to dst, bit for bit what the two separate kernels write.
void ggml_cuda_mul_mat_vec_q_moe_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * weights, ggml_tensor * dst);

// whether ggml_cuda_mul_mat_vec_q_moe_sum has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_moe_sum_supports_type(ggml_type type);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
