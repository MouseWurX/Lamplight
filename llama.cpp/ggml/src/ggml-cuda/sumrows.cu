#include "reduce_rows.cuh"
#include "sumrows.cuh"

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream) {
    const int  id  = ggml_cuda_get_device();
    const int  nsm = ggml_cuda_info().devices[id].nsm;
    const dim3 block_nums(nrows, 1, 1);
    if ((nrows / nsm) < 2) {
        const dim3 block_dims(512, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, ncols);
    } else {
        const dim3 block_dims(ncols < 1024 ? 32 : 128, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, ncols);
    }
}

// Lamplight 0551: ggml_sum_sqr_runs. One block for each run, at most 128 threads
static __global__ void sum_sqr_runs_f32(const char * __restrict__ x, char * __restrict__ dst, const int64_t ncols, const int64_t n_run,
        const int64_t n_out, const int64_t ne1, const size_t nb01, const size_t nb02, const size_t nb1, const size_t nb2) {
    __shared__ float part[128];

    ggml_cuda_pdl_sync(); // before the first read: a kernel launched so may start while the one before it still writes

    const int64_t block = blockIdx.x;
    const int     tid   = threadIdx.x;
    const int64_t g     = block % n_out;
    const int64_t row   = block / n_out;
    const int64_t i1    = row % ne1;
    const int64_t i2    = row / ne1;

    const float * v   = (const float *) (x + i1*nb01 + i2*nb02);
    const int64_t end = min((g + 1)*n_run, ncols);

    float sum = 0.0f;
    for (int64_t i = g*n_run + tid; i < end; i += blockDim.x) {
        sum += v[i]*v[i];
    }
    part[tid] = sum;
    for (int s = blockDim.x/2; s > 0; s /= 2) {
        __syncthreads();
        if (tid < s) {
            part[tid] += part[tid + s];
        }
    }
    if (tid == 0) {
        ((float *) (dst + i1*nb1 + i2*nb2))[g] = part[0];
    }
}

void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    if (const int32_t n_run = ggml_get_op_params_i32(dst, 0); n_run != 0) {
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
        const dim3 block_nums(ggml_nelements(dst), 1, 1);
        const dim3 block_dims(n_run <= 32 ? 16 : n_run < 1024 ? 32 : 128, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(sum_sqr_runs_f32, launch_params, (const char *) src0->data, (char *) dst->data, src0->ne[0], (int64_t) n_run,
                dst->ne[0], src0->ne[1], src0->nb[1], src0->nb[2], dst->nb[1], dst->nb[2]);
        return;
    }

    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    if (ggml_is_contiguous(src0)) {
        sum_rows_f32_cuda(src0_d, dst_d, ncols, nrows, stream);
        return;
    }

    const dim3 block_nums(nrows, 1, 1);

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    dim3 block_dims;
    if ((nrows / nsm) < 2) {
        // Increase num threads to 512 for small nrows to better hide the latency
        block_dims = dim3(512, 1, 1);
    } else {
        // Enough active SMs to hide latency, use smaller blocks to allow better scheduling
        block_dims = dim3(ncols < 1024 ? 32 : 128, 1, 1);
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const char * src0_d_bytes = (const char *) src0->data;
    ggml_cuda_kernel_launch(reduce_rows_f32_strided</*norm=*/false>, launch_params, src0_d_bytes, dst_d, ncols,
            src0->ne[1], src0->ne[2], src0->nb[1], src0->nb[2], src0->nb[3]);
}
