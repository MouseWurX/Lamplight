// Lamplight 0406: GGML_OP_MUL_MAT_ID_BACK on the card.
// dst[k, i1, t] = sum over the picks i of token t with i % ne1 == i1 of sum_j as[k, j, ids[i, t]] * g[j, i, t]
// The experts can be quantized: a group of experts at a time is turned into F32 in a pool buffer with the type's own
// to_fp32 (the same one every other op uses), then one kernel adds what each token's picks in that group give.
// Each block makes whole elements of dst (no atomics), so the result is the same every run.
#include "mmid-back.cuh"
#include "convert.cuh"

#define CUDA_MMID_BACK_BLOCK_SIZE 128

static __global__ void k_mul_mat_id_back(
        const float * __restrict__ w, const float * __restrict__ g, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int64_t K, const int64_t N, const int64_t n_used, const int64_t ne1, const int64_t T,
        const int32_t e0, const int32_t e1, const int64_t sw2,
        const int64_t sg1, const int64_t sg2, const int64_t si0, const int64_t si1, const int64_t sd1, const int64_t sd2,
        const bool first) {
    const int64_t k  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i1 = blockIdx.y;

    if (k >= K) {
        return;
    }

    for (int64_t t = blockIdx.z; t < T; t += gridDim.z) {
        float * y = dst + i1*sd1 + t*sd2 + k;
        float acc = first ? 0.0f : *y;

        for (int64_t i = i1; i < n_used; i += ne1) {
            const int32_t e = ids[i*si0 + t*si1];
            if (e < e0 || e >= e1) {
                continue; // another group's expert, or a pick left out (below 0)
            }
            const float * we = w + (int64_t) (e - e0)*sw2 + k;
            const float * gp = g + i*sg1 + t*sg2;
            for (int64_t j = 0; j < N; ++j) {
                acc += we[j*K]*gp[j];
            }
        }

        *y = acc;
    }
}

bool ggml_cuda_mul_mat_id_back_supported(const ggml_tensor * op) {
    const ggml_tensor * as  = op->src[0];
    const ggml_tensor * g   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (op->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (as->type != GGML_TYPE_F32 && ggml_get_to_fp32_cuda(as->type) == nullptr) {
        return false;
    }
    // each expert's rows next to each other, so one expert turns into F32 in one call
    return as->nb[1] == ggml_row_size(as->type, as->ne[0]) && g->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
        ids->nb[0] % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0 &&
        g->nb[1] % sizeof(float) == 0 && g->nb[2] % sizeof(float) == 0;
}

void ggml_cuda_op_mul_mat_id_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * as  = dst->src[0];
    const ggml_tensor * g   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];

    GGML_ASSERT(ggml_cuda_mul_mat_id_back_supported(dst));

    cudaStream_t stream = ctx.stream();

    const int64_t K      = as->ne[0];
    const int64_t N      = as->ne[1];
    const int64_t n_as   = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t ne1    = dst->ne[1];
    const int64_t T      = dst->ne[2];

    // experts per group: F32 experts are read in place; others up to 256 MiB of F32 at a time
    const int64_t per_expert = K*N;
    int64_t group = n_as;
    if (as->type != GGML_TYPE_F32) {
        group = std::max<int64_t>(1, std::min<int64_t>(n_as, (int64_t(256) << 20) / (per_expert*(int64_t) sizeof(float))));
    }

    ggml_cuda_pool_alloc<float> buf(ctx.pool());
    if (as->type != GGML_TYPE_F32) {
        buf.alloc(group*per_expert);
    }
    to_fp32_cuda_t to_fp32 = as->type == GGML_TYPE_F32 ? nullptr : ggml_get_to_fp32_cuda(as->type);

    const dim3 block_dims(CUDA_MMID_BACK_BLOCK_SIZE, 1, 1);
    const dim3 block_nums((K + CUDA_MMID_BACK_BLOCK_SIZE - 1)/CUDA_MMID_BACK_BLOCK_SIZE, ne1, std::min<int64_t>(T, UINT16_MAX));

    for (int64_t e0 = 0; e0 < n_as; e0 += group) {
        const int64_t e1 = std::min(n_as, e0 + group);
        const float * w;
        int64_t sw2;
        if (to_fp32 == nullptr) {
            w   = (const float *) ((const char *) as->data + e0*as->nb[2]);
            sw2 = as->nb[2]/sizeof(float);
            GGML_ASSERT(as->nb[2] % sizeof(float) == 0);
        } else {
            for (int64_t e = e0; e < e1; ++e) {
                to_fp32((const char *) as->data + e*as->nb[2], buf.get() + (e - e0)*per_expert, per_expert, stream);
            }
            w   = buf.get();
            sw2 = per_expert;
        }
        k_mul_mat_id_back<<<block_nums, block_dims, 0, stream>>>(
            w, (const float *) g->data, (const int32_t *) ids->data, (float *) dst->data,
            K, N, n_used, ne1, T, (int32_t) e0, (int32_t) e1, sw2,
            g->nb[1]/sizeof(float), g->nb[2]/sizeof(float), ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), e0 == 0);
        CUDA_CHECK(cudaGetLastError());
    }
}
