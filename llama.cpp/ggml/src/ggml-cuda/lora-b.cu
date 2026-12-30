#include "lora-b.cuh"
#include "convert.cuh"

#define LORA_B_BLOCK_SIZE 256

struct lora_b_args {
    uint3    ne0;        // rows
    uint3    ne1;        // experts used (columns without ids)
    uint32_t n;          // output numbers
    int      ncols;      // the rank
    // strides in elements
    int64_t  b1, b2;
    int64_t  y1, y2;
    int64_t  base1, base2;
    int64_t  mask1, mask2;
    int64_t  d1, d2;
    int      ids1;
    float    scale;
};

// mul_mat_vec_f gives every thread a pair of columns and adds the threads up in warp_reduce_sum's order. The same order here, in
// one thread. fmaf, __fmul_rn and __fadd_rn leave the compiler nothing to contract, so scale, mask and sum round as their own
// kernels do.
template <typename T, bool half_acc, int npairs>
static __global__ void lora_b(const T * b_ptr, const float * y_ptr, const int32_t * ids_ptr, const float * base, const float * mask_ptr,
                              float * dst, const lora_b_args a) {
    const T       * GGML_CUDA_RESTRICT b    = b_ptr;
    const float   * GGML_CUDA_RESTRICT y    = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids  = ids_ptr;
    const float   * GGML_CUDA_RESTRICT mask = mask_ptr;
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= a.n) {
        return;
    }

    const uint2    dm0 = fast_div_modulo(i,     a.ne0); // <column, row>
    const uint2    dm1 = fast_div_modulo(dm0.x, a.ne1); // <token, pick>
    const uint32_t i0  = dm0.y;
    const uint32_t i1  = dm1.y;
    const uint32_t i2  = dm1.x;

    const int32_t expert = ids != nullptr ? ids[i1 + int64_t(i2)*a.ids1] : int32_t(i2);

    float v = 0.0f;
    if (expert >= 0) { // a negative id is a skipped pick
        const T     * bx = b + expert*a.b2 + i0*a.b1;
        const float * yx = y + i2*a.y2 + i1*a.y1;

        float s[npairs];
#pragma unroll
        for (int p = 0; p < npairs; ++p) {
            s[p] = 0.0f;
            if (2*p < a.ncols) {
                const bool two = 2*p + 1 < a.ncols;
                if constexpr (half_acc) {
#ifdef FP16_AVAILABLE
                    const half2 h = make_half2(bx[2*p], two ? bx[2*p + 1] : bx[2*p])*make_half2(yx[2*p], two ? yx[2*p + 1] : 0.0f);
                    s[p] = __fadd_rn(__low2float(h), __high2float(h));
#else
                    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
                } else {
                    s[p] = __fmul_rn(ggml_cuda_cast<float>(bx[2*p]), yx[2*p]);
                    if (two) {
                        s[p] = fmaf(ggml_cuda_cast<float>(bx[2*p + 1]), yx[2*p + 1], s[p]);
                    }
                }
            }
        }
#pragma unroll
        for (int o = npairs/2; o > 0; o >>= 1) {
#pragma unroll
            for (int p = 0; p < o; ++p) {
                s[p] = __fadd_rn(s[p], s[p + o]);
            }
        }
        v = s[0];
    }

    if (base != nullptr) {
        v = __fmul_rn(a.scale, v);
        if (mask != nullptr) {
            v = __fmul_rn(v, mask[i2*a.mask2 + i1*a.mask1]);
        }
        v = __fadd_rn(base[i2*a.base2 + i1*a.base1 + i0], v);
    }

    dst[i2*a.d2 + i1*a.d1 + i0] = v;
}

template <typename T, bool half_acc, int npairs>
static void lora_b_launch(const void * b, const float * y, const int32_t * ids, const float * base, const float * mask, float * dst,
                          const lora_b_args & a, cudaStream_t stream) {
    if constexpr (2*npairs < LORA_B_MAX_RANK) {
        if (a.ncols > 2*npairs) {
            lora_b_launch<T, half_acc, 2*npairs>(b, y, ids, base, mask, dst, a, stream);
            return;
        }
    }
    const dim3 block_nums((a.n + LORA_B_BLOCK_SIZE - 1)/LORA_B_BLOCK_SIZE, 1, 1);
    const dim3 block_dims(LORA_B_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
    ggml_cuda_kernel_launch(lora_b<T, half_acc, npairs>, launch_params, (const T *) b, y, ids, base, mask, dst, a);
}

bool ggml_cuda_lora_b_supported(const ggml_tensor * mm) {
    const ggml_tensor * b   = mm->src[0];
    const ggml_tensor * y   = mm->src[1];
    const ggml_tensor * ids = mm->op == GGML_OP_MUL_MAT_ID ? mm->src[2] : nullptr;

    if ((b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16 && b->type != GGML_TYPE_BF16) || y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    if (b->ne[0] > LORA_B_MAX_RANK || !ggml_is_contiguous_rows(b) || !ggml_is_contiguous_rows(y) || !ggml_is_contiguous_rows(mm)) {
        return false;
    }
    if (b->ne[3] != 1 || y->ne[3] != 1 || ggml_nelements(mm) > INT32_MAX) {
        return false;
    }
    if (ids != nullptr) {
        return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && (y->ne[1] == 1 || y->ne[1] == ids->ne[0]);
    }
    return b->ne[2] == 1 && y->ne[2] == 1;
}

void ggml_cuda_op_lora_b(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const ggml_cuda_lora_tail * tail) {
    GGML_ASSERT(ggml_cuda_lora_b_supported(mm));
    const ggml_tensor * b    = mm->src[0];
    const ggml_tensor * y    = mm->src[1];
    const ggml_tensor * ids  = mm->op == GGML_OP_MUL_MAT_ID ? mm->src[2] : nullptr;
    const ggml_tensor * mask = tail != nullptr ? tail->mask : nullptr;
    const ggml_tensor * base = tail != nullptr ? tail->base : nullptr;
    ggml_tensor       * dst  = tail != nullptr ? tail->dst  : mm;

    const size_t  ts = ggml_type_size(b->type);
    constexpr size_t sf = sizeof(float);

    lora_b_args a = {};
    a.ne0   = init_fastdiv_values(mm->ne[0]);
    a.ne1   = init_fastdiv_values(mm->ne[1]);
    a.n     = (uint32_t) ggml_nelements(mm);
    a.ncols = (int) b->ne[0];
    a.b1    = b->nb[1]/ts;
    a.b2    = b->nb[2]/ts;
    a.y1    = y->ne[1] == 1 ? 0 : y->nb[1]/sf;
    a.y2    = y->nb[2]/sf;
    a.d1    = dst->nb[1]/sf;
    a.d2    = dst->nb[2]/sf;
    a.ids1  = ids != nullptr ? (int) (ids->nb[1]/sizeof(int32_t)) : 0;
    a.scale = tail != nullptr ? tail->scale : 1.0f;
    if (base != nullptr) {
        a.base1 = base->nb[1]/sf;
        a.base2 = base->nb[2]/sf;
    }
    if (mask != nullptr) {
        a.mask1 = mask->nb[1]/sf;
        a.mask2 = mask->nb[2]/sf;
    }

    const float   * y_d    = (const float *) y->data;
    const int32_t * ids_d  = ids  != nullptr ? (const int32_t *) ids->data  : nullptr;
    const float   * base_d = base != nullptr ? (const float *)   base->data : nullptr;
    const float   * mask_d = mask != nullptr ? (const float *)   mask->data : nullptr;
    float         * dst_d  = (float *) dst->data;

    switch (b->type) {
        case GGML_TYPE_F32:
            lora_b_launch<float, false, 1>(b->data, y_d, ids_d, base_d, mask_d, dst_d, a, ctx.stream());
            break;
        case GGML_TYPE_F16: {
            // without ids as mul_mat_vec_f sums it; an expert product sums in F32
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ids == nullptr && fast_fp16_available(cc) && !ggml_cuda_float_mul_f32() && ggml_prec_get_acc(mm) == GGML_PREC_UNDEFINED) {
                lora_b_launch<half, true, 1>(b->data, y_d, ids_d, base_d, mask_d, dst_d, a, ctx.stream());
            } else {
                lora_b_launch<half, false, 1>(b->data, y_d, ids_d, base_d, mask_d, dst_d, a, ctx.stream());
            }
        } break;
        case GGML_TYPE_BF16:
            lora_b_launch<nv_bfloat16, false, 1>(b->data, y_d, ids_d, base_d, mask_d, dst_d, a, ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}
