// Lamplight 0234 flyx-norm-q8 (see flyx-norm.cuh). The RMS part is ggml's vectorized rms_norm_f32 (norm.cu) with
// do_multiply, the same arithmetic in the same order; the 8-bit part is FLYX's k_stage_q8_round_fast
// (flyx/lamplight_blocks.cu), with its two divisions as __fdiv_rn so this file's -use_fast_math leaves them exact.
#include "flyx-norm.cuh"
#include "unary.cuh"

#ifdef GGML_CUDA_FLYX

// FLYX's round_q8_at (flyx/device.cuh): the byte of value 16 half + i of group `unit` in its row.
static __device__ __forceinline__ int flyx_round_q8_at(int unit, int units, int half) {
    const int span = unit >> 5, in_span = min(32, units - (span << 5));
    return (span << 10) + half * 16 * in_span + 16 * (unit & 31);
}

static __device__ __forceinline__ uint32_t flyx_pack_q8_four(int p0, int p1, int p2, int p3) {
    return uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
           (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
}

template <int block_size, int vpt>
// a or b may alias add_dst (in-place residual add): no __restrict__ on them
static __global__ void k_flyx_add_rms_norm_q8(const float * a, const float * b,
                                              float * add_dst, const float * __restrict__ w, float * mul_dst,
                                              const int ncols, const float eps, int8_t * q, float * d, float * sums) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int ncols4 = ncols / 4;
    const int units  = ncols / 32;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float4 * a4 = (const float4 *) (a + (int64_t) row*ncols);
    const float4 * b4 = (const float4 *) (b + (int64_t) row*ncols);
    float4 * add4     = (float4 *) (add_dst + (int64_t) row*ncols);
    const float4 * w4 = (const float4 *) w;
    float4 * dst4     = (float4 *) (mul_dst + (int64_t) row*ncols);

    float4 xs[vpt];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 x = a4[i];
            const float4 y = b4[i];
            xs[k] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
            add4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    int8_t * qr = q + (int64_t) row*ncols;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int  i     = tid + k*block_size;
        const bool valid = i < ncols4;
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            dst4[i] = r;
        }
        // FLYX's staging of a group of 32: 8 neighbouring threads, 4 values each (block_size is a multiple of 8)
        const int sub = i & 7, grp = i >> 3;
        float mx = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
#pragma unroll
        for (int o = 4; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float dg = __fdiv_rn(mx, 127.f);
        const bool  ok = valid && dg > 0.f && dg <= 3.402823466e38f;
        const int p0 = ok ? __float2int_rn(__fdiv_rn(r.x, dg)) : 0;
        const int p1 = ok ? __float2int_rn(__fdiv_rn(r.y, dg)) : 0;
        const int p2 = ok ? __float2int_rn(__fdiv_rn(r.z, dg)) : 0;
        const int p3 = ok ? __float2int_rn(__fdiv_rn(r.w, dg)) : 0;
        int s = (p0 + p1) + (p2 + p3);
#pragma unroll
        for (int o = 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (valid) {
            const int half = sub >> 2;
            reinterpret_cast<uint32_t *>(qr + flyx_round_q8_at(grp, units, half))[sub & 3] = flyx_pack_q8_four(p0, p1, p2, p3);
            if (!(sub & 3)) sums[((int64_t) row*units + grp)*2 + half] = dg*float(s);
            if (!sub) d[(int64_t) row*units + grp] = dg;
        }
    }
}

// Lamplight 0283 flyx-glu-q8: SWIGLU of split gate and up rows (unary.cu's unary_gated_op_kernel arithmetic) and the
// 8-bit staging of the product (the same staging as above), in one kernel. Grid (ceil(ncols/4 / 256), rows).
static __global__ void k_flyx_swiglu_q8(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
                                        const int ncols, const int64_t ldx, const int64_t ldg,
                                        int8_t * __restrict__ q, float * __restrict__ d, float * __restrict__ sums) {
    ggml_cuda_pdl_lc();
    const int row    = blockIdx.y;
    const int i      = blockIdx.x*blockDim.x + threadIdx.x; // float4 index in the row
    const int ncols4 = ncols / 4;
    const int units  = ncols / 32;
    const bool valid = i < ncols4;

    ggml_cuda_pdl_sync();

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        const float4 xv = ((const float4 *) (x + (int64_t) row*ldx))[i];
        const float4 gv = ((const float4 *) (g + (int64_t) row*ldg))[i];
        r.x = ggml_cuda_op_silu_single(xv.x) * gv.x;
        r.y = ggml_cuda_op_silu_single(xv.y) * gv.y;
        r.z = ggml_cuda_op_silu_single(xv.z) * gv.z;
        r.w = ggml_cuda_op_silu_single(xv.w) * gv.w;
        ((float4 *) (dst + (int64_t) row*ncols))[i] = r;
    }
    // every lane takes part in the shuffles (ncols4 % 8 == 0, so a group of 8 lanes is all valid or all not)
    const int sub = i & 7, grp = i >> 3;
    float mx = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
#pragma unroll
    for (int o = 4; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float dg = __fdiv_rn(mx, 127.f);
    const bool  ok = valid && dg > 0.f && dg <= 3.402823466e38f;
    const int p0 = ok ? __float2int_rn(__fdiv_rn(r.x, dg)) : 0;
    const int p1 = ok ? __float2int_rn(__fdiv_rn(r.y, dg)) : 0;
    const int p2 = ok ? __float2int_rn(__fdiv_rn(r.z, dg)) : 0;
    const int p3 = ok ? __float2int_rn(__fdiv_rn(r.w, dg)) : 0;
    int s = (p0 + p1) + (p2 + p3);
#pragma unroll
    for (int o = 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (valid) {
        int8_t * qr = q + (int64_t) row*ncols;
        const int half = sub >> 2;
        reinterpret_cast<uint32_t *>(qr + flyx_round_q8_at(grp, units, half))[sub & 3] = flyx_pack_q8_four(p0, p1, p2, p3);
        if (!(sub & 3)) sums[((int64_t) row*units + grp)*2 + half] = dg*float(s);
        if (!sub) d[(int64_t) row*units + grp] = dg;
    }
}

bool ggml_cuda_flyx_glu_q8_takes(int64_t ncols) {
    return ncols > 0 && ncols % 32 == 0 && ncols <= INT32_MAX;
}

void ggml_cuda_flyx_swiglu_q8(const float * x, const float * g, float * dst, int ncols, int nrows, int64_t ldx, int64_t ldg,
                              int8_t * q, float * d, float * sums, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_flyx_glu_q8_takes(ncols));
    const int n4 = ncols / 4;
    const dim3 block_dims(256, 1, 1);
    const dim3 blocks_num((n4 + 255) / 256, nrows, 1);
    const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, 0, stream };
    ggml_cuda_kernel_launch(k_flyx_swiglu_q8, launch_params, x, g, dst, ncols, ldx, ldg, q, d, sums);
}

bool ggml_cuda_flyx_norm_q8_takes(int64_t ncols) {
    return ncols > 0 && ncols % 32 == 0 && ncols / 4 <= 4096;
}

void ggml_cuda_flyx_add_rms_norm_q8(const float * a, const float * b, float * add_dst, const float * w, float * mul_dst,
                                    int ncols, int nrows, float eps, int8_t * q, float * d, float * sums,
                                    cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_flyx_norm_q8_takes(ncols));
    const int n4 = ncols / 4;
    const dim3 blocks_num(nrows, 1, 1);
#define FLYX_NORM_LAUNCH(BLOCK_SIZE, VPT) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(k_flyx_add_rms_norm_q8<BLOCK_SIZE, VPT>, launch_params, \
            a, b, add_dst, w, mul_dst, ncols, eps, q, d, sums); \
    } while (0)
    // the block sizes of rms_norm_f32_dispatch's vectorized branch (norm.cu)
    if (n4 <= 32) {
        FLYX_NORM_LAUNCH(32,   1);
    } else if (n4 <= 128) {
        FLYX_NORM_LAUNCH(128,  1);
    } else if (n4 <= 256) {
        FLYX_NORM_LAUNCH(256,  1);
    } else if (n4 <= 512) {
        FLYX_NORM_LAUNCH(512,  1);
    } else if (n4 <= 1024) {
        FLYX_NORM_LAUNCH(1024, 1);
    } else {
        FLYX_NORM_LAUNCH(1024, 4);
    }
#undef FLYX_NORM_LAUNCH
}

#else

bool ggml_cuda_flyx_norm_q8_takes(int64_t ncols) {
    GGML_UNUSED(ncols);
    return false;
}

void ggml_cuda_flyx_add_rms_norm_q8(const float *, const float *, float *, const float *, float *, int, int, float,
                                    int8_t *, float *, float *, cudaStream_t) {
    GGML_ABORT("flyx-norm-q8: built without GGML_CUDA_FLYX");
}

bool ggml_cuda_flyx_glu_q8_takes(int64_t ncols) {
    GGML_UNUSED(ncols);
    return false;
}

void ggml_cuda_flyx_swiglu_q8(const float *, const float *, float *, int, int, int64_t, int64_t, int8_t *, float *, float *,
                              cudaStream_t) {
    GGML_ABORT("flyx-glu-q8: built without GGML_CUDA_FLYX");
}

#endif // GGML_CUDA_FLYX
