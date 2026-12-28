// Lamplight 0625: GGML_OP_ADD_GRAM on the card (ggml_add_gram).
// Two kernels. The first lists each expert's rows in the order of the tokens, one thread for each expert, and counts them.
// The second makes the lower triangle in tiles of 32 x 32: a block reads both sides of its tile from every row of the list,
// 2 x 2 elements a thread, and adds to the sums once at the end. Nothing is atomic, so the result is the same every run.
#include "add-gram.cuh"

#define GRAM_TILE       32
#define GRAM_LIST_BLOCK 64

struct gram_params {
    int64_t n;       // numbers in a row
    int64_t n_exp;
    int64_t expert0;
    int64_t k;       // picks of a token; without picks 1
    int64_t cap;     // the most rows an expert can get: one for each token; without picks all rows
    int64_t ne1, ne2;       // x: rows of a token, tokens
    int64_t s1, s2, s3;     // x's steps, in floats
    int64_t si0, si1;       // the picks' steps, in ints
};

// where row r of all rows starts in x, in floats
static __device__ __forceinline__ int64_t gram_row(const gram_params & p, int64_t r) {
    return (r % p.ne1)*p.s1 + (r/p.ne1 % p.ne2)*p.s2 + r/p.ne1/p.ne2*p.s3;
}

static __global__ void k_gram_list(const int32_t * __restrict__ ids, uint32_t * __restrict__ count, int64_t * __restrict__ list,
        float * __restrict__ sums, const gram_params p) {
    ggml_cuda_pdl_sync(); // before the first read

    const int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= p.n_exp) {
        return;
    }
    int64_t * rows = list + e*p.cap;
    uint32_t c = 0;
    for (int64_t t = 0; t < p.cap; t++) {
        if (ids == nullptr) {
            rows[c++] = gram_row(p, t);
            continue;
        }
        for (int64_t i = 0; i < p.k; i++) {
            if (ids[i*p.si0 + t*p.si1] - p.expert0 == e && c < p.cap) {
                rows[c++] = (i % p.ne1)*p.s1 + t*p.s2;
            }
        }
    }
    count[e] = c;
    ((uint32_t *) sums)[e*p.n*(p.n + 1) + p.n*p.n] += c;
}

static __global__ void k_gram_add(const float * __restrict__ x, const uint32_t * __restrict__ count, const int64_t * __restrict__ list,
        float * __restrict__ sums, const gram_params p) {
    ggml_cuda_pdl_sync(); // before the first read

    const int64_t e = blockIdx.y;
    const uint32_t c = count[e];
    if (c == 0) {
        return;
    }
    // the tile's place in the triangle: ti*(ti + 1)/2 + tj, tj <= ti
    const int64_t tile = (int64_t) blockIdx.z*gridDim.x + blockIdx.x;
    int64_t ti = (int64_t) ((sqrtf(8.0f*tile + 1.0f) - 1.0f)*0.5f);
    while (ti*(ti + 1)/2 > tile) { ti--; }
    while ((ti + 1)*(ti + 2)/2 <= tile) { ti++; }
    const int64_t tj = tile - ti*(ti + 1)/2;

    const int64_t j = tj*GRAM_TILE + threadIdx.x*2;
    const int64_t i = ti*GRAM_TILE + threadIdx.y*2;
    if (i >= p.n || j > i + 1) {
        return; // outside, or all above the diagonal
    }
    const bool i_two = i + 1 < p.n;
    const bool j_two = j + 1 < p.n;

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    const int64_t * rows = list + e*p.cap;
    for (uint32_t r = 0; r < c; r++) {
        const float * v = x + rows[r];
        const float a0 = v[i];
        const float a1 = i_two ? v[i + 1] : 0.0f;
        const float b0 = j < p.n ? v[j] : 0.0f;
        const float b1 = j_two ? v[j + 1] : 0.0f;
        s00 += a0*b0;
        s01 += a0*b1;
        s10 += a1*b0;
        s11 += a1*b1;
    }

    float * out = sums + e*p.n*(p.n + 1) + i*p.n + j;
    if (j <= i) {
        out[0] += s00;
    }
    if (j + 1 <= i) {
        out[1] += s01;
    }
    if (i_two && j <= i + 1) {
        out[p.n] += s10;
    }
    if (i_two && j_two && j + 1 <= i + 1) {
        out[p.n + 1] += s11;
    }
}

bool ggml_cuda_add_gram_supported(const ggml_tensor * op) {
    const ggml_tensor * x   = op->src[0];
    const ggml_tensor * ids = op->src[1];
    return op->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
        x->nb[1] % sizeof(float) == 0 && x->nb[2] % sizeof(float) == 0 && x->nb[3] % sizeof(float) == 0 && op->ne[2] <= UINT16_MAX &&
        (ids == nullptr || (ids->type == GGML_TYPE_I32 && ids->nb[0] % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0));
}

void ggml_cuda_op_add_gram(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * ids = dst->src[1];

    GGML_ASSERT(ggml_cuda_add_gram_supported(dst));

    gram_params p;
    p.n       = x->ne[0];
    p.n_exp   = dst->ne[2];
    p.expert0 = ggml_get_op_params_i32(dst, 0);
    p.k       = ids ? ids->ne[0] : 1;
    p.cap     = ids ? ids->ne[1] : ggml_nrows(x);
    p.ne1     = x->ne[1];
    p.ne2     = x->ne[2];
    p.s1      = x->nb[1]/sizeof(float);
    p.s2      = x->nb[2]/sizeof(float);
    p.s3      = x->nb[3]/sizeof(float);
    p.si0     = ids ? ids->nb[0]/sizeof(int32_t) : 0;
    p.si1     = ids ? ids->nb[1]/sizeof(int32_t) : 0;
    if (p.cap == 0) {
        return;
    }

    ggml_cuda_pool_alloc<int64_t>  list(ctx.pool(), p.n_exp*p.cap);
    ggml_cuda_pool_alloc<uint32_t> count(ctx.pool(), p.n_exp);

    cudaStream_t stream = ctx.stream();

    {
        const dim3 block_nums((p.n_exp + GRAM_LIST_BLOCK - 1)/GRAM_LIST_BLOCK, 1, 1);
        const dim3 block_dims(GRAM_LIST_BLOCK, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(k_gram_list, launch_params, ids ? (const int32_t *) ids->data : (const int32_t *) nullptr, count.get(), list.get(),
                (float *) dst->data, p);
    }
    {
        const int64_t side    = (p.n + GRAM_TILE - 1)/GRAM_TILE;
        const int64_t n_tiles = side*(side + 1)/2;
        const int64_t nx      = std::min<int64_t>(n_tiles, 32768);
        // tiles past the last one start outside the matrix and return at once
        const dim3 block_nums(nx, p.n_exp, (n_tiles + nx - 1)/nx);
        const dim3 block_dims(GRAM_TILE/2, GRAM_TILE/2, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(k_gram_add, launch_params, (const float *) x->data, (const uint32_t *) count.get(), (const int64_t *) list.get(),
                (float *) dst->data, p);
    }
}
