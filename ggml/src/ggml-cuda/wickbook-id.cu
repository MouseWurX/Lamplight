// Lamplight 0309: WickBook experts on CUDA (ggml.h, ggml_wickbook_mul_mat_id). The picks are read back to the host
// (as the mul_mat_id fallback does), sorted by expert, their columns gathered in that order, and each expert with picks
// runs as one coded linear through 0304's ggml_cuda_op_wickbook on its own slice of the tables (its meta rows, row
// scales and signs; the index and book offsets in meta are into the whole tensors). The results are put back in place.
#include "wickbook.cuh"

#include <vector>

static __global__ void wb_id_gather(const float * x, const int32_t * order, float * xg, int K, int n_x, int n_used) {
    const int i = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) {
        return;
    }
    const int p = order[i];
    const int u = p % n_used, t = p / n_used;
    const int64_t col = (int64_t) t * n_x + (n_x == 1 ? 0 : u);
    xg[(int64_t) i * K + k] = x[col * K + k];
}

static __global__ void wb_id_scatter(const float * yg, const int32_t * order, float * y, int N) {
    const int i = blockIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }
    y[(int64_t) order[i] * N + n] = yg[(int64_t) i * N + n];
}

bool ggml_cuda_wickbook_id_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * ids = op->src[6];
    const int64_t K = x->ne[0], N = op->op_params[0];
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           ids->type == GGML_TYPE_I32 && K % GGML_WICKBOOK_TILE == 0 && K <= INT_MAX / 2 && N <= INT_MAX / 2 &&
           ggml_nelements(ids) <= 65535;
}

void ggml_cuda_op_wickbook_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * idx  = dst->src[0];
    ggml_tensor * x    = dst->src[1];
    ggml_tensor * book = dst->src[2];
    ggml_tensor * meta = dst->src[3];
    ggml_tensor * rs   = dst->src[4];
    ggml_tensor * sign = dst->src[5];
    const ggml_tensor * ids = dst->src[6];
    cudaStream_t st = ctx.stream();

    const int K = (int) x->ne[0], N = dst->op_params[0], E = dst->op_params[1];
    const int n_used = (int) ids->ne[0], T = (int) ids->ne[1], P = n_used * T;
    const int n_x = (int) x->ne[1];
    const int64_t n_tiles = (N + GGML_WICKBOOK_TILE - 1) / GGML_WICKBOOK_TILE;

    // the picks, on the host
    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ids_host.size(), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    auto expert_of = [&](int p) {
        const int32_t e = *(const int32_t *) (ids_host.data() + (size_t) (p % n_used) * ids->nb[0] + (size_t) (p / n_used) * ids->nb[1]);
        GGML_ASSERT(e >= 0 && e < E);
        return e;
    };
    std::vector<int32_t> start(E + 1, 0), fill(E), order(P);
    for (int p = 0; p < P; p++) {
        start[expert_of(p) + 1]++;
    }
    for (int e = 0; e < E; e++) {
        start[e + 1] += start[e];
        fill[e] = start[e];
    }
    for (int p = 0; p < P; p++) {
        order[fill[expert_of(p)]++] = p;
    }

    ggml_cuda_pool_alloc<int32_t> ord(ctx.pool(), P);
    ggml_cuda_pool_alloc<float> xg(ctx.pool(), (size_t) P * K), yg(ctx.pool(), (size_t) P * N);
    CUDA_CHECK(cudaMemcpyAsync(ord.ptr, order.data(), sizeof(int32_t) * P, cudaMemcpyHostToDevice, st));
    wb_id_gather<<<dim3((K + 255) / 256, P), 256, 0, st>>>((const float *) x->data, ord.ptr, xg.ptr, K, n_x, n_used);

    for (int e = 0; e < E; e++) {
        const int cnt = start[e + 1] - start[e];
        if (cnt == 0) {
            continue;
        }
        ggml_tensor xe = {}, me = {}, re = {}, se = {}, ye = {};
        xe.type = GGML_TYPE_F32;
        xe.buffer = x->buffer;
        xe.ne[0] = K; xe.ne[1] = cnt; xe.ne[2] = xe.ne[3] = 1;
        xe.nb[0] = sizeof(float); xe.nb[1] = (size_t) K * sizeof(float); xe.nb[2] = xe.nb[3] = xe.nb[1] * cnt;
        xe.data = xg.ptr + (size_t) start[e] * K;
        me = *meta;
        me.ne[1] = n_tiles; me.ne[2] = me.ne[3] = 1;
        me.nb[2] = me.nb[3] = me.nb[1] * n_tiles;
        me.data = (char *) meta->data + (size_t) e * n_tiles * me.nb[1];
        re = *rs;
        re.ne[0] = N;
        re.nb[1] = re.nb[2] = re.nb[3] = (size_t) N * re.nb[0];
        re.data = (char *) rs->data + (size_t) e * N * rs->nb[0];
        se = *sign;
        se.ne[0] = K;
        se.nb[1] = se.nb[2] = se.nb[3] = (size_t) K * se.nb[0];
        se.data = (char *) sign->data + (size_t) e * K * sign->nb[0];
        ye.type = GGML_TYPE_F32;
        ye.op = GGML_OP_WICKBOOK;
        ye.buffer = dst->buffer;
        ye.ne[0] = N; ye.ne[1] = cnt; ye.ne[2] = ye.ne[3] = 1;
        ye.nb[0] = sizeof(float); ye.nb[1] = (size_t) N * sizeof(float); ye.nb[2] = ye.nb[3] = ye.nb[1] * cnt;
        ye.data = yg.ptr + (size_t) start[e] * N;
        ye.src[0] = idx;
        ye.src[1] = &xe;
        ye.src[2] = book;
        ye.src[3] = &me;
        ye.src[4] = &re;
        ye.src[5] = &se;
        ggml_cuda_op_wickbook(ctx, &ye);
    }
    wb_id_scatter<<<dim3((N + 255) / 256, P), 256, 0, st>>>(yg.ptr, ord.ptr, (float *) dst->data, N);
}
