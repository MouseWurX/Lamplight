// Lamplight 0309: WickBook experts on CUDA (ggml.h, ggml_wickbook_mul_mat_id). Two paths:
//  - card (default): wb_id_mv, the Vulkan expert shader's plan (wickbook_mv.comp, WB_ID): a block is 32 rows of one
//    128-row tile for one pick; it reads the pick's expert on the card and uses that expert's meta rows, row scales and
//    signs (the index and book offsets in meta are into the whole tensors). No read-back, so CUDA graphs stay on.
//  - host (LAMPLIGHT_WICKBOOK_CUDA_EXPERTS=host, the first version): the picks are read back to the host, sorted by
//    expert, their columns gathered in that order, each expert with picks runs through 0304's ggml_cuda_op_wickbook on
//    its slice of the tables, and the results are put back in place. On an RTX 5090 (Dec 8) it took 87 us for one
//    token at 2048 x 512 with 256 experts, 8 used, against 20 us for the Vulkan shader.
#include "wickbook.cuh"

#include <cstdlib>
#include <cstring>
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

bool ggml_cuda_wickbook_id_host() {
    static const bool v = [] {
        const char * e = getenv("LAMPLIGHT_WICKBOOK_CUDA_EXPERTS");
        return e != nullptr && strcmp(e, "host") == 0;
    }();
    return v;
}

// one pick's 32 rows of one tile; 128 threads, 4 a row (as wickbook_mv.comp with WB_ID)
static constexpr int WBI_R = 32, WBI_TPR = 4, WBI_CH = 256;

static __global__ void __launch_bounds__(128) wb_id_mv(
        const uint32_t * __restrict__ idx, const uint32_t * __restrict__ book, const int32_t * __restrict__ meta,
        const half * __restrict__ rs, const int8_t * __restrict__ sign, const float * __restrict__ x,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int K, const int N, const int n_used, const int n_x, const int64_t ids_nb1, const int p_first) {
    __shared__ float    xs[WBI_CH];
    __shared__ uint32_t bk[4096];  // the largest book: 2^12 entries of 4 int8

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x * WBI_R;
    const int tile = row0 / 128;
    const int pk = p_first + blockIdx.y;
    const int pu = pk % n_used, pt = pk / n_used;
    const int e  = ids[pt * ids_nb1 + pu];
    const int n_tiles = (N + 127) / 128;

    const int32_t * m = meta + 4 * ((int64_t) n_tiles * e + tile);
    const uint32_t dim  = (uint32_t) m[0] & 0xffu;
    const uint32_t bits = ((uint32_t) m[0] >> 8) & 0xffu;
    const uint32_t boff = (uint32_t) m[1];
    const uint32_t ioff = (uint32_t) m[2];
    const float bscale = __int_as_float(m[3]);

    const uint32_t nwords = ((1u << bits) * dim) >> 2;
    for (uint32_t i = tid; i < nwords; i += 128) {
        bk[i] = book[(boff >> 2) + i];
    }

    const int  r    = row0 + tid / WBI_TPR;
    const int  sub  = tid % WBI_TPR;
    const bool live = r < N;
    const uint32_t rowbytes = (uint32_t) (K / dim) * bits / 8u;
    const uint32_t rowstart = ioff + (uint32_t) (r % 128) * rowbytes;
    const uint32_t mask = (1u << bits) - 1u;
    const int8_t * sg = sign + (int64_t) K * e;
    const float  * xc = x + ((int64_t) pt * n_x + (n_x == 1 ? 0 : pu)) * K;

    float acc = 0.0f;
    for (int kc = 0; kc < K; kc += WBI_CH) {
        const int ch  = min(WBI_CH, K - kc);  // a multiple of 128
        const int gpr = ch / (8 * (int) dim);
        __syncthreads();
        for (int i = tid; i < WBI_CH; i += 128) {
            float v = 0.0f;
            if (i < ch) {
                v = xc[kc + i];
                v = sg[kc + i] < 0 ? -v : v;
            }
            xs[i] = v;
        }
        // H128 on each block of 128 (unnormalized; 1/sqrt(128) goes into the final scale)
#pragma unroll
        for (int h = 1; h < 128; h *= 2) {
            __syncthreads();
            for (int b = tid; b < WBI_CH / 2; b += 128) {
                const int i0 = (b / h) * (2 * h) + (b % h);
                const float a = xs[i0], c = xs[i0 + h];
                xs[i0] = a + c;
                xs[i0 + h] = a - c;
            }
        }
        __syncthreads();

        if (live) {
            for (int g = sub; g < gpr; g += WBI_TPR) {
                // the group's `bits` bytes (<= 12) as a 96-bit little-endian value q0 | q1 << 32 | q2 << 64
                const uint32_t a = rowstart + (uint32_t) (kc / (8 * (int) dim) + g) * bits;
                const uint32_t w = a >> 2, s = (a & 3u) * 8u;
                const uint32_t nw = ((a & 3u) + bits + 3u) >> 2;  // only the words the group touches
                const uint32_t w0 = idx[w];
                const uint32_t w1 = nw > 1u ? idx[w + 1] : 0u;
                const uint32_t w2 = nw > 2u ? idx[w + 2] : 0u;
                const uint32_t w3 = nw > 3u ? idx[w + 3] : 0u;
                const uint32_t q0 = s != 0u ? (w0 >> s) | (w1 << (32u - s)) : w0;
                const uint32_t q1 = s != 0u ? (w1 >> s) | (w2 << (32u - s)) : w1;
                const uint32_t q2 = s != 0u ? (w2 >> s) | (w3 << (32u - s)) : w2;
                const int xb = g * 8 * (int) dim;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t pos = (uint32_t) i * bits, wi = pos >> 5, sh = pos & 31u;
                    const uint32_t lo = wi == 0u ? q0 : wi == 1u ? q1 : q2;
                    const uint32_t hi = wi == 0u ? q1 : q2;
                    const uint32_t ev = (sh == 0u ? lo : (lo >> sh) | (hi << (32u - sh))) & mask;
                    if (dim == 4u) {
                        const uint32_t ew = bk[ev];
                        const int xi = xb + i * 4;
                        acc += (float) (int8_t) (ew & 0xff) * xs[xi] + (float) (int8_t) ((ew >> 8) & 0xff) * xs[xi + 1] +
                               (float) (int8_t) ((ew >> 16) & 0xff) * xs[xi + 2] + (float) (int8_t) (ew >> 24) * xs[xi + 3];
                    } else {
                        const uint32_t ew = bk[ev >> 1] >> ((ev & 1u) * 16u);
                        const int xi = xb + i * 2;
                        acc += (float) (int8_t) (ew & 0xff) * xs[xi] + (float) (int8_t) ((ew >> 8) & 0xff) * xs[xi + 1];
                    }
                }
            }
        }
    }
    // the 4 partial sums of each row (adjacent lanes)
    acc += __shfl_down_sync(0xffffffff, acc, 2, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 1, 4);
    if (live && sub == 0) {
        const float scale = bscale * __half2float(rs[(int64_t) N * e + r]) * 0.08838834764831845f;  // 1/sqrt(128)
        dst[(int64_t) pk * N + r] = acc * scale;
    }
}

bool ggml_cuda_wickbook_id_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * ids = op->src[6];
    const int64_t K = x->ne[0], N = op->op_params[0];
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 &&
           K % GGML_WICKBOOK_TILE == 0 && K <= INT_MAX / 2 && N <= INT_MAX / 2 &&
           ggml_nelements(op) <= INT_MAX && ggml_nelements(x) <= INT_MAX &&
           (!ggml_cuda_wickbook_id_host() || ggml_nelements(ids) <= 65535);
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

    if (!ggml_cuda_wickbook_id_host()) {
        GGML_ASSERT(((uintptr_t) idx->data & 3) == 0 && ((uintptr_t) book->data & 3) == 0);
        const int64_t ids_nb1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
        for (int first = 0; first < P; first += 65535) {
            const int np = std::min(65535, P - first);
            wb_id_mv<<<dim3((N + WBI_R - 1) / WBI_R, np), 128, 0, st>>>(
                (const uint32_t *) idx->data, (const uint32_t *) book->data, (const int32_t *) meta->data,
                (const half *) rs->data, (const int8_t *) sign->data, (const float *) x->data, (const int32_t *) ids->data,
                (float *) dst->data, K, N, n_used, n_x, ids_nb1, first);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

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
