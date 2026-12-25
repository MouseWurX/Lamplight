#include "moe-plan.cuh"
#include "top-k-mask.cuh"
#include "../ggml-moe-plan.h"

#include <cstdlib>
#include <cstring>

// Lamplight 0366: the MoE cache's lookup and fill inside the graph, after upstream llama.cpp's in-graph cache lookup (MIT)
//
// lamplight_moe_plan: one thread runs the host's plan on the state in device memory (the lists are serial), the others
// load the state the plan reads first, so the serial part finds it in the caches
// lamplight_moe_fill: copies the missing experts from host memory, read at their host address (pinned, mapped)

#define CUDA_MOE_PLAN_BLOCK 128
#define CUDA_MOE_FILL_BLOCK 256
#define CUDA_MOE_FILL_BLOCKS 32 // 0356 run 6, L40S: 2 blocks (upstream's) 43.6 tok/s, 8 49.2, 32 49.4
#define CUDA_MOE_PLAN_MAX_SMEM (32*1024)

// The plan of one layer, with the choices of ggml_moe_plan_run (the host's plan) but in parallel where the order does not
// matter (card run 5: one thread running it all cost more than the host stop it saves):
// - the CRF of each selected expert (distinct keys) in parallel;
// - the hits move to the tails of their lists in order (one thread);
// - each miss's victim is searched by a warp, lane c walking list c, as upstream's cache_victim. Moving a slot this plan
//   selects never changes the first unselected slot of any list, so the victims are the serial plan's.
static __global__ void moe_plan_kernel(const int32_t * ids, int32_t * st, int32_t * dst, const ggml_moe_plan_layout l,
        const int il, const int n_ids, const int n_tokens) {
    extern __shared__ int32_t smem[];
    const int n_words = (l.n_expert + 31)/32;
    uint32_t * seen    = (uint32_t *) smem;               // [n_words] the selected experts
    int32_t  * first   = smem + n_words;                  // [n_expert] index in ids of the expert's first use
    int32_t  * uniq    = first + l.n_expert;              // [n_ids] the selected experts in the order of their first use
    int32_t  * s_class = uniq + n_ids;                    // [n_ids] the class of uniq[k] after its use
    int32_t  * misses  = s_class + n_ids;                 // [n_ids]
    int32_t  * s_ids   = misses + n_ids;                  // [n_ids]
    __shared__ int n_uniq, n_miss, n_hit;

    // the lists and the heads are read by the serial parts: load them into the caches in parallel first
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    for (int64_t i = 32*threadIdx.x; i < 4*(int64_t) l.n_slots + 2*GGML_MOE_PLAN_N_CLASS; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st + l.off_key + i));
    }
#endif
    for (int i = threadIdx.x; i < n_words; i += blockDim.x) {
        seen[i] = 0;
    }
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        s_ids[i] = ids[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            dst[n_ids + i] = -1;
            if (e < 0 || e >= l.n_expert) {
                continue;
            }
            if (!((seen[e >> 5] >> (e & 31)) & 1)) {
                seen[e >> 5] |= 1u << (e & 31);
                first[e]  = i;
                uniq[n++] = e;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    int32_t * map = st + l.off_map + (int64_t) il*l.n_expert;
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        const int32_t key = il*l.n_expert + uniq[k];
        const float   crf = __fadd_rn(ggml_moe_plan_decayed(st, l, il, key), 1.0f);
        st[l.off_crf  + key] = ggml_moe_plan_i(crf);
        st[l.off_last + key] = st[l.off_clock + il];
        s_class[k] = ggml_moe_plan_class(crf);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int nm = 0, nh = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t e = uniq[k];
            if (map[e] >= 0) {
                ggml_moe_plan_move(st, l, map[e], s_class[k]);
                nh++;
            } else {
                misses[nm++] = k; // as an index in uniq
            }
        }
        // in expert order, as the host does it
        for (int i = 1; i < nm; ++i) {
            const int32_t k = misses[i];
            int j = i;
            for (; j > 0 && uniq[misses[j - 1]] > uniq[k]; --j) {
                misses[j] = misses[j - 1];
            }
            misses[j] = k;
        }
        n_miss = nm;
        n_hit  = nh;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        int done = n_miss;
        for (int i = 0; i < n_miss; ++i) {
            const int32_t k = misses[i];
            const int32_t e = uniq[k];
            // lane c: the first slot of list c this plan does not select
            int32_t s     = -1;
            float   score = -1.0f;
            bool    empty = false;
            if (lane < GGML_MOE_PLAN_N_CLASS) {
                s = st[l.off_head + lane];
                while (s >= 0 && ggml_moe_plan_selected(l, seen, il, st[l.off_key + s])) {
                    s = st[l.off_next + s];
                }
                if (s >= 0) {
                    const int32_t key = st[l.off_key + s];
                    empty = key < 0;
                    if (!empty) {
                        const int32_t age = st[l.off_clock + key / l.n_expert] - st[l.off_last + key];
                        score = __fmul_rn((float) age, 1.0f / (float) (1 << lane));
                    }
                }
            }
            const unsigned m = __ballot_sync(0xffffffff, empty);
            int32_t v;
            if (m != 0) {
                v = __shfl_sync(0xffffffff, s, __ffs(m) - 1);
            } else {
                // the max score, the lower class on ties (the serial plan takes a later class only if strictly better)
                int src = lane;
#pragma unroll
                for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                    const float score_o = __shfl_xor_sync(0xffffffff, score, off);
                    const int   src_o   = __shfl_xor_sync(0xffffffff, src,   off);
                    if (score_o > score || (score_o == score && src_o < src)) {
                        score = score_o;
                        src   = src_o;
                    }
                }
                v = __shfl_sync(0xffffffff, s, src);
                v = score < 0.0f ? -1 : v;
            }
            if (v < 0) {
                done = i; // cannot happen with at most n_slots distinct experts (checked when the graph is built)
                break;
            }
            if (lane == 0) {
                const int32_t old = st[l.off_key + v];
                if (old >= 0) {
                    st[l.off_map + old] = -1;
                } else {
                    st[l.off_filled]++;
                }
                st[l.off_key + v] = il*l.n_expert + e;
                map[e] = v;
                ggml_moe_plan_move(st, l, v, s_class[k]);
                dst[n_ids + first[e]] = e; // copied at its first use
            }
            __syncwarp();
        }
        if (lane == 0) {
            st[l.off_clock + il] += n_tokens;
            st[l.off_hits]   += n_hit;
            st[l.off_misses] += done;
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = s_ids[i];
        dst[i] = e >= 0 && e < l.n_expert && map[e] >= 0 ? map[e] : 0;
    }
}

static size_t moe_plan_smem(const ggml_moe_plan_layout & l, int64_t n_ids) {
    return ((l.n_expert + 31)/32 + l.n_expert + 4*n_ids)*sizeof(int32_t);
}

static ggml_moe_plan_layout moe_plan_layout(const ggml_tensor * op) {
    const int32_t * pp = op->op_params + GGML_INTERNAL_OP_PARAMS;
    return ggml_moe_plan_make_layout(pp[3], pp[2], pp[1], pp[4]);
}

static bool ggml_cuda_moe_plan_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    const ggml_tensor * st  = op->src[1];
    if (ids == nullptr || st == nullptr || ids->type != GGML_TYPE_I32 || st->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(ids) || !ggml_is_contiguous(st) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t * pp = op->op_params + GGML_INTERNAL_OP_PARAMS;
    const ggml_moe_plan_layout l = moe_plan_layout(op);
    const int64_t n_ids = ggml_nelements(ids);
    return pp[0] >= 0 && pp[0] < l.n_layer && l.n_slots > 0 && l.n_expert > 0 && ggml_nelements(st) >= l.size &&
        op->ne[0] == n_ids && op->ne[1] == 2 && pp[5] > 0 && moe_plan_smem(l, n_ids) <= CUDA_MOE_PLAN_MAX_SMEM;
}

static void ggml_cuda_moe_plan(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    const int32_t * pp = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    const ggml_moe_plan_layout l = moe_plan_layout(dst);
    const int n_ids = (int) ggml_nelements(ids);
    moe_plan_kernel<<<1, CUDA_MOE_PLAN_BLOCK, moe_plan_smem(l, n_ids), ctx.stream()>>>(
        (const int32_t *) ids->data, (int32_t *) dst->src[1]->data, (int32_t *) dst->data, l, pp[0], n_ids, pp[5]);
    CUDA_CHECK(cudaGetLastError());
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster (upstream's cache_fill)
// Lamplight 0375: the host's experts lie row_size apart, the bank's slots slot_size apart (bigger when striped, 0051)
static __global__ void moe_fill_kernel(const int32_t * plan, const char * host, char * dst, const int n, const int64_t row_size,
        const int64_t slot_size) {
    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = plan[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + plan[k]*slot_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

static bool moe_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 != nullptr && b0 != nullptr && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

ggml_cuda_moe_async::~ggml_cuda_moe_async() {
    for (cudaEvent_t e : events) {
        CUDA_CHECK(cudaEventDestroy(e));
    }
    if (fork != nullptr) {
        CUDA_CHECK(cudaEventDestroy(fork));
    }
    if (stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
}

bool ggml_cuda_moe_async_on() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false; // untested there
#else
    static const bool on = getenv("GGML_CUDA_MOE_FILL_ASYNC") != nullptr && atoi(getenv("GGML_CUDA_MOE_FILL_ASYNC")) != 0;
    return on;
#endif
}

// a copy reads the list (its node, in place on the plan) and writes the bank (its src[1])
static bool moe_async_needs(const ggml_tensor * fill, const ggml_tensor * node) {
    if (ggml_cuda_is_moe_fill(node)) {
        return fill->src[1]->data == node->src[1]->data; // the banks of a layer can be striped (0051), their slots never overlap
    }
    if (moe_overlap(node, fill->src[1]) || moe_overlap(node, fill)) {
        return true;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (node->src[j] != nullptr && moe_overlap(node->src[j], fill->src[1])) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_moe_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_moe_async & as = *ctx.moe_async;
    for (size_t i = 0; i < as.open.size(); ) {
        if (node == nullptr || moe_async_needs(as.open[i].node, node)) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.open[i].done, 0));
            as.open.erase(as.open.begin() + i);
        } else {
            ++i;
        }
    }
}

void ggml_cuda_moe_async_join_banks(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate) {
    ggml_cuda_moe_async & as = *ctx.moe_async;
    for (size_t i = 0; i < as.open.size(); ) {
        const ggml_tensor * bank = as.open[i].node->src[1];
        if (moe_overlap(bank, up) || (gate != nullptr && moe_overlap(bank, gate))) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.open[i].done, 0));
            as.open.erase(as.open.begin() + i);
        } else {
            ++i;
        }
    }
}

bool ggml_cuda_moe_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    for (const auto & o : ctx.moe_async->open) {
        if (moe_async_needs(o.node, node)) {
            return true;
        }
    }
    return false;
}

const int32_t * ggml_cuda_moe_async_miss(const ggml_backend_cuda_context & ctx, const ggml_tensor * ids) {
    if (!ctx.moe_async->split) {
        return nullptr;
    }
    for (const auto & o : ctx.moe_async->open) {
        if (o.node->data == ids->data && o.node->ne[0] == ggml_nelements(ids)) {
            return (const int32_t *) o.node->data + o.node->ne[0];
        }
    }
    return nullptr;
}

// the stream a copy runs on, after what the main stream got so far
static cudaStream_t moe_async_fork(ggml_backend_cuda_context & ctx) {
    ggml_cuda_moe_async & as = *ctx.moe_async;
    if (as.stream == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&as.fork, cudaEventDisableTiming));
        GGML_LOG_INFO("moe-fill-async: missing experts are copied on a stream of their own (GGML_CUDA_MOE_FILL_ASYNC=1)\n");
    }
    CUDA_CHECK(cudaEventRecord(as.fork, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(as.stream, as.fork, 0));
    return as.stream;
}

static void moe_async_opened(ggml_backend_cuda_context & ctx, const ggml_tensor * fill) {
    ggml_cuda_moe_async & as = *ctx.moe_async;
    cudaEvent_t done = nullptr;
    for (cudaEvent_t e : as.events) {
        bool used = false;
        for (const auto & o : as.open) {
            used = used || o.done == e;
        }
        if (!used) {
            done = e;
            break;
        }
    }
    if (done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        as.events.push_back(done);
    }
    CUDA_CHECK(cudaEventRecord(done, as.stream));
    as.open.push_back({ fill, done });
}

bool ggml_cuda_is_moe_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "lamplight_moe_fill") == 0;
}

static const char * moe_fill_host(const ggml_tensor * op, int64_t * expert_size = nullptr) {
    int64_t addr[3];
    memcpy(addr, op->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(addr));
    if (expert_size) {
        *expert_size = addr[2];
    }
    return (const char *) (intptr_t) addr[0];
}

// true if the card reads the host memory at its host address
static bool moe_host_mapped(const void * ptr) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ptr);
    return false; // untested there
#else
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
#endif
}

static bool ggml_cuda_moe_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * plan = op->src[0];
    const ggml_tensor * rows = op->src[1];
    if (plan == nullptr || rows == nullptr || plan->type != GGML_TYPE_I32 || !ggml_is_contiguous(plan) || plan->ne[1] < 2) {
        return false;
    }
    // 0375: a bank laid out slot by slot (0051) is not contiguous; its experts are
    int64_t expert_size = 0;
    const char * host = moe_fill_host(op, &expert_size);
    if (expert_size <= 0 || (size_t) expert_size > rows->nb[2] || (size_t) expert_size != rows->nb[1]*rows->ne[1]) {
        return false;
    }
    // a graph that is only measured has no host address
    return host == nullptr || moe_host_mapped(host);
}

static void ggml_cuda_moe_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[1];
    int64_t expert_size = 0;
    const char * host = moe_fill_host(dst, &expert_size);
    GGML_ASSERT(host != nullptr);
    // GGML_CUDA_MOE_FILL_BLOCKS: how many blocks read the host experts over the bus (default 32)
    static const int n_blocks = getenv("GGML_CUDA_MOE_FILL_BLOCKS") && atoi(getenv("GGML_CUDA_MOE_FILL_BLOCKS")) > 0 ?
        atoi(getenv("GGML_CUDA_MOE_FILL_BLOCKS")) : CUDA_MOE_FILL_BLOCKS;
    const bool async = ggml_cuda_moe_async_on(); // Lamplight 0533
    cudaStream_t stream = async ? moe_async_fork(ctx) : ctx.stream();
    moe_fill_kernel<<<n_blocks, CUDA_MOE_FILL_BLOCK, 0, stream>>>(
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], expert_size, (int64_t) rows->nb[2]);
    CUDA_CHECK(cudaGetLastError());
    if (async) {
        moe_async_opened(ctx, dst);
    }
}

// Lamplight 0444, see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "lamplight_moe_plan", ggml_cuda_moe_plan_supported, ggml_cuda_moe_plan },
    { "lamplight_moe_fill", ggml_cuda_moe_fill_supported, ggml_cuda_moe_fill },
    { "ggml_internal_top_k_rows", ggml_cuda_top_k_rows_supported, ggml_cuda_op_top_k_rows },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
