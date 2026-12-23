// Lamplight 0403: backward pass of flash attention (ggml_flash_attn_ext_back), the same two passes as the Vulkan
// shader flash_attn_back.comp and the processor's version:
//   pass 0, one block per query row: its log-sum-exp, dO.O (from the probabilities, kept in the scratch part of dst)
//           and its q gradient;
//   pass 1, one block per key: its k and v gradients.
// Masked keys (-inf, e.g. a top-k sparse mask) are skipped. K and V are f32 or f16, head sizes up to 256, the same
// head count for k and v. No n_kv x n_q matrix is kept.
#include "fattn-back.cuh"

#define FAB_WG    64
#define FAB_MAX_D 256
#define FAB_NR    (FAB_MAX_D / FAB_WG)

struct fab_params {
    int NQ, NKV, H, HK, S, D, DV;
    int64_t q_nb1, q_nb2, q_nb3;
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb2, m_nb3;
    int m_ne2, m_ne3;
    int64_t o_nb1, o_nb2, o_nb3;
    int64_t dk_off, dv_off, scr_off;
    float scale, max_bias, softcap;
    bool has_mask, has_sinks;
};

template <typename T>
static __device__ __forceinline__ float fab_load(const T * p, int64_t i) {
    return (float) p[i];
}
template <>
__device__ __forceinline__ float fab_load<half>(const half * p, int64_t i) {
    return __half2float(p[i]);
}

static __device__ float fab_slope(const fab_params & p, int h) {
    if (p.max_bias <= 0.0f) {
        return 1.0f;
    }
    const int n_head_log2 = 1 << (31 - __clz(p.H));
    const float m0 = exp2f(-p.max_bias / n_head_log2);
    const float m1 = exp2f(-(p.max_bias / 2.0f) / n_head_log2);
    return h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1);
}

static __device__ __forceinline__ float fab_score(const fab_params & p, float qk, float mv, float & dt) {
    if (p.softcap != 0.0f) {
        const float t = tanhf(qk * (p.scale / p.softcap));
        dt = p.scale * (1.0f - t*t);
        return p.softcap * t + mv;
    }
    dt = p.scale;
    return qk * p.scale + mv;
}

static __device__ __forceinline__ float fab_mask(const fab_params & p, const half * m, int i, int h, int s, int j, float slope) {
    if (!p.has_mask) {
        return 0.0f;
    }
    const float mv = __half2float(m[i*p.m_nb1 + (h % p.m_ne2)*p.m_nb2 + (s % p.m_ne3)*p.m_nb3 + j]);
    return mv == -INFINITY ? mv : slope * mv;
}

template <typename T>
static __global__ void fab_rows(const fab_params p, const float * __restrict__ q, const T * __restrict__ k,
        const T * __restrict__ v, const half * __restrict__ m, const float * __restrict__ sinks,
        const float * __restrict__ go, float * __restrict__ dst) {
    __shared__ float sq[FAB_MAX_D];
    __shared__ float sg[FAB_MAX_D];
    __shared__ float red0[FAB_WG];
    __shared__ float red1[FAB_WG];

    const int tid = threadIdx.x;
    const int64_t id = blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (id >= (int64_t) p.NQ*p.H*p.S) {
        return;
    }
    const int i  = id % p.NQ;
    const int h  = (id / p.NQ) % p.H;
    const int s  = id / ((int64_t) p.NQ*p.H);
    const int hk = h / (p.H / p.HK);
    const float slope = fab_slope(p, h);
    const int64_t qb = i*p.q_nb1 + h*p.q_nb2 + s*p.q_nb3;
    const int64_t ob = h*p.o_nb1 + i*p.o_nb2 + s*p.o_nb3;

    for (int d = tid; d < p.D; d += FAB_WG) {
        sq[d] = q[qb + d];
    }
    for (int d = tid; d < p.DV; d += FAB_WG) {
        sg[d] = go[ob + d];
    }
    __syncthreads();

    auto qk_of = [&](int j) {
        const int64_t kb = j*p.k_nb1 + hk*p.k_nb2 + s*p.k_nb3;
        float acc = 0.0f;
        for (int d = 0; d < p.D; ++d) {
            acc += sq[d] * fab_load(k, kb + d);
        }
        return acc;
    };
    auto gv_of = [&](int j) {
        const int64_t vb = j*p.v_nb1 + hk*p.v_nb2 + s*p.v_nb3;
        float acc = 0.0f;
        for (int d = 0; d < p.DV; ++d) {
            acc += sg[d] * fab_load(v, vb + d);
        }
        return acc;
    };

    float M = -INFINITY, SUM = 0.0f;
    for (int j = tid; j < p.NKV; j += FAB_WG) {
        const float mv = fab_mask(p, m, i, h, s, j, slope);
        if (mv == -INFINITY) {
            continue;
        }
        float dt;
        const float sc = fab_score(p, qk_of(j), mv, dt);
        if (sc > M) {
            SUM = SUM * expf(M - sc) + 1.0f;
            M = sc;
        } else {
            SUM += expf(sc - M);
        }
    }
    red0[tid] = M;
    red1[tid] = SUM;
    __syncthreads();
    for (int w = FAB_WG/2; w > 0; w >>= 1) {
        if (tid < w) {
            const float m1 = red0[tid], m2 = red0[tid + w];
            const float mm = fmaxf(m1, m2);
            if (mm != -INFINITY) {
                red1[tid] = red1[tid] * expf(m1 - mm) + red1[tid + w] * expf(m2 - mm);
            }
            red0[tid] = mm;
        }
        __syncthreads();
    }
    M = red0[0];
    SUM = red1[0];
    if (p.has_sinks) {
        const float sk = sinks[h];
        if (sk > M) {
            SUM = SUM * expf(M - sk) + 1.0f;
            M = sk;
        } else {
            SUM += expf(sk - M);
        }
    }
    const float lse = SUM > 0.0f ? M + logf(SUM) : -INFINITY;
    __syncthreads();

    // dO.O from the probabilities, not the forward result (the forward kernels may round in f16)
    float part = 0.0f;
    if (lse != -INFINITY) {
        for (int j = tid; j < p.NKV; j += FAB_WG) {
            const float mv = fab_mask(p, m, i, h, s, j, slope);
            if (mv == -INFINITY) {
                continue;
            }
            float dt;
            part += expf(fab_score(p, qk_of(j), mv, dt) - lse) * gv_of(j);
        }
    }
    red0[tid] = part;
    __syncthreads();
    for (int w = FAB_WG/2; w > 0; w >>= 1) {
        if (tid < w) {
            red0[tid] += red0[tid + w];
        }
        __syncthreads();
    }
    const float dd = red0[0];
    if (tid == 0) {
        dst[p.scr_off + 2*id + 0] = lse;
        dst[p.scr_off + 2*id + 1] = dd;
    }
    __syncthreads();

    float acc[FAB_NR];
#pragma unroll
    for (int r = 0; r < FAB_NR; ++r) {
        acc[r] = 0.0f;
    }
    if (lse != -INFINITY) {
        for (int j0 = 0; j0 < p.NKV; j0 += FAB_WG) {
            const int j = j0 + tid;
            float g = 0.0f;
            if (j < p.NKV) {
                const float mv = fab_mask(p, m, i, h, s, j, slope);
                if (mv != -INFINITY) {
                    float dt;
                    const float pr = expf(fab_score(p, qk_of(j), mv, dt) - lse);
                    g = pr * (gv_of(j) - dd) * dt;
                }
            }
            red0[tid] = g;
            __syncthreads();
            const int nt = min(FAB_WG, p.NKV - j0);
            for (int t = 0; t < nt; ++t) {
                const float gt = red0[t];
                if (gt != 0.0f) {
                    const int64_t kb = (int64_t) (j0 + t)*p.k_nb1 + hk*p.k_nb2 + s*p.k_nb3;
#pragma unroll
                    for (int r = 0; r < FAB_NR; ++r) {
                        const int d = tid + r*FAB_WG;
                        if (d < p.D) {
                            acc[r] += gt * fab_load(k, kb + d);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < FAB_NR; ++r) {
        const int d = tid + r*FAB_WG;
        if (d < p.D) {
            dst[(((int64_t) s*p.H + h)*p.NQ + i)*p.D + d] = acc[r];
        }
    }
}

template <typename T>
static __global__ void fab_keys(const fab_params p, const float * __restrict__ q, const T * __restrict__ k,
        const T * __restrict__ v, const half * __restrict__ m, const float * __restrict__ go, float * __restrict__ dst) {
    __shared__ float sk[FAB_MAX_D];
    __shared__ float sv[FAB_MAX_D];
    __shared__ float red0[FAB_WG];
    __shared__ float red1[FAB_WG];

    const int tid = threadIdx.x;
    const int64_t id = blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (id >= (int64_t) p.NKV*p.HK*p.S) {
        return;
    }
    const int j  = id % p.NKV;
    const int hh = (id / p.NKV) % p.HK;
    const int s  = id / ((int64_t) p.NKV*p.HK);
    const int rr = p.H / p.HK;
    const int R  = rr * p.NQ;
    const int64_t kb = j*p.k_nb1 + hh*p.k_nb2 + s*p.k_nb3;
    const int64_t vb = j*p.v_nb1 + hh*p.v_nb2 + s*p.v_nb3;
    for (int d = tid; d < p.D; d += FAB_WG) {
        sk[d] = fab_load(k, kb + d);
    }
    for (int d = tid; d < p.DV; d += FAB_WG) {
        sv[d] = fab_load(v, vb + d);
    }
    __syncthreads();

    float acc_k[FAB_NR], acc_v[FAB_NR];
#pragma unroll
    for (int r = 0; r < FAB_NR; ++r) {
        acc_k[r] = 0.0f;
        acc_v[r] = 0.0f;
    }
    for (int r0 = 0; r0 < R; r0 += FAB_WG) {
        const int r = r0 + tid;
        float pr = 0.0f, g = 0.0f;
        if (r < R) {
            const int h = hh*rr + r / p.NQ;
            const int i = r % p.NQ;
            const int64_t row = ((int64_t) s*p.H + h)*p.NQ + i;
            const float lse = dst[p.scr_off + 2*row + 0];
            const float dd  = dst[p.scr_off + 2*row + 1];
            const float mv  = fab_mask(p, m, i, h, s, j, fab_slope(p, h));
            if (mv != -INFINITY && lse != -INFINITY) {
                const int64_t qb = i*p.q_nb1 + h*p.q_nb2 + s*p.q_nb3;
                const int64_t ob = h*p.o_nb1 + i*p.o_nb2 + s*p.o_nb3;
                float qk = 0.0f, gv = 0.0f;
                for (int d = 0; d < p.D; ++d) {
                    qk += q[qb + d] * sk[d];
                }
                for (int d = 0; d < p.DV; ++d) {
                    gv += go[ob + d] * sv[d];
                }
                float dt;
                pr = expf(fab_score(p, qk, mv, dt) - lse);
                g  = pr * (gv - dd) * dt;
            }
        }
        red0[tid] = pr;
        red1[tid] = g;
        __syncthreads();
        const int nt = min(FAB_WG, R - r0);
        for (int t = 0; t < nt; ++t) {
            const float pt = red0[t];
            const float gt = red1[t];
            if (pt != 0.0f || gt != 0.0f) {
                const int h = hh*rr + (r0 + t) / p.NQ;
                const int i = (r0 + t) % p.NQ;
                const int64_t qb = i*p.q_nb1 + h*p.q_nb2 + s*p.q_nb3;
                const int64_t ob = h*p.o_nb1 + i*p.o_nb2 + s*p.o_nb3;
#pragma unroll
                for (int rr2 = 0; rr2 < FAB_NR; ++rr2) {
                    const int d = tid + rr2*FAB_WG;
                    if (d < p.D) {
                        acc_k[rr2] += gt * q[qb + d];
                    }
                    if (d < p.DV) {
                        acc_v[rr2] += pt * go[ob + d];
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < FAB_NR; ++r) {
        const int d = tid + r*FAB_WG;
        if (d < p.D) {
            dst[p.dk_off + (((int64_t) s*p.HK + hh)*p.NKV + j)*p.D + d] = acc_k[r];
        }
        if (d < p.DV) {
            dst[p.dv_off + (((int64_t) s*p.HK + hh)*p.NKV + j)*p.DV + d] = acc_v[r];
        }
    }
}

static dim3 fab_grid(int64_t n) {
    const int64_t x = std::min<int64_t>(n, 65535);
    return dim3((unsigned) x, (unsigned) ((n + x - 1)/x), 1);
}

bool ggml_cuda_flash_attn_ext_back_supported(const ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if ((k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) || v->type != k->type || k->ne[2] != v->ne[2] ||
            dst->src[0]->ne[0] > FAB_MAX_D || v->ne[0] > FAB_MAX_D) {
        return false;
    }
    for (int i = 0; i < 7; ++i) {
        const ggml_tensor * t = dst->src[i];
        if (t && t->nb[0] != ggml_type_size(t->type)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_flash_attn_ext_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * m     = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * o     = dst->src[5];
    const ggml_tensor * go    = dst->src[6];
    GGML_ASSERT(ggml_cuda_flash_attn_ext_back_supported(dst));

    const size_t kts = ggml_type_size(k->type);
    const size_t fs  = sizeof(float);
    const size_t hs  = sizeof(half);

    fab_params p = {};
    p.NQ = q->ne[1]; p.NKV = k->ne[1]; p.H = q->ne[2]; p.HK = k->ne[2]; p.S = q->ne[3]; p.D = q->ne[0]; p.DV = v->ne[0];
    p.q_nb1 = q->nb[1]/fs;  p.q_nb2 = q->nb[2]/fs;  p.q_nb3 = q->nb[3]/fs;
    p.k_nb1 = k->nb[1]/kts; p.k_nb2 = k->nb[2]/kts; p.k_nb3 = k->nb[3]/kts;
    p.v_nb1 = v->nb[1]/kts; p.v_nb2 = v->nb[2]/kts; p.v_nb3 = v->nb[3]/kts;
    p.has_mask = m != nullptr;
    p.has_sinks = sinks != nullptr;
    if (m) {
        p.m_nb1 = m->nb[1]/hs; p.m_nb2 = m->nb[2]/hs; p.m_nb3 = m->nb[3]/hs; p.m_ne2 = m->ne[2]; p.m_ne3 = m->ne[3];
    } else {
        p.m_ne2 = 1; p.m_ne3 = 1;
    }
    // go has the shape of o and is contiguous, as is o (a flash attention result)
    GGML_ASSERT(ggml_is_contiguous(o) && ggml_is_contiguous(go));
    p.o_nb1 = o->nb[1]/fs; p.o_nb2 = o->nb[2]/fs; p.o_nb3 = o->nb[3]/fs;
    p.dk_off  = ggml_flash_attn_ext_back_offs(dst, 1)/fs;
    p.dv_off  = ggml_flash_attn_ext_back_offs(dst, 2)/fs;
    p.scr_off = ggml_flash_attn_ext_back_offs(dst, 3)/fs;
    memcpy(&p.scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&p.max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&p.softcap,  (const float *) dst->op_params + 2, sizeof(float));

    cudaStream_t stream = ctx.stream();
    const float * qd  = (const float *) q->data;
    const half  * md  = m ? (const half *) m->data : nullptr;
    const float * sd  = sinks ? (const float *) sinks->data : nullptr;
    const float * gd  = (const float *) go->data;
    float * dd = (float *) dst->data;
    const dim3 g0 = fab_grid((int64_t) p.NQ*p.H*p.S);
    const dim3 g1 = fab_grid((int64_t) p.NKV*p.HK*p.S);
    if (k->type == GGML_TYPE_F16) {
        fab_rows<half><<<g0, FAB_WG, 0, stream>>>(p, qd, (const half *) k->data, (const half *) v->data, md, sd, gd, dd);
        fab_keys<half><<<g1, FAB_WG, 0, stream>>>(p, qd, (const half *) k->data, (const half *) v->data, md, gd, dd);
    } else {
        fab_rows<float><<<g0, FAB_WG, 0, stream>>>(p, qd, (const float *) k->data, (const float *) v->data, md, sd, gd, dd);
        fab_keys<float><<<g1, FAB_WG, 0, stream>>>(p, qd, (const float *) k->data, (const float *) v->data, md, gd, dd);
    }
    CUDA_CHECK(cudaGetLastError());
}
