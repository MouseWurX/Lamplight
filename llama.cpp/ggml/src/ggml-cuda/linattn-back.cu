// Lamplight 0401: CUDA backward of the linear-attention ops (GGML_OP_SSM_CONV_BACK, GGML_OP_SSM_SCAN_BACK,
// GGML_OP_GATED_DELTA_NET_BACK). Same math, packed layout and scratch layout as the CPU reference
// (ggml/src/ggml-cpu/linattn-back.cpp): sqrt(T) checkpoints, chunks walked from last to first, each recomputed into
// the chunk buffer and differentiated token by token in reverse. Sums over rows/columns go through registers, then
// float atomics, so the low bits can differ from run to run (the CPU is exact and ordered).

#include "linattn-back.cuh"

// ---------------------------------------------------------------------------------------------------------------
// ssm_conv: one thread per channel, loops the sequences (it owns d w of its channel and d sx of its rows)

static __global__ void ssm_conv_back_f32(
        const float * __restrict__ sx, const float * __restrict__ w, const float * __restrict__ dy,
        float * __restrict__ dsx, float * __restrict__ dw,
        const int64_t nk, const int64_t nc, const int64_t nt, const int64_t ns, const int64_t nx,
        const int64_t sx1, const int64_t sx2, const int64_t w1, const int64_t dy0, const int64_t dy1, const int64_t dy2) {
    const int64_t c = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nc) {
        return;
    }
    float wc[8];
    float dwc[8];
    for (int k = 0; k < nk; ++k) {
        wc[k]  = w[c*w1 + k];
        dwc[k] = 0.0f;
    }
    for (int64_t s = 0; s < ns; ++s) {
        const float * xr  = sx + c*sx1 + s*sx2;
        float       * dxr = dsx + (s*nc + c)*nx;
        for (int64_t i = 0; i < nx; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < nk; ++k) {
                const int64_t t = i - k;
                if (t >= 0 && t < nt) {
                    acc += dy[c*dy0 + t*dy1 + s*dy2]*wc[k];
                }
            }
            dxr[i] = acc;
        }
        for (int64_t t = 0; t < nt; ++t) {
            const float g = dy[c*dy0 + t*dy1 + s*dy2];
            for (int k = 0; k < nk; ++k) {
                dwc[k] += g*xr[t + k];
            }
        }
    }
    for (int k = 0; k < nk; ++k) {
        dw[c*nk + k] = dwc[k];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ssm_scan (Mamba-2): a block holds LA_SCAN_WARPS warps of RPW rows each of one head and sequence; a lane holds NPL
// of the d_state values of each of its rows. d B, d C and d dt are summed over the block's rows in shared memory
// before one atomic per value.

#define LA_SCAN_WARPS 4

static __device__ __forceinline__ float la_softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}
static __device__ __forceinline__ float la_softplus_grad(float x) {
    return x > 20.0f ? 1.0f : 1.0f/(1.0f + expf(-x));
}

struct la_scan_args {
    const float * s; const float * x; const float * dt; const float * A; const float * B; const float * C;
    const int32_t * ids; const float * go;
    float * d_x; float * d_dt; float * d_A; float * d_B; float * d_C; float * scr;
    int64_t nr, nh, nt, ns, ng, K, chunk, n_ck, n_state;
    int64_t s2, s3;          // s strides (floats)
    int64_t x2, x3;          // x strides (floats), x1 = nr
    int64_t b2, b3, c2, c3;  // B, C strides (floats), *1 = nc
};

template <int NPL, int RPW>
static __global__ void __launch_bounds__(WARP_SIZE*LA_SCAN_WARPS)
ssm_scan_back_f32(const la_scan_args p) {
    constexpr int nc = NPL*WARP_SIZE;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int64_t h = blockIdx.y;
    const int64_t s = blockIdx.z;
    const int64_t g = h/(p.nh/p.ng);
    const int64_t i0 = ((int64_t) blockIdx.x*LA_SCAN_WARPS + wid)*RPW;

    __shared__ float sB[LA_SCAN_WARPS][nc];
    __shared__ float sC[LA_SCAN_WARPS][nc];
    __shared__ float sdt[LA_SCAN_WARPS];

    const float A = p.A[h];
    const float * s0 = p.s + p.ids[s]*p.s3 + h*p.s2;

    float cur[RPW][NPL];
    float dh[RPW][NPL];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int64_t i = i0 + r;
#pragma unroll
        for (int m = 0; m < NPL; ++m) {
            cur[r][m] = i < p.nr ? s0[i*nc + m*WARP_SIZE + lane] : 0.0f;
            dh[r][m]  = 0.0f;
        }
    }
    auto base = [&](int64_t i) { return ((s*p.nh + h)*p.nr + i)*nc; };
    auto step = [&](int64_t t, float (&st)[RPW][NPL]) {
        const float sp = la_softplus(p.dt[(s*p.nt + t)*p.nh + h]);
        const float a  = expf(sp*A);
        const float * B = p.B + g*nc + t*p.b2 + s*p.b3;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int64_t i = i0 + r;
            const float u = i < p.nr ? sp*p.x[i + h*p.nr + t*p.x2 + s*p.x3] : 0.0f;
#pragma unroll
            for (int m = 0; m < NPL; ++m) {
                st[r][m] = a*st[r][m] + u*B[m*WARP_SIZE + lane];
            }
        }
    };
    auto save = [&](int64_t slot) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (i0 + r < p.nr) {
                float * dstp = p.scr + slot*p.n_state + base(i0 + r);
#pragma unroll
                for (int m = 0; m < NPL; ++m) {
                    dstp[m*WARP_SIZE + lane] = cur[r][m];
                }
            }
        }
    };
    auto load = [&](int64_t slot) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (i0 + r < p.nr) {
                const float * srcp = p.scr + slot*p.n_state + base(i0 + r);
#pragma unroll
                for (int m = 0; m < NPL; ++m) {
                    cur[r][m] = srcp[m*WARP_SIZE + lane];
                }
            }
        }
    };

    for (int64_t t = 0; t < p.nt; ++t) {
        if (t % p.chunk == 0) {
            save(t/p.chunk);
        }
        step(t, cur);
    }

    float dA = 0.0f;
    for (int64_t c = p.n_ck - 1; c >= 0; --c) {
        const int64_t t0 = c*p.chunk;
        const int64_t t1 = min(p.nt, t0 + p.chunk);
        load(c);
        for (int64_t t = t0; t < t1; ++t) {
            save(p.n_ck + t - t0);
            step(t, cur);
        }
        for (int64_t t = t1 - 1; t >= t0; --t) {
            load(p.n_ck + t - t0); // cur = state before token t
            const float dtr = p.dt[(s*p.nt + t)*p.nh + h];
            const float sp  = la_softplus(dtr);
            const float a   = expf(sp*A);
            const float * B = p.B + g*nc + t*p.b2 + s*p.b3;
            const float * C = p.C + g*nc + t*p.c2 + s*p.c3;
            const int64_t slot = p.nt - 1 - t;

            float bv[NPL], cv[NPL], dBa[NPL], dCa[NPL];
#pragma unroll
            for (int m = 0; m < NPL; ++m) {
                bv[m] = B[m*WARP_SIZE + lane];
                cv[m] = C[m*WARP_SIZE + lane];
                dBa[m] = 0.0f;
                dCa[m] = 0.0f;
            }
            float dsp = 0.0f;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int64_t i = i0 + r;
                if (i >= p.nr) {
                    continue;
                }
                const float xv = p.x[i + h*p.nr + t*p.x2 + s*p.x3];
                const float u  = sp*xv;
                const float dy = p.go[((s*p.nt + t)*p.nh + h)*p.nr + i];
                const float * gsl = slot < p.K ? p.go + p.nr*p.nh*p.nt*p.ns + ((slot*p.ns + s)*p.nh*p.nr + h*p.nr + i)*nc : nullptr;
                float du = 0.0f;
                float da = 0.0f;
#pragma unroll
                for (int m = 0; m < NPL; ++m) {
                    if (gsl) {
                        dh[r][m] += gsl[m*WARP_SIZE + lane];
                    }
                    const float hn = a*cur[r][m] + u*bv[m];
                    dCa[m]   += dy*hn;
                    dh[r][m] += dy*cv[m];
                    du       += dh[r][m]*bv[m];
                    dBa[m]   += dh[r][m]*u;
                    da       += dh[r][m]*cur[r][m];
                    dh[r][m] *= a;
                }
                du = warp_reduce_sum(du);
                da = warp_reduce_sum(da);
                if (lane == 0) {
                    p.d_x[((s*p.nt + t)*p.nh + h)*p.nr + i] = du*sp;
                }
                dsp += du*xv + da*a*A;
                dA  += da*a*sp;
            }
#pragma unroll
            for (int m = 0; m < NPL; ++m) {
                sB[wid][m*WARP_SIZE + lane] = dBa[m];
                sC[wid][m*WARP_SIZE + lane] = dCa[m];
            }
            if (lane == 0) {
                sdt[wid] = dsp;
            }
            __syncthreads();
            const int tid = wid*WARP_SIZE + lane;
            for (int n = tid; n < nc; n += WARP_SIZE*LA_SCAN_WARPS) {
                float b = 0.0f, cc = 0.0f;
#pragma unroll
                for (int ww = 0; ww < LA_SCAN_WARPS; ++ww) {
                    b  += sB[ww][n];
                    cc += sC[ww][n];
                }
                atomicAdd(p.d_B + ((s*p.nt + t)*p.ng + g)*nc + n, b);
                atomicAdd(p.d_C + ((s*p.nt + t)*p.ng + g)*nc + n, cc);
            }
            if (tid == 0) {
                float d = 0.0f;
#pragma unroll
                for (int ww = 0; ww < LA_SCAN_WARPS; ++ww) {
                    d += sdt[ww];
                }
                atomicAdd(p.d_dt + (s*p.nt + t)*p.nh + h, d*la_softplus_grad(dtr));
            }
            __syncthreads();
        }
    }
    if (lane == 0) {
        atomicAdd(p.d_A + h, dA);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gated delta net: a warp holds CPW state columns of one v head (lanes over rows), a block LA_GDN_WARPS warps.
// Columns are independent in the recurrence; d q, d k, d g and d beta are summed over the warp's columns in
// registers, then one atomic per value.

#define LA_GDN_WARPS 4

struct la_gdn_args {
    const float * q; const float * k; const float * v; const float * g; const float * beta; const float * s;
    const float * go;
    float * d_q; float * d_k; float * d_v; float * d_g; float * d_b; float * scr;
    int64_t H, T, NS, Hk, rk3, K, chunk, n_ck, n_state, g0;
    int64_t q1, q2, q3, k1, k2, k3, v1, v2, v3, s2, s3; // strides (floats)
    float scale;
};

template <int S, int CPW, bool KDA>
static __global__ void __launch_bounds__(WARP_SIZE*LA_GDN_WARPS)
gated_delta_net_back_f32(const la_gdn_args p) {
    constexpr int RPL = S/WARP_SIZE;
    constexpr int SS  = S*S;
    const int lane = threadIdx.x;
    const int64_t h  = blockIdx.x;
    const int64_t sq = blockIdx.y;
    const int     j0 = ((int) blockIdx.z*LA_GDN_WARPS + threadIdx.y)*CPW;
    const int64_t ik1 = h % p.Hk;
    const int64_t ik3 = sq/p.rk3;
    const int64_t base = (sq*p.H + h)*SS;

    float st[CPW][RPL];
    float ds[CPW][RPL];

    const float * s0 = p.s + h*p.s2 + sq*p.s3;
#pragma unroll
    for (int cc = 0; cc < CPW; ++cc) {
#pragma unroll
        for (int r = 0; r < RPL; ++r) {
            st[cc][r] = s0[(j0 + cc)*S + r*WARP_SIZE + lane];
            ds[cc][r] = 0.0f;
        }
    }

    float kr[RPL], qr[RPL], ar[RPL];
    auto token = [&](int64_t t) {
        const float * kk = p.k + ik1*p.k1 + t*p.k2 + ik3*p.k3;
        const float * qq = p.q + ik1*p.q1 + t*p.q2 + ik3*p.q3;
        const float * gg = p.g + ((sq*p.T + t)*p.H + h)*p.g0;
#pragma unroll
        for (int r = 0; r < RPL; ++r) {
            kr[r] = kk[r*WARP_SIZE + lane];
            qr[r] = qq[r*WARP_SIZE + lane];
            ar[r] = expf(gg[KDA ? r*WARP_SIZE + lane : 0]);
        }
    };
    // one token forward for every column of the warp
    auto step = [&](int64_t t) {
        token(t);
        const float * vv = p.v + h*p.v1 + t*p.v2 + sq*p.v3;
        const float beta = p.beta[(sq*p.T + t)*p.H + h];
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) {
            float pr = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                st[cc][r] *= ar[r];
                pr += st[cc][r]*kr[r];
            }
            pr = warp_reduce_sum(pr);
            const float delta = beta*(vv[j0 + cc] - pr);
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                st[cc][r] += kr[r]*delta;
            }
        }
    };
    auto save = [&](int64_t slot) {
        float * d = p.scr + slot*p.n_state + base;
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                d[(j0 + cc)*S + r*WARP_SIZE + lane] = st[cc][r];
            }
        }
    };
    auto load = [&](int64_t slot) {
        const float * d = p.scr + slot*p.n_state + base;
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                st[cc][r] = d[(j0 + cc)*S + r*WARP_SIZE + lane];
            }
        }
    };

    for (int64_t t = 0; t < p.T; ++t) {
        if (t % p.chunk == 0) {
            save(t/p.chunk);
        }
        step(t);
    }

    const float * gs = p.go + (int64_t) S*p.H*p.T*p.NS;
    for (int64_t c = p.n_ck - 1; c >= 0; --c) {
        const int64_t t0 = c*p.chunk;
        const int64_t t1 = min(p.T, t0 + p.chunk);
        load(c);
        for (int64_t t = t0; t < t1; ++t) {
            save(p.n_ck + t - t0);
            step(t);
        }
        for (int64_t t = t1 - 1; t >= t0; --t) {
            load(p.n_ck + t - t0); // st = state before token t
            token(t);
            const float * vv = p.v + h*p.v1 + t*p.v2 + sq*p.v3;
            const float beta = p.beta[(sq*p.T + t)*p.H + h];
            const float * got = p.go + ((sq*p.T + t)*p.H + h)*S;
            const int64_t slot = p.T - 1 - t;

            float dq[RPL], dk[RPL], dg[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                dq[r] = 0.0f; dk[r] = 0.0f; dg[r] = 0.0f;
            }
            float dbeta = 0.0f;
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) {
                const int j = j0 + cc;
                float pr = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    st[cc][r] *= ar[r]; // S'
                    pr += st[cc][r]*kr[r];
                }
                pr = warp_reduce_sum(pr);
                const float delta = beta*(vv[j] - pr);
                const float dO = got[j]*p.scale;
                if (slot < p.K) {
                    const float * gsl = gs + (slot*p.NS*p.H + sq*p.H + h)*SS + j*S;
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        ds[cc][r] += gsl[r*WARP_SIZE + lane];
                    }
                }
                float dd = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    dq[r] += st[cc][r]*dO + kr[r]*delta*dO;
                    ds[cc][r] += qr[r]*dO;
                    dd += ds[cc][r]*kr[r];
                }
                dd = warp_reduce_sum(dd);
                if (lane == 0) {
                    p.d_v[((sq*p.T + t)*p.H + h)*S + j] = beta*dd;
                }
                dbeta += dd*(vv[j] - pr);
                const float dpred = -beta*dd;
                float dgs = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    dk[r] += ds[cc][r]*delta + st[cc][r]*dpred;
                    const float dsp = ds[cc][r] + kr[r]*dpred;
                    if (KDA) {
                        dg[r] += dsp*st[cc][r];
                    } else {
                        dgs += dsp*st[cc][r];
                    }
                    ds[cc][r] = ar[r]*dsp;
                }
                if (!KDA) {
                    dg[0] += dgs;
                }
            }
            float * dqp = p.d_q + ((ik3*p.T + t)*p.Hk + ik1)*S;
            float * dkp = p.d_k + ((ik3*p.T + t)*p.Hk + ik1)*S;
            float * dgp = p.d_g + ((sq*p.T + t)*p.H + h)*p.g0;
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                atomicAdd(dqp + r*WARP_SIZE + lane, dq[r]);
                atomicAdd(dkp + r*WARP_SIZE + lane, dk[r]);
                if (KDA) {
                    atomicAdd(dgp + r*WARP_SIZE + lane, dg[r]);
                }
            }
            if (!KDA) {
                const float d = warp_reduce_sum(dg[0]);
                if (lane == 0) {
                    atomicAdd(dgp, d);
                }
            }
            if (lane == 0) {
                atomicAdd(p.d_b + (sq*p.T + t)*p.H + h, dbeta);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------

bool ggml_cuda_linattn_back_supported(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_SSM_CONV_BACK:
            return op->src[1]->ne[0] <= 8;
        case GGML_OP_SSM_SCAN_BACK: {
            const int64_t nc = op->src[0]->ne[0];
            return op->src[3]->ne[0] == 1 && (nc == 32 || nc == 64 || nc == 96 || nc == 128 || nc == 256) &&
                ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]) &&
                op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] == op->src[1]->ne[0]*sizeof(float) &&
                op->src[4]->nb[1] == nc*sizeof(float) && op->src[5]->nb[1] == nc*sizeof(float);
        }
        case GGML_OP_GATED_DELTA_NET_BACK: {
            const int64_t S = op->src[2]->ne[0];
            return (S == 32 || S == 64 || S == 128) && ggml_is_contiguous(op->src[5]);
        }
        default:
            return false;
    }
}

static void la_conv_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * sx = dst->src[0];
    const ggml_tensor * w  = dst->src[1];
    const ggml_tensor * dy = dst->src[2];
    const int64_t nk = w->ne[0], nc = w->ne[1], nt = dy->ne[1], ns = dy->ne[2], nx = sx->ne[0];
    GGML_ASSERT(sx->nb[0] == sizeof(float) && w->nb[0] == sizeof(float));
    float * dsx = (float *) dst->data;
    float * dw  = dsx + ggml_nelements(sx);
    const int threads = 128;
    ssm_conv_back_f32<<<(nc + threads - 1)/threads, threads, 0, ctx.stream()>>>(
        (const float *) sx->data, (const float *) w->data, (const float *) dy->data, dsx, dw,
        nk, nc, nt, ns, nx, sx->nb[1]/4, sx->nb[2]/4, w->nb[1]/4, dy->nb[0]/4, dy->nb[1]/4, dy->nb[2]/4);
}

template <int NPL>
static void la_scan_launch(const la_scan_args & a, cudaStream_t st) {
    constexpr int RPW = 4;
    const dim3 grid((a.nr + LA_SCAN_WARPS*RPW - 1)/(LA_SCAN_WARPS*RPW), a.nh, a.ns);
    const dim3 block(WARP_SIZE, LA_SCAN_WARPS, 1);
    ssm_scan_back_f32<NPL, RPW><<<grid, block, 0, st>>>(a);
}

static void la_scan_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * s  = dst->src[0];
    const ggml_tensor * x  = dst->src[1];
    const ggml_tensor * dt = dst->src[2];
    const ggml_tensor * A  = dst->src[3];
    const ggml_tensor * B  = dst->src[4];
    const ggml_tensor * C  = dst->src[5];
    la_scan_args a;
    a.s = (const float *) s->data; a.x = (const float *) x->data; a.dt = (const float *) dt->data;
    a.A = (const float *) A->data; a.B = (const float *) B->data; a.C = (const float *) C->data;
    a.ids = (const int32_t *) dst->src[6]->data; a.go = (const float *) dst->src[7]->data;
    a.d_x  = (float *) dst->data;
    a.d_dt = a.d_x  + ggml_nelements(x);
    a.d_A  = a.d_dt + ggml_nelements(dt);
    a.d_B  = a.d_A  + ggml_nelements(A);
    a.d_C  = a.d_B  + ggml_nelements(B);
    a.scr  = a.d_C  + ggml_nelements(C);
    const int64_t nc = s->ne[0];
    a.nr = x->ne[0]; a.nh = x->ne[1]; a.nt = x->ne[2]; a.ns = x->ne[3]; a.ng = B->ne[1];
    a.K = ggml_get_op_params_i32(dst, 0); a.chunk = ggml_get_op_params_i32(dst, 1);
    a.n_ck = (a.nt + a.chunk - 1)/a.chunk;
    a.n_state = nc*a.nr*a.nh*a.ns;
    a.s2 = s->nb[2]/4; a.s3 = s->nb[3]/4; a.x2 = x->nb[2]/4; a.x3 = x->nb[3]/4;
    a.b2 = B->nb[2]/4; a.b3 = B->nb[3]/4; a.c2 = C->nb[2]/4; a.c3 = C->nb[3]/4;

    cudaStream_t st = ctx.stream();
    // d dt, d A, d B and d C are atomic sums (d x is written once)
    CUDA_CHECK(cudaMemsetAsync(a.d_dt, 0, (ggml_nelements(dt) + ggml_nelements(A) + ggml_nelements(B) + ggml_nelements(C))*sizeof(float), st));
    switch (nc) {
        case 32:  la_scan_launch<1>(a, st); break;
        case 64:  la_scan_launch<2>(a, st); break;
        case 96:  la_scan_launch<3>(a, st); break;
        case 128: la_scan_launch<4>(a, st); break;
        case 256: la_scan_launch<8>(a, st); break;
        default: GGML_ABORT("ssm_scan_back: d_state %d", (int) nc);
    }
}

template <int S, bool KDA>
static void la_gdn_launch(const la_gdn_args & a, cudaStream_t st) {
    constexpr int CPW = S/16 > 0 ? (S/16 > 8 ? 8 : S/16) : 1; // 32 -> 2, 64 -> 4, 128 -> 8
    static_assert(S % (CPW*LA_GDN_WARPS) == 0, "columns");
    const dim3 grid(a.H, a.NS, S/(CPW*LA_GDN_WARPS));
    const dim3 block(WARP_SIZE, LA_GDN_WARPS, 1);
    gated_delta_net_back_f32<S, CPW, KDA><<<grid, block, 0, st>>>(a);
}

static void la_gdn_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * g = dst->src[3];
    const ggml_tensor * b = dst->src[4];
    const ggml_tensor * s = dst->src[5];
    GGML_ASSERT(q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));
    la_gdn_args a;
    a.q = (const float *) q->data; a.k = (const float *) k->data; a.v = (const float *) v->data;
    a.g = (const float *) g->data; a.beta = (const float *) b->data; a.s = (const float *) s->data;
    a.go = (const float *) dst->src[6]->data;
    a.d_q = (float *) dst->data;
    a.d_k = a.d_q + ggml_nelements(q);
    a.d_v = a.d_k + ggml_nelements(k);
    a.d_g = a.d_v + ggml_nelements(v);
    a.d_b = a.d_g + ggml_nelements(g);
    a.scr = a.d_b + ggml_nelements(b);
    const int64_t S = v->ne[0];
    a.H = v->ne[1]; a.T = v->ne[2]; a.NS = v->ne[3]; a.Hk = q->ne[1]; a.rk3 = a.NS/q->ne[3];
    a.K = ggml_get_op_params_i32(dst, 0); a.chunk = ggml_get_op_params_i32(dst, 1);
    a.n_ck = (a.T + a.chunk - 1)/a.chunk;
    a.n_state = S*S*a.H*a.NS;
    a.g0 = g->ne[0];
    a.q1 = q->nb[1]/4; a.q2 = q->nb[2]/4; a.q3 = q->nb[3]/4;
    a.k1 = k->nb[1]/4; a.k2 = k->nb[2]/4; a.k3 = k->nb[3]/4;
    a.v1 = v->nb[1]/4; a.v2 = v->nb[2]/4; a.v3 = v->nb[3]/4;
    a.s2 = s->nb[2]/4; a.s3 = s->nb[3]/4;
    a.scale = 1.0f/sqrtf((float) S);

    cudaStream_t st = ctx.stream();
    // d q, d k, d g and d beta are atomic sums (d v is written once)
    CUDA_CHECK(cudaMemsetAsync(a.d_q, 0, (ggml_nelements(q) + ggml_nelements(k))*sizeof(float), st));
    CUDA_CHECK(cudaMemsetAsync(a.d_g, 0, (ggml_nelements(g) + ggml_nelements(b))*sizeof(float), st));
    const bool kda = a.g0 == S;
    switch (S) {
        case 32:  kda ? la_gdn_launch<32,  true>(a, st) : la_gdn_launch<32,  false>(a, st); break;
        case 64:  kda ? la_gdn_launch<64,  true>(a, st) : la_gdn_launch<64,  false>(a, st); break;
        case 128: kda ? la_gdn_launch<128, true>(a, st) : la_gdn_launch<128, false>(a, st); break;
        default: GGML_ABORT("gated_delta_net_back: S_v %d", (int) S);
    }
}

void ggml_cuda_op_linattn_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_SSM_CONV_BACK:        la_conv_back(ctx, dst); break;
        case GGML_OP_SSM_SCAN_BACK:        la_scan_back(ctx, dst); break;
        case GGML_OP_GATED_DELTA_NET_BACK: la_gdn_back(ctx, dst);  break;
        default: GGML_ABORT("not a linattn back op");
    }
}
