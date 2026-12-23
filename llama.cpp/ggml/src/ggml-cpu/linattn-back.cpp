// Lamplight 0400: CPU backward of the linear-attention ops (GGML_OP_SSM_CONV_BACK, GGML_OP_SSM_SCAN_BACK,
// GGML_OP_GATED_DELTA_NET_BACK). This is the reference the CUDA (0401) and Vulkan (0402) kernels are checked against.
//
// The recurrent ops keep only sqrt(T) states: a forward run saves the state every `chunk` tokens in the scratch tail
// of dst, then the chunks are walked from the last to the first, each recomputed from its checkpoint into the chunk
// buffer (state before each token) and differentiated token by token in reverse.

#include "linattn-back.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstring>
#include <vector>

static inline float linattn_softplus(float x) {
    // same as ggml_compute_softplus_f32
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static inline float linattn_softplus_grad(float x) {
    return (x > 20.0f) ? 1.0f : 1.0f/(1.0f + expf(-x));
}

// ---------------------------------------------------------------------------------------------------------------
// ssm_conv: y[c, t, s] = sum_k sx[t + k, c, s] * w[k, c]

void ggml_compute_forward_ssm_conv_back(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * sx = dst->src[0]; // [d_conv - 1 + n_t, d_inner, n_s]
    const ggml_tensor * w  = dst->src[1]; // [d_conv, d_inner]
    const ggml_tensor * dy = dst->src[2]; // [d_inner, n_t, n_s]

    const int64_t nk = w->ne[0];
    const int64_t nc = w->ne[1];
    const int64_t nt = dy->ne[1];
    const int64_t ns = dy->ne[2];
    const int64_t nx = sx->ne[0];

    float * dsx = (float *) dst->data;                    // [nx, nc, ns]
    float * dw  = (float *) dst->data + ggml_nelements(sx); // [nk, nc]

    for (int64_t c = params->ith; c < nc; c += params->nth) {
        const float * wc = (const float *) ((const char *) w->data + c*w->nb[1]);
        float * dwc = dw + c*nk;
        for (int64_t k = 0; k < nk; ++k) {
            dwc[k] = 0.0f;
        }
        for (int64_t s = 0; s < ns; ++s) {
            const float * xr  = (const float *) ((const char *) sx->data + c*sx->nb[1] + s*sx->nb[2]);
            float       * dxr = dsx + (s*nc + c)*nx;
            for (int64_t i = 0; i < nx; ++i) {
                dxr[i] = 0.0f;
            }
            for (int64_t t = 0; t < nt; ++t) {
                const float g = *(const float *) ((const char *) dy->data + c*dy->nb[0] + t*dy->nb[1] + s*dy->nb[2]);
                for (int64_t k = 0; k < nk; ++k) {
                    dxr[t + k] += g*wc[k];
                    dwc[k]     += g*xr[t + k];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ssm_scan (Mamba-2), per row i of head h:
//   sp = softplus(dt), a = exp(sp*A[h]), u = sp*x[i]
//   st[n] = a*st_prev[n] + u*B[n]
//   y[i]  = sum_n st[n]*C[n]

void ggml_compute_forward_ssm_scan_back(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src_s  = dst->src[0]; // s  {d_state, dim, n_head, n_rs}
    const ggml_tensor * src_x  = dst->src[1]; // x  {dim, n_head, n_t, n_s}
    const ggml_tensor * src_dt = dst->src[2]; // dt {n_head, n_t, n_s}
    const ggml_tensor * src_A  = dst->src[3]; // A  {1, n_head}
    const ggml_tensor * src_B  = dst->src[4]; // B  {d_state, n_group, n_t, n_s}
    const ggml_tensor * src_C  = dst->src[5]; // C  {d_state, n_group, n_t, n_s}
    const ggml_tensor * src_id = dst->src[6]; // ids {n_s}
    const ggml_tensor * dout   = dst->src[7]; // grad of [y | K state slots]

    const int64_t nc = src_s->ne[0];
    const int64_t nr = src_x->ne[0];
    const int64_t nh = src_x->ne[1];
    const int64_t nt = src_x->ne[2];
    const int64_t ns = src_x->ne[3];
    const int64_t ng = src_B->ne[1];
    const int64_t hg = nh/ng;
    const int64_t K     = ggml_get_op_params_i32(dst, 0);
    const int64_t chunk = ggml_get_op_params_i32(dst, 1);
    const int64_t n_ck  = (nt + chunk - 1)/chunk;
    const int64_t n_state = nc*nr*nh*ns;

    GGML_ASSERT(src_A->ne[0] == 1);

    float * d_x  = (float *) dst->data;
    float * d_dt = d_x  + ggml_nelements(src_x);
    float * d_A  = d_dt + ggml_nelements(src_dt);
    float * d_B  = d_A  + ggml_nelements(src_A);
    float * d_C  = d_B  + ggml_nelements(src_B);
    float * scr  = d_C  + ggml_nelements(src_C);

    const float * go   = (const float *) dout->data;
    const float * gs   = go + ggml_nelements(src_x); // K slots of {d_state, dim, n_head, n_s}
    const int32_t * ids = (const int32_t *) src_id->data;
    const float * A = (const float *) src_A->data;

    auto X  = [&](int64_t i, int64_t h, int64_t t, int64_t s) {
        return *(const float *) ((const char *) src_x->data + i*src_x->nb[0] + h*src_x->nb[1] + t*src_x->nb[2] + s*src_x->nb[3]);
    };
    auto DT = [&](int64_t h, int64_t t, int64_t s) {
        return *(const float *) ((const char *) src_dt->data + h*src_dt->nb[0] + t*src_dt->nb[1] + s*src_dt->nb[2]);
    };
    auto Bp = [&](const ggml_tensor * T, int64_t g, int64_t t, int64_t s) {
        return (const float *) ((const char *) T->data + g*T->nb[1] + t*T->nb[2] + s*T->nb[3]);
    };

    std::vector<float> dh(nc);

    // a unit is a group: it owns d B and d C of the group and d dt, d A of its heads
    for (int64_t g = params->ith; g < ng; g += params->nth) {
        for (int64_t s = 0; s < ns; ++s) {
            for (int64_t t = 0; t < nt; ++t) {
                memset(d_B + ((s*nt + t)*ng + g)*nc, 0, nc*sizeof(float));
                memset(d_C + ((s*nt + t)*ng + g)*nc, 0, nc*sizeof(float));
            }
        }
        for (int64_t h = g*hg; h < (g + 1)*hg; ++h) {
            float dA = 0.0f;
            for (int64_t s = 0; s < ns; ++s) {
                for (int64_t t = 0; t < nt; ++t) {
                    d_dt[(s*nt + t)*nh + h] = 0.0f;
                }
            }
            for (int64_t s = 0; s < ns; ++s) {
                const float * s0 = (const float *) ((const char *) src_s->data + ids[s]*src_s->nb[3] + h*src_s->nb[2]);
                for (int64_t i = 0; i < nr; ++i) {
                    const int64_t base = ((s*nh + h)*nr + i)*nc;
                    float * st = scr + base; // running state lives in checkpoint 0's place first

                    // forward: checkpoints every chunk tokens (state before the chunk's first token)
                    std::vector<float> cur(s0 + i*nc, s0 + (i + 1)*nc);
                    for (int64_t t = 0; t < nt; ++t) {
                        if (t % chunk == 0) {
                            memcpy(st + (t/chunk)*n_state, cur.data(), nc*sizeof(float));
                        }
                        const float sp = linattn_softplus(DT(h, t, s));
                        const float a  = expf(sp*A[h]);
                        const float u  = sp*X(i, h, t, s);
                        const float * B = Bp(src_B, g, t, s);
                        for (int64_t n = 0; n < nc; ++n) {
                            cur[n] = a*cur[n] + u*B[n];
                        }
                    }

                    // backward
                    for (int64_t n = 0; n < nc; ++n) {
                        dh[n] = 0.0f;
                    }
                    for (int64_t c = n_ck - 1; c >= 0; --c) {
                        const int64_t t0 = c*chunk;
                        const int64_t t1 = std::min(nt, t0 + chunk);
                        float * buf = scr + n_ck*n_state + base;
                        memcpy(cur.data(), st + c*n_state, nc*sizeof(float));
                        for (int64_t t = t0; t < t1; ++t) {
                            memcpy(buf + (t - t0)*n_state, cur.data(), nc*sizeof(float));
                            const float sp = linattn_softplus(DT(h, t, s));
                            const float a  = expf(sp*A[h]);
                            const float u  = sp*X(i, h, t, s);
                            const float * B = Bp(src_B, g, t, s);
                            for (int64_t n = 0; n < nc; ++n) {
                                cur[n] = a*cur[n] + u*B[n];
                            }
                        }
                        for (int64_t t = t1 - 1; t >= t0; --t) {
                            const float * prev = buf + (t - t0)*n_state;
                            const float dtr = DT(h, t, s);
                            const float sp  = linattn_softplus(dtr);
                            const float a   = expf(sp*A[h]);
                            const float xv  = X(i, h, t, s);
                            const float u   = sp*xv;
                            const float * B = Bp(src_B, g, t, s);
                            const float * C = Bp(src_C, g, t, s);
                            float * dB = d_B + ((s*nt + t)*ng + g)*nc;
                            float * dC = d_C + ((s*nt + t)*ng + g)*nc;

                            const int64_t slot = nt - 1 - t;
                            if (slot < K) {
                                const float * gsl = gs + ((slot*ns + s)*nh*nr + h*nr + i)*nc;
                                for (int64_t n = 0; n < nc; ++n) {
                                    dh[n] += gsl[n];
                                }
                            }
                            const float dy = go[((s*nt + t)*nh + h)*nr + i];
                            float du = 0.0f;
                            float da = 0.0f;
                            for (int64_t n = 0; n < nc; ++n) {
                                const float hn = a*prev[n] + u*B[n];
                                dC[n] += dy*hn;
                                dh[n] += dy*C[n];
                                du    += dh[n]*B[n];
                                dB[n] += dh[n]*u;
                                da    += dh[n]*prev[n];
                                dh[n] *= a;
                            }
                            d_x[((s*nt + t)*nh + h)*nr + i] = du*sp;
                            const float dsp = du*xv + da*a*A[h];
                            d_dt[(s*nt + t)*nh + h] += dsp*linattn_softplus_grad(dtr);
                            dA += da*a*sp;
                        }
                    }
                }
            }
            d_A[h] = dA;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gated delta net, per v head (S[i][j], stored M[j*S + i]):
//   S'    = a (.) S_prev            a = exp(g) (scalar) or exp(g_i) per row (KDA)
//   pred  = S'^T k,  delta = beta (v - pred)
//   S     = S' + k delta^T
//   o     = scale S^T q              scale = 1/sqrt(S_v)

void ggml_compute_forward_gated_delta_net_back(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src_q  = dst->src[0];
    const ggml_tensor * src_k  = dst->src[1];
    const ggml_tensor * src_v  = dst->src[2];
    const ggml_tensor * src_g  = dst->src[3];
    const ggml_tensor * src_b  = dst->src[4];
    const ggml_tensor * src_s  = dst->src[5];
    const ggml_tensor * dout   = dst->src[6];

    const int64_t S   = src_v->ne[0];
    const int64_t H   = src_v->ne[1];
    const int64_t T   = src_v->ne[2];
    const int64_t NS  = src_v->ne[3];
    const int64_t Hk  = src_q->ne[1];
    const int64_t NSk = src_q->ne[3];
    const int64_t rk3 = NS/NSk;
    const bool    kda = src_g->ne[0] == S;
    const int64_t K     = ggml_get_op_params_i32(dst, 0);
    const int64_t chunk = ggml_get_op_params_i32(dst, 1);
    const int64_t n_ck  = (T + chunk - 1)/chunk;
    const int64_t SS    = S*S;
    const int64_t n_state = SS*H*NS;
    const float   scale = 1.0f/sqrtf((float) S);

    float * d_q = (float *) dst->data;
    float * d_k = d_q + ggml_nelements(src_q);
    float * d_v = d_k + ggml_nelements(src_k);
    float * d_g = d_v + ggml_nelements(src_v);
    float * d_b = d_g + ggml_nelements(src_g);
    float * scr = d_b + ggml_nelements(src_b);

    const float * go = (const float *) dout->data;
    const float * gs = go + S*H*T*NS; // K slots of [S, S, H, NS]

    auto row = [](const ggml_tensor * x, int64_t h, int64_t t, int64_t s) {
        return (const float *) ((const char *) x->data + h*x->nb[1] + t*x->nb[2] + s*x->nb[3]);
    };
    const int64_t g0 = src_g->ne[0];

    std::vector<float> cur(SS), dS(SS), Sp(SS), a(S), pred(S), delta(S), ddelta(S), dpred(S), dO(S);

    const int64_t n_units = Hk*NSk;
    for (int64_t unit = params->ith; unit < n_units; unit += params->nth) {
        const int64_t ik1 = unit % Hk;
        const int64_t ik3 = unit / Hk;

        for (int64_t t = 0; t < T; ++t) {
            memset(d_q + ((ik3*T + t)*Hk + ik1)*S, 0, S*sizeof(float));
            memset(d_k + ((ik3*T + t)*Hk + ik1)*S, 0, S*sizeof(float));
        }

        for (int64_t iv3 = ik3*rk3; iv3 < (ik3 + 1)*rk3; ++iv3) {
            for (int64_t iv1 = ik1; iv1 < H; iv1 += Hk) {
                const int64_t base = (iv3*H + iv1)*SS;
                const float * s0 = (const float *) ((const char *) src_s->data + iv1*src_s->nb[2] + iv3*src_s->nb[3]);

                auto gate = [&](int64_t t) {
                    const float * gp = (const float *) src_g->data + ((iv3*T + t)*H + iv1)*g0;
                    for (int64_t i = 0; i < S; ++i) {
                        a[i] = expf(gp[kda ? i : 0]);
                    }
                };
                // one token forward: cur = S_prev -> S_t; keeps S' in Sp, pred and delta
                auto step = [&](int64_t t) {
                    gate(t);
                    const float * kk = row(src_k, ik1, t, ik3);
                    const float * vv = row(src_v, iv1, t, iv3);
                    const float beta = ((const float *) src_b->data)[(iv3*T + t)*H + iv1];
                    for (int64_t j = 0; j < S; ++j) {
                        float p = 0.0f;
                        for (int64_t i = 0; i < S; ++i) {
                            Sp[j*S + i] = a[i]*cur[j*S + i];
                            p += Sp[j*S + i]*kk[i];
                        }
                        pred[j]  = p;
                        delta[j] = beta*(vv[j] - p);
                        for (int64_t i = 0; i < S; ++i) {
                            cur[j*S + i] = Sp[j*S + i] + kk[i]*delta[j];
                        }
                    }
                };

                memcpy(cur.data(), s0, SS*sizeof(float));
                for (int64_t t = 0; t < T; ++t) {
                    if (t % chunk == 0) {
                        memcpy(scr + (t/chunk)*n_state + base, cur.data(), SS*sizeof(float));
                    }
                    step(t);
                }

                std::fill(dS.begin(), dS.end(), 0.0f);
                for (int64_t c = n_ck - 1; c >= 0; --c) {
                    const int64_t t0 = c*chunk;
                    const int64_t t1 = std::min(T, t0 + chunk);
                    memcpy(cur.data(), scr + c*n_state + base, SS*sizeof(float));
                    for (int64_t t = t0; t < t1; ++t) {
                        memcpy(scr + (n_ck + t - t0)*n_state + base, cur.data(), SS*sizeof(float));
                        step(t);
                    }
                    for (int64_t t = t1 - 1; t >= t0; --t) {
                        memcpy(cur.data(), scr + (n_ck + t - t0)*n_state + base, SS*sizeof(float));
                        step(t); // Sp, pred, delta of token t (cur becomes S_t, unused)

                        const float * qq = row(src_q, ik1, t, ik3);
                        const float * kk = row(src_k, ik1, t, ik3);
                        const float * vv = row(src_v, iv1, t, iv3);
                        const float beta = ((const float *) src_b->data)[(iv3*T + t)*H + iv1];
                        float * dq = d_q + ((ik3*T + t)*Hk + ik1)*S;
                        float * dk = d_k + ((ik3*T + t)*Hk + ik1)*S;

                        const int64_t slot = T - 1 - t;
                        if (slot < K) {
                            const float * gsl = gs + (slot*NS*H + iv3*H + iv1)*SS;
                            for (int64_t e = 0; e < SS; ++e) {
                                dS[e] += gsl[e];
                            }
                        }
                        const float * go_t = go + ((iv3*T + t)*H + iv1)*S;
                        float ddo = 0.0f; // delta . dO
                        for (int64_t j = 0; j < S; ++j) {
                            dO[j] = go_t[j]*scale;
                            ddo  += delta[j]*dO[j];
                        }
                        // dq_i = sum_j S_t[i][j] dO_j ; dS += q dO^T
                        for (int64_t i = 0; i < S; ++i) {
                            dq[i] += kk[i]*ddo;
                        }
                        for (int64_t j = 0; j < S; ++j) {
                            for (int64_t i = 0; i < S; ++i) {
                                dq[i]       += Sp[j*S + i]*dO[j];
                                dS[j*S + i] += qq[i]*dO[j];
                            }
                        }
                        float dbeta = 0.0f;
                        for (int64_t j = 0; j < S; ++j) {
                            float dd = 0.0f;
                            for (int64_t i = 0; i < S; ++i) {
                                dd    += dS[j*S + i]*kk[i];
                                dk[i] += dS[j*S + i]*delta[j];
                            }
                            ddelta[j] = dd;
                            dbeta    += dd*(vv[j] - pred[j]);
                            dpred[j]  = -beta*dd;
                        }
                        float * dv = d_v + ((iv3*T + t)*H + iv1)*S;
                        for (int64_t j = 0; j < S; ++j) {
                            dv[j] = beta*ddelta[j];
                        }
                        d_b[(iv3*T + t)*H + iv1] = dbeta;

                        float * dg = d_g + ((iv3*T + t)*H + iv1)*g0;
                        for (int64_t i = 0; i < g0; ++i) {
                            dg[i] = 0.0f;
                        }
                        for (int64_t j = 0; j < S; ++j) {
                            for (int64_t i = 0; i < S; ++i) {
                                const float dsp = dS[j*S + i] + kk[i]*dpred[j]; // grad of S'
                                dk[i] += Sp[j*S + i]*dpred[j];
                                dg[kda ? i : 0] += dsp*Sp[j*S + i];
                                dS[j*S + i] = a[i]*dsp;
                            }
                        }
                    }
                }
            }
        }
    }
}
