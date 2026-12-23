// Lamplight 0406-0408 check: one MoE layer as build_moe_ffn makes it (router, gating, top-k picks, picked weights,
// norm, scale, experts up -> relu^2 -> down, weighted sum), run forward and backward on one ggml backend. The gradient
// asked for is the input's (calibration needs activation gradients only; the experts stay quantized and are read only).
// moe-backward.py writes the input, runs this, and checks the numbers against PyTorch.
//   moe-backward-step <backend: CPU | Vulkan0 | CUDA0 ...> <in.bin> <out.bin>
// in.bin:  int32 n_embd, n_ff, n_expert, n_used, n_tokens, gating (0 softmax, 1 sigmoid, 2 softmax over the picks),
//          norm_w, expert type (ggml_type), bias (0/1), broadcast-free down (unused, 0); float w_scale, norm eps;
//          then float32 x [n_embd, T], router [n_embd, E], bias [E], up [n_embd, n_ff, E], down [n_ff, n_embd, E], r [n_embd, T]
// out.bin: float32 out [n_embd, T], dx [n_embd, T], up and down as the experts hold them (dequantized); int32 picks [n_used, T]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<float> rd(FILE * f, size_t n) {
    std::vector<float> v(n);
    if (fread(v.data(), sizeof(float), n, f) != n) { fprintf(stderr, "short read\n"); exit(2); }
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <backend> <in.bin> <out.bin>\n", argv[0]); return 2; }
    ggml_backend_load_all();
    ggml_backend_t be = strcmp(argv[1], "CPU") == 0 ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)
                                                     : ggml_backend_init_by_name(argv[1], nullptr);
    if (!be) { fprintf(stderr, "no backend %s\n", argv[1]); return 3; }

    FILE * f = fopen(argv[2], "rb");
    int32_t h[10];
    if (!f || fread(h, sizeof(int32_t), 10, f) != 10) { fprintf(stderr, "bad input\n"); return 2; }
    const int n_embd = h[0], n_ff = h[1], E = h[2], n_used = h[3], T = h[4], gating = h[5], norm_w = h[6], bias_on = h[8];
    const ggml_type wtype = (ggml_type) h[7];
    float fl[2];
    if (fread(fl, sizeof(float), 2, f) != 2) return 2;
    const float w_scale = fl[0], norm_eps = fl[1];
    auto x_v = rd(f, (size_t) n_embd*T), router_v = rd(f, (size_t) n_embd*E), bias_v = rd(f, E);
    auto up_v = rd(f, (size_t) n_embd*n_ff*E), down_v = rd(f, (size_t) n_ff*n_embd*E), r_v = rd(f, (size_t) n_embd*T);
    fclose(f);

    // the weights and inputs in one context on the backend; the graph's own tensors are placed by the scheduler, with
    // the processor behind the backend for any op the backend lacks (the experts' backward must run on the backend:
    // checked below)
    ggml_init_params wp = { ggml_tensor_overhead()*16, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_init_params ip = { ggml_tensor_overhead()*1024 + ggml_graph_overhead_custom(4096, true)*2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x      = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, T);
    ggml_tensor * router = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, E);
    ggml_tensor * bias   = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, E);
    ggml_tensor * up     = ggml_new_tensor_3d(wctx, wtype, n_embd, n_ff, E);
    ggml_tensor * down   = ggml_new_tensor_3d(wctx, wtype, n_ff, n_embd, E);
    ggml_tensor * r      = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, T);
    ggml_set_param(x);

    ggml_tensor * logits = ggml_mul_mat(ctx, router, x);                       // [E, T]
    ggml_tensor * probs  = gating == 1 ? ggml_sigmoid(ctx, logits) : gating == 2 ? logits : ggml_soft_max(ctx, logits);
    ggml_tensor * sel    = bias_on ? ggml_add(ctx, probs, bias) : probs;
    ggml_tensor * ids    = ggml_argsort_top_k(ctx, sel, n_used);              // [n_used, T]
    ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, T), ids); // [1, n_used, T]
    if (gating == 2) {
        w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, ggml_reshape_2d(ctx, w, n_used, T)), 1, n_used, T);
    }
    if (norm_w) {
        ggml_tensor * w2 = ggml_reshape_2d(ctx, w, n_used, T);
        ggml_tensor * s  = ggml_scale_bias(ctx, ggml_sum_rows(ctx, w2), 1.0f, norm_eps); // [1, T]
        w = ggml_reshape_3d(ctx, ggml_div(ctx, w2, s), 1, n_used, T);
    }
    if (w_scale != 1.0f) {
        w = ggml_scale(ctx, w, w_scale);
    }

    // the experts
    ggml_tensor * cur = ggml_reshape_3d(ctx, x, n_embd, 1, T);
    ggml_tensor * u   = ggml_mul_mat_id(ctx, up, cur, ids);                   // [n_ff, n_used, T]
    ggml_tensor * a   = ggml_sqr(ctx, ggml_relu(ctx, u));
    ggml_tensor * dn  = ggml_mul_mat_id(ctx, down, a, ids);                   // [n_embd, n_used, T]
    // Blackwell CUDA rounds the input of MXFP4/NVFP4 experts to 4 bits by default (W4A4, mmq.cu); ask for 8-bit input so
    // the forward is checked at the same rounding as every other card (the backward reads the experts exactly either way)
    ggml_prec_set_src(u,  GGML_PREC_Q8, 1);
    ggml_prec_set_src(dn, GGML_PREC_Q8, 1);
    ggml_tensor * ew  = ggml_mul(ctx, dn, w);
    ggml_tensor * out = ggml_view_2d(ctx, ew, n_embd, T, ew->nb[2], 0);
    for (int i = 1; i < n_used; ++i) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, ew, n_embd, T, ew->nb[2], i*ew->nb[1]));
    }
    if (n_used == 1) out = ggml_cont(ctx, out);
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, out, r));
    ggml_set_loss(loss);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, ids);
    ggml_cgraph * gb = ggml_new_graph_custom(ctx, 4096, true);
    ggml_graph_cpy(gf, gb);
    ggml_build_backward_expand(ctx, gb, nullptr);
    ggml_tensor * dx = ggml_graph_get_grad(gb, x);
    if (!dx) { fprintf(stderr, "no gradient for x\n"); return 4; }
    // kept to the end, so the scheduler's allocator does not reuse their memory
    ggml_set_output(dx);
    ggml_set_output(out);
    ggml_set_output(ids->view_src ? ids->view_src : ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, be);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 6; }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const bool same = strcmp(ggml_backend_name(be), ggml_backend_name(cpu)) == 0;
    ggml_backend_t bes[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, same ? 1 : 2, 4096, false, true);
    if (!ggml_backend_sched_alloc_graph(sched, gb)) { fprintf(stderr, "sched alloc failed\n"); return 6; }

    // the experts in their type; what they hold, turned back to floats, goes to the reference
    auto put_w = [&](ggml_tensor * t, const std::vector<float> & v, std::vector<float> & held) {
        const int64_t ne0 = t->ne[0], nrows = ggml_nelements(t)/ne0;
        held.resize(v.size());
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(float));
            held = v;
            return;
        }
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, v.data(), q.data(), 0, nrows, ne0, nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
        ggml_get_type_traits(t->type)->to_float(q.data(), held.data(), ggml_nelements(t));
    };
    std::vector<float> up_h, down_h;
    put_w(up, up_v, up_h);
    put_w(down, down_v, down_h);
    ggml_backend_tensor_set(x, x_v.data(), 0, x_v.size()*sizeof(float));
    ggml_backend_tensor_set(router, router_v.data(), 0, router_v.size()*sizeof(float));
    ggml_backend_tensor_set(bias, bias_v.data(), 0, bias_v.size()*sizeof(float));
    ggml_backend_tensor_set(r, r_v.data(), 0, r_v.size()*sizeof(float));
    ggml_graph_reset(gb);

    if (ggml_backend_sched_graph_compute(sched, gb) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 7; }

    std::vector<float> out_h((size_t) n_embd*T), dx_h((size_t) n_embd*T);
    std::vector<int32_t> ids_h((size_t) n_used*T);
    ggml_backend_tensor_get(out, out_h.data(), 0, out_h.size()*sizeof(float));
    ggml_backend_tensor_get(dx, dx_h.data(), 0, dx_h.size()*sizeof(float));
    for (int t = 0; t < T; ++t) {
        ggml_backend_tensor_get(ids, ids_h.data() + (size_t) t*n_used, t*ids->nb[1], n_used*sizeof(int32_t));
    }

    FILE * o = fopen(argv[3], "wb");
    fwrite(out_h.data(), sizeof(float), out_h.size(), o);
    fwrite(dx_h.data(), sizeof(float), dx_h.size(), o);
    fwrite(up_h.data(), sizeof(float), up_h.size(), o);
    fwrite(down_h.data(), sizeof(float), down_h.size(), o);
    fwrite(ids_h.data(), sizeof(int32_t), ids_h.size(), o);
    fclose(o);

    // the experts' backward and the picked weights' backward must have run on the backend asked for
    int n_back = 0, n_back_off = 0, n_off = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) {
        ggml_tensor * t = ggml_graph_node(gb, i);
        const bool here = ggml_backend_sched_get_tensor_backend(sched, t) == be;
        if (t->op == GGML_OP_MUL_MAT_ID_BACK) { n_back++; n_back_off += !here; }
        if (t->op == GGML_OP_GET_ROWS_BACK) { n_back_off += !here; }
        if (!here && t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) {
            if (n_off++ < 8) fprintf(stderr, "on the processor instead: %s (%s)\n", ggml_op_desc(t), t->name);
        }
    }
    printf("ok %s mul_mat_id_back nodes: %d, routing backward off the backend: %d, other ops off the backend: %d\n",
           ggml_backend_name(be), n_back, n_back_off, n_off);

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_free(wctx);
    ggml_backend_free(be);
    return 0;
}
