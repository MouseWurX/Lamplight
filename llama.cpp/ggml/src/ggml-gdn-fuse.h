#pragma once

// Lamplight 0417/0418 gdn-fuse: finds the runs of nodes around a delta-net layer that one kernel can do, for the CUDA and the
// Vulkan backend alike. Two runs per layer:
//   conv:   [window | x] -> the store of the new window -> SSM_CONV -> SILU, without building [window | x] in memory
//   inputs: the normed and scaled q and k, the gate and beta, from what the layer computed
// The forms without rollback slots come from upstream llama.cpp #33868 (Aman Gupta), #34076 (uvos) and #34386 (Destin M);
// the form with rollback slots (what guess-ahead runs by default here) is Lamplight's.
//
// graph_optimize calls the gather functions, which put the nodes of a run next to each other in one fixed order and keep what
// the run reads allocated until its end. They must not look at batch sizes: every ubatch size has to give the same node order.
// graph_compute calls the match functions, which check everything a kernel relies on and give 0 when something differs.

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <vector>

// a run after a gather: nodes [start, start + count)
struct ggml_gdn_run {
    int start = 0;
    int count = 0;
};

enum ggml_gdn_conv_form {
    GGML_GDN_CONV_HIST,  // replay (build_conv_state_replay): the window is a GET_ROWS of the history
    GGML_GDN_CONV_STATE, // no rollback (build_conv_state): the window is the state
    GGML_GDN_CONV_SLOTS, // rollback slots (build_conv_state with n_rs_seq > 0): one window stored per slot
};

static inline const char * ggml_gdn_conv_form_name(ggml_gdn_conv_form form) {
    switch (form) {
        case GGML_GDN_CONV_HIST:  return "conv history";
        case GGML_GDN_CONV_STATE: return "conv state";
        case GGML_GDN_CONV_SLOTS: return "conv state with rollback slots";
    }
    return "?";
}

// strides in elements; element (channel, column, seq) of the state is at channel*state_sc + column*state_sj + seq*state_ss
struct ggml_gdn_conv {
    ggml_gdn_conv_form form;

    const ggml_tensor * state;
    const ggml_tensor * cols;  // [n_conv] window columns per seq, null: the first n_conv columns
    const ggml_tensor * x;     // [channels, n_t, n_seqs]
    const ggml_tensor * w;     // [n_conv + 1, channels]
    ggml_tensor *       store;
    ggml_tensor *       silu;  // [channels, n_t, n_seqs]
    bool                in_place; // the store writes over the state it reads, seq by seq

    int64_t n_conv;
    int64_t channels;
    int64_t n_t;
    int64_t n_seqs;

    int64_t state_sc;
    int64_t state_sj;
    int64_t state_ss;
    int64_t store_sc;
    int64_t store_sj;
    int64_t store_ss;
    int64_t n_dst;   // columns of [window | x] to store: slot s keeps the n_dst columns that end s tokens before the last
    int64_t n_slots; // rollback slots to write, 1 without
    int64_t slot_s;
};

// the 9 nodes of the inputs run:
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta)
#define GGML_GDN_INPUTS_NODES 9

struct ggml_gdn_inputs {
    const ggml_tensor * q;     // [S, H_k, n_t, n_seqs]
    const ggml_tensor * k;
    const ggml_tensor * alpha; // [H, n_t, n_seqs]
    const ggml_tensor * dt;    // [H]
    const ggml_tensor * a;     // [H]
    const ggml_tensor * beta;  // [1, H, n_t, n_seqs]

    ggml_tensor * q_out;
    ggml_tensor * k_out;
    ggml_tensor * gate_out;    // [H, n_t, n_seqs]
    ggml_tensor * beta_out;    // [1, H, n_t, n_seqs]

    float eps;
    float qk_scale;
};

static inline const ggml_tensor * ggml_gdn_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// data addresses only compare within one buffer
static inline bool ggml_gdn_same_data(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data && ggml_gdn_view_root(a)->buffer == ggml_gdn_view_root(b)->buffer;
}

// index of t in nodes [lo, hi), -1 if none
static inline int ggml_gdn_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes of `run` to right before node `end`, in the order of `run` (a topological one); the others keep theirs
// state is what the run writes in place (or null): no node in between may read or write it
static inline bool ggml_gdn_gather(ggml_cgraph * cgraph, const std::vector<const ggml_tensor *> & run, int lo, int end, const ggml_tensor * state) {
    std::vector<ggml_tensor *> moved;
    int start = end;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_gdn_node_idx(cgraph, t, lo, end);
        if (idx < 0) {
            return false;
        }
        start = std::min(start, idx);
        moved.push_back(cgraph->nodes[idx]);
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(moved.begin(), moved.end(), t) != moved.end();
    };

    std::vector<ggml_tensor *> kept;
    for (int j = start; j < end; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (is_moved(t)) {
            continue;
        }
        if (is_moved(t->view_src) || (state && ggml_gdn_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_gdn_view_root(src) == state))) {
                return false;
            }
        }
        kept.push_back(t);
    }
    if (kept.size() + moved.size() != (size_t) (end - start)) {
        return false; // a node twice in the run
    }

    std::copy(kept.begin(),  kept.end(),  cgraph->nodes + start);
    std::copy(moved.begin(), moved.end(), cgraph->nodes + start + kept.size());
    return true;
}

// how far in front of its last node the nodes of a run are looked for
#define GGML_GDN_GATHER_WINDOW 128

// the conv run that ends at the SILU at silu_idx
static inline ggml_gdn_run ggml_gdn_gather_conv(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return {};
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return {};
    }

    // the history form reads CONT(TRANSPOSE(cat)), the others the concat
    const ggml_tensor * cat  = conv->src[0];
    int                 end  = silu_idx - 1;
    const bool          hist = cat->op == GGML_OP_CONT;
    if (hist) {
        if (cat->src[0]->op != GGML_OP_TRANSPOSE || cgraph->nodes[silu_idx - 2] != cat || cgraph->nodes[silu_idx - 3] != cat->src[0]) {
            return {};
        }
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT || (hist ? cat->src[0]->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE)) {
        return {};
    }
    const ggml_tensor * win = cat->src[0];
    const ggml_tensor * x   = hist ? cat->src[1] : cat->src[1]->src[0];

    const int lo      = end - GGML_GDN_GATHER_WINDOW;
    const int cat_idx = ggml_gdn_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return {};
    }

    // the store: CPY(VIEW(cat), VIEW(state)), or with rollback slots SET_ROWS(VIEW(cat), order, VIEW(state))
    const ggml_tensor * store = nullptr;
    for (int j = cat_idx + 1; j < end && store == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if ((t->op == GGML_OP_CPY || (t->op == GGML_OP_SET_ROWS && !hist)) && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            store = t;
        }
    }
    if (store == nullptr) {
        return {};
    }
    const ggml_tensor * tail = store->src[0];
    const ggml_tensor * dst  = store->op == GGML_OP_SET_ROWS ? store->src[2] : store->src[1];
    if (dst == nullptr || dst->op != GGML_OP_VIEW) {
        return {};
    }

    std::vector<const ggml_tensor *> run;
    if (hist) {
        run = { win, cat, tail, dst->src[0], dst, store };
    } else if (store->op == GGML_OP_CPY) {
        run = { cat, tail, dst, store };
    } else {
        // the slot order: VIEW(CPY(SCALE(ARANGE)))
        const ggml_tensor * order = store->src[1];
        const ggml_tensor * cast  = order->op == GGML_OP_VIEW ? order->src[0] : nullptr;
        const ggml_tensor * scale = cast && cast->op == GGML_OP_CPY ? cast->src[0] : nullptr;
        const ggml_tensor * range = scale && scale->op == GGML_OP_SCALE ? scale->src[0] : nullptr;
        if (range == nullptr || range->op != GGML_OP_ARANGE) {
            return {};
        }
        run = { cat, range, scale, cast, order, tail, dst, store };
    }
    if (!ggml_gdn_gather(cgraph, run, lo, end, ggml_gdn_view_root(dst))) {
        return {};
    }

    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(hist ? win->src[0] : win), silu);

    const int start = end - (int) run.size();
    return { start, silu_idx + 1 - start };
}

// the inputs run of the delta-net op at gdn_idx; what it reads stays until the last node of the run, or until the delta-net op
// itself where its kernel does the reading (until_gdn)
static inline ggml_gdn_run ggml_gdn_gather_inputs(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params, bool until_gdn) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return {};
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    ggml_tensor *       beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return {};
    }
    const ggml_tensor * mul  = gate->src[0];
    const ggml_tensor * soft = mul->src[0];
    const ggml_tensor * add  = soft->src[0];

    const std::vector<const ggml_tensor *> run = { q->src[0], q, k->src[0], k, add, soft, mul, gate, beta };
    if (!ggml_gdn_gather(cgraph, run, gdn_idx - GGML_GDN_GATHER_WINDOW, gdn_idx, nullptr)) {
        return {};
    }

    for (const ggml_tensor * src : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], add->src[1], mul->src[1], beta->src[0] }) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(src), until_gdn ? gdn : beta);
    }
    return { gdn_idx - GGML_GDN_INPUTS_NODES, GGML_GDN_INPUTS_NODES };
}

static inline bool ggml_gdn_match_ops(const ggml_cgraph * cgraph, int i, std::initializer_list<ggml_op> ops) {
    if (i + (int) ops.size() > cgraph->n_nodes) {
        return false;
    }
    for (const ggml_op op : ops) {
        if (cgraph->nodes[i++]->op != op) {
            return false;
        }
    }
    return true;
}

// the nodes i + rel of a run as one group with the outputs i + outs
static inline bool ggml_gdn_can_fuse(const ggml_cgraph * cgraph, int i, std::initializer_list<int> rel, std::initializer_list<int> outs) {
    int     idxs[16];
    ggml_op ops[16];
    int     outputs[8];
    GGML_ASSERT(rel.size() <= 16 && outs.size() <= 8);
    int n = 0;
    for (const int r : rel) {
        idxs[n]  = i + r;
        ops[n++] = cgraph->nodes[i + r]->op;
    }
    int n_out = 0;
    for (const int o : outs) {
        outputs[n_out++] = i + o;
    }
    return ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outputs, n_out);
}

// the conv run that starts at node i: its number of nodes, 0 if a kernel can't take it
// overlap(a, b): whether two tensors share memory
template <typename Overlap>
static inline int ggml_gdn_match_conv(const ggml_cgraph * cgraph, int i, const Overlap & overlap, ggml_gdn_conv & r) {
    int n = 0;
    if (ggml_gdn_match_ops(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
                                        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY })) {
        r.form = GGML_GDN_CONV_HIST;
        n = 10;
    } else if (ggml_gdn_match_ops(cgraph, i, { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY })) {
        r.form = GGML_GDN_CONV_STATE;
        n = 6;
    } else if (ggml_gdn_match_ops(cgraph, i, { GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
                                               GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY })) {
        r.form = GGML_GDN_CONV_SLOTS;
        n = 10;
    } else {
        return 0;
    }

    ggml_tensor ** nd   = cgraph->nodes + i;
    const bool     hist = r.form == GGML_GDN_CONV_HIST;

    const ggml_tensor * cat  = nd[hist ? 1 : 0];
    const ggml_tensor * conv = nd[n - 2];
    r.silu = nd[n - 1];
    r.w    = conv->src[1];

    if (r.silu->src[0] != conv || ggml_get_unary_op(r.silu) != GGML_UNARY_OP_SILU || ggml_get_op_params_i32(cat, 0) != (hist ? 1 : 0)) {
        return 0;
    }
    if (hist) {
        if (cat->src[0] != nd[0] || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] || conv->src[0] != nd[7]) {
            return 0;
        }
        r.state = nd[0]->src[0];
        r.cols  = nd[0]->src[1];
        r.x     = cat->src[1];
    } else {
        if (cat->src[1]->op != GGML_OP_TRANSPOSE || conv->src[0] != cat) {
            return 0;
        }
        r.state = cat->src[0];
        r.cols  = nullptr;
        r.x     = cat->src[1]->src[0];
    }

    const ggml_tensor * x = r.x;
    r.n_conv   = hist ? nd[0]->ne[1] : r.state->ne[0];
    r.channels = x->ne[0];
    r.n_t      = x->ne[1];
    r.n_seqs   = x->ne[2];
    const int64_t n_conv = r.n_conv, C = r.channels, n_t = r.n_t, S = r.n_seqs;

    // the tensors the views below are checked against; the kernels take 4 taps and one thread per channel in blocks of 128
    if (n_conv != 3 || C % 128 != 0 || n_t < 1 || r.w->ne[0] != n_conv + 1 || r.w->ne[1] != C || x->ne[3] != 1 ||
        cat->ne[hist ? 0 : 1] != C || cat->ne[hist ? 1 : 0] != n_conv + n_t || cat->ne[2] != S || cat->ne[3] != 1 || !ggml_is_contiguous(cat) ||
        r.silu->ne[0] != C || r.silu->ne[1] != n_t || r.silu->ne[2] != S || r.silu->ne[3] != 1 || !ggml_is_contiguous(r.silu)) {
        return 0;
    }

    const ggml_tensor * tail = nullptr; // the view of cat that is stored
    const ggml_tensor * dst  = nullptr; // the view of the state it is stored to
    r.n_slots = 1;
    r.slot_s  = 0;
    if (hist) {
        tail    = nd[2];
        dst     = nd[4];
        r.store = nd[5];
        r.n_dst = tail->ne[1];
        if (r.store->src[0] != tail || r.store->src[1] != dst ||
            r.state->ne[0] != C || r.state->ne[2] != S || r.state->ne[3] != 1 ||
            r.cols->type != GGML_TYPE_I32 || r.cols->nb[0] != sizeof(int32_t) || r.cols->ne[0] != n_conv || r.cols->ne[1] != S || r.cols->ne[2] != 1 ||
            tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] || !ggml_are_same_shape(tail, dst) ||
            // past 64 tokens only the kernel's first part has the window, and it stores: n_dst must not reach into the window
            r.n_dst < 1 || r.n_dst > n_conv + n_t || (n_t > 64 && r.n_dst > n_t) ||
            tail->view_offs != (size_t) (n_conv + n_t - r.n_dst)*cat->nb[1]) {
            return 0;
        }
        r.state_sc = 1;
        r.state_sj = r.state->nb[1]/sizeof(float);
        r.state_ss = r.state->nb[2]/sizeof(float);
        r.store_sc = 1;
        r.store_sj = dst->nb[1]/sizeof(float);
        r.store_ss = dst->nb[2]/sizeof(float);
        if (!ggml_gdn_can_fuse(cgraph, i, { 0, 1, 2, 5, 6, 7, 8, 9 }, { 5, 9 })) {
            return 0;
        }
    } else {
        r.n_dst    = n_conv;
        r.state_sc = r.state->nb[1]/sizeof(float);
        r.state_sj = 1;
        r.state_ss = r.state->nb[2]/sizeof(float);
        r.store_sj = 1;
        if (r.state->ne[1] != C || r.state->ne[2] != S || r.state->ne[3] != 1) {
            return 0;
        }
    }
    if (r.form == GGML_GDN_CONV_STATE) {
        // one row of the state per seq
        tail    = nd[1];
        dst     = nd[2];
        r.store = nd[3];
        if (r.store->src[0] != tail || r.store->src[1] != dst ||
            tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
            tail->view_offs != (size_t) n_t*sizeof(float) ||
            dst->ne[0] != n_conv*C || dst->ne[1] != S || dst->ne[2] != 1 || dst->ne[3] != 1) {
            return 0;
        }
        r.store_sc = n_conv;
        r.store_ss = dst->nb[1]/sizeof(float);
        if (!ggml_gdn_can_fuse(cgraph, i, { 0, 1, 3, 4, 5 }, { 3, 5 })) {
            return 0;
        }
    }
    if (r.form == GGML_GDN_CONV_SLOTS) {
        const ggml_tensor * range = nd[1];
        const ggml_tensor * scale = nd[2];
        const ggml_tensor * cast  = nd[3];
        const ggml_tensor * order = nd[4];
        tail    = nd[5];
        dst     = nd[6];
        r.store = nd[7];
        const int64_t K = range->ne[0];
        r.n_slots = order->ne[0];
        // the slot order {K - 1, ..., 0} and its last n_slots entries; nothing else reads it (a cast is its own src[1])
        if (r.store->src[0] != tail || r.store->src[1] != order || r.store->src[2] != dst || scale->src[0] != range || cast->src[0] != scale ||
            ggml_get_op_params_f32(range, 0) != 0.0f || ggml_get_op_params_f32(range, 2) != 1.0f ||
            ggml_get_op_params_f32(scale, 0) != -1.0f || ggml_get_op_params_f32(scale, 1) != (float) (K - 1) ||
            cast->type != GGML_TYPE_I32 || order->view_src != cast || !ggml_is_vector(order) ||
            r.n_slots < 1 || r.n_slots > K || r.n_slots > n_t || order->view_offs != (size_t) (K - r.n_slots)*sizeof(int32_t) ||
            ggml_node_get_use_count(cgraph, i + 1) != 1 || ggml_node_get_use_count(cgraph, i + 2) != 1 ||
            ggml_node_get_use_count(cgraph, i + 3) != 1 + (cast->src[1] == cast ? 1 : 0) || ggml_node_get_use_count(cgraph, i + 4) != 1) {
            return 0;
        }
        for (int j = 1; j <= 4; ++j) {
            if (nd[j]->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return 0;
            }
        }
        // window j holds the columns from n_t - (n_slots - 1) + j on and goes to slot n_slots - 1 - j: slot s starts at column n_t - s
        if (tail->view_src != cat || tail->ne[0] != n_conv || tail->ne[1] != r.n_slots || tail->ne[2] != C || tail->ne[3] != S ||
            tail->nb[1] != sizeof(float) || tail->nb[2] != cat->nb[1] || tail->nb[3] != cat->nb[2] ||
            tail->view_offs != (size_t) (n_t - (r.n_slots - 1))*sizeof(float) ||
            dst->ne[0] != n_conv || dst->ne[1] != K || dst->ne[2] != C || dst->ne[3] != S) {
            return 0;
        }
        r.slot_s   = dst->nb[1]/sizeof(float);
        r.store_sc = dst->nb[2]/sizeof(float);
        r.store_ss = dst->nb[3]/sizeof(float);
        if (!ggml_gdn_can_fuse(cgraph, i, { 0, 5, 7, 8, 9 }, { 7, 9 })) {
            return 0;
        }
    }
    r.store = const_cast<ggml_tensor *>(dst);

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ r.state, x, cat, tail, dst, r.w, conv, r.silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (tail->view_src != cat) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    r.in_place = ggml_gdn_same_data(r.state, dst) && r.state_sc == r.store_sc && r.state_sj == r.store_sj && (r.state_ss == r.store_ss || S == 1);
    if ((!r.in_place && overlap(dst, r.state)) || overlap(r.silu, r.state) || overlap(r.silu, dst)) {
        return 0;
    }
    for (const ggml_tensor * src : { r.cols, x, r.w }) {
        if (src && (overlap(r.silu, src) || overlap(dst, src))) {
            return 0;
        }
    }
    return n;
}

// the inputs run that starts at node i: GGML_GDN_INPUTS_NODES, or 0 if it is not one. Who reads the results, their memory and
// which shapes the kernel takes is left to the caller
static inline int ggml_gdn_match_inputs(const ggml_cgraph * cgraph, int i, ggml_gdn_inputs & r) {
    if (!ggml_gdn_match_ops(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
                                         GGML_OP_RESHAPE, GGML_OP_UNARY })) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes + i;
    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }

    r.q        = nd[0]->src[0];
    r.k        = nd[2]->src[0];
    r.alpha    = nd[4]->src[0];
    r.dt       = nd[4]->src[1];
    r.a        = nd[6]->src[1];
    r.beta     = nd[8]->src[0];
    r.q_out    = nd[1];
    r.k_out    = nd[3];
    r.gate_out = nd[6];
    r.beta_out = nd[8];
    r.eps      = ggml_get_op_params_f32(nd[0], 0);
    r.qk_scale = ggml_get_op_params_f32(nd[1], 0);

    for (int j = 0; j < GGML_GDN_INPUTS_NODES; ++j) {
        if (nd[j]->type != GGML_TYPE_F32 || !ggml_is_contiguous(nd[j])) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { r.q, r.k, r.alpha, r.dt, r.a, r.beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // one row of q and k per head and token, one alpha and beta per head and token, one dt and a per head
    const int64_t H = r.alpha->ne[0], n_t = r.alpha->ne[1], S = r.alpha->ne[2];
    if (!ggml_are_same_shape(r.q, r.q_out) || !ggml_are_same_shape(r.k, r.k_out) || !ggml_are_same_shape(r.q, r.k) ||
        ggml_get_op_params_f32(nd[2], 0) != r.eps || ggml_get_op_params_f32(nd[3], 0) != r.qk_scale ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f ||
        r.alpha->ne[3] != 1 || !ggml_are_same_shape(r.alpha, nd[4]) || !ggml_are_same_shape(r.alpha, r.gate_out) ||
        nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_t || nd[7]->ne[3] != S ||
        !ggml_are_same_shape(nd[7], r.beta) || !ggml_are_same_shape(r.beta, r.beta_out) ||
        r.dt->ne[0] != H || ggml_nelements(r.dt) != H || r.a->ne[0] != H || ggml_nelements(r.a) != H) {
        return 0;
    }
    return GGML_GDN_INPUTS_NODES;
}
