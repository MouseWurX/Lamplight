// Lamplight 0398 grad-stats: calibration gradients through the engine's own graph.
//
// For every weight W of a matrix product y = W x, the backward pass gives g = dLoss/dy; this sums g^2 over the chunk's
// tokens for each output row (and for each expert of an expert weight). With the input-side sums of x^2 that
// llama-imatrix already writes, that is the Kronecker-factored diagonal of the Fisher (YAQA-style output-side numbers).
// Only activations get gradients: the one parameter is the token-embedding node, so the weights stay frozen and may be
// quantized. Integer nodes (argsort, top-k, the lightning indexer's picks) cut the gradient, as in ggml's own backward.

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-memory.h"

#include "ggml-backend.h"

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

int32_t llama_context::grad_init() {
    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: flash attention off, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }
    if (cparams.n_ubatch != cparams.n_ctx || cparams.n_batch != cparams.n_ctx) {
        LLAMA_LOG_ERROR("%s: needs n_batch == n_ubatch == n_ctx (%u, %u, %u): gradients cannot flow through the KV cache\n",
                __func__, cparams.n_batch, cparams.n_ubatch, cparams.n_ctx);
        return 1;
    }
    cparams.training   = true;
    sched_need_reserve = true;
    sched_reserve();
    return 0;
}

namespace {
struct grad_stat {
    std::string   name;
    ggml_tensor * sq   = nullptr; // [n_rows, n_cols] (dense: summed over tokens, n_cols = 1) or [n_rows, n_used, n_tok]
    ggml_tensor * ids  = nullptr; // expert picks [n_used, n_tok] for MUL_MAT_ID
    int64_t       n_rows   = 0;
    int64_t       n_expert = 1;
};
}

int32_t llama_context::grad_stats(const llama_token * tokens, const llama_token * labels, const float * weights, int32_t n_tokens,
        uint64_t sample_seed, float * loss,
        llama_grad_stats_callback cb, void * user_data) {
    if (!cparams.training) {
        LLAMA_LOG_ERROR("%s: call llama_grad_init first\n", __func__);
        return 1;
    }
    if ((uint32_t) n_tokens != cparams.n_ctx) {
        LLAMA_LOG_ERROR("%s: a chunk must be n_ctx (%u) tokens, got %d\n", __func__, cparams.n_ctx, n_tokens);
        return 1;
    }
    const int64_t n_vocab = model.vocab.n_tokens();

    memory->clear(true);

    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = true;
    }
    {
        llama_batch_compat compat(this, batch);
        if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            llama_batch_free(batch);
            return 1;
        }
    }
    llama_batch_free(batch);

    auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: could not initialize the memory for the chunk\n", __func__);
        return 1;
    }
    const auto & ubatch = mctx->get_ubatch();
    if ((int32_t) ubatch.n_tokens != n_tokens) {
        LLAMA_LOG_ERROR("%s: the chunk was split (%u of %d tokens in the first ubatch)\n", __func__, ubatch.n_tokens, n_tokens);
        return 1;
    }
    if (output_reserve(n_tokens) < (size_t) n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve the outputs\n", __func__);
        return 1;
    }
    n_outputs = n_tokens; // after output_reserve, which clears it

    auto * res = get_gf_res_prev();
    gf_res_prev_active = nullptr; // the next decode must rebuild
    res->reset();
    ggml_backend_sched_reset(sched.get());

    const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);
    ggml_cgraph * gf = model.build_graph(gparams);
    ggml_tensor * logits = res->get_logits();
    ggml_tensor * embd   = res->t_inp_embd;
    if (!gf || !logits || !embd || logits->ne[1] != n_tokens) {
        LLAMA_LOG_ERROR("%s: the graph has no logits or embeddings for every token (gf %p, logits %p ne1 %lld, embd %p)\n", __func__, (void *) gf, (void *) logits, logits ? (long long) logits->ne[1] : -1LL, (void *) embd);
        return 1;
    }

    // CUDA on Blackwell rounds the input of an MXFP4 / NVFP4 product to 4 bits by default (W4A4), which put outputs and
    // gradients ~20% off an exact reference in the expert-routing card runs: calibration keeps the usual 8-bit input
    // rounding unless LLAMA_GRAD_W4A4=1 asks for the deployed 4-bit behaviour
    if (!(getenv("LLAMA_GRAD_W4A4") && atoi(getenv("LLAMA_GRAD_W4A4")) != 0)) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
                    (node->src[0]->type == GGML_TYPE_MXFP4 || node->src[0]->type == GGML_TYPE_NVFP4)) {
                ggml_prec_set_src(node, GGML_PREC_Q8, 1);
            }
        }
    }

    const size_t n_graph = ggml_graph_size(gf);
    ggml_init_params ip = {
        /*.mem_size   =*/ 4*n_graph*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(4*n_graph, true),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * lab = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, n_tokens);
    ggml_set_name(lab, "grad_labels");
    ggml_set_input(lab);
    ggml_tensor * lg = logits->type == GGML_TYPE_F32 ? logits : ggml_cast(ctx, logits, GGML_TYPE_F32);
    ggml_set_output(lg);
    // ggml's cross-entropy backward gives every row softmax - labels, so a row with no label would still send back its
    // softmax: rows that don't count (no next word, weight 0) get their logits zeroed through a 0/1 row mask instead,
    // which sends them no gradient (and adds 0 to the loss)
    ggml_tensor * msk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
    ggml_set_name(msk, "grad_row_mask");
    ggml_set_input(msk);
    ggml_tensor * l = ggml_cross_entropy_loss(ctx, ggml_mul(ctx, lg, msk), lab);
    ggml_set_name(l, "grad_loss");
    ggml_set_output(l);
    ggml_set_loss(l);

    // the one parameter: the embeddings that feed the trunk (a node, not a leaf, so set the flag directly)
    embd->flags |= GGML_TENSOR_FLAG_PARAM;

    ggml_cgraph * gb = ggml_new_graph_custom(ctx, 4*n_graph, true);
    ggml_graph_cpy(gf, gb);
    ggml_build_forward_expand(gb, l);
    const int n_fwd = ggml_graph_n_nodes(gb);
    if (getenv("LLAMA_GRAD_OPS")) { // list the forward graph's ops (an audit of what the backward pass must handle)
        std::map<std::string, int> ops;
        for (int i = 0; i < n_fwd; ++i) {
            ggml_tensor * node = ggml_graph_node(gb, i);
            std::string op = ggml_op_desc(node);
            ops[op + (node->type == GGML_TYPE_I32 ? " (int)" : "")]++;
        }
        for (const auto & kv : ops) {
            fprintf(stderr, "grad-ops: %-28s x%d\n", kv.first.c_str(), kv.second);
        }
    }
    ggml_build_backward_expand(ctx, gb, nullptr);
    ggml_tensor * l_grad = ggml_graph_get_grad_acc(gb, l); // dLoss/dLoss, set to 1 after the allocation
    GGML_ASSERT(l_grad);
    ggml_set_input(l_grad);

    // the linear-attention backward ops recompute from the layer's start state, but by then the forward has stored its
    // end state over it (the state is read straight from the recurrent memory): the memory was cleared for this chunk,
    // so hand them a zeroed copy instead
    std::vector<ggml_tensor *> zeros;
    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) {
        ggml_tensor * node = ggml_graph_node(gb, i);
        const int si = node->op == GGML_OP_GATED_DELTA_NET_BACK ? 5 : node->op == GGML_OP_SSM_SCAN_BACK ? 0 : -1;
        if (si < 0) {
            continue;
        }
        ggml_tensor * st = node->src[si];
        const ggml_tensor * base = st;
        while (base->view_src) {
            base = base->view_src;
        }
        if (base->op != GGML_OP_NONE || (base->flags & GGML_TENSOR_FLAG_INPUT)) {
            continue; // computed in the graph: still there
        }
        ggml_tensor * z = ggml_new_tensor(ctx, st->type, GGML_MAX_DIMS, st->ne);
        ggml_set_name(z, "grad_start_state");
        ggml_set_input(z);
        ggml_build_forward_expand(gb, z);
        node->src[si] = z;
        zeros.push_back(z);
    }

    std::vector<grad_stat> stats;
    for (int i = 0; i < n_fwd; ++i) {
        ggml_tensor * node = ggml_graph_node(gb, i);
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        ggml_tensor * w = node->src[0];
        if (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || w->name[0] == '\0') {
            continue;
        }
        ggml_tensor * g = ggml_graph_get_grad(gb, node);
        if (!g) {
            continue; // nothing downstream of this product reaches the loss (e.g. the indexer)
        }
        grad_stat st;
        st.name   = w->name;
        st.n_rows = node->ne[0];
        ggml_tensor * sq = ggml_sqr(ctx, ggml_cont(ctx, g));
        if (node->op == GGML_OP_MUL_MAT) {
            sq = ggml_reshape_2d(ctx, sq, node->ne[0], ggml_nelements(node)/node->ne[0]);
            sq = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, sq))); // [1, n_rows]
        } else {
            st.n_expert = w->ne[2];
            st.ids = node->src[2];
            if (!ggml_is_contiguous(st.ids)) {
                st.ids = ggml_cont(ctx, st.ids); // often a view of the top-k picks
                ggml_build_forward_expand(gb, st.ids);
            }
            ggml_set_output(st.ids);
        }
        ggml_set_output(sq);
        ggml_build_forward_expand(gb, sq);
        st.sq = sq;
        stats.push_back(st);
    }

    // inputs the calibration graph leaves unused (e.g. the V cache's row ids when K and V are read directly) still get
    // set by set_inputs, so give them room as graph leafs
    for (ggml_tensor * t = ggml_get_first_tensor(res->get_ctx()); t; t = ggml_get_next_tensor(res->get_ctx(), t)) {
        if ((t->flags & GGML_TENSOR_FLAG_INPUT) && t->op == GGML_OP_NONE && t->view_src == nullptr && t->data == nullptr && t->buffer == nullptr) {
            ggml_build_forward_expand(gb, t);
        }
    }

    ggml_backend_sched_reset(sched.get());
    int32_t ret = 0;
    if (!ggml_backend_sched_alloc_graph(sched.get(), gb)) {
        LLAMA_LOG_ERROR("%s: failed to allocate the backward graph\n", __func__);
        ret = 1;
    } else {
        res->set_inputs(&ubatch);
        std::vector<float> one_hot((size_t) n_vocab*n_tokens, 0.0f);
        const float one = 1.0f;
        ggml_backend_tensor_set(l_grad, &one, 0, sizeof(float));
        for (ggml_tensor * z : zeros) {
            ggml_backend_tensor_memset(z, 0, 0, ggml_nbytes(z));
        }

        // true Fisher (sample_seed != 0): each position's label is drawn from the model's own next-word distribution,
        // so a first run with no labels (zero gradients) gives the logits to draw from
        std::vector<llama_token> drawn;
        if (sample_seed != 0) {
            ggml_backend_tensor_set(lab, one_hot.data(), 0, ggml_nbytes(lab));
            const std::vector<float> zeros(n_tokens, 0.0f);
            ggml_backend_tensor_set(msk, zeros.data(), 0, ggml_nbytes(msk));
            if (graph_compute(gb, true) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: the sampling pass failed\n", __func__);
                ret = 1;
            } else {
                std::vector<float> lv((size_t) n_vocab*n_tokens);
                ggml_backend_tensor_get(lg, lv.data(), 0, lv.size()*sizeof(float));
                std::mt19937_64 rng(sample_seed);
                drawn.resize(n_tokens);
                for (int32_t i = 0; i < n_tokens; ++i) {
                    const float * row = lv.data() + (size_t) i*n_vocab;
                    float mx = row[0];
                    for (int64_t v = 1; v < n_vocab; ++v) mx = std::max(mx, row[v]);
                    double sum = 0.0;
                    for (int64_t v = 0; v < n_vocab; ++v) sum += std::exp((double) row[v] - mx);
                    double r = std::uniform_real_distribution<double>(0.0, sum)(rng);
                    llama_token pick = (llama_token) (n_vocab - 1);
                    for (int64_t v = 0; v < n_vocab; ++v) {
                        r -= std::exp((double) row[v] - mx);
                        if (r <= 0.0) { pick = (llama_token) v; break; }
                    }
                    drawn[i] = pick;
                }
            }
        }

        double w_sum = 0.0; // rows that count
        std::vector<float> row_mask(n_tokens, 0.0f);
        for (int32_t i = 0; i < n_tokens; ++i) {
            llama_token t = labels ? labels[i] : (i + 1 < n_tokens ? tokens[i + 1] : -1);
            const float w = weights ? weights[i] : 1.0f;
            if (!drawn.empty() && t >= 0) {
                t = drawn[i]; // the position keeps its weight (and its "no label" mark), the word is the model's
            }
            if (t >= 0 && t < n_vocab && w != 0.0f) {
                one_hot[(size_t) i*n_vocab + t] = 1.0f;
                row_mask[i] = 1.0f;
                w_sum += 1.0;
            }
        }
        ggml_backend_tensor_set(lab, one_hot.data(), 0, ggml_nbytes(lab));
        ggml_backend_tensor_set(msk, row_mask.data(), 0, ggml_nbytes(msk));
        if (sample_seed != 0) {
            // the sampling pass may have reused the input buffers: set them again
            res->set_inputs(&ubatch);
            ggml_backend_tensor_set(l_grad, &one, 0, sizeof(float));
        for (ggml_tensor * z : zeros) {
            ggml_backend_tensor_memset(z, 0, 0, ggml_nbytes(z));
        }
        }

        if (ret != 0) {
            // the sampling pass failed
        } else if (graph_compute(gb, true) != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: the backward graph failed\n", __func__);
            ret = 1;
        } else {
            float lv = 0.0f;
            ggml_backend_tensor_get(l, &lv, 0, sizeof(float));
            // ggml's loss is the mean over all rows; rows with no label (or weight 0) count as 0
            if (loss) {
                *loss = w_sum > 0.0 ? (float) (lv*n_tokens/w_sum) : 0.0f;
            }
            std::vector<float>   host, sum2;
            std::vector<int32_t> ids;
            std::vector<int64_t> counts;
            for (const auto & st : stats) {
                host.resize(ggml_nelements(st.sq));
                ggml_backend_tensor_get(st.sq, host.data(), 0, ggml_nbytes(st.sq));
                sum2.assign(st.n_rows*st.n_expert, 0.0f);
                counts.assign(st.n_expert, 0);
                if (!st.ids) {
                    for (int64_t r = 0; r < st.n_rows; ++r) {
                        sum2[r] = host[r];
                    }
                    counts[0] = n_tokens;
                } else {
                    ids.resize(ggml_nelements(st.ids));
                    GGML_ASSERT(st.ids->type == GGML_TYPE_I32 && ggml_is_contiguous(st.ids));
                    ggml_backend_tensor_get(st.ids, ids.data(), 0, ggml_nbytes(st.ids));
                    const int64_t n_used = st.sq->ne[1];
                    const int64_t n_tok  = st.sq->ne[2];
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int64_t u = 0; u < n_used; ++u) {
                            const int32_t e = ids[t*st.ids->ne[0] + u];
                            if (e < 0 || e >= st.n_expert) {
                                continue;
                            }
                            const float * src = host.data() + (t*n_used + u)*st.n_rows;
                            float * dst = sum2.data() + e*st.n_rows;
                            for (int64_t r = 0; r < st.n_rows; ++r) {
                                dst[r] += src[r];
                            }
                            counts[e]++;
                        }
                    }
                }
                cb(st.name.c_str(), sum2.data(), st.n_rows, st.n_expert, counts.data(), user_data);
            }
        }
    }

    embd->flags &= ~GGML_TENSOR_FLAG_PARAM;
    ggml_backend_sched_reset(sched.get());
    ggml_free(ctx);
    memory->clear(true);
    return ret;
}

int32_t llama_grad_init(llama_context * ctx) {
    return ctx->grad_init();
}

int32_t llama_grad_stats(llama_context * ctx, const llama_token * tokens, const llama_token * labels, const float * weights,
        int32_t n_tokens, uint64_t sample_seed, float * loss, llama_grad_stats_callback cb, void * user_data) {
    return ctx->grad_stats(tokens, labels, weights, n_tokens, sample_seed, loss, cb, user_data);
}
