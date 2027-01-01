#include "llama-graph.h"

#include "llama-impl.h"
#include "../ggml/src/ggml-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-moe-focus.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <cassert>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention requires an f16 mask
    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

// Lamplight 0025 (LLAMA_KQ_MASK_BUILD): can this ubatch's mask be made in the graph from positions? Only the plain
// cases: causal, no ALiBi (kq_mask_build is off for ALiBi brains), no 2-D (vision) positions, no or standard sliding
// window, and one chat per stream with every word in one chat. Everything else keeps the processor-filled table.
static bool kq_mask_can_build(
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_tps,
        int64_t ns) {
    if (!(cparams.kq_mask_build || (cparams.kq_mask_pos && cparams.flash_attn)) || !cparams.causal_attn) {
        return false;
    }
    // Lamplight 0412: a tree round's guesses share positions, so its few rows take the table the processor fills
    if (ubatch.tree_up) {
        return false;
    }
    // Lamplight 0028: M-RoPE brains (Qwen 3.5 / 3.6) always have 2-D positions, even for plain text. The stock
    // table has one extra rule for them: a cell at the SAME position as a word is hidden when its picture place
    // (y, x) is further along than the word's. Plain text gets the place [p, p], so when every word of this batch
    // and every cell in the cache is [p, p], the rule never hides anything and the mask from positions is exact.
    // Otherwise (a picture in the cache or the batch) keep the table.
    if (ubatch.is_pos_2d()) {
        if (mctx->get_has_ext_2d()) {
            return false;
        }
        const uint32_t n = ubatch.n_tokens;
        for (uint32_t i = 0; i < n; ++i) {
            if (ubatch.pos[i + n] != ubatch.pos[i] || ubatch.pos[i + 2*n] != ubatch.pos[i]) {
                return false;
            }
        }
    }
    const llama_swa_type st = mctx->get_swa_type();
    if (st != LLAMA_SWA_TYPE_NONE && st != LLAMA_SWA_TYPE_STANDARD) {
        return false;
    }
    if (n_tps*ns != (int64_t) ubatch.n_tokens) {
        return false;
    }
    for (int64_t s = 0; s < ns; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id[s*n_tps][0];
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t i = s*n_tps + ii;
            if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != seq_id) {
                return false;
            }
        }
    }
    return true;
}

// Lamplight 0026: the table shape a mask stands for: a position mask (I32) keeps it in its op params
static void kq_mask_shape(const ggml_tensor * m, int64_t & n_kv, int64_t & n_q, int64_t & n_s) {
    if (m->type == GGML_TYPE_I32) {
        n_kv = ((const int32_t *) m->op_params)[0];
        n_q  = ((const int32_t *) m->op_params)[1];
    } else {
        n_kv = m->ne[0];
        n_q  = m->ne[1];
    }
    n_s = m->ne[3];
}

static int64_t kq_mask_n_kv(const ggml_tensor * m) {
    int64_t n_kv, n_q, n_s;
    kq_mask_shape(m, n_kv, n_q, n_s);
    return n_kv;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    int64_t m_kv, m_q, m_s; // Lamplight 0026
    kq_mask_shape(kq_mask, m_kv, m_q, m_s);

    res &= (m_kv == n_kv);
    res &= (m_q  == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (m_s  == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    // Lamplight 0494: a mask that never has rows was compared as if it should, so with several slots the graph of
    // every step was made again
    const uint32_t n_kv_rows = attn_mask.may_rows && cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    // Lamplight 0025: and on whether the mask is made in the graph
    int64_t m_kv, m_q, m_s; // Lamplight 0026: a position mask keeps the table shape in its op params
    kq_mask_shape(attn_mask.raw, m_kv, m_q, m_s);
    const bool made = attn_mask.kv_pos != nullptr || attn_mask.raw->type == GGML_TYPE_I32;
    if (made != kq_mask_can_build(mctx, ubatch, cparams, m_q, m_s)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= m_kv == n_kv_rows;
    res &= m_q  == n_tokens/n_slices;
    res &= m_s  == n_slices;

    return res;
}

// Lamplight 0025: replace attn_mask.raw by a table made in the graph. For a block of query rows at a time:
//   d       = cell position - query position                       (repeat + sub)
//   allowed = step(0.5 - d)              (cell not later: causal)  (scale_bias + step)
//           * step(d + n_swa - 0.5)      (inside the window: SWA)  (scale_bias + step + mul, standard SWA only)
//   row     = log(allowed)               = 0 or -inf, the values the processor writes
// then written into the table with set_rows (which also turns f32 into the f16 flash attention reads). Positions are
// whole numbers below 2^24, exact in f32; hidden cells get 1e9 so the causal test hides them. A block is at most
// 64 MiB of f32 unless that needs more than 64 blocks.
static void build_attn_inp_attn_mask_made(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        llm_attn_mask & attn_mask) {
    ggml_tensor * tmpl = attn_mask.raw;

    const int64_t n_kv  = tmpl->ne[0];
    const int64_t n_tps = tmpl->ne[1];
    const int64_t ns    = tmpl->ne[3];
    GGML_ASSERT(tmpl->ne[2] == 1);

    attn_mask.kv_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, 1, 1, ns);
    ggml_set_input(attn_mask.kv_pos);
    ggml_set_name(attn_mask.kv_pos, "attn_inp_kq_mask_kv_pos");

    attn_mask.q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_tps, 1, ns);
    ggml_set_input(attn_mask.q_pos);
    ggml_set_name(attn_mask.q_pos, "attn_inp_kq_mask_q_pos");

    attn_mask.q_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tps);
    ggml_set_input(attn_mask.q_rows);
    ggml_set_name(attn_mask.q_rows, "attn_inp_kq_mask_rows");

    // the table itself: not an input any more, every row is written below
    tmpl->flags &= ~GGML_TENSOR_FLAG_INPUT;
    ggml_set_name(tmpl, "attn_kq_mask_made");
    attn_mask.made.push_back(tmpl);

    const llama_swa_type st    = mctx->get_swa_type();
    const float          n_swa = (float) mctx->get_n_swa();

    const int64_t blk_mem = std::max<int64_t>(1, (int64_t) (64u*1024*1024) / (n_kv*ns*(int64_t) sizeof(float)));
    const int64_t blk     = std::min<int64_t>(n_tps, std::max<int64_t>(blk_mem, (n_tps + 63)/64));

    ggml_tensor * cur = tmpl;
    for (int64_t r0 = 0; r0 < n_tps; r0 += blk) {
        const int64_t nr = std::min<int64_t>(blk, n_tps - r0);

        ggml_tensor * q = ggml_view_4d(ctx, attn_mask.q_pos, 1, nr, 1, ns,
                attn_mask.q_pos->nb[1], attn_mask.q_pos->nb[2], attn_mask.q_pos->nb[3], r0*attn_mask.q_pos->nb[1]);
        if (ns > 1) {
            q = ggml_cont(ctx, q);
            attn_mask.made.push_back(q);
        }

        ggml_tensor * d = ggml_repeat_4d(ctx, attn_mask.kv_pos, n_kv, nr, 1, ns);
        attn_mask.made.push_back(d);
        d = ggml_sub_inplace(ctx, d, q);
        attn_mask.made.push_back(d);

        ggml_tensor * a = ggml_scale_bias(ctx, d, -1.0f, 0.5f);
        attn_mask.made.push_back(a);
        a = ggml_step_inplace(ctx, a);
        attn_mask.made.push_back(a);

        if (st == LLAMA_SWA_TYPE_STANDARD) {
            ggml_tensor * w = ggml_scale_bias(ctx, d, 1.0f, n_swa - 0.5f);
            attn_mask.made.push_back(w);
            w = ggml_step_inplace(ctx, w);
            attn_mask.made.push_back(w);
            a = ggml_mul_inplace(ctx, a, w);
            attn_mask.made.push_back(a);
        }

        a = ggml_log_inplace(ctx, a);
        attn_mask.made.push_back(a);

        ggml_tensor * idx = ggml_view_1d(ctx, attn_mask.q_rows, nr, r0*ggml_element_size(attn_mask.q_rows));

        cur = ggml_set_rows(ctx, cur, a, idx);
        attn_mask.made.push_back(cur);
    }

    ggml_set_name(cur, "attn_kq_mask");
    attn_mask.raw = cur;

    LLAMA_LOG_DEBUG("%s: attention mask made in the graph: %lld cells x %lld words x %lld streams, %lld rows a block\n",
            __func__, (long long) n_kv, (long long) n_tps, (long long) ns, (long long) blk);
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();
    attn_mask.may_rows = true;

    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    // Lamplight 0025 / 0026
    if (kq_mask_can_build(mctx, ubatch, cparams, attn_mask.raw->ne[1], attn_mask.raw->ne[3])) {
        if (cparams.kq_mask_pos && cparams.flash_attn) {
            // 0026: no table: flash attention gets the positions (query rows first, then the cells) and works out
            // the mask itself; the table tensor above is never used, so it is never allocated
            const int64_t n_kv  = attn_mask.raw->ne[0];
            const int64_t n_tps = attn_mask.raw->ne[1];
            const int64_t ns    = attn_mask.raw->ne[3];
            const int32_t n_swa = mctx->get_swa_type() == LLAMA_SWA_TYPE_STANDARD ? (int32_t) mctx->get_n_swa() : 0;
            ggml_tensor * pm = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_tps + n_kv, 1, 1, ns);
            ggml_set_input(pm);
            ggml_set_name(pm, "attn_inp_kq_mask_pos");
            ggml_flash_attn_ext_pos_mask_init(pm, (int32_t) n_kv, (int32_t) n_tps, n_swa);
            attn_mask.raw = pm;
            LLAMA_LOG_DEBUG("%s: attention mask as positions: %lld cells x %lld words x %lld streams\n",
                    __func__, (long long) n_kv, (long long) n_tps, (long long) ns);
        } else {
            build_attn_inp_attn_mask_made(ctx, mctx, attn_mask);
        }
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->embd && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        ggml_backend_tensor_set(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)       || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

// Lamplight 0449 refusal-gate-latch
void llm_graph_input_gate_latch::set_input(const llama_ubatch * ubatch) {
    // a mask no place reads is not given a buffer
    const bool use_a = all  && all->buffer;
    const bool use_o = outs && outs->buffer;
    GGML_ASSERT(!use_a || ggml_backend_buffer_is_host(all->buffer));
    GGML_ASSERT(!use_o || ggml_backend_buffer_is_host(outs->buffer));
    std::vector<float> a_buf(n_tokens, 0.0f), o_buf(std::max<uint32_t>(1, n_outputs), 0.0f);
    float * a = use_a ? (float *) all->data  : a_buf.data();
    float * o = use_o ? (float *) outs->data : o_buf.data();
    uint32_t k = 0;
    for (uint32_t i = 0; i < ubatch->n_tokens && i < n_tokens; ++i) {
        bool on = false;
        for (int32_t j = 0; j < ubatch->n_seq_id[i]; ++j) {
            on = on || cvec->gate_seq_latched(ubatch->seq_id[i][j]);
        }
        a[i] = on ? 1.0f : 0.0f;
        const bool is_out = n_outputs == n_tokens || (ubatch->output && ubatch->output[i]);
        if (is_out && k < n_outputs) {
            o[k++] = a[i];
        }
    }
    for (; k < std::max<uint32_t>(1, n_outputs); ++k) {
        o[k] = 0.0f;
    }
}

bool llm_graph_input_gate_latch::can_reuse(const llm_graph_params & params) {
    return n_tokens == params.ubatch.n_tokens && n_outputs == params.n_outputs && lstate == state_of(cvec, params.ubatch);
}

int32_t llm_graph_input_gate_latch::state_of(const llama_adapter_cvec * cvec, const llama_ubatch & ub) {
    bool any = false, all = ub.n_tokens > 0;
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        bool on = false;
        for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
            on = on || cvec->gate_seq_latched(ub.seq_id[i][j]);
        }
        any = any || on;
        all = all && on;
    }
    return all ? 2 : any ? 1 : 0;
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

// Lamplight 0260: a tree ubatch on delta-net layers, as root-to-leaf paths (see llm_graph_input_rs::tree_rows)
struct rs_tree_plan {
    int64_t n_paths = 0;
    int64_t depth   = 0;
    std::vector<std::vector<int32_t>> paths; // ubatch rows, root first
    std::vector<int32_t> path_seq;            // ubatch seq of each path
};

static rs_tree_plan rs_tree_plan_make(const llama_ubatch & ub) {
    rs_tree_plan plan;
    const int64_t nst = ub.n_seq_tokens, ns = ub.n_seqs;
    for (int64_t s = 0; s < ns; ++s) {
        std::vector<int32_t> parent(nst, -1);
        std::vector<uint8_t> has_child(nst, 0);
        for (int64_t t = 0; t < nst; ++t) {
            const int32_t up = ub.tree_up ? ub.tree_up[s*nst + t] : 0;
            parent[t] = up > 0 ? (int32_t) (t - up) : (int32_t) t - 1;
            if (parent[t] >= 0) {
                has_child[parent[t]] = 1;
            }
        }
        for (int64_t t = 0; t < nst; ++t) {
            if (has_child[t]) {
                continue;
            }
            std::vector<int32_t> path;
            for (int32_t a = (int32_t) t; a >= 0; a = parent[a]) {
                path.push_back((int32_t) (s*nst + a));
            }
            std::reverse(path.begin(), path.end());
            plan.depth = std::max<int64_t>(plan.depth, (int64_t) path.size());
            plan.paths.push_back(std::move(path));
            plan.path_seq.push_back((int32_t) s);
        }
    }
    plan.n_paths = (int64_t) plan.paths.size();
    return plan;
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx->get_n_rs();

    // s_copy stays unallocated when every layer reads its states in place (single-sequence decode shortcuts)
    if (s_copy && s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    set_input_rep(mctx, ubatch);
}

static void rs_tree_set_input(llm_graph_input_rs * inp, const llama_ubatch * ubatch);

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (!has_rep) {
        return;
    }

    rs_tree_set_input(this, ubatch); // Lamplight 0260

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    GGML_ASSERT(ggml_backend_buffer_is_host(rep_n->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols->buffer));

    int32_t * rrows = rep_rows    && rep_rows->buffer    ? (int32_t *) rep_rows->data    : nullptr;
    int32_t * rgb   = rep_rows_gb && rep_rows_gb->buffer ? (int32_t *) rep_rows_gb->data : nullptr;

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        reps[s] = n_rep*n_rep_stride;

        // Lamplight 0260: the pending rows replayed, in order: a tree round's accepted path, else the first n_rep
        const std::vector<int32_t> & path = mctx->get_rs_rep_path(s);
        GGML_ASSERT(path.empty() || (int64_t) path.size() == n_rep);
        if (rrows && rgb) {
            GGML_ASSERT(ggml_backend_buffer_is_host(rep_rows->buffer) && ggml_backend_buffer_is_host(rep_rows_gb->buffer));
            for (int64_t j = 0; j < n_pend; ++j) {
                const int32_t r = j < (int64_t) path.size() ? path[j] : (int32_t) j;
                rrows[s*n_pend + j]            = r;
                rgb[s*2*n_pend + j]            = r;
                rgb[s*2*n_pend + n_pend + j]   = (int32_t) n_pend + r;
            }
        }

        // the conv history is [window | pending]: the window after the kept tokens
        const auto fill_cols = [&](int32_t * dst, int64_t nc) {
            for (int64_t c = 0; c < nc; ++c) {
                if (path.empty()) {
                    dst[s*nc + c] = n_rep + c;
                } else {
                    // [window columns 0..nc-1, then nc + path[j]]: the last nc of them
                    const int64_t j = n_rep + c; // index into that list
                    dst[s*nc + c] = j < nc ? (int32_t) j : (int32_t) (nc + path[j - nc]);
                }
            }
        };
        fill_cols(cols, n_conv);
        if (rep_cols2 && rep_cols2->buffer) {
            GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols2->buffer));
            fill_cols((int32_t *) rep_cols2->data, rep_cols2->ne[0]);
        }
    }
}

// Lamplight 0260: the tree inputs of a delta-net tree ubatch
static void rs_tree_set_input(llm_graph_input_rs * inp, const llama_ubatch * ubatch) {
    if (!inp->tree || !inp->tree_rows || !inp->tree_rows->buffer) {
        return;
    }
    rs_tree_plan plan = rs_tree_plan_make(*ubatch);
    GGML_ASSERT(plan.n_paths <= inp->tree_paths && plan.depth <= inp->tree_depth);

    // Lamplight 0413: a graph with room for more paths runs the first one again, nothing reads those rows
    while (plan.n_paths < inp->tree_paths) {
        plan.paths.push_back(plan.paths[0]);
        plan.path_seq.push_back(plan.path_seq[0]);
        plan.n_paths++;
    }

    const int64_t nst = ubatch->n_seq_tokens, D = inp->tree_depth;
    int32_t * rows = (int32_t *) inp->tree_rows->data;
    int32_t * seqs = (int32_t *) inp->tree_seq->data;
    int32_t * outs = (int32_t *) inp->tree_out->data;
    std::fill(outs, outs + ubatch->n_tokens, -1);
    for (int64_t p = 0; p < plan.n_paths; ++p) {
        const auto & path = plan.paths[p];
        seqs[p] = plan.path_seq[p];
        for (int64_t d = 0; d < D; ++d) {
            const int32_t r = path[std::min<int64_t>(d, (int64_t) path.size() - 1)]; // padded with the leaf
            rows[p*D + d] = r;
            if (d < (int64_t) path.size() && outs[r] < 0) {
                outs[r] = (int32_t) (p*D + d);
                // the row's conv window: [window | its ancestors], the last nc + 1 columns, per seq
                const auto fill_conv = [&](ggml_tensor * t, int64_t nc) {
                    if (!t || !t->buffer) {
                        return;
                    }
                    int32_t * conv = (int32_t *) t->data;
                    const int64_t s = r / nst;
                    std::vector<int32_t> c;
                    for (int64_t w = 0; w < nc; ++w) {
                        c.push_back((int32_t) w);
                    }
                    for (int64_t a = 0; a <= d; ++a) {
                        c.push_back((int32_t) (nc + path[a] - s*nst));
                    }
                    for (int64_t k = 0; k <= nc; ++k) {
                        conv[r*(nc + 1) + k] = (int32_t) (s*(nc + nst)) + c[c.size() - (nc + 1) + k];
                    }
                };
                fill_conv(inp->tree_conv,   inp->n_conv_r);
                fill_conv(inp->tree_conv_p, inp->n_conv_p); // Lamplight 0412
            }
        }
    }
}

// Lamplight 0260: a tree ubatch's graph has a row per step of each root-to-leaf path
static bool rs_tree_can_reuse(const llm_graph_input_rs * inp, const llm_graph_params & params) {
    const bool t = inp->has_rep && params.cparams.tree_gdn && params.ubatch.tree_up != nullptr;
    if (t != inp->tree) {
        return false;
    }
    if (t) {
        const rs_tree_plan plan = rs_tree_plan_make(params.ubatch);
        // Lamplight 0413: the graph of a wider or deeper tree serves this one too (padded), so after a few rounds every
        // tree of a chat runs the same graph, rather than one graph per shape
        return plan.n_paths <= inp->tree_paths && plan.depth <= inp->tree_depth;
    }
    return true;
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= rs_tree_can_reuse(this, params); // Lamplight 0260

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= rs_in_place == mctx->get_rs_in_place();

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa);
        }
    }
}

// Lamplight 0036: how attention reads a split KV cache for this batch
static int kv_split_mode(const llama_kv_cache_context * mctx, uint32_t n_tokens, bool training) {
    const uint32_t r = mctx->get_split_hot();
    if (r == 0 || training) {
        return 0;
    }
    if (mctx->get_n_kv() <= r) {
        return 1;
    }
    // Lamplight 0252: StrataFlux takes writing and the small batches of guess-ahead rounds
    if (mctx->get_kv()->strata_on() && n_tokens <= mctx->get_kv()->get_strata().rows && mctx->split_hot_used()) {
        return 4;
    }
    return n_tokens == 1 && mctx->split_hot_used() ? 2 : 3;
}

// says once per cache, when a batch first runs a way of reading the split
static void kv_split_tell(const llama_kv_cache_context * mctx, int used) {
    if (used >= 2 && mctx->split_first(used)) {
        if (used == 2) {
            LLAMA_LOG_INFO("%s: KV split: writing past cell %u: the card attends to its copy and the processor to the rest, merged\n", __func__, mctx->get_split_hot());
        } else if (used == 4) {
            LLAMA_LOG_INFO("%s: StrataFlux: writing past cell %u: the card scans the copy and reads its most attended cells exactly from RAM\n", __func__, mctx->get_split_hot());
        } else {
            LLAMA_LOG_INFO("%s: KV split: a batch past cell %u reads the RAM copy on the card\n", __func__, mctx->get_split_hot());
        }
    }
}

// Lamplight 0039: how attention reads Progressive Memory for this batch
static int kv_tiers_mode(const llama_kv_cache_context * mctx, uint32_t n_tokens, bool training) {
    const auto * kv = mctx->get_kv();
    if (kv == nullptr || kv->n_tiers() == 0 || training) {
        return 0;
    }
    // Lamplight 0123: with sealed blocks one word reads like a batch too (the records are laid over the main cache)
    return n_tokens == 1 && !kv->body_on() ? 1 : kv->tiers_fit(n_tokens) ? 2 : 3;
}

static void kv_tiers_tell(const llama_kv_cache_context * mctx, int used) {
    const auto * kv = mctx->get_kv();
    if (used > 0 && kv->tiers_first(used)) {
        if (used == 1) {
            LLAMA_LOG_INFO("%s: Progressive Memory: writing: each word attends to the sharpest copy of every word, merged\n", __func__);
        } else if (used == 2) {
            LLAMA_LOG_INFO("%s: Progressive Memory: reading: the newest words' sharp copies laid over the cache\n", __func__);
        } else if (used == 3) {
            LLAMA_LOG_INFO("%s: Progressive Memory: a batch bigger than LLAMA_KV_TIERS_SLACK reads the main cache only (its words are still kept sharp)\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: !!! Progressive Memory NOT USED for some layers: this attention can't merge (sinks, soft-capping, ALiBi or no flash attention); they read the main cache\n", __func__);
        }
    }
}

static void kv_tiers_set_input(llm_graph_input_attn_kv * inp, const llama_kv_cache_context * mctx, const llama_ubatch * ubatch) {
    if (inp->tiers_mode == 0) {
        return;
    }
    const auto * kv = mctx->get_kv();
    for (uint32_t t = 0; t < inp->tier_idxs.size(); ++t) {
        if (inp->tier_idxs[t] && inp->tier_idxs[t]->buffer) {
            kv->set_input_tier_idxs(inp->tier_idxs[t], ubatch, t);
        }
        if (t < inp->tier_mask.size() && inp->tier_mask[t] && inp->tier_mask[t]->buffer) {
            kv->set_input_tier_mask(inp->tier_mask[t], ubatch, t);
        }
        if (t < inp->tier_slots.size() && inp->tier_slots[t] && inp->tier_slots[t]->buffer) {
            kv->set_input_tier_fill(inp->tier_slots[t], inp->tier_cells[t], ubatch, t, mctx->get_n_kv());
        }
    }
    if (inp->body_pos && inp->body_pos->buffer) {
        kv->set_input_body_pos(inp->body_pos, mctx->get_n_kv()); // Lamplight 0123
    }
    if (inp->body_used && kv->tiers_first(7)) {
        LLAMA_LOG_INFO("%s: sealed blocks: words older than the rings are read from their sealed records (LLAMA_KV_BODY)\n", __func__);
    }
    // one word: the main cache's mask without the cells a tier holds (a copy of the plain mask's row)
    // (filled the plain way first: the plain mask itself may be left unallocated when no layer reads it)
    if (inp->tier_main_mask && inp->tier_main_mask->buffer) {
        llm_attn_mask m = inp->self_attn_mask;
        m.raw  = inp->tier_main_mask;
        m.rows = nullptr;
        mctx->set_input_attn_mask(m, ubatch, inp->cparams.causal_attn);
        kv->tiers_cut_main_mask(inp->tier_main_mask, ubatch, mctx->get_n_kv());
    }
    kv_tiers_tell(mctx, inp->tiers_used);
    // Lamplight 0045: said once each, how writing got each part's share
    if (inp->tiers_used == 1 && inp->tiers_lse == 1 && kv->tiers_first(5)) {
        LLAMA_LOG_INFO("%s: Progressive Memory: writing: each part's share comes from its own flash attention (the main cache read once a word)\n", __func__);
    } else if (inp->tiers_used == 1 && inp->tiers_lse == 2 && kv->tiers_first(6)) {
        LLAMA_LOG_INFO("%s: Progressive Memory: writing: some parts' shares come from one more pass over their K "
            "(LLAMA_KV_TIERS_EXPLICIT, or flash attention that can't hand them back on this back end)\n", __func__);
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_kv_idxs_hot && self_kv_idxs_hot->buffer) {
        mctx->set_input_idxs_hot(self_kv_idxs_hot, ubatch);
        kv_split_tell(mctx, split_used);
    }
    if (strata_prio && strata_prio->buffer) {
        mctx->set_input_strata_prio(strata_prio, ubatch); // Lamplight 0252
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }

    kv_tiers_set_input(this, mctx, ubatch); // Lamplight 0039
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    res &= split_mode == kv_split_mode(mctx, params.ubatch.n_tokens, params.cparams.training); // Lamplight 0036
    res &= tiers_mode == kv_tiers_mode(mctx, params.ubatch.n_tokens, params.cparams.training); // Lamplight 0039

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_attn_mask(self_attn_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_attn_mask(self_attn_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") != 0 && cparams.flash_attn) || (strcmp(name, "lid") == 0 && cparams.fused_lid) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    if (inp_attn->self_kv_idxs_hot && inp_attn->self_kv_idxs_hot->buffer) {
        mctx->get_attn()->set_input_idxs_hot(inp_attn->self_kv_idxs_hot, ubatch); // Lamplight 0036
        kv_split_tell(mctx->get_attn(), inp_attn->split_used);
    }
    if (inp_attn->strata_prio && inp_attn->strata_prio->buffer) {
        mctx->get_attn()->set_input_strata_prio(inp_attn->strata_prio, ubatch); // Lamplight 0252
    }

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    kv_tiers_set_input(inp_attn.get(), mctx->get_attn(), ubatch); // Lamplight 0039

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {  // unallocated when every state is read in place
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_attn->split_mode == kv_split_mode(mctx->get_attn(), params.ubatch.n_tokens, params.cparams.training); // Lamplight 0036
    res &= inp_attn->tiers_mode == kv_tiers_mode(mctx->get_attn(), params.ubatch.n_tokens, params.cparams.training); // Lamplight 0039

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= rs_tree_can_reuse(&*inp_rs, params); // Lamplight 0260
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. glm5-next DSA)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {  // unallocated when every state is read in place
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= rs_tree_can_reuse(&*inp_rs, params); // Lamplight 0260
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {  // unallocated when every state is read in place
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= rs_tree_can_reuse(&*inp_rs, params); // Lamplight 0260
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // the masks are always dense, see build_inp_mem_hybrid_iswa_rel()

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, attn_ctx->get_base(), params.ubatch, params.cparams);

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask_swa.raw, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= rs_tree_can_reuse(&*inp_rs, params); // Lamplight 0260
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_gate_c.clear(); // Lamplight 0440
    gate_latch_inp = nullptr; // Lamplight 0449

    t_dfly_cells.clear(); // Lamplight 0492
    t_dfly_guess.clear();
    t_dfly_conf.clear();

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampling_all.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    ids_kept.clear();
    vals_kept.clear();
    trace_shape.clear();
    trace_nodes.clear();
    picks_end.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

bool llama_dflash_rows_early() {
    static const bool on = [] { const char * v = getenv("LLAMA_DFLASH_ROWS_EARLY"); return v != nullptr && atoi(v) != 0; }();
    return on;
}

void llm_graph_result::rows_early(int first, const std::function<bool(int il)> & same_dev) {
    // the new nodes come in groups that end at a SET_ROWS, one per tapped layer in ascending order
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> after;
    std::vector<ggml_tensor *> rest;
    std::vector<ggml_tensor *> group;
    std::vector<int> layers;
    for (int il = 0; il < (int) t_layer_inp.size(); ++il) {
        if (t_layer_inp[il] != nullptr) {
            layers.push_back(il);
        }
    }
    std::unordered_set<const ggml_tensor *> old(gf->nodes, gf->nodes + first);
    for (int i = first; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        group.push_back(t);
        if (t->op != GGML_OP_SET_ROWS) {
            continue;
        }
        const ggml_tensor * tap = t->src[0] != nullptr && t->src[0]->op == GGML_OP_RESHAPE ? t->src[0]->src[0] : nullptr;
        const auto it = std::find_if(layers.begin(), layers.end(), [&](int il) { return t_layer_inp[il] == tap; });
        const bool move = tap != nullptr && old.count(tap) > 0 && it != layers.end() && same_dev(*it);
        auto & to = move ? after[tap] : rest;
        to.insert(to.end(), group.begin(), group.end());
        group.clear();
    }
    rest.insert(rest.end(), group.begin(), group.end());
    if (after.empty()) {
        return;
    }

    std::vector<ggml_tensor *> nodes;
    nodes.reserve(gf->n_nodes);
    for (int i = 0; i < first; ++i) {
        nodes.push_back(gf->nodes[i]);
        const auto it = after.find(gf->nodes[i]);
        if (it != after.end()) {
            nodes.insert(nodes.end(), it->second.begin(), it->second.end());
        }
    }
    nodes.insert(nodes.end(), rest.begin(), rest.end());
    GGML_ASSERT((int) nodes.size() == gf->n_nodes);
    std::copy(nodes.begin(), nodes.end(), gf->nodes);
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    emask            (params.emask),
    moe_focus        (params.moe_focus),
    dials            (params.dials),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    prec_policy      (params.prec_policy),
    hdmd             (params.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
    // Lamplight 0551: every attention builder names its heads' output so, right before the output projection
    if (cparams.keep_trace == LLAMA_KEEP_TRACE_HEADS && il >= 0 && strcmp(name, "kqv_out") == 0) {
        const int64_t n_head_il = hparams.n_head(il);
        if (n_head_il > 0 && cur->ne[0] % n_head_il == 0) {
            build_trace_groups(cur, cur->ne[0]/n_head_il, llm_trace_heads_used(n_head_il), il);
        }
    }
}

// Lamplight 0551 trace-whole. The server's trace of masses, neurons and heads used to stop the card at every layer and copy
// whole layers out (gigabytes for a long read); kernels that a normal run merges then ran apart and the words changed. Here
// the card works out the small numbers itself, in nodes that only watch (GGML_TENSOR_FLAG_ASIDE). The brain's own nodes must
// round as they do without them, and that depends on more than their order: a backend also decides by where the graph's
// memory lies whether a merge is safe, and Vulkan reorders within a window. So these nodes
//   - write to memory of their own, never the graph's (the kept tensors and trace_scratch),
//   - join the graph when it is complete, each right behind what it reads, and the backends never see them when they reorder,
//   - read only what a merged kernel reads or writes, never what lies inside it (0548).

// gives t (a new node) a place of its own in the layer's scratch memory
ggml_tensor * llm_graph_context::trace_place(ggml_tensor * t, size_t & offs, int il) const {
    ggml_tensor * mem = cparams.trace_scratch[il];
    GGML_ASSERT(offs + ggml_nbytes(t) <= ggml_nbytes(mem));
    t->view_src  = mem;
    t->view_offs = offs;
    t->data      = (char *) mem->data + offs;
    offs += GGML_PAD(ggml_nbytes(t), 256);
    return t;
}

void llm_graph_context::build_trace_keep(ggml_tensor * kept, const char * name, std::vector<std::array<int32_t, 3>> & list, int32_t k, int32_t n, int il) const {
    ggml_format_name(kept, "%s-%d", name, il);
    res->trace_nodes.push_back({ il, kept });
    // a layer that comes by again in the same graph writes over what it kept before
    list.erase(std::remove_if(list.begin(), list.end(), [&](const auto & e) { return e[0] == il; }), list.end());
    list.push_back({ il, k, n });
}

// picks [k, n_tokens] i32. after: the node that they wait for, where they lie inside a merged kernel that ends later
void llm_graph_context::build_trace_picks(ggml_tensor * picks, ggml_tensor * after, int il) const {
    ggml_tensor * keep = cparams.expert_ids_keep && il >= 0 && (uint32_t) il < cparams.expert_ids_keep_n ? cparams.expert_ids_keep[il] : nullptr;
    if (keep == nullptr || picks->type != GGML_TYPE_I32 || picks->ne[2] != 1 || picks->ne[3] != 1 || picks->ne[1] <= 0 ||
            picks->ne[0] > keep->ne[0] || picks->ne[1] > keep->ne[1]) {
        return;
    }
    // keep is a view into its device's [k_max, n_slots, n_ubatch] tensor: its rows are a token apart
    ggml_tensor * kept = ggml_cpy(ctx0, picks, ggml_view_2d(ctx0, keep, picks->ne[0], picks->ne[1], keep->nb[1], 0));
    if (after) {
        kept->src[2] = after; // not read
    }
    build_trace_keep(kept, "trace_ids_kept", res->ids_kept, picks->ne[0], picks->ne[1], il);
}

// x [n, n_tokens] cut into runs of n_run: keeps the k with the biggest sum of squares, and that of the whole row
void llm_graph_context::build_trace_groups(ggml_tensor * x, int64_t n_run, int32_t k, int il) const {
    ggml_tensor * keep = cparams.trace_vals_keep && il >= 0 && (uint32_t) il < cparams.expert_ids_keep_n ? cparams.trace_vals_keep[il] : nullptr;
    const int64_t n = x->ne[0], n_tok = x->ne[1], n_group = (n + n_run - 1)/n_run;
    if (keep == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(x) || ggml_nelements(x) != n*n_tok || n_group < k || n_tok <= 0 || n_tok > keep->ne[1]) {
        return;
    }
    size_t offs = 0;
    ggml_tensor * sums = ggml_sum_sqr_runs(ctx0, x, n_run, trace_place(ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_group, n_tok), offs, il));
    ggml_tensor * rank = ggml_argsort_top_k(ctx0, sums, k);
    trace_place(rank->src[0], offs, il);
    rank->view_src  = rank->src[0]->view_src;
    rank->view_offs = rank->src[0]->view_offs;
    rank->data      = rank->src[0]->data;
    build_trace_picks(rank, nullptr, il);
    build_trace_keep(ggml_sum_sqr_runs(ctx0, x, n, ggml_view_2d(ctx0, keep, 1, n_tok, keep->nb[1], 0)), "trace_vals_kept", res->vals_kept, 1, n_tok, il);
    auto & shape = res->trace_shape;
    shape.erase(std::remove_if(shape.begin(), shape.end(), [&](const auto & e) { return e[0] == il; }), shape.end());
    shape.push_back({ il, (int32_t) n, (int32_t) n_group });
}

// experts [n_embd, k, n_tokens]: the picks' outputs, weighted: the same times weights [1, k, n_tokens]
void llm_graph_context::build_trace_mass(ggml_tensor * experts, ggml_tensor * weighted, ggml_tensor * weights, int il) const {
    ggml_tensor * keep = cparams.trace_vals_keep && il >= 0 && (uint32_t) il < cparams.expert_ids_keep_n ? cparams.trace_vals_keep[il] : nullptr;
    const int64_t k = weighted->ne[1], n_tok = weighted->ne[2];
    if (keep == nullptr || LLM_TRACE_MASS_VALS*k > keep->ne[0] || n_tok <= 0 || n_tok > keep->ne[1]) {
        return;
    }
    ggml_backend_dev_t dev = model.dev_layer(il);
    if ((dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !model.devices.empty()) {
        dev = model.devices[0].dev; // experts in RAM are still weighted and summed on the card that holds the rest
    }
    const bool vulkan = dev != nullptr && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") == 0;

    // Vulkan merges the down projection with the weighting, so the weighted outputs are read. CUDA merges the weighting with
    // the sum over the experts, so there the plain outputs are read, and the weights kept beside their sizes. (0436 merges all
    // three; it leaves outputs that are read alone, and adds up the same bit for bit then.)
    ggml_tensor * outs = vulkan ? weighted : experts;
    std::vector<ggml_tensor *> scales; // what the sizes are still to be multiplied by, one number for each pick
    if (!vulkan) {
        scales.push_back(weights);
        if (outs->op == GGML_OP_MUL && outs->src[1]->ne[0] == 1 && outs->src[1]->ne[1] == k) {
            scales.push_back(outs->src[1]); // amax_src1: CUDA's merged kernel starts at this product
            outs = outs->src[0];
        }
    }
    const ggml_tensor * norm = nullptr;
    if (!vulkan && outs->op == GGML_OP_RMS_NORM) {
        // Muse Spark: CUDA merges this norm with the weighting, so its input is read, and the size of its output worked out
        norm = outs;
        outs = outs->src[0];
    }
    const char * e = getenv("GGML_VK_MOE_FUSE");
    if (vulkan && e != nullptr && atoi(e) != 0 && n_tok <= LLM_TRACE_VK_FUSE_TOKENS) {
        // 0433 merges all three for a few tokens, and rounds differently: a down projection of its own, for the sizes only.
        // The key is read here each time: GUPPI may set it while the engine runs
        size_t offs = 0;
        std::function<ggml_tensor * (ggml_tensor *)> again = [&](ggml_tensor * t) -> ggml_tensor * {
            if (t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_ADD_ID) {
                return t;
            }
            ggml_tensor * copy = ggml_dup_tensor(ctx0, t);
            copy->op = t->op;
            memcpy(copy->op_params, t->op_params, sizeof(t->op_params));
            std::copy(std::begin(t->src), std::end(t->src), std::begin(copy->src));
            if (t->op == GGML_OP_ADD_ID) {
                copy->src[0] = again(t->src[0]);
            }
            return trace_place(copy, offs, il);
        };
        outs   = again(experts);
        scales = { weights };
    }
    const size_t w = ggml_element_size(keep);
    if (outs->type != GGML_TYPE_F32 || !ggml_is_contiguous(outs)) {
        return;
    }
    for (const ggml_tensor * t : scales) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != 1 || t->ne[1] != k || t->ne[2] != n_tok || t->ne[3] != 1) {
            return;
        }
    }
    for (size_t i = 0; i < scales.size(); i++) {
        res->trace_nodes.push_back({ il, ggml_cpy(ctx0, scales[i], ggml_view_3d(ctx0, keep, 1, k, n_tok, w, keep->nb[1], (i + 1)*k*w)) });
    }
    ggml_tensor * kept = ggml_view_3d(ctx0, keep, 1, k, n_tok, w, keep->nb[1], 0);
    if (norm) {
        // of a row of n numbers with the sum of squares s, the norm's output has s/(s/n + eps)
        float eps;
        memcpy(&eps, norm->op_params, sizeof(eps));
        size_t offs = 0;
        ggml_tensor * sums = ggml_sum_sqr_runs(ctx0, outs, outs->ne[0], trace_place(ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, k, n_tok), offs, il));
        ggml_tensor * mean = trace_place(ggml_scale_bias(ctx0, sums, 1.0f/outs->ne[0], eps), offs, il);
        kept = ggml_cpy(ctx0, trace_place(ggml_div(ctx0, sums, mean), offs, il), kept);
    } else {
        kept = ggml_sum_sqr_runs(ctx0, outs, outs->ne[0], kept);
    }
    build_trace_keep(kept, "trace_vals_kept", res->vals_kept, (1 + scales.size())*k, n_tok, il);
}

void llm_graph_result::place_trace_nodes() {
    if (trace_nodes.empty()) {
        return;
    }
    const int n_main = ggml_graph_n_nodes(gf);
    const std::unordered_set<const ggml_tensor *> main(ggml_graph_nodes(gf), ggml_graph_nodes(gf) + n_main);
    // what isn't in the graph must be the trace's own, in memory of its own: a node that the brain left out would take the graph's
    std::function<bool(const ggml_tensor *)> ok = [&](const ggml_tensor * t) {
        if (main.count(t) > 0 || t->op == GGML_OP_NONE) {
            return true;
        }
        return t->view_src != nullptr && std::all_of(std::begin(t->src), std::end(t->src), [&](const ggml_tensor * s) { return s == nullptr || ok(s); });
    };
    for (const auto & [il, t] : trace_nodes) {
        if (ok(t)) {
            ggml_build_forward_expand(gf, t);
            continue;
        }
        for (auto * list : { &ids_kept, &vals_kept }) {
            list->erase(std::remove_if(list->begin(), list->end(), [il = il](const auto & e) { return e[0] == il; }), list->end());
        }
    }
    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    const int n = ggml_graph_n_nodes(gf);
    for (int i = n_main; i < n; i++) {
        nodes[i]->flags |= GGML_TENSOR_FLAG_ASIDE;
    }
    ggml_graph_place_aside(gf);
}

// Lamplight 0625 (llama_set_input_sums): behind each input that a listed weight reads, a node that adds x x^T of its rows to
// the weight's sums. They only watch, as the trace's nodes do: memory of their own, and unseen when the backends reorder
void llm_graph_result::place_input_sums(const std::vector<llama_input_sum_entry> & list) {
    const int n_main = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> adds;
    for (int i = 0; i < n_main; i++) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if ((t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) || (t->flags & GGML_TENSOR_FLAG_ASIDE)) {
            continue;
        }
        const ggml_tensor * w = t->src[0];
        ggml_tensor * x   = t->src[1];
        ggml_tensor * ids = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
        for (const auto & e : list) {
            if (e.weight != w->name || x->type != GGML_TYPE_F32 || e.sums->ne[0] != x->ne[0] || (ids == nullptr && e.sums->ne[2] != 1)) {
                continue;
            }
            ggml_tensor * add = ggml_add_gram(ctx_compute.get(), x, ids, e.sums, e.expert0);
            const auto end = ids ? picks_end.find(ids) : picks_end.end();
            if (end != picks_end.end()) {
                add->src[2] = end->second; // not read: the picks may lie inside a merged kernel that ends here
            }
            ggml_format_name(add, "input_sums-%s", w->name);
            adds.push_back(add);
        }
    }
    for (ggml_tensor * add : adds) {
        ggml_build_forward_expand(gf, add);
    }
    for (int i = n_main; i < ggml_graph_n_nodes(gf); i++) {
        ggml_graph_node(gf, i)->flags |= GGML_TENSOR_FLAG_ASIDE;
    }
    ggml_graph_place_aside(gf);
}

// the hidden neurons of a feed-forward block without experts, after the activation and before the down projection
void llm_graph_context::build_trace_neurons(ggml_tensor * x, int il) const {
    if (cparams.keep_trace == LLAMA_KEEP_TRACE_NEURONS) {
        build_trace_groups(x, (x->ne[0] + LLM_TRACE_N_GROUP - 1)/LLM_TRACE_N_GROUP, LLM_TRACE_N_USED, il);
    }
}

bool llm_graph_context::cvec_at(int il) const {
    cvec->graph_place_note(il);
    return cvec->active(il);
}

ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    cvec->graph_place_note(il); // Lamplight 0616
    // Lamplight 0440 refusal-gate-threshold: which tokens the rows at this place belong to (per = rows for each
    // token; outs = the output tokens only), so the gate's lean can be counted and, with 0449, masked per token
    const int64_t rows = cur->ne[0] > 0 ? ggml_nelements(cur) / cur->ne[0] : 0;
    int32_t per  = res->t_gate_c.empty() ? 1 : res->t_gate_c.back().per;
    bool    outs = false;
    if (n_tokens <= 0) {
        per = 0;
    } else if (rows == (int64_t) per * n_tokens) {
        // every token, as at the place before
    } else if (n_outputs > 0 && n_outputs != n_tokens && rows == (int64_t) per * n_outputs) {
        outs = true;
    } else if (rows % n_tokens == 0) {
        per = (int32_t) (rows / n_tokens);
    } else if (n_outputs > 0 && rows % n_outputs == 0) {
        per  = (int32_t) (rows / n_outputs);
        outs = true;
    } else {
        per = 0; // rows that do not map to tokens: not counted
    }

    // Lamplight 0449 refusal-gate-latch: the per-token mask, made once for the graph. Lamplight 0580: only when some but
    // not all of the ubatch's tokens are latched; the state is kept either way, so a graph is reused only for the same
    ggml_tensor * latch  = nullptr;
    int32_t       lstate = 1;
    if (per > 0 && cvec->gate_latch_on()) {
        if (res->gate_latch_inp == nullptr) {
            const int32_t st = llm_graph_input_gate_latch::state_of(cvec, ubatch);
            auto inp = std::make_unique<llm_graph_input_gate_latch>(cvec, (uint32_t) n_tokens, (uint32_t) n_outputs, st);
            if (st == 1) {
                inp->all  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
                inp->outs = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, std::max<int64_t>(1, n_outputs));
                ggml_set_input(inp->all);
                ggml_set_input(inp->outs);
                ggml_set_name(inp->all,  "gate_latch");
                ggml_set_name(inp->outs, "gate_latch_out");
            }
            res->gate_latch_inp = inp.get();
            res->add_input(std::move(inp));
        }
        lstate = res->gate_latch_inp->lstate;
        latch  = outs ? res->gate_latch_inp->outs : res->gate_latch_inp->all;
    }

    ggml_tensor * c = nullptr;
    ggml_tensor * out = cvec->apply_to(ctx0, cur, il, &c, latch, per, lstate);
    if (c != nullptr && per > 0) {
        ggml_set_output(c);
        if (out == cur) {
            ggml_build_forward_expand(gf, c); // Lamplight 0580: a lean only counted is not on the way to the result
        }
        res->t_gate_c.push_back({ il + 1, c, per, outs });
    }
    return out;
}

ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

// trellis fork: the logits of a coded lm_head in frequency bands: every band's coded linear, concatenated in band order,
// then each vocabulary row picked from its band (logits[t] = banded[vocab_gather[t]])
ggml_tensor * llm_graph_context::build_trellis_bands(ggml_tensor * cur) const {
    ggml_tensor * banded = nullptr;
    if (ggml_nrows(cur) == 1) {
        // one token: concatenate pairwise, so each band is copied log2(n_bands) times instead of up to n_bands times
        std::vector<ggml_tensor *> level;
        for (ggml_tensor * w : model.trellis.bands) {
            level.push_back(build_lora_mm(w, cur));
        }
        while (level.size() > 1) {
            size_t n = 0;
            for (size_t i = 0; i < level.size(); i += 2) {
                level[n++] = i + 1 < level.size() ? ggml_concat(ctx0, level[i], level[i + 1], 0) : level[i];
            }
            level.resize(n);
        }
        banded = level.front();
    } else {
        for (ggml_tensor * w : model.trellis.bands) {
            ggml_tensor * y = build_lora_mm(w, cur);
            banded = banded ? ggml_concat(ctx0, banded, y, 0) : y;
        }
    }
    if (banded->ne[1] == 1) {  // one token: the transposes are reshapes
        ggml_tensor * bt = ggml_reshape_2d(ctx0, banded, 1, banded->ne[0]);
        bt = ggml_get_rows(ctx0, bt, model.trellis.vocab_gather);
        return ggml_reshape_2d(ctx0, bt, bt->ne[1], 1);
    }
    ggml_tensor * bt = ggml_cont(ctx0, ggml_transpose(ctx0, banded));  // [n_tokens, n_vocab]
    bt = ggml_get_rows(ctx0, bt, model.trellis.vocab_gather);          // rows in vocabulary order
    return ggml_cont(ctx0, ggml_transpose(ctx0, bt));                  // [n_vocab, n_tokens]
}

ggml_tensor * llm_graph_context::build_output_bands(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (model.output_bands.empty() || w != model.output_bands[0]) {
        return nullptr;
    }
    GGML_ASSERT(cur->ne[2] == 1 && cur->ne[3] == 1 && "banded output head: cur must be 2D");
    // each band times cur, the bands laid end to end (a balanced tree of concats: fewer copies than one by one)
    std::vector<ggml_tensor *> parts;
    for (ggml_tensor * band : model.output_bands) {
        ggml_tensor * r = ggml_mul_mat(ctx0, band, cur);
        if (prec_policy) {
            prec_policy->apply(r);
        }
        parts.push_back(r);
    }
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) {
            next.push_back(ggml_concat(ctx0, parts[i], parts[i + 1], 0));
        }
        if (parts.size() % 2 == 1) {
            next.push_back(parts.back());
        }
        parts.swap(next);
    }
    ggml_tensor * sorted = parts[0];                                  // [n_vocab, n_tokens], band order
    ggml_tensor * pos = ggml_cast(ctx0, model.output_band_pos, GGML_TYPE_I32);
    const int64_t n_vocab_head = sorted->ne[0];
    const int64_t n_tok        = sorted->ne[1];
    if (n_tok == 1) {
        ggml_tensor * col = ggml_reshape_2d(ctx0, sorted, 1, n_vocab_head);
        return ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, col, pos), n_vocab_head, 1);
    }
    ggml_tensor * by_row = ggml_cont(ctx0, ggml_transpose(ctx0, sorted));  // [n_tokens, n_vocab]
    return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_get_rows(ctx0, by_row, pos)));
}

ggml_tensor * llm_graph_context::build_output_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (ggml_tensor * res = build_output_bands(w, cur)) {
        return res;
    }
    return ggml_mul_mat(ctx0, w, cur);
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s) const {
    // trellis fork: a trellis-coded weight runs as one coded linear (its rotations, scales and gathers included)
    if (const llama_trellis_weight * tw = model.trellis_weight(w)) {
        ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
        ggml_tensor * res = ggml_trellis_mul_mat(ctx0, w, x, tw->s16, tw->pre, tw->post, tw->pin, tw->pout,
                                                 tw->desc.data(), (int) tw->desc.size());
        // placed in the graph now, so the coded linears that read one x (q/k/v, up/gate, the DeltaNet in-projections)
        // are consecutive nodes: the CUDA backend runs them as one input group
        if (gf) {
            ggml_build_forward_expand(gf, res);
        }
        if (w_s) {
            res = ggml_mul(ctx0, res, w_s);
        }
        return res;
    }
    if (ggml_tensor * res = build_output_bands(w, cur)) {
        return w_s ? ggml_mul(ctx0, res, w_s) : res;
    }
    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);

    if (prec_policy) {
        prec_policy->apply(res);
    }

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        res = ggml_mul(ctx0, res, w_s);
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * w_s,
          ggml_tensor * slots,
                 bool   cached,
   const llm_graph_lora_moe * lm) const {
    // Lamplight 0139: coded experts run as one coded expert op (the MoE copy cache is off for them, see llama_context)
    if (const llama_trellis_weight * tw = model.trellis_weight(w)) {
        GGML_ASSERT(slots == nullptr && "trellis: coded experts and the MoE copy cache");
        ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
        ggml_tensor * res = ggml_trellis_mul_mat_id(ctx0, w, x, ids, tw->s16, tw->pre, tw->post,
                                                    tw->desc.data(), (int) tw->desc.size());
        if (w_s) {
            const int64_t n_expert = w_s->ne[0];
            const int64_t n_tokens = cur->ne[2];
            ggml_tensor * s = ggml_reshape_3d(ctx0, w_s, 1, n_expert, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, ids);
            res = ggml_mul(ctx0, res, s);
        }
        return res;
    }
    // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        ggml_mul_mat_id(ctx0, w, cur_mm, ids) :
        ggml_mul_mat_id(ctx0, cached ? moe_cache->get_experts(w) : w, cur_mm, slots);

    if (prec_policy) {
        prec_policy->apply(res);
    }

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        const int64_t n_expert = w_s->ne[0];
        const int64_t n_tokens = cur->ne[2];
        ggml_tensor * s = ggml_reshape_3d(ctx0, w_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, ids);
        res = ggml_mul(ctx0, res, s);
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        // Lamplight 0326: a heal adapter adds only to the picks a stand-in plays (lm->heal), nothing elsewhere; the
        // others add only to the picks this part of the layer computes (lm->ids, lm->own), so the card's part and the
        // processor's part of a shared layer never both add it
        const bool heal = llama_moe_lora_is_heal(lora.first);
        if (heal && (lm == nullptr || lm->heal == nullptr)) {
            continue;
        }
        ggml_tensor * lora_ids = lm != nullptr && lm->ids != nullptr && !heal ? lm->ids : ids;
        ggml_tensor * mask     = lm == nullptr ? nullptr : heal ? lm->heal : lm->own;

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, lora_ids),
                lora_ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        if (mask != nullptr) {
            ab_cur = ggml_mul(ctx0, ab_cur, mask); // [n_out, n_expert_used, n_tokens] * [1, n_expert_used, n_tokens]
        }
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur, layer.wq_s);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_situ(
         ggml_tensor * gate,
         ggml_tensor * up) const {
    const float beta = hparams.situ_beta;
    const float lb   = hparams.situ_linear_beta;

    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, gate, 1.0f/beta)), beta);
    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, gate));

    if (lb > 0.0f) {
        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
    }
    return ggml_mul(ctx0, act, up);
}

static ggml_tensor * build_relu_clamp(ggml_context * ctx, ggml_tensor * x, float limit) {
    if (limit > 0) {
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
    }
    return ggml_relu(ctx, x);
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    // NVFP4 support is currently restricted to
    // 1) LORA absence (*_s would be applied after LORA residual, which is incorrect)
    // 2) bias absense (*_s would be applied after bias addition, which is incorrect)
    // TODO: disambiguate LLM-architectural scales (which use *_s) from NVFP4 scale_2 (which also uses *_s currently)
    auto has_lora = [this](ggml_tensor * w) {
        if (!w) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return false;
    };

    auto is_scaled_low_precision = [](ggml_tensor * w) {
        return w && (w->type == GGML_TYPE_NVFP4 || w->type == GGML_TYPE_F8_E4M3);
    };

    GGML_ASSERT(!up_s   || !up_b   || !is_scaled_low_precision(up));
    GGML_ASSERT(!gate_s || !gate_b || !is_scaled_low_precision(gate));
    GGML_ASSERT(!down_s || !down_b || !is_scaled_low_precision(down));
    GGML_ASSERT(!up_s   || !is_scaled_low_precision(up)   || !has_lora(up));
    GGML_ASSERT(!gate_s || !is_scaled_low_precision(gate) || !has_lora(gate));
    GGML_ASSERT(!down_s || !is_scaled_low_precision(down) || !has_lora(down));

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            {
                GGML_ASSERT(gate && type_gate == LLM_FFN_PAR);
                cur = build_situ(cur, tmp);
                cb(cur, "ffn_situ", il);
                type_gate = LLM_FFN_SEQ;
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    build_trace_neurons(cur, il); // Lamplight 0551

    if (down) {
        cur = build_lora_mm(down, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 have numerical issues with F16 accumulators
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
        } else if (arch == LLM_ARCH_RAON1 || arch == LLM_ARCH_RAON1_NANO) {
            // Raon-1 (from Krafton's fork): the FFN down projection of the last layers exceeds the F16 range (65504) with a
            // half-precision accumulator (CUDA cuBLAS on prompts); the result is inf, then NaN logits
            ggml_prec_set_acc(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    // Lamplight dials: the layer's feed-forward block as a whole
    if (ggml_tensor * dial = dials->ffn_for(il)) {
        cur = ggml_mul(ctx0, cur, dial);
        cb(cur, "ffn_out_dialed", il);
    }

    return cur;
}

// Lamplight 0527 (LLAMA_MOE_FOCUS): adds this batch to the layer's counters on the card.
//   want: for the router's own picks (before any expert was left out), how many tokens and their squared weight
//   got:  for the experts that ran, their squared weight and their part of the token's answer, |weight * output|^2 over
//         the sum of the token's picks; of at most small_max tokens, evenly spread, so a big step needs no room for it
// router [1, n_used, n_tokens]: the weights as the router made them; outs [n_embd, n_used, n_tokens]: what the experts gave,
// times weights (outs_weighted) or not
// Lamplight 0548: it must not read a tensor from inside a merged kernel (the router's top-k, the weighted sum of the
// experts), or that kernel is not merged, the rounding differs and the words change: so while nothing is stopped the
// router's scores are not read, only its picks and their weights, which the kernel writes
void llm_graph_context::build_moe_focus_counts(ggml_tensor * scores, ggml_tensor * probs, ggml_tensor * selected, ggml_tensor * router,
        ggml_tensor * weights, ggml_tensor * outs, bool outs_weighted, llama_expert_gating_func_type gating_op, int il, ggml_tensor * own) const {
    const int64_t n_used = selected->ne[0];
    const int64_t n_tok  = selected->ne[1];
    // the weights of a token's picks, summing to 1, squared
    auto share_sqr = [&](ggml_tensor * w, int64_t n) {
        w = ggml_div(ctx0, w, ggml_clamp(ctx0, ggml_sum_rows(ctx0, w), 1e-12f, INFINITY));
        return ggml_reshape_2d(ctx0, ggml_sqr(ctx0, w), 1, n_used*n);
    };
    auto count = [&](ggml_tensor * dst, ggml_tensor * a, ggml_tensor * b, ggml_tensor * ids, const char * name) {
        ggml_tensor * rows = ggml_concat(ctx0, a, b, 0); // [2, n]
        ggml_tensor * sum  = ggml_get_rows_back(ctx0, rows, ids, dst);
        ggml_tensor * out  = ggml_cpy(ctx0, ggml_add(ctx0, sum, dst), dst);
        cb(out, name, il);
        ggml_build_forward_expand(gf, out);
    };

    {
        ggml_tensor * ids = nullptr;
        ggml_tensor * w   = nullptr;
        if (cparams.moe_focus_stop) {
            ids = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, scores, n_used));
            w   = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, probs, ids), n_used, n_tok);
            if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
                w = ggml_soft_max(ctx0, w);
            }
        } else {
            // the picks are the router's own; share_sqr makes the weights sum to 1, so a norm or scale in them changes nothing
            ids = ggml_cont(ctx0, selected);
            w   = ggml_reshape_2d(ctx0, router, n_used, n_tok);
        }
        w = share_sqr(w, n_tok);
        count(moe_focus->want(il), ggml_fill(ctx0, w, 1.0f), w, ggml_reshape_1d(ctx0, ids, n_used*n_tok), "ffn_moe_focus_want");
    }
    {
        const int64_t n    = std::min<int64_t>(n_tok, llama_moe_focus::small_max);
        const int64_t step = n_tok/n;
        // rows [ne0, n_used] of n tokens, step apart
        auto some = [&](ggml_tensor * t) {
            return ggml_cont(ctx0, ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], n, t->nb[1], step*t->nb[2], 0));
        };
        ggml_tensor * ids  = ggml_cont(ctx0, ggml_view_2d(ctx0, selected, n_used, n, step*selected->nb[1], 0));
        ggml_tensor * w    = ggml_reshape_2d(ctx0, some(weights), n_used, n);
        // Lamplight 0573: CUDA can merge the step that makes the plain outputs with the weighting as well: a scale for each
        // expert (the file's own, or the one that undoes build_amax_src1_f16), or a norm (Muse Spark). Then what that step
        // reads is read here, and the energy after it is worked out
        ggml_tensor * scale = nullptr;
        ggml_tensor * norm  = nullptr;
        if (!outs_weighted && outs->op == GGML_OP_MUL && outs->src[1]->ne[0] == 1 && outs->src[1]->ne[1] == n_used && outs->src[1]->ne[2] == n_tok) {
            scale = outs->src[1];
            outs  = outs->src[0];
        }
        if (!outs_weighted && outs->op == GGML_OP_RMS_NORM) {
            norm = outs;
            outs = outs->src[0];
        }
        ggml_tensor * e    = ggml_sum_rows(ctx0, ggml_sqr(ctx0, some(outs))); // [1, n_used, n]
        e = ggml_reshape_2d(ctx0, e, n_used, n);
        if (norm) {
            // a row of m numbers with the sum of squares e has e/(e/m + eps) after the norm
            float eps;
            memcpy(&eps, norm->op_params, sizeof(eps));
            e = ggml_div(ctx0, e, ggml_scale_bias(ctx0, e, 1.0f/outs->ne[0], eps));
        }
        if (scale) {
            e = ggml_mul(ctx0, e, ggml_sqr(ctx0, ggml_reshape_2d(ctx0, some(scale), n_used, n)));
        }
        if (!outs_weighted) {
            e = ggml_mul(ctx0, e, ggml_sqr(ctx0, w));
        }
        // Lamplight 0608: the outputs of a token's picks against each other, read by the host at the next lookup
        if (const llama_moe_standin::layer * s = moe_focus->standin_layer(il); s != nullptr && s->n_used == n_used) {
            ggml_tensor * x = some(outs); // [n_embd, n_used, n]
            ggml_tensor * g = ggml_mul_mat(ctx0, x, x); // a norm or a scale of an expert's whole output cancels out of the match
            ggml_tensor * o = ggml_concat(ctx0, ggml_reshape_2d(ctx0, g, n_used*n_used, n), ggml_concat(ctx0, e, w, 0), 0);
            o = ggml_cpy(ctx0, o, ggml_view_2d(ctx0, s->obs, s->obs->ne[0], n, s->obs->nb[1], 0));
            cb(o, "ffn_moe_standin_obs", il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ids, ggml_view_2d(ctx0, s->obs_ids, n_used, n, s->obs_ids->nb[1], 0)));
            ggml_build_forward_expand(gf, o);
        }
        e = ggml_div(ctx0, e, ggml_clamp(ctx0, ggml_sum_rows(ctx0, e), 1e-20f, INFINITY));
        ggml_tensor * w2 = share_sqr(w, n);
        e = ggml_reshape_2d(ctx0, e, 1, n_used*n);
        if (own != nullptr) {
            // Lamplight 0608: what a stand-in gave says nothing about the expert it played (n = n_tok: a small batch)
            w2 = ggml_mul(ctx0, w2, own);
            e  = ggml_mul(ctx0, e,  own);
        }
        count(moe_focus->got(il), w2, e, ggml_reshape_1d(ctx0, ids, n_used*n), "ffn_moe_focus_got");
    }
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
    const llm_graph_moe_latent * latent) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps,
        latent
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
    const llm_graph_moe_latent * latent) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    // Lamplight: experts per word set live (llama_set_expert_used) take the place of the model's own count
    // for this layer. Never for a layer handed its picks by another.
    const bool expert_used_live = cparams.expert_used != nullptr && selected_experts_in == nullptr &&
        n_expert == hparams.n_expert && il >= 0 && (uint32_t) il < cparams.expert_used_n && cparams.expert_used[il] > 0;
    if (expert_used_live) {
        n_expert_used = cparams.expert_used[il];
    }

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
            // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
            ggml_prec_set_acc(logits, GGML_PREC_F32);
        }
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    // experts that are off get -inf, as if their router rows were removed
    ggml_tensor * expert_mask = n_expert == hparams.n_expert ? emask->tensor_for(il) : nullptr;
    if (expert_mask) {
        logits = ggml_add(ctx0, logits, expert_mask);
        cb(logits, "ffn_moe_logits_masked", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);

        if (expert_mask) {
            selection_probs = ggml_add(ctx0, selection_probs, expert_mask);
        }
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // Lamplight 0527 (LLAMA_MOE_FOCUS): the experts no longer streamed score lower (or not at all) in the picks; the
    // weights below stay the router's own. The router's own picks are still counted
    ggml_tensor * focus_probs = nullptr; // the scores as the router made them
    if (moe_focus != nullptr && moe_focus->has(il) && n_expert == hparams.n_expert && selected_experts_in == nullptr && n_tokens > 0) {
        focus_probs = selection_probs;
        if (cparams.moe_focus_stop) {
            const bool by_logits = gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT || (exp_probs_b != nullptr && hparams.router_bias_on_logits);
            if (ggml_tensor * f = moe_focus->factor(il, by_logits, n_tokens)) {
                if (by_logits) {
                    selection_probs = ggml_add(ctx0, selection_probs, f);
                } else if (exp_probs_b == nullptr) {
                    selection_probs = ggml_mul(ctx0, selection_probs, f);
                } else {
                    selection_probs = ggml_add(ctx0, ggml_mul(ctx0, probs, f), exp_probs_b);
                    if (expert_mask) {
                        selection_probs = ggml_add(ctx0, selection_probs, expert_mask);
                    }
                }
            }
            if (ggml_tensor * off = moe_focus->stop(il, n_tokens)) {
                selection_probs = ggml_add(ctx0, selection_probs, off);
            }
            cb(selection_probs, "ffn_moe_probs_focus", il);
        }
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);
    // Lamplight: the picks as the router made them, for the kept copy below
    ggml_tensor * picks_made = selected_experts;

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }
    ggml_tensor * router_weights = weights; // Lamplight 0548

    // Lamplight dials: each picked expert's share is multiplied by its dial (1 = as built)
    if (ggml_tensor * dial = n_expert == hparams.n_expert && n_tokens > 0 ? dials->expert_for(il) : nullptr) {
        ggml_tensor * per_token = ggml_repeat_4d(ctx0, dial, 1, n_expert, n_tokens, 1); // [1, n_expert, n_tokens]
        ggml_tensor * picked    = ggml_get_rows(ctx0, per_token, selected_experts);     // [1, n_expert_used, n_tokens]
        weights = ggml_mul(ctx0, weights, picked);
        cb(weights, "ffn_moe_weights_dialed", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);
    ggml_tensor * router_end = weights; // Lamplight 0551: the last node of the fused kernel

    // Lamplight 0041 (LLAMA_MOE_LOOKAHEAD): guess the next layer's experts with its own router on this layer's expert
    // input, for the MoE cache to upload them ahead while this layer computes. Only the guess is new: the picks and
    // the experts used are the same, so the words are too
    // Lamplight 0106: also la_depth layers ahead (LLAMA_MOE_LOOKAHEAD_DEPTH), each with the target layer's router, and
    // with HotRod's learned correction (LLAMA_MOE_LOOKAHEAD_LEARN) added to its scores. None of it feeds the picks.
    bool x_done = false; // the learner's copy of cur, once a layer
    // Lamplight 0539: a brain that scores its experts itself (Hy4.1 flash: the router reads the full width, the experts a
    // latent one; Mistral Nano 5, 0605) hands over the router's input in moe_router_inp; without it there is no guess, as before
    ggml_tensor * guess_inp = probs_in == nullptr ? cur : moe_router_inp;
    for (int32_t di = 0; moe_cache != nullptr && il >= 0 && guess_inp != nullptr && selected_experts_in == nullptr; ++di) {
        const int32_t depth = moe_cache->get_guess_depth(di);
        const int32_t il_next = depth > 0 ? moe_cache->guess_target(il, di) : -1; // 0091: in run order
        if (il_next < 0) {
            break;
        }
        ggml_tensor * next_inp = model.layers[il_next].ffn_gate_inp;
        int32_t k = 0;
        if (next_inp != nullptr && next_inp->ne[0] == guess_inp->ne[0] && next_inp->ne[1] == n_expert && guess_inp->ne[1] == n_tokens) {
            if (ggml_tensor * dst = moe_cache->get_guess(ctx0, il, n_tokens, &k, di)) {
                ggml_tensor * scores = ggml_mul_mat(ctx0, next_inp, guess_inp); // [n_expert, n_tokens]
                llama_moe_cache::guess_learn gl;
                if (moe_cache->get_guess_learn(il, di, n_tokens, &gl) && gl.a->ne[0] == guess_inp->ne[0] && gl.b->ne[1] == n_expert) {
                    ggml_tensor * u = ggml_mul_mat(ctx0, gl.a, guess_inp); // [rank, n_tokens]
                    if (gl.plain != nullptr) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, scores, gl.plain));
                    }
                    if (gl.x != nullptr && !x_done) {
                        x_done = true;
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, guess_inp, gl.x));
                    }
                    scores = ggml_add(ctx0, scores, ggml_mul_mat(ctx0, gl.b, u));
                }
                // Lamplight 0539: the target layer picks on its scores plus a bias of its own, so the guess does too
                ggml_tensor * next_b = model.layers[il_next].ffn_exp_probs_b;
                if (probs_in != nullptr && next_b != nullptr && gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
                    // 0605: on the plain scores where the brain adds it there (Mistral Nano 5)
                    scores = ggml_add(ctx0, hparams.router_bias_on_logits ? scores : ggml_sigmoid(ctx0, scores), next_b);
                }
                ggml_tensor * guess = ggml_argsort_top_k(ctx0, scores, k); // [k, n_tokens]
                cb(guess, depth == 1 ? "ffn_moe_guess_next" : "ffn_moe_guess_ahead", il);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, guess, dst));
            }
        }
    }

    // Lamplight 0658: each pick reads the input through its own pair, so the experts get a row for each pick. All pairs are
    // computed: ten picks over eight pairs leave few of them out
    ggml_tensor * latent_onehot = nullptr; // [n_group, n_expert_used*n_tokens]
    ggml_tensor * latent_inp    = nullptr; // [n_latent*n_group, n_tokens]
    if (latent != nullptr) {
        GGML_ASSERT(!weight_before_ffn && post_exp_norm == nullptr);
        const int64_t n_group  = latent->group->ne[0];
        const int64_t n_latent = latent->down->ne[1]/n_group;
        GGML_ASSERT(latent->group->ne[1] == n_expert && n_latent*n_group == latent->down->ne[1] && latent->down->ne[1] == latent->up->ne[0]);

        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        latent_onehot = ggml_get_rows(ctx0, latent->group, ggml_reshape_1d(ctx0, ids, n_expert_used*n_tokens));
        ggml_tensor * pick = ggml_reshape_2d(ctx0, ggml_argmax(ctx0, latent_onehot), n_expert_used, n_tokens);
        cb(pick, "ffn_moe_latent_pick", il);

        cur = build_lora_mm(latent->down, cur); // [n_latent*n_group, n_tokens]
        cb(cur, "ffn_moe_latent_down", il);
        latent_inp = cur;
        cur = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cur, n_latent, n_group, n_tokens), pick); // [n_latent, n_expert_used, n_tokens]
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache, and part of the misses computed from the host experts
    // the CPU part does not support weights before the FFN or rotated experts
    // Lamplight 0326: LoRAs are fine, each part adds them only to its own picks (LLAMA_MOE_CACHE_LORA_SHARE=0: no CPU part with a LoRA, as before)
    const std::array<ggml_tensor *, 4> exps = { up_exps, gate_exps, down_exps, gate_up_exps };
    const bool can_cpu_share = !weight_before_ffn && (loras->empty() || llama_moe_lora_share_on()) &&
        std::none_of(exps.begin(), exps.end(), [&](ggml_tensor * w) { return w != nullptr && hdmd != nullptr && hdmd->rot.count(w) > 0; });

    // Lamplight 0042 (LLAMA_MOE_DOORBELL): while writing with a full cache and misses on the processor, no slot lookup
    // through the copy callback (which stops the card) and no CPU split: one ring and one join on the card, the misses
    // in the cache's own thread (see llama_moe_cache::doorbell_*). Every weight the processor's part reads must be on the host.
    bool doorbell = false;
    // (not with a LoRA: the processor's part runs in the cache's own graph, which has no adapters)
    // (nor with latent experts, 0658: its rings carry one full-width input for all picks)
    if (moe_cache != nullptr && can_cpu_share && loras->empty() && il >= 0 && probs_in == nullptr && latent == nullptr && moe_cache->get_cpu_map(il, n_tokens) != nullptr &&
            moe_cache->doorbell_on(il, n_tokens, n_expert_used, n_embd)) {
        doorbell = true;
        for (ggml_tensor * w : { up_exps, gate_exps, down_exps, gate_up_exps, up_exps_b, gate_exps_b, gate_up_exps_b, up_exps_s, gate_exps_s, down_exps_s }) {
            if (w != nullptr && (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer))) {
                doorbell = false;
            }
        }
        for (ggml_tensor * w : { up_exps, gate_exps, down_exps, gate_up_exps }) {
            ggml_tensor * experts = w != nullptr ? moe_cache->get_experts(w) : nullptr;
            if (w != nullptr && experts == nullptr) {
                doorbell = false;
            }
            if (doorbell && experts != nullptr) {
                ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
                if (!ggml_backend_supports_op(moe_cache->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
                    doorbell = false;
                }
            }
        }
    }
    // Lamplight 0043 (LLAMA_MOE_STANDIN): for a one-word batch the MoE cache reads the router scores with the picks,
    // so it can let an expert on the card play a missed one; the weights then take its factors (below). Off: no change.
    // A word written through the doorbell (0042) has no copy callback, so no stand-ins there
    ggml_tensor * standin_scale = nullptr;
    if (moe_cache != nullptr && !doorbell && il >= 0 && n_tokens == 1 && probs_in == nullptr && selected_experts_in == nullptr && !weight_before_ffn &&
            (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX || gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) &&
            n_expert == hparams.n_expert && hparams.n_expert_groups <= 1 && arch != LLM_ARCH_GROVEMOE &&
            logits->ne[0] == n_expert && logits->ne[1] == 1 && logits->type == GGML_TYPE_F32) {
        if (ggml_tensor * dst = moe_cache->get_standin_scores(il, n_tokens, gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)) {
            ggml_tensor * scores = ggml_cpy(ctx0, logits, dst);
            cb(scores, "ffn_moe_standin_scores", il);
            ggml_build_forward_expand(gf, scores);
            standin_scale = moe_cache->get_standin_scale(il);
        }
    }

    // Lamplight 0608 (LLAMA_MOE_STANDIN=score): the cache's lookup reads the weights of the picks to decide which misses are
    // worth their wait
    llama_moe_standin::layer * scored = nullptr;
    if (cparams.moe_standin && moe_focus != nullptr && moe_cache != nullptr && !doorbell && il >= 0 && selected_experts_in == nullptr && !weight_before_ffn &&
            n_expert == hparams.n_expert && n_tokens > 0 && n_tokens <= llama_moe_standin::max_tokens && (loras->empty() || !can_cpu_share)) {
        scored = moe_focus->standin_layer(il);
        if (scored != nullptr && scored->n_used != n_expert_used) {
            scored = nullptr;
        }
    }
    if (scored != nullptr) {
        ggml_tensor * w = ggml_cpy(ctx0, ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens),
            ggml_view_2d(ctx0, scored->w, n_expert_used, n_tokens, scored->w->nb[1], 0));
        cb(w, "ffn_moe_standin_w", il);
        ggml_build_forward_expand(gf, w);
    }

    const llm_graph_moe_cache_slots cache = doorbell ? llm_graph_moe_cache_slots{ nullptr, nullptr } :
        build_moe_cache_slots(selected_experts, up_exps, gate_exps, down_exps, gate_up_exps, can_cpu_share, il);

    // Lamplight 0043: each pick's weight times the factor the cache set for its slot (1 unless a stand-in played in
    // this word). Read through the slots, so it comes after the lookup that sets the factors
    if (standin_scale != nullptr && cache.slots != nullptr) {
        ggml_tensor * f = ggml_get_rows(ctx0, standin_scale, ggml_reshape_1d(ctx0, cache.slots, ggml_nelements(cache.slots))); // [1, n_expert_used]
        f = ggml_reshape_3d(ctx0, f, 1, weights->ne[1], weights->ne[2]);
        cb(f, "ffn_moe_standin_factor", il);
        weights = ggml_mul(ctx0, weights, f);
        cb(weights, "ffn_moe_weights_standin", il);
    }

    // Lamplight 0608: by expert, not by slot: a stand-in's slot can be read by its own pick too. After the lookup, which sends them
    ggml_tensor * standin_own = nullptr;
    if (scored != nullptr && cache.slots != nullptr) {
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ggml_tensor * f = ggml_get_rows(ctx0, scored->f, ggml_reshape_1d(ctx0, ids, n_expert_used*n_tokens)); // [2, n_expert_used*n_tokens]
        cb(f, "ffn_moe_standin_factor", il);
        standin_own = ggml_cont(ctx0, ggml_view_2d(ctx0, f, 1, n_expert_used*n_tokens, f->nb[1], f->nb[0]));
        f = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, f, 1, n_expert_used*n_tokens, f->nb[1], 0)), 1, n_expert_used, n_tokens);
        weights = ggml_mul(ctx0, weights, f);
        cb(weights, "ffn_moe_weights_standin", il);
        ggml_build_forward_expand(gf, weights);
    }

    // Lamplight 0326: which picks each part's LoRAs touch. The card's part next to a processor share reads the processor's
    // picks from zero slots: its LoRAs leave them out (own); the processor's part gives its LoRAs its own picks (cpu_ids).
    // A heal adapter adds only where a stand-in played this word (heal), which only the card's part has
    llm_graph_lora_moe lora_card;
    llm_graph_lora_moe lora_cpu;
    if (!loras->empty() && cache.slots != nullptr) {
        ggml_tensor * slots_1d = ggml_reshape_1d(ctx0, cache.slots, ggml_nelements(cache.slots));
        if (cache.cpu_ids != nullptr) {
            ggml_tensor * own = moe_cache->get_own_mask(il);
            GGML_ASSERT(own != nullptr && "Lamplight 0326: a CPU part without the cache's own-slot mask");
            lora_card.own = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, own, slots_1d), 1, cache.slots->ne[0], cache.slots->ne[1]);
            cb(lora_card.own, "ffn_moe_lora_own", il);
            lora_cpu.ids = cache.cpu_ids;
        }
        if (standin_scale != nullptr) {
            if (ggml_tensor * heal = moe_cache->get_standin_heal(il)) {
                lora_card.heal = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, heal, slots_1d), 1, cache.slots->ne[0], cache.slots->ne[1]);
                cb(lora_card.heal, "ffn_moe_lora_heal", il);
            }
        }
    }

    // Lamplight: copy the picks into this layer's kept tensor. The copy comes after the router's last node, so the
    // fused top-k kernel and CUDA graphs stay on, nothing in the graph is marked as an output, and no eval callback
    // is needed: the context reads the kept tensors after each micro-batch
    // Lamplight 0551: the backends don't see the copy when they order the graph. A layer read through the MoE cache is copied
    // the same way (the cache used to hand over what it read for its lookup, which it doesn't read when it is planned inside
    // the graph or shares the misses with the processor: then there was no trace)
    const bool keep_mass = cparams.keep_trace == LLAMA_KEEP_TRACE_MASS && !weight_before_ffn && n_tokens > 0;
    if (cparams.keep_trace == LLAMA_KEEP_TRACE_EXPERTS || cparams.keep_trace == LLAMA_KEEP_TRACE_MASS) {
        build_trace_picks(picks_made, router_end, il);
    }
    if (cparams.input_sums != nullptr) {
        res->picks_end[selected_experts] = router_end; // Lamplight 0625
    }

    if (latent == nullptr) {
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    }
    cb(cur, latent == nullptr ? "ffn_moe_in" : "ffn_moe_latent_in", il); // Lamplight 0327: what every picked expert reads (llama-act-dump --act-tensors in)

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, const llm_graph_lora_moe * lm = nullptr) {
        ggml_tensor * up = nullptr;

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, up_exps_s, mm_ids, cached, lm); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (up_exps_s) {
                cb(gate_up, "ffn_moe_gate_up_scaled", il);
            }

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, up_exps_s, mm_ids, cached, lm); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_s) {
                cb(up, "ffn_moe_up_scaled", il);
            }

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, gate_exps_s, mm_ids, cached, lm); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_s) {
                cb(cur, "ffn_moe_gate_scaled", il);
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                    GGML_ASSERT(has_gate);
                    const float beta = hparams.situ_beta;
                    const float lb   = hparams.situ_linear_beta;

                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                    if (lb > 0.0f) {
                        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                    }
                    cur = ggml_mul(ctx0, act, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // TODO: this graph-level rescaling should only be applied when the corresponding backend does not support
        //       ggml_prec_set_src(experts, GGML_PREC_BF16, 1);
        //       the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        //       ref: https://github.com/ggml-org/llama.cpp/pull/30656#issuecomment-6269597922
        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (arch == LLM_ARCH_MISTRAL4 || arch == LLM_ARCH_MELLUM || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_LAGUNA) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, down_exps_s, mm_ids, cached, lm); // [n_embd, n_expert_used, n_tokens]
        //ggml_prec_set_src(experts, GGML_PREC_BF16, 1); // (see TODO above)
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = nullptr;
    if (doorbell) {
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ggml_backend_t where = moe_cache->doorbell_backend(il, backend_cpu);
        // the ring: slots from the mirror on the card's side, and the picks and the input handed to the processor
        ggml_tensor * slots = moe_cache->doorbell_ring(ctx0, il, ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur), ids);
        ggml_backend_sched_set_tensor_backend(sched, slots, where);
        cb(slots, "ffn_moe_doorbell_ring", il);
        experts = build_experts(cur, selected_experts, slots, true);
        // the processor's part: the same steps as the old CPU part, made once per layer and size in the cache's own graph
        {
            const char * e = getenv("LLAMA_MOE_CACHE_CPU_ROUND");
            const bool round = e == nullptr || strcmp(e, "0") != 0;
            ggml_context *& ctx_ref = const_cast<ggml_context *&>(ctx0);
            moe_cache->doorbell_side(il, n_tokens, n_expert_used, [&](ggml_context * ctx, ggml_tensor * c, ggml_tensor * i, ggml_tensor * ci) {
                ggml_context * saved = ctx_ref;
                ctx_ref = ctx;
                ggml_tensor * res = build_experts(c, i, ci, false);
                ctx_ref = saved;
                return res;
            }, round);
        }
        // the join: once a layer, the card's experts and the processor's misses
        experts = moe_cache->doorbell_join(ctx0, il, experts, slots);
        ggml_backend_sched_set_tensor_backend(sched, experts, where);
        cb(experts, "ffn_moe_down_merged", il);
    } else {
        experts = build_experts(cur, selected_experts, cache.slots, true, &lora_card);
    }
    if (cache.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(gf, experts);
        ggml_tensor * cpu_experts = build_experts(cur, selected_experts, cache.cpu_ids, false, &lora_cpu);
        // Lamplight 0032: the CPU part's expert products stay on the processor, so a card that offloads big batches
        // from host weights doesn't copy the experts over for them (for small batches it never would)
        // every expert product of the CPU part (gate, up and down), not just the last one: the walk goes on past each
        // pinned product, or gate and up would be offloaded to the card with ids of -1 for experts not on the processor
        {
            std::vector<ggml_tensor *> todo = { cpu_experts };
            int n_pinned = 0;
            static const bool card_round = [] {
                const char * e = getenv("LLAMA_MOE_CACHE_CPU_ROUND");
                const bool on = e == nullptr || strcmp(e, "0") != 0;
                LLAMA_LOG_INFO("%s: the expert cache's processor part rounds like the card (blocks of 32): %s\n", __func__, on ? "on" : "off (LLAMA_MOE_CACHE_CPU_ROUND=0)");
                return on;
            }();
            for (size_t i = 0; i < todo.size() && i < 256; ++i) {
                ggml_tensor * t = todo[i];
                if (t == nullptr || t == cur || t == selected_experts) {
                    continue;
                }
                if (std::find(todo.begin(), todo.begin() + i, t) != todo.begin() + i) {
                    continue;
                }
                if (t->op == GGML_OP_MUL_MAT_ID) {
                    ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu);
                    n_pinned++;
                    // Lamplight 0040: the processor rounds the product's input in blocks of 32 like the card, so the
                    // misses come out as the card would have made them (LLAMA_MOE_CACHE_CPU_ROUND=0: the k-quants' own 256)
                    if (card_round) {
                        const int32_t one = 1;
                        memcpy(t->op_params, &one, sizeof(one));
                        // repacked experts run in the repack code, which keeps the k-quants' own rounding
                        static bool told = false;
                        if (!told && t->src[0] != nullptr && t->src[0]->buffer != nullptr &&
                            strstr(ggml_backend_buft_name(ggml_backend_buffer_get_type(t->src[0]->buffer)), "REPACK") != nullptr) {
                            told = true;
                            LLAMA_LOG_WARN("%s: !!! rounding like the card NOT USED for repacked experts (they keep blocks of 256)\n", __func__);
                        }
                    }
                }
                for (ggml_tensor * src : t->src) {
                    if (src != nullptr && src->op != GGML_OP_NONE) {
                        todo.push_back(src);
                    }
                }
            }
            if (getenv("LLAMA_MOE_CACHE_LOG_EVERY") != nullptr) {
                LLAMA_LOG_INFO("%s: layer %d: %d expert products of the CPU part pinned to the processor\n", __func__, il, n_pinned);
            }
        }
        experts = ggml_add(ctx0, experts, cpu_experts);
        cb(experts, "ffn_moe_down_merged", il);
    }

    if (down_exps_s) {
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    // ergo: each expert has its own norm weight [n_embd, n_expert], applied after the norm
    if (post_exp_norm && arch != LLM_ARCH_ERGO) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    } else if (post_exp_norm) {
        GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
        ggml_tensor * norm_w = ggml_get_rows(ctx0, post_exp_norm, ids); // [n_embd, n_expert_used * n_tokens]
        norm_w = ggml_reshape_3d(ctx0, norm_w, experts->ne[0], n_expert_used, n_tokens);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        experts = ggml_mul(ctx0, experts, norm_w);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    ggml_tensor * experts_raw = experts; // Lamplight 0548, 0551
    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    if (keep_mass) {
        build_trace_mass(experts_raw, experts, weights, il); // Lamplight 0551
    }

    ggml_tensor * moe_out = nullptr;

    assert(n_expert_used > 0);

    if (latent != nullptr) {
        // Lamplight 0658: the weighted outputs summed by pair, then every pair's way back up
        const int64_t n_latent = experts->ne[0];
        const int64_t n_group  = latent_onehot->ne[0];
        ggml_tensor * sums = latent_inp; // no token: nothing to sum, only its shape counts (a step whose words are not asked for)
        if (n_tokens > 0) {
            ggml_tensor * outs = ggml_cont(ctx0, ggml_transpose(ctx0, experts)); // [n_expert_used, n_latent, n_tokens]
            ggml_tensor * own  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, latent_onehot, n_group, n_expert_used, n_tokens)));
            sums = ggml_mul_mat(ctx0, outs, own); // [n_latent, n_group, n_tokens]
            ggml_prec_set_acc(sums, GGML_PREC_F32);
            cb(sums, "ffn_moe_latent_sum", il);
        }
        moe_out = build_lora_mm(latent->up, ggml_reshape_2d(ctx0, sums, n_latent*n_group, n_tokens));
    } else {
        ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

        // order the views before the adds
        // Use per-layer n_expert_used to bound the graph even during warmup (avoids
        // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
        // value is correct). ref: https://github.com/ggml-org/llama.cpp/pull/14753
        const uint32_t n_expert_used_il = expert_used_live ? (uint32_t) n_expert_used : hparams.n_expert_used(il);
        for (uint32_t i = 0; i < n_expert_used_il; ++i) {
            cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

            ggml_build_forward_expand(gf, cur_experts[i]);
        }

        // aggregate experts
        moe_out = cur_experts[0];

        for (uint32_t i = 1; i < n_expert_used_il; ++i) {
            moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

            ggml_build_forward_expand(gf, moe_out);
        }

        if (n_expert_used_il == 1) {
            // avoid returning a non-contiguous tensor
            moe_out = ggml_cont(ctx0, moe_out);
        }
    }

    cb(moe_out, "ffn_moe_out", il);

    // Lamplight 0527, 0548: counted after the sum, so that none of its nodes stand between the ones a card merges. CUDA
    // merges the weighting with the sum over the experts, so there the unweighted outputs are read; Vulkan merges the
    // down projection with the weighting, so there the weighted ones
    if (focus_probs != nullptr && cparams.moe_focus_measure && !weight_before_ffn) {
        ggml_build_forward_expand(gf, moe_out);
        const bool weighted = moe_focus->on_vulkan(il);
        build_moe_focus_counts(focus_probs, probs, selected_experts, router_weights, weights, weighted ? experts : experts_raw, weighted, gating_op, il, standin_own);
    }

    if (ggml_tensor * dial = dials->ffn_for(il)) {
        moe_out = ggml_mul(ctx0, moe_out, dial);
        cb(moe_out, "ffn_moe_out_dialed", il);
    }

    return moe_out;
}

// Lamplight 0025: the made mask and the ops that make it go on the card that runs the attention layers, so the
// scheduler copies only the small inputs over
void llm_graph_context::place_kq_mask(const llm_attn_mask & m) const {
    if (cparams.kq_mask_backend == nullptr || m.kv_pos == nullptr) {
        return;
    }
    for (ggml_tensor * t : m.made) {
        ggml_backend_sched_set_tensor_backend(sched, t, cparams.kq_mask_backend);
    }
}

// Lamplight 0366: before each graph, the side that looks up the MoE cache in it (the card or the host) gets the cache's state
class llm_graph_input_moe_cache : public llm_graph_input_i {
public:
    llm_graph_input_moe_cache(llama_moe_cache * mc, bool in_graph, bool scratch) : mc(mc), in_graph(in_graph), scratch(scratch), scratch_gen(mc->scratch_gen()) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        mc->scratch_run(scratch); // Lamplight 0511
        mc->in_graph_sync(in_graph);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return mc->in_graph_wanted(params.ubatch.n_tokens, params.cparams.cb_eval != nullptr) == in_graph && mc->scratch_gen() == scratch_gen;
    }

    llama_moe_cache * mc;
    bool in_graph;
    bool scratch;         // Lamplight 0511: the graph reads the slots in the working memory
    uint64_t scratch_gen;
};

llm_graph_moe_cache_slots llm_graph_context::build_moe_cache_slots(
         ggml_tensor * selected_experts,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * gate_up_exps,
                bool   cpu_part,
                 int   il) const {
    if (moe_cache == nullptr) {
        return { nullptr, nullptr };
    }

    // Lamplight 0366: one input per graph syncs the cache's state for the side that looks up in it
    const bool in_graph = moe_cache->in_graph_wanted(ubatch.n_tokens, cparams.cb_eval != nullptr);
    if (!moe_in_graph_input) {
        moe_in_graph_input = true;
        const bool scratch = moe_cache->scratch_build(ubatch.n_tokens); // Lamplight 0511
        res->add_input(std::make_unique<llm_graph_input_moe_cache>(const_cast<llama_moe_cache *>(moe_cache), in_graph, scratch));
        std::vector<ggml_tensor *> none;
        moe_cache->in_graph_lookup(ctx0, true, -1, nullptr, none); // a new graph: no plan before this one
    }

    ggml_tensor * cpu_map  = cpu_part ? moe_cache->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = moe_cache->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return { nullptr, nullptr };
    }
    for (ggml_tensor * w : { up_exps, gate_exps, down_exps, gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = moe_cache->get_experts(w);
        if (experts == nullptr) {
            return { nullptr, nullptr };
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(moe_cache->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return { nullptr, nullptr };
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    // Lamplight 0366: the card plans the slots and copies the misses itself, no split and no stop for the host
    if (in_graph && cpu_map == nullptr) {
        std::vector<ggml_tensor *> nodes;
        if (ggml_tensor * slots = moe_cache->in_graph_lookup(ctx0, false, il, ids, nodes)) {
            for (ggml_tensor * n : nodes) {
                ggml_backend_sched_set_tensor_backend(sched, n, moe_cache->backend(il));
            }
            cb(nodes.front(), "ffn_moe_plan", il);
            ggml_build_forward_expand(gf, nodes.back());
            return { slots, nullptr };
        }
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(moe_cache->backend(il), slots)) {
        return { nullptr, nullptr };
    }
    ggml_backend_sched_set_tensor_backend(sched, slots, moe_cache->backend(il));
    cb(slots, "ffn_moe_slots", il);

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        // trellis fork: a trellis-coded embedding decodes its rows (in host memory, on the CPU); one in frequency bands
        // (tok_embd NULL) decodes each id's row from its band, one op per band writing in place
        const llama_trellis_weight * tw = tok_embd ? model.trellis_weight(tok_embd) : nullptr;
        auto get_rows = [&](ggml_tensor * ids) {
            if (tok_embd == nullptr) {
                GGML_ASSERT(!model.trellis.embed_bands.empty() && model.trellis.embed_gather != nullptr);
                ggml_tensor * rows = nullptr;
                int64_t row0 = 0;
                for (ggml_tensor * w : model.trellis.embed_bands) {
                    const llama_trellis_weight * bw = model.trellis_weight(w);
                    rows = ggml_trellis_get_rows_band(ctx0, rows, w, ids, model.trellis.embed_gather, row0, bw->s16,
                                                      bw->pre, bw->post, bw->desc.data(), (int) bw->desc.size());
                    row0 += w->ne[1];
                }
                return rows;
            }
            return tw ? ggml_trellis_get_rows(ctx0, tok_embd, ids, tw->s16, tw->pre, tw->post, tw->desc.data(),
                                              (int) tw->desc.size())
                      : ggml_get_rows(ctx0, tok_embd, ids);
        };
        embd0 = get_rows(inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = get_rows(inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), embd_mixed, inp->mixed_slots);

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor ** lse,
        llm_fused_op   rows_op) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);
    GGML_ASSERT(use_flash_attn || lse == nullptr);
    GGML_ASSERT((use_flash_attn || kq_mask == nullptr || kq_mask->type != GGML_TYPE_I32) && "Lamplight 0026: a position mask needs flash attention");
    if (use_flash_attn) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (lse != nullptr) {
            // Lamplight 0045: the same attention, and each row's log-sum-exp in one more slice
            GGML_ASSERT(kv_rows == nullptr && v_mla == nullptr);
            cur = ggml_flash_attn_ext_with_lse(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                               hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? rows_op : LLM_FUSED_OP_FLASH_ATTN, cur, il});
        if (fa_backend != nullptr) {
            ggml_backend_sched_set_tensor_backend(sched, cur, fa_backend); // Lamplight 0036
        }

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (lse != nullptr) {
            *lse = ggml_flash_attn_ext_get_lse(ctx0, cur);
            cur  = ggml_flash_attn_ext_get_out(ctx0, cur);
        }

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    // Lamplight dials: a head's part of the attention output, and the layer's attention as a whole
    if (ggml_tensor * dial = dials->head_for(il)) {
        const int64_t n_head_il = dial->ne[1];
        if (ggml_n_dims(cur) <= 2 && cur->ne[0] % n_head_il == 0) {
            const int64_t n_out = cur->ne[0], n_tok = cur->ne[1];
            cur = ggml_reshape_3d(ctx0, cur, n_out/n_head_il, n_head_il, n_tok);
            cur = ggml_mul(ctx0, cur, dial);
            cur = ggml_reshape_2d(ctx0, cur, n_out, n_tok);
        }
    }
    if (ggml_tensor * dial = dials->attn_for(il)) {
        cur = ggml_mul(ctx0, cur, dial);
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask_n_kv(kq_mask) - k->ne[2]; // Lamplight 0026: a position mask keeps n_kv in its op params

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);

        // Lamplight 0036: a split cache also writes the card's copy, and reads it one of three ways
        inp->split_mode = kv_split_mode(mctx_cur, ubatch.n_tokens, cparams.training);
        if (inp->split_mode > 0) {
            inp->self_kv_idxs_hot = mctx_cur->build_input_idxs_hot(ctx0, ubatch);
        }
        if (inp->split_mode == 4) { // Lamplight 0252
            inp->strata_prio = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, mctx_cur->get_n_kv(), ubatch.n_tokens);
            ggml_set_input(inp->strata_prio);
            ggml_set_name(inp->strata_prio, "attn_inp_strata_prio");
        }

        // Lamplight 0039: Progressive Memory's inputs
        inp->tiers_mode = kv_tiers_mode(mctx_cur, ubatch.n_tokens, cparams.training);
        if (inp->tiers_mode > 0) {
            const auto * kv = mctx_cur->get_kv();
            for (uint32_t t = 0; t < kv->n_tiers(); ++t) {
                ggml_tensor * ix = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, ubatch.n_tokens);
                ggml_set_input(ix);
                ggml_format_name(ix, "attn_inp_tier%u_idxs", t);
                inp->tier_idxs.push_back(ix);
                if (inp->tiers_mode == 1 && t == 0 && inp->self_attn_mask.raw && inp->self_attn_mask.raw->type == GGML_TYPE_F16 &&
                    inp->self_attn_mask.rows == nullptr && inp->self_attn_mask.raw->ne[1] == 1 && inp->self_attn_mask.raw->ne[3] == 1) {
                    inp->tier_main_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, inp->self_attn_mask.raw->ne[0], 1);
                    ggml_set_input(inp->tier_main_mask);
                    ggml_set_name(inp->tier_main_mask, "attn_inp_tier_main_mask");
                }
                if (inp->tiers_mode == 1) {
                    ggml_tensor * m = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, kv->tier_ring(t), 1);
                    ggml_set_input(m);
                    ggml_format_name(m, "attn_inp_tier%u_mask", t);
                    inp->tier_mask.push_back(m);
                }
                // Lamplight 0543: one word reads them too on QSA (qwen4exp), which gathers its picked cells by them;
                // plain attention leaves them unallocated then
                if (inp->tiers_mode == 1 || inp->tiers_mode == 2) {
                    const uint32_t w = std::min(kv->tier_window(t), mctx_cur->get_n_kv());
                    ggml_tensor * sl = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, w);
                    ggml_tensor * ce = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, w);
                    ggml_set_input(sl);
                    ggml_set_input(ce);
                    ggml_format_name(sl, "attn_inp_tier%u_slots", t);
                    ggml_format_name(ce, "attn_inp_tier%u_cells", t);
                    inp->tier_slots.push_back(sl);
                    inp->tier_cells.push_back(ce);
                }
            }
            if (inp->tiers_mode == 2 && kv->body_on()) {
                inp->body_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, mctx_cur->get_n_kv()); // Lamplight 0123
                ggml_set_input(inp->body_pos);
                ggml_set_name(inp->body_pos, "attn_inp_body_pos");
            }
        }
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

// Lamplight 0036: the backend whose device holds a tensor
static ggml_backend_t kv_split_backend_of(ggml_backend_sched_t sched, const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == dev) {
            return b;
        }
    }
    return nullptr;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);
    place_kq_mask(inp->self_attn_mask); // Lamplight 0025

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

// Lamplight 0252: can the card run StrataFlux's ops on this copy type? Asked once per cache with stand-in nodes in a
// scratch context, so nothing is added to the graph; a card that can't reads the RAM copy instead (as a prompt does)
bool llm_graph_context::strata_card_ok(llm_graph_input_attn_kv * inp, ggml_tensor * q, ggml_backend_t be_card, int il) const {
    const llama_kv_cache * kv = inp->mctx->get_kv();
    if (kv->strata_card_ok != 0) {
        return kv->strata_card_ok > 0;
    }
    ggml_init_params ip = { 32*ggml_tensor_overhead(), nullptr, true };
    ggml_context * cx = ggml_init(ip);
    if (cx == nullptr) {
        return false;
    }
    const int64_t n = 4096, Hk = hparams.n_head_kv(il), H = q->ne[1], D = q->ne[0], Dv = hparams.n_embd_head_v(il);
    const ggml_type t = kv->get_strata().type;
    ggml_tensor * kc   = ggml_new_tensor_3d(cx, t, D,  n, Hk);
    ggml_tensor * vc   = ggml_new_tensor_3d(cx, t, Dv, n, Hk);
    ggml_tensor * qp   = ggml_new_tensor_3d(cx, GGML_TYPE_F32, D, 1, H);
    ggml_tensor * mask = ggml_new_tensor_2d(cx, GGML_TYPE_F16, n, 1);
    ggml_tensor * idx  = ggml_new_tensor_2d(cx, GGML_TYPE_I32, 256, Hk);
    ggml_tensor * sel  = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n, Hk);
    ggml_tensor * mm   = ggml_mul_mat(cx, kc, qp);
    ggml_prec_set_acc(mm, GGML_PREC_F32);
    ggml_tensor * fa   = ggml_flash_attn_ext(cx, qp, kc, vc, mask, 1.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(fa, GGML_PREC_F32);
    ggml_tensor * src  = ggml_permute(cx, ggml_new_tensor_3d(cx, GGML_TYPE_F32, D, Hk, 1), 0, 2, 1, 3);
    const char * what = nullptr;
    if (!ggml_backend_supports_op(be_card, mm)) {
        what = "a vector product on it";
    } else if (!ggml_backend_supports_op(be_card, fa)) {
        what = "flash attention over it";
    } else if (!ggml_backend_supports_op(be_card, ggml_get_rows(cx, kc, idx))) {
        what = "reading picked rows of it";
    } else if (!ggml_backend_supports_op(be_card, ggml_top_k(cx, sel, 256))) {
        what = "picking the top cells";
    } else if (!ggml_backend_supports_op(be_card, ggml_set_rows(cx, kc, src, ggml_new_tensor_1d(cx, GGML_TYPE_I64, 1)))) {
        what = "writing it";
    }
    ggml_free(cx);
    kv->strata_card_ok = what == nullptr ? 1 : -1;
    if (what != nullptr) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_KV_STRATA NOT USED on %s: it can't run %s at %s; writing past the split reads the RAM copy "
            "on the card instead\n", __func__, ggml_backend_name(be_card), what, ggml_type_name(t));
    }
    return what == nullptr;
}

// Lamplight 0252 (LLAMA_KV_STRATA): StrataFlux attention past the split, after FLYX's attention_strata.cu (enwove/flyx,
// Apache-2.0; StrataFlux: Hyun et al., 2026). Built from ggml ops every back end has, so the processor, CUDA and
// Vulkan all run it. Each row on its own, so a row's result depends on its own query and the cache only, never on how
// many rows the batch has (a guess-ahead round reads the same words as one row at a time). For each row:
//  1. the card scores every cold cell (from the split on) against the low-bit copy, and takes each head's log-sum-exp;
//  2. each KV head picks its most attended cells (its query heads' copy weights summed; the newest words always);
//  3. the processor reads just those cells' exact K and V from RAM, the card the same cells from the copy;
//  4. the copy's attention is corrected with them (StrataFlux's equation 8): their copy share out, their exact share in;
//  5. merged with the exact attention over the card's own cells [0, split), each part weighted by its share.
ggml_tensor * llm_graph_context::build_attn_strata(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * q,
        ggml_tensor * kq_mask,
     ggml_backend_t be_card,
              float kq_scale,
                int il) const {
    const auto * mctx_cur = inp->mctx;
    const llama_kv_cache * kv = mctx_cur->get_kv();
    const auto & cfg = kv->get_strata();

    const int64_t n_kv   = mctx_cur->get_n_kv();
    const int64_t n_hot  = mctx_cur->get_split_hot();
    const int64_t n_cold = n_kv - n_hot;
    const int64_t D  = q->ne[0];
    const int64_t H  = q->ne[1];
    const int64_t T  = q->ne[2];
    const int64_t Hk = hparams.n_head_kv(il);
    const int64_t G  = H / Hk;
    const int64_t Dv = hparams.n_embd_head_v(il);
    const int64_t n_sel = std::min<int64_t>(n_cold, std::clamp<int64_t>(n_cold / cfg.denom, cfg.kmin, cfg.kmax));
    GGML_ASSERT(n_cold > 0 && H % Hk == 0);

    auto card = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, be_card);     return t; };
    auto proc = [&](ggml_tensor * t) { ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu); return t; };

    ggml_tensor * k_hot = mctx_cur->get_k_hot(ctx0, il, n_hot);
    ggml_tensor * v_hot = mctx_cur->get_v_hot(ctx0, il, n_hot);
    ggml_tensor * kc3 = kv->get_kv_heads(ctx0, il, n_hot, n_cold, false, true);  // [D,  n_cold, Hk] the copy
    ggml_tensor * vc3 = kv->get_kv_heads(ctx0, il, n_hot, n_cold, true,  true);
    ggml_tensor * ke3 = kv->get_kv_heads(ctx0, il, n_hot, n_cold, false, false); // [D,  n_cold, Hk] the cache in RAM
    ggml_tensor * ve3 = kv->get_kv_heads(ctx0, il, n_hot, n_cold, true,  false);

    // a part's log-sum-exp per head from its own scores, on the card: [1, H]
    // (kp: [D, Hk, n, 1] as the cache lays it out, or [D, n, Hk] head-major already, as the copy is)
    auto scores_lse = [&](ggml_tensor * kp, bool head_major, ggml_tensor * qt, ggml_tensor * mp, int64_t n, ggml_tensor ** x_out) {
        ggml_tensor * qp = ggml_permute(ctx0, qt, 0, 2, 1, 3);                  // [D, 1, H]
        ggml_tensor * kt = head_major ? kp : ggml_permute(ctx0, kp, 0, 2, 1, 3); // [D, n, Hk]
        ggml_tensor * x  = ggml_mul_mat(ctx0, kt, qp);                          // [n, 1, H]
        if (!head_major && ggml_is_quantized(kp->type) && !ggml_backend_supports_op(be_card, x)) {
            // a card that can't take a quantized cache with its heads apart (Vulkan) scores an f32 copy of the part
            kt = ggml_permute(ctx0, card(ggml_cast(ctx0, kp, GGML_TYPE_F32)), 0, 2, 1, 3);
            x  = ggml_mul_mat(ctx0, kt, qp);
        }
        x = card(x);
        ggml_prec_set_acc(x, GGML_PREC_F32);
        x = card(ggml_scale(ctx0, x, kq_scale));
        x = card(ggml_add(ctx0, x, card(ggml_cast(ctx0, mp, GGML_TYPE_F32))));
        x = ggml_reshape_2d(ctx0, x, n, H);
        ggml_tensor * c = card(ggml_clamp(ctx0, card(ggml_pool_1d(ctx0, x, GGML_OP_POOL_MAX, n, n, 0)), -1e30f, 1e30f));
        ggml_tensor * e = card(ggml_exp(ctx0, card(ggml_sub(ctx0, x, c))));
        ggml_tensor * l = card(ggml_add(ctx0, card(ggml_log(ctx0, card(ggml_sum_rows(ctx0, e)))), c));
        if (x_out != nullptr) {
            *x_out = x;
        }
        return card(ggml_clamp(ctx0, l, -1e30f, 1e30f));                       // a part with nothing to read: -1e30
    };

    ggml_tensor * out = nullptr;
    for (int64_t t = 0; t < T; ++t) {
        ggml_tensor * qt     = ggml_view_3d(ctx0, q, D, H, 1, q->nb[1], q->nb[2], t*q->nb[2]);  // [D, H, 1]
        ggml_tensor * m_hot  = ggml_view_2d(ctx0, kq_mask, n_hot,  1, kq_mask->nb[1], t*kq_mask->nb[1]);
        ggml_tensor * m_cold = ggml_view_2d(ctx0, kq_mask, n_cold, 1, kq_mask->nb[1], t*kq_mask->nb[1] + ggml_row_size(kq_mask->type, n_hot));

        // 1. the copy's scores of every cold cell and their log-sum-exp
        ggml_tensor * x = nullptr;
        ggml_tensor * lse = scores_lse(kc3, true, qt, m_cold, n_cold, &x);           // [1, H]
        ggml_tensor * p   = card(ggml_exp(ctx0, card(ggml_sub(ctx0, x, lse)))); // [n_cold, H], the copy's softmax weights
        cb(lse, "kv_strata_lse", il);

        // 2. each KV head's picks
        ggml_tensor * p3  = ggml_reshape_3d(ctx0, p, n_cold, G, Hk);
        ggml_tensor * sel = nullptr;
        for (int64_t g = 0; g < G; ++g) {
            ggml_tensor * pg = ggml_view_2d(ctx0, p3, n_cold, Hk, p3->nb[2], g*p3->nb[1]);
            sel = sel == nullptr ? pg : card(ggml_add(ctx0, sel, pg));
        }
        ggml_tensor * prio = ggml_view_2d(ctx0, inp->strata_prio, n_cold, 1, inp->strata_prio->nb[1],
                t*inp->strata_prio->nb[1] + n_hot*ggml_element_size(inp->strata_prio));
        sel = card(ggml_add(ctx0, sel, prio));                                   // [n_cold, Hk]
        ggml_tensor * idx = card(ggml_top_k(ctx0, sel, n_sel));                  // I32 [n_sel, Hk]
        cb(idx, "kv_strata_pick", il);

        // 3. the picked cells: exactly from RAM (the processor reads only those rows), and from the copy on the card
        ggml_tensor * keg = proc(ggml_get_rows(ctx0, ke3, idx));                 // [D,  n_sel, Hk]
        ggml_tensor * veg = proc(ggml_get_rows(ctx0, ve3, idx));                 // [Dv, n_sel, Hk]
        ggml_tensor * kcg = card(ggml_get_rows(ctx0, kc3, idx));
        ggml_tensor * vcg = card(ggml_get_rows(ctx0, vc3, idx));
        ggml_tensor * mv  = ggml_view_3d(ctx0, kq_mask, 1, n_cold, 1, ggml_element_size(kq_mask), kq_mask->nb[1],
                t*kq_mask->nb[1] + ggml_row_size(kq_mask->type, n_hot));        // the row's mask, a cell a row
        ggml_tensor * mg  = card(ggml_get_rows(ctx0, mv, ggml_reshape_2d(ctx0, idx, n_sel*Hk, 1)));
        mg = ggml_reshape_3d(ctx0, mg, n_sel, 1, Hk);

        // 4. their weights, exact and in the copy, relative to the copy's log-sum-exp
        ggml_tensor * q3   = ggml_reshape_3d(ctx0, card(ggml_cont(ctx0, qt)), D, G, Hk);
        ggml_tensor * lse3 = ggml_reshape_3d(ctx0, lse, 1, G, Hk);
        auto weights = [&](ggml_tensor * kg) {
            ggml_tensor * s = card(ggml_mul_mat(ctx0, kg, q3));                  // [n_sel, G, Hk]
            ggml_prec_set_acc(s, GGML_PREC_F32);
            s = card(ggml_scale(ctx0, s, kq_scale));
            s = card(ggml_add(ctx0, s, mg));
            s = card(ggml_sub(ctx0, s, lse3));
            return card(ggml_exp(ctx0, card(ggml_clamp(ctx0, s, -1e30f, 60.0f))));
        };
        ggml_tensor * we = weights(keg);
        ggml_tensor * wc = weights(kcg);
        auto vsum = [&](ggml_tensor * vg, ggml_tensor * w) {
            ggml_tensor * vt = card(ggml_cont(ctx0, ggml_permute(ctx0, vg, 1, 0, 2, 3))); // [n_sel, Dv, Hk]
            return card(ggml_mul_mat(ctx0, vt, w));                                       // [Dv, G, Hk]
        };

        // 5. the copy's attention, corrected: (O_copy - sum wc vc + sum we ve) / (1 - sum wc + sum we)
        // (flash attention on the head-major copy straight, [D, n, Hk]: build_attn_mha would take its strides for a
        // transposed V)
        ggml_tensor * oc = card(ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, qt, 0, 2, 1, 3), kc3, vc3, m_cold, kq_scale, 0.0f, 0.0f));
        ggml_prec_set_acc(oc, GGML_PREC_F32);
        oc = ggml_reshape_3d(ctx0, oc, Dv, G, Hk);                                         // [Dv, H, 1, 1] out
        ggml_tensor * num = card(ggml_add(ctx0, card(ggml_sub(ctx0, oc, vsum(vcg, wc))), vsum(veg, we)));
        ggml_tensor * den = card(ggml_sub(ctx0, card(ggml_sum_rows(ctx0, we)), card(ggml_sum_rows(ctx0, wc)))); // [1, G, Hk]
        den = card(ggml_clamp(ctx0, card(ggml_scale_bias(ctx0, den, 1.0f, 1.0f)), 1e-20f, 1e30f));
        ggml_tensor * o_cold = card(ggml_div(ctx0, num, den));                             // [Dv, G, Hk]
        ggml_tensor * l_cold = card(ggml_add(ctx0, lse3, card(ggml_log(ctx0, den))));      // [1, G, Hk]

        // 6. the exact cells on the card, and both parts weighted by their shares
        ggml_tensor * l_hot = ggml_reshape_3d(ctx0, scores_lse(k_hot, false, qt, m_hot, n_hot, nullptr), 1, G, Hk);
        fa_backend = be_card;
        ggml_tensor * o_hot = build_attn_mha(qt, k_hot, v_hot, nullptr, m_hot, nullptr, nullptr, nullptr, 0, kq_scale, il);
        fa_backend = nullptr;
        o_hot = ggml_reshape_3d(ctx0, o_hot, Dv, G, Hk);
        ggml_tensor * w2 = card(ggml_soft_max(ctx0, card(ggml_concat(ctx0, l_hot, l_cold, 0))));        // [2, G, Hk]
        ggml_tensor * wh = card(ggml_cont(ctx0, ggml_view_3d(ctx0, w2, 1, G, Hk, w2->nb[1], w2->nb[2], 0)));
        ggml_tensor * wl = card(ggml_cont(ctx0, ggml_view_3d(ctx0, w2, 1, G, Hk, w2->nb[1], w2->nb[2], w2->nb[0])));
        ggml_tensor * o  = card(ggml_add(ctx0, card(ggml_mul(ctx0, o_hot, wh)), card(ggml_mul(ctx0, o_cold, wl))));
        o = ggml_reshape_2d(ctx0, o, Dv*H, 1);
        out = out == nullptr ? o : card(ggml_concat(ctx0, out, o, 1));
    }
    return out; // [Dv*H, T]
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & q,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (ggml_tensor * scale = mctx->get_k_scale(il)) {
        // Store K/s and move its dequant scale to Q: (Q*s) dot (K/s) = Q dot K.
        q = ggml_mul(ctx, q, scale);
        if (k) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        // Store V/s here and restore its dequant scale after the weighted sum.
        ggml_tensor * scale = mctx->get_v_scale(il);
        if (scale) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

static ggml_tensor * build_attn_scale_kv_output(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * cur,
        int32_t il) {
    if (ggml_tensor * scale = mctx->get_v_scale(il)) {
        // P*(V/s)*s = P*V.
        cur = ggml_mul(ctx, cur, scale);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * mask) const {
    const llm_arch arch = model.arch;

    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, q_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    ggml_tensor * kq_mask = mask ? mask : inp->self_attn_mask.raw; // NemoChonk passes its sparse (indexer) mask
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = nullptr;

    // Lamplight 0036 (LLAMA_KV_SPLIT): this layer's K and V are in RAM with a copy of the first cells on the card
    const bool split = !cparams.training && inp->split_mode > 0 && inp->self_kv_idxs_hot != nullptr && mctx_cur->has_split(il);
    // Lamplight 0039 (LLAMA_KV_TIERS): Progressive Memory, sharper copies of the newest words in rings
    const llama_kv_cache * kvt = mctx_cur->get_kv();
    const bool tiered = !cparams.training && inp->tiers_mode > 0 && kvt->has_tiers(il) && inp->tier_idxs.size() == kvt->n_tiers();
    const bool tiers_can = tiered && cparams.flash_attn && sinks == nullptr && kq_b == nullptr && kv_rows == nullptr && mask == nullptr &&
            kq_mask != nullptr && kq_mask->type == GGML_TYPE_F16 && !hparams.attn_soft_cap && hparams.f_max_alibi_bias == 0.0f && v_mla == nullptr;

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            if (split || tiered) {
                mctx_cur->split_write_begin();
            }
            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
            if (split || tiered) {
                mctx_cur->split_write_end();
            }
            if (split) {
                ggml_build_forward_expand(gf, mctx_cur->cpy_k_hot(ctx0, k_cur, inp->self_kv_idxs_hot, il));
                ggml_build_forward_expand(gf, mctx_cur->cpy_v_hot(ctx0, v_cur, inp->self_kv_idxs_hot, il));
            }
            // Lamplight 0252: and StrataFlux's copy, from the same full-precision (turned) K and V
            if (split && kvt->has_strata(il)) {
                ggml_build_forward_expand(gf, kvt->cpy_kv_strata(ctx0, k_cur, k_idxs, il, false));
                ggml_build_forward_expand(gf, kvt->cpy_kv_strata(ctx0, v_cur, v_idxs, il, true));
            }
            // Lamplight 0039: every word also goes into each tier's ring, from the same full-precision K and V
            for (uint32_t t = 0; tiered && t < kvt->n_tiers(); ++t) {
                ggml_build_forward_expand(gf, kvt->cpy_k_tier(ctx0, k_cur, inp->tier_idxs[t], il, t));
                ggml_build_forward_expand(gf, kvt->cpy_v_tier(ctx0, v_cur, inp->tier_idxs[t], il, t));
            }
        }

        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);
    }

    const uint32_t n_kv  = split ? mctx_cur->get_n_kv() : 0;
    const uint32_t n_hot = split ? mctx_cur->get_split_hot() : 0;
    ggml_backend_t be_card = split ? kv_split_backend_of(sched, mctx_cur->get_k_hot(ctx0, il, 1)->view_src) : nullptr;

    if (tiered && !tiers_can && inp->tiers_mode < 3) {
        inp->tiers_used = 4; // said once: these layers read the main cache
    }
    if (tiers_can && inp->tiers_mode == 1 && inp->tier_main_mask != nullptr) {
        // one word: attend to the main cache (without the cells a tier holds) and to each ring, each part on its own
        // with a sink far below every score (so a part with nothing to read gives 0, not 0/0), then weight each part
        // by its share: the softmax of the parts' log-sum-exps.
        // Lamplight 0045: each part's log-sum-exp comes from its own flash attention, which keeps it anyway, so the
        // main cache is read once a word as without tiers. A part whose back end can't hand it back (or every part,
        // with LLAMA_KV_TIERS_EXPLICIT=1, for tests) works it out from its own scores, as 0039 did: one more pass over K.
        static const bool lse_explicit = [] {
            const char * e = getenv("LLAMA_KV_TIERS_EXPLICIT");
            return e != nullptr && atoi(e) != 0;
        }();
        const uint32_t n_kv = mctx_cur->get_n_kv();
        struct part { ggml_tensor * k, * v, * m; int64_t n; };
        std::vector<part> parts;
        parts.push_back({ k, v, inp->tier_main_mask, (int64_t) n_kv });
        for (uint32_t t = 0; t < kvt->n_tiers(); ++t) {
            parts.push_back({ kvt->get_k_tier(ctx0, il, t), kvt->get_v_tier(ctx0, il, t), inp->tier_mask[t], (int64_t) kvt->tier_ring(t) });
        }
        const int64_t n_head = q->ne[1];
        ggml_tensor * floor_sink = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), -1e30f);
        ggml_tensor * lses = nullptr;
        std::vector<ggml_tensor *> outs;
        // can the back end holding this part's K hand back the log-sum-exp? Asked with a stand-in node in a scratch
        // context of its own, so nothing is added to the graph
        auto fa_gives_lse = [&](ggml_tensor * kp, ggml_tensor * vp, ggml_tensor * mp) {
            if (lse_explicit || n_tokens != 1) {
                return false;
            }
            const ggml_tensor * kc = kp->view_src ? kp->view_src : kp;
            ggml_backend_t be = kv_split_backend_of(sched, kc);
            for (int i = 0; be == nullptr && kc->buffer != nullptr && i < ggml_backend_sched_get_n_backends(sched); ++i) {
                // the processor's buffer type names no device: take the first back end that can use the buffer
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_supports_buft(b, ggml_backend_buffer_get_type(kc->buffer))) {
                    be = b;
                }
            }
            if (be == nullptr) {
                return false;
            }
            ggml_init_params ip = { 16*ggml_tensor_overhead(), nullptr, true };
            ggml_context * cx = ggml_init(ip);
            if (cx == nullptr) {
                return false;
            }
            ggml_tensor * probe = ggml_flash_attn_ext_with_lse(cx, ggml_permute(cx, q, 0, 2, 1, 3), ggml_permute(cx, kp, 0, 2, 1, 3),
                    ggml_permute(cx, vp, 0, 2, 1, 3), mp, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(probe, floor_sink);
            ggml_prec_set_acc(probe, GGML_PREC_F32);
            const bool ok = ggml_backend_supports_op(be, probe);
            ggml_free(cx);
            return ok;
        };
        for (const auto & pt : parts) {
            ggml_tensor * l = nullptr;
            if (fa_gives_lse(pt.k, pt.v, pt.m)) {
                outs.push_back(build_attn_mha(q, pt.k, pt.v, nullptr, pt.m, nullptr, floor_sink, nullptr, 0, kq_scale, il, &l));
                l = ggml_reshape_2d(ctx0, l, 1, n_head);                // [1, n_head]
                inp->tiers_lse = std::max(inp->tiers_lse, 1);
            } else {
                ggml_tensor * qp = ggml_permute(ctx0, q, 0, 2, 1, 3);       // [d, n_tokens, n_head]
                ggml_tensor * kt = ggml_permute(ctx0, pt.k, 0, 2, 1, 3);    // [d, n, n_head_kv]
                ggml_tensor * x  = ggml_mul_mat(ctx0, kt, qp);              // [n, n_tokens, n_head]
                ggml_prec_set_acc(x, GGML_PREC_F32);
                x = ggml_scale(ctx0, x, kq_scale);
                x = ggml_add(ctx0, x, ggml_cast(ctx0, ggml_view_2d(ctx0, pt.m, pt.n, 1, pt.m->nb[1], 0), GGML_TYPE_F32));
                x = ggml_reshape_2d(ctx0, x, pt.n, x->ne[1]*x->ne[2]);
                ggml_tensor * c = ggml_clamp(ctx0, ggml_pool_1d(ctx0, x, GGML_OP_POOL_MAX, pt.n, pt.n, 0), -1e30f, 1e30f);
                ggml_tensor * e = ggml_exp(ctx0, ggml_sub(ctx0, x, c));
                l = ggml_add(ctx0, ggml_log(ctx0, ggml_sum_rows(ctx0, e)), c); // [1, n_head]
                l = ggml_reshape_2d(ctx0, l, 1, n_head);
                outs.push_back(build_attn_mha(q, pt.k, pt.v, nullptr, pt.m, nullptr, floor_sink, nullptr, 0, kq_scale, il));
                inp->tiers_lse = 2;
            }
            lses = lses == nullptr ? l : ggml_concat(ctx0, lses, l, 0);   // [n_parts, n_head]
        }
        cb(lses, "tiers_lse", il);
        ggml_tensor * w = ggml_soft_max(ctx0, lses);                      // [n_parts, n_head]
        for (size_t i = 0; i < outs.size(); ++i) {
            ggml_tensor * wi = ggml_cont(ctx0, ggml_view_2d(ctx0, w, 1, n_head, w->nb[1], i*ggml_element_size(w)));
            ggml_tensor * oi = ggml_reshape_3d(ctx0, outs[i], outs[i]->ne[0]/n_head, n_head, outs[i]->ne[1]);
            oi = ggml_mul(ctx0, oi, ggml_reshape_3d(ctx0, wi, 1, n_head, 1));
            cur = cur == nullptr ? oi : ggml_add(ctx0, cur, oi);
        }
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]);
        cb(cur, "tiers_merged", il);
        inp->tiers_used = std::max(inp->tiers_used, 1);
    } else if (tiers_can && inp->tiers_mode == 2 && inp->tier_slots.size() == kvt->n_tiers()) {
        // a batch: read the main cache as f16 and lay each tier's copies of the newest words over it, the widest
        // tier first so the sharpest one wins; then one plain attention over it
        const uint32_t n_kv = mctx_cur->get_n_kv();
        auto overlay = [&](ggml_tensor * main, bool is_k) {
            ggml_tensor * f = ggml_cast(ctx0, main, GGML_TYPE_F16);      // [d, n_head_kv, n_kv, 1]
            f = ggml_reshape_2d(ctx0, f, f->ne[0]*f->ne[1], f->ne[2]);
            // Lamplight 0123: the sealed words, from their records. The decode is processor code, so it and the overlay
            // that writes into its result stay on the processor (a card can't write into the processor's memory)
            const bool on_cpu = inp->body_pos != nullptr && kvt->has_body(il) && backend_cpu != nullptr;
            if (inp->body_pos != nullptr && kvt->has_body(il)) {
                f = kvt->body_read(ctx0, f, inp->body_pos, il, !is_k);
                if (on_cpu) {
                    ggml_backend_sched_set_tensor_backend(sched, f, backend_cpu);
                }
                inp->body_used = 1;
            }
            for (int t = (int) kvt->n_tiers() - 1; t >= 0; --t) {
                ggml_tensor * ring = is_k ? kvt->get_k_tier(ctx0, il, t) : kvt->get_v_tier(ctx0, il, t);
                ring = ggml_reshape_2d(ctx0, ring, ring->ne[0]*ring->ne[1], ring->ne[2]);
                ggml_tensor * rows = ggml_get_rows(ctx0, ring, inp->tier_slots[t]); // f32 [d*h, w]
                f = ggml_set_rows(ctx0, f, rows, inp->tier_cells[t]);
                if (on_cpu) {
                    ggml_backend_sched_set_tensor_backend(sched, f, backend_cpu);
                }
            }
            return ggml_reshape_4d(ctx0, f, main->ne[0], main->ne[1], n_kv, 1);
        };
        ggml_tensor * kf = overlay(k, true);
        ggml_tensor * vf = overlay(v, false);
        cb(kf, "tiers_k", il);
        cb(vf, "tiers_v", il);
        cur = build_attn_mha(q, kf, vf, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
        inp->tiers_used = std::max(inp->tiers_used, 2);
    } else if (tiered && inp->tiers_mode == 3) {
        inp->tiers_used = std::max(inp->tiers_used, 3);
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    } else if (split && be_card != nullptr && inp->split_mode == 1) {
        // the whole chat fits in the card's copy
        inp->split_used = std::max(inp->split_used, 1);
        cur = build_attn_mha(q, mctx_cur->get_k_hot(ctx0, il, n_kv), mctx_cur->get_v_hot(ctx0, il, n_kv),
                kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    } else if (split && be_card != nullptr && backend_cpu != nullptr && inp->split_mode == 4 && inp->strata_prio != nullptr &&
               kvt->has_strata(il) && sinks == nullptr && kq_b == nullptr && kv_rows == nullptr && cparams.flash_attn &&
               kq_mask != nullptr && kq_mask->type == GGML_TYPE_F16 && kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 &&
               !hparams.attn_soft_cap && hparams.f_max_alibi_bias == 0.0f && n_kv > n_hot && strata_card_ok(inp, q, be_card, il)) {
        // Lamplight 0252: StrataFlux past the split
        cur = build_attn_strata(inp, q, kq_mask, be_card, kq_scale, il);
        cb(cur, "kv_strata_out", il);
        inp->split_used = 4;
    } else if (split && be_card != nullptr && inp->split_mode == 4) {
        // Lamplight 0252: a layer StrataFlux can't take here reads the RAM copy on the card, as a prompt does
        fa_backend = be_card;
        inp->split_used = std::max(inp->split_used, 3);
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
        fa_backend = nullptr;
    } else if (split && be_card != nullptr && inp->split_mode == 2 && sinks == nullptr && kq_b == nullptr && kv_rows == nullptr &&
               cparams.flash_attn && kq_mask != nullptr && kq_mask->type == GGML_TYPE_F16 && !hparams.attn_soft_cap &&
               hparams.f_max_alibi_bias == 0.0f && n_tokens == 1) {
        // writing past the card's copy: the card attends to cells [0, n_hot), the processor to [n_hot, n_kv), and the two
        // are merged exactly. Each part's log-sum-exp is the other's sink, so each comes out already weighted by its share.
        const uint32_t n_cold = n_kv - n_hot;
        ggml_tensor * k_hot  = mctx_cur->get_k_hot(ctx0, il, n_hot);
        ggml_tensor * v_hot  = mctx_cur->get_v_hot(ctx0, il, n_hot);
        ggml_tensor * k_cold = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], n_cold, 1, k->nb[1], k->nb[2], k->nb[3], k->nb[2]*n_hot);
        ggml_tensor * v_cold = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], n_cold, 1, v->nb[1], v->nb[2], v->nb[3], v->nb[2]*n_hot);
        ggml_tensor * m_hot  = ggml_view_2d(ctx0, kq_mask, n_hot,  1, kq_mask->nb[1], 0);
        ggml_tensor * m_cold = ggml_view_2d(ctx0, kq_mask, n_cold, 1, kq_mask->nb[1], ggml_row_size(kq_mask->type, n_hot));

        auto pin = [&](ggml_tensor * t, ggml_backend_t be) {
            ggml_backend_sched_set_tensor_backend(sched, t, be);
            return t;
        };
        auto part_lse = [&](ggml_tensor * kp, ggml_tensor * mp, uint32_t n_part, ggml_backend_t be) {
            ggml_tensor * qp = ggml_permute(ctx0, q, 0, 2, 1, 3);  // [d, n_tokens, n_head]
            ggml_tensor * kt = ggml_permute(ctx0, kp, 0, 2, 1, 3); // [d, n_part, n_head_kv]
            ggml_tensor * x  = ggml_mul_mat(ctx0, kt, qp);         // [n_part, n_tokens, n_head]
            if (be != backend_cpu && ggml_is_quantized(kp->type) && !ggml_backend_supports_op(be, x)) {
                // Lamplight 0254: a card that can't take a quantized cache with its heads apart (Vulkan) scores an f32
                // copy of its part
                kt = ggml_permute(ctx0, pin(ggml_cast(ctx0, kp, GGML_TYPE_F32), be), 0, 2, 1, 3);
                x  = ggml_mul_mat(ctx0, kt, qp);
            }
            x = pin(x, be);
            ggml_prec_set_acc(x, GGML_PREC_F32);
            x = pin(ggml_scale(ctx0, x, kq_scale), be);
            x = pin(ggml_add(ctx0, x, pin(ggml_cast(ctx0, mp, GGML_TYPE_F32), be)), be);
            x = ggml_reshape_2d(ctx0, x, n_part, x->ne[1]*x->ne[2]);
            ggml_tensor * c = pin(ggml_pool_1d(ctx0, x, GGML_OP_POOL_MAX, n_part, n_part, 0), be); // [1, n_head]
            ggml_tensor * e = pin(ggml_exp(ctx0, pin(ggml_sub(ctx0, x, c), be)), be);
            ggml_tensor * l = pin(ggml_add(ctx0, pin(ggml_log(ctx0, pin(ggml_sum_rows(ctx0, e), be)), be), c), be);
            return ggml_reshape_1d(ctx0, l, l->ne[1]); // [n_head]
        };

        ggml_tensor * lse_hot  = part_lse(k_hot,  m_hot,  n_hot,  be_card);
        ggml_tensor * lse_cold = part_lse(k_cold, m_cold, n_cold, backend_cpu);
        cb(lse_hot,  "kv_split_lse_hot",  il);
        cb(lse_cold, "kv_split_lse_cold", il);

        fa_backend = be_card;
        ggml_tensor * o_hot  = build_attn_mha(q, k_hot,  v_hot,  nullptr, m_hot,  nullptr, lse_cold, nullptr, 0, kq_scale, il);
        fa_backend = backend_cpu;
        ggml_tensor * o_cold = build_attn_mha(q, k_cold, v_cold, nullptr, m_cold, nullptr, lse_hot,  nullptr, 0, kq_scale, il);
        fa_backend = nullptr;
        cur = ggml_add(ctx0, o_hot, o_cold);
        cb(cur, "kv_split_merged", il);
        inp->split_used = 2;
    } else if (split && be_card != nullptr) {
        // a prompt past the card's copy: the card attends to the RAM copy, which the scheduler uploads for this layer
        fa_backend = be_card;
        inp->split_used = std::max(inp->split_used, 3);
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
        fa_backend = nullptr;
    } else {
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    }
    cur = build_attn_scale_kv_output(ctx0, mctx_cur, cur, il);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 have numerical issues with F16 accumulators
            cur = build_lora_mm(wo, cur);
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const llm_arch arch = model.arch;

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE have numerical issues with F16 accumulators
            cur = build_lora_mm(wo, cur);
            ggml_prec_set_acc(cur, GGML_PREC_BF16);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask_top_k, nullptr, sinks, v_mla, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, q_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    // optionally store to KV cache
    if (store_kv && k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (store_kv && v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = gctx.build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cur = build_attn_scale_kv_output(ctx0, mctx_cur, cur, il);
    gctx.cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, wo_s, q_cur, k_cur, v_cur, kq_b, kq_mask, kv_rows, sinks, v_mla, kq_scale, il);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        // ensure that mask type matches fused lightning indexer use (requires f16 mask)
        auto cparams_copy = cparams;
        cparams_copy.flash_attn = cparams.fused_lid;

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams_copy);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        place_kq_mask(inp->self_attn_mask); // Lamplight 0025
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        place_kq_mask(inp->self_attn_mask_swa); // Lamplight 0025
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place, so the readers read the gathered states directly
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // move the gathered states into their cells, the readers then read them from the cache
        // when the states are already in place the gather and the move have no rows, so the graph only changes in size
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));
        // view of the cache: all readers must run after the move and before the new states are stored over it
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    inp->rs_in_place = mctx_cur->get_rs_in_place();
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;
        inp->n_rep_stride = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;

        inp->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_conv, n_seqs);
        ggml_set_input(inp->rep_cols);
        ggml_set_name(inp->rep_cols, "rs_rep_cols");

        const auto win = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = win(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? win(n_conv_p) : nullptr;

        // Lamplight 0412: a replayed tree path is not a run of columns, so the narrower window needs its own list (a run
        // of columns reads the head of the wider one's)
        if (cparams.tree_gdn && n_conv_p > 0 && n_conv_p != n_conv_r) {
            inp->rep_cols2 = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, std::min(n_conv_r, n_conv_p), n_seqs);
            ggml_set_input(inp->rep_cols2);
            ggml_set_name(inp->rep_cols2, "rs_rep_cols2");
            (n_conv_r < n_conv_p ? inp->rep_cols_r : inp->rep_cols_p) = inp->rep_cols2;
        }

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");

        // Lamplight 0260: tree rounds on delta-net layers
        if (cparams.tree_gdn) {
            inp->rep_rows    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_pend, n_seqs);
            inp->rep_rows_gb = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2*inp->n_pend, n_seqs);
            ggml_set_input(inp->rep_rows);
            ggml_set_input(inp->rep_rows_gb);
            ggml_set_name(inp->rep_rows,    "rs_rep_rows");
            ggml_set_name(inp->rep_rows_gb, "rs_rep_rows_gb");

            if (ubatch.tree_up) {
                rs_tree_plan plan = rs_tree_plan_make(ubatch);
                mctx_cur->tree_shape_fit(plan.n_paths, plan.depth, n_seqs); // Lamplight 0413
                GGML_ASSERT(ubatch.n_seq_tokens <= inp->n_pend && "a tree round must fit the pending rows (n_rs_seq)");
                inp->tree       = true;
                inp->tree_paths = plan.n_paths;
                inp->tree_depth = plan.depth;
                inp->n_conv_r   = n_conv_r;
                inp->tree_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, plan.depth*plan.n_paths);
                inp->tree_seq  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, plan.n_paths);
                inp->tree_out  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
                inp->tree_conv = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (n_conv_r + 1)*ubatch.n_tokens);
                for (ggml_tensor * t : { inp->tree_rows, inp->tree_seq, inp->tree_out, inp->tree_conv }) {
                    ggml_set_input(t);
                }
                ggml_set_name(inp->tree_rows, "rs_tree_rows");
                ggml_set_name(inp->tree_seq,  "rs_tree_seq");
                ggml_set_name(inp->tree_out,  "rs_tree_out");
                ggml_set_name(inp->tree_conv, "rs_tree_conv");
                if (n_conv_p > 0 && n_conv_p != n_conv_r) { // Lamplight 0412
                    inp->n_conv_p    = n_conv_p;
                    inp->tree_conv_p = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (n_conv_p + 1)*ubatch.n_tokens);
                    ggml_set_input(inp->tree_conv_p);
                    ggml_set_name(inp->tree_conv_p, "rs_tree_conv_p");
                }
            }
        }
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * kv_state = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // the snapshot mode is fixed per context, so the graph shape is stable
    // Lamplight 0186: and LLAMA_RS_IN_PLACE=0 reads a copy, as before
    const bool from_cache = !gathered && kv_state->get_rs_from_cache();
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32); // the states are read from the cache, the gather is F32

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());
    place_kq_mask(inp_attn->self_attn_mask); // Lamplight 0025

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask = build_attn_inp_attn_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos);
    ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

    inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos_swa);
    ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    // TODO: support kv_rows - fill the distances over the kv_rows cell lists and pass the rows to build_attn_mha,
    //       needs a kv_rows flash attention with a per-head mask (CUDA has none)
    GGML_ASSERT(attn_mask.rows == nullptr);

    // a mask per head, in the dense layout of the input mask, which flash attention takes in F16
    ggml_tensor * kq_mask = attn_mask.raw;
    if (kq_b->type == GGML_TYPE_F16 && kq_mask->type == GGML_TYPE_F16 && cparams.flash_attn) {
        // Lamplight 0322 (LLAMA_INKLING_F16_BIAS): the bias is already f16; f16 + f16, broadcast over the heads
        kq_mask = ggml_add(ctx0, kq_b, kq_mask);
    } else {
        if (kq_b->type != GGML_TYPE_F32) {
            kq_b = ggml_cast(ctx0, kq_b, GGML_TYPE_F32);
        }
        if (kq_mask->type != GGML_TYPE_F32) {
            kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        }
        kq_mask = ggml_add(ctx0, kq_b, kq_mask);
        if (cparams.flash_attn) {
            kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
        }
    }
    cb(kq_mask, "kq_mask_rel_pos", il);

    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, wo_s, q_cur, k_cur, v_cur, nullptr, kq_mask, nullptr, sinks, nullptr, kq_scale, il);
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    // Raon (BE 0080): a model with a wider residual (hyper-connection streams) exports n_embd_layer_inp() per tap
    const int64_t n_w = hparams.n_embd_layer_inp();

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_w);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_w, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_w*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_w, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_w == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}

// Lamplight 0225: the two-stage draft head (FLYX, github.com/enwove/flyx draft_head.cu, Apache-2.0; EAGLE's
// "efficient LM head"): rough scores from the 1-bit copy, the best K rows of the real head scored exactly and put back
// in place, every other token at -1e30 so it is never drafted. Drafts only: the target checks every guess.
ggml_tensor * llm_graph_context::build_draft_head(ggml_tensor * w, ggml_tensor * cur, ggml_tensor * w_s) const {
    if (w == nullptr || w != model.output || model.output_sign == nullptr || w_s != nullptr || cur->ne[0] != w->ne[0] ||
        ggml_n_dims(cur) > 2 || cur->ne[1] < 1) {
        return build_lora_mm(w, cur, w_s); // also a step that outputs no rows (a catch-up)
    }
    static const int k_env = [] {
        const char * e = getenv("LLAMA_DRAFT_HEAD_K");
        const int v = e ? atoi(e) : 0;
        return v > 0 ? v : 256;
    }();
    const int64_t E = cur->ne[0], T = cur->ne[1], V = w->ne[1];
    const int     K = (int) std::min<int64_t>(k_env, V);

    ggml_tensor * rough = ggml_mul_mat(ctx0, model.output_sign, cur);       // [V, T]
    cb(rough, "draft_head_rough", -1);
    ggml_tensor * cand  = ggml_top_k(ctx0, rough, K);                       // [K, T] I32
    ggml_tensor * rows  = ggml_get_rows(ctx0, w, ggml_reshape_1d(ctx0, cand, (int64_t) K * T)); // [E, K*T]
    rows                = ggml_reshape_3d(ctx0, rows, E, K, T);
    ggml_tensor * exact = ggml_mul_mat(ctx0, rows, ggml_reshape_3d(ctx0, cur, E, 1, T)); // [K, 1, T]
    ggml_tensor * base  = ggml_scale_bias(ctx0, rough, 0.0f, -1e30f);       // [V, T]
    ggml_tensor * out   = ggml_set_rows(ctx0, ggml_reshape_3d(ctx0, base, 1, V, T),
                                        ggml_reshape_3d(ctx0, exact, 1, K, T), cand);
    out = ggml_reshape_2d(ctx0, out, V, T);
    cb(out, "draft_head_logits", -1);
    return out;
}
