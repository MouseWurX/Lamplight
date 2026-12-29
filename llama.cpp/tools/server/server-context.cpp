#include "server-context.h"
#include "server-guppi.h" // Lamplight 0287
#include <atomic>
#include <tuple> // Lamplight 0268
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "gguf.h" // Lamplight 0440
#include "ggml-cpp.h" // Lamplight 0597
#include "../../src/llama-ext.h" // Lamplight 0193: llama_reserve_pending
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "spec-tree.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstddef>
#include <cstring>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <filesystem>
#include <random>
#include <utility>
#include <cstdio>
#include <fstream>
#include <sstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// Lamplight 0175: the live guard's state for a reply's timings, null when LLAMA_LIVE_GUARD is not set
static json live_guard_json(const llama_context * ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    llama_live_guard_state st;
    llama_live_guard_get(ctx, &st);
    if (!st.on) {
        return nullptr;
    }
    json j = {
        {"hot",        st.hot},
        {"chat_step",  st.chat_step},
        {"step_cap",   st.step_cap},
        {"last_step",  st.last_step},
        {"n_hot",      st.n_hot},
        {"n_edge",     st.n_edge},
    };
    if (st.heat_read) {
        j["throttle_mask"] = st.throttle_mask;
    }
    if (st.hot) {
        j["why"] = st.why;
    }
    if (st.min_free_mib >= 0) {
        j["min_free_mib"] = st.min_free_mib;
    }
    if (st.spill_mib >= 0) {
        j["spill_mib"] = st.spill_mib;
    }
    if (st.away_mib >= 0) {
        j["away_mib"] = st.away_mib; // Lamplight 0572
    }
    return j;
}

// also used by GUPPI (server-guppi.cpp) so its measures reserve the outputs the server will ask for
common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    // Lamplight 0262: a tree round outputs a row per guess, LLAMA_SPEC_TREE of them
    int32_t n_spec = common_speculative_n_max(&params.speculative);
    if (const char * t = getenv("LLAMA_SPEC_TREE"); t != nullptr && atoi(t) > 0 && n_spec > 0) {
        n_spec = std::max(n_spec, std::min(atoi(t), 254));
    }
    auto result = common_speculative_get_output_limits(params.n_batch, params.n_parallel, n_spec);

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

// Lamplight: the expert trace. While a request asks for it, an eval callback copies what every layer's router
// picked (the "ffn_moe_topk-<layer>" node) for every token computed. Tokens are computed in the order they were
// submitted, so the columns of each layer line up with `tags`, one entry per submitted token.
struct server_expert_trace {
    std::mutex mutex;
    bool on  = false;
    std::string why;  // Lamplight 0644: what made it bad
    bool bad = false; // a decode failed or a layer was seen in a shape we don't follow: no trace for this run
    int32_t n_used = 0; // the most experts any layer picked for a token
    std::vector<int32_t> k_of;              // per layer, the experts it picks for each token (experts per word can differ by layer)
    std::vector<std::vector<int32_t>> cols; // per layer, k_of ids per token
    std::vector<int32_t> n_cols;            // per layer, tokens seen
    struct tag { int32_t id_slot; llama_token token; bool is_prompt; bool output; };
    std::vector<tag> tags; // per submitted token
    std::vector<int32_t> buf;
    // with mass: per layer, the size (L2 norm) of each picked expert's router-weighted output ("ffn_moe_weighted-<layer>",
    // [n_embd, n_used, n_tokens]), in the same order as cols, so a token's picks and their sizes line up
    bool mass = false;
    bool mass_bad = false; // this brain's router weights don't scale the experts' outputs (llama4 weighs the input)
    std::vector<std::vector<float>> norms;
    // a brain without experts: the same trace over groups of neighbouring neurons. Each layer's hidden neurons
    // (after the activation) are cut into n_group equal runs, and the N_NEURON_USED busiest runs (mean square)
    // are reported for every token, busiest first.
    static constexpr int32_t N_NEURON_GROUP = 256;
    static constexpr int32_t N_NEURON_USED  = 8;
    bool neurons = false;
    // any brain: the same trace over attention heads. The attention output of a layer ("kqv_out-<layer>",
    // [n_head*head_dim, n_tokens], one run per head) is cut into its heads and the busiest are reported.
    bool heads = false;
    int32_t n_head = 0;
    // with neurons or heads: how hard each layer worked for each token (the mean square of the whole node)
    std::vector<std::vector<float>> acts;
    int32_t n_group = 0;
    int32_t n_ff    = 0;
    // a pass is one ubatch going through the layers in order, so a lower layer than the last one seen starts the next
    // (a long prompt is computed in several ubatches within one decode). A later node of a layer in the same pass replaces.
    std::vector<int64_t> at_pass; // per layer, the pass it was last filled in
    int64_t pass    = 0;
    int32_t last_il = -1;
    std::vector<float> fbuf;
    std::vector<std::pair<float, int32_t>> rank;

    void clear(int32_t n_layer) {
        bad = false;
        why.clear();
        n_used = 0;
        k_of.assign(n_layer, 0);
        n_group = 0;
        n_ff = 0;
        cols.assign(n_layer, {});
        acts.assign(n_layer, {});
        norms.assign(n_layer, {});
        mass_bad = false;
        n_cols.assign(n_layer, 0);
        at_pass.assign(n_layer, -1);
        pass    = 0;
        last_il = -1;
        tags.clear();
        sent_tag = 0;
        sent_out = 0;
        sent_rows = 0;
        seen_tag = 0;
        seen_out = 0;
        seen_prompt = 0;
        last_moe_il = -1;
        pending.clear();
    }

    // Lamplight, streamed trace: how far the pieces sent so far reach (in tags, in tokens with an output, and in
    // the slot's own rows)
    size_t  sent_tag  = 0;
    size_t  sent_out  = 0;
    int32_t sent_rows = 0;
    // running counts over the tags (so a piece costs the same at any context length, not a walk over every tag):
    // how many tags are counted, how many of them have an output, how many are the traced slot's prompt
    size_t  seen_tag    = 0;
    size_t  seen_out    = 0;
    int32_t seen_prompt = 0;
    // a piece carries at most this many of the slot's rows (a long prompt arrives as one piece: only its end is sent,
    // and "from" says where that end starts)
    static constexpr size_t part_max_rows = 64;

    // Lamplight, read once per step: with llama_set_keep_expert_ids on, every layer's picks stay on the card until
    // the step ends, so the callback only stops at the last layer with experts and reads them all there with one wait
    // (stopping the card at every layer cost Riker about a fifth of his word speed). last_moe_il is learned on the
    // first step, which still stops at every layer.
    llama_context * ctx = nullptr;
    bool keep = false;
    int32_t last_moe_il = -1;
    std::vector<struct ggml_tensor *> pending;
    std::vector<std::vector<int32_t>> pbuf;

    // the hidden neurons of a layer's feed-forward block, after the activation: [n_ff, n_tokens]
    static int neuron_layer(const char * name) {
        static const char * const names[] = {
            "ffn_swiglu_limited-", "ffn_swiglu_oai-", "ffn_swiglu-", "ffn_gate_par-", "ffn_geglu_erf-", "ffn_reglu-",
            "ffn_gelu_erf-", "ffn_gelu-", "ffn_relu-", "ffn_silu-", "ffn_geglu-", "ffn_situ-", "ffn_sqr(relu)-",
        };
        for (const char * p : names) {
            const size_t n = strlen(p);
            if (strncmp(name, p, n) == 0 && name[n] >= '0' && name[n] <= '9') {
                return atoi(name + n);
            }
        }
        return -1;
    }

    bool eval_neurons(struct ggml_tensor * t, int il) {
        const int64_t n = t->ne[0], n_tok = t->ne[1];
        if (n_tok == 0) {
            return true; // the last layer of a part of a long prompt with no answer wanted: nothing computed
        }
        if (il >= (int) cols.size() || t->type != GGML_TYPE_F32 || (t->view_src != nullptr && !(heads && t->view_offs == 0)) || // the heads' node may be a plain reshape
                n < (heads ? 1 : N_NEURON_USED) || n_tok <= 0 ||
                t->ne[2] != 1 || t->ne[3] != 1 || (n_ff != 0 && n_ff != n)) {
            bad = true;
            return true;
        }
        if (heads && (n_head <= 0 || n % n_head != 0)) {
            bad = true;
            return true;
        }
        n_ff    = (int32_t) n;
        // Lamplight 0551: runs of the same length (the last one may be shorter), as the card cuts them
        const int64_t n_run = heads ? n/n_head : (n + N_NEURON_GROUP - 1)/N_NEURON_GROUP;
        n_group = (int32_t) ((n + n_run - 1)/n_run);
        if (n_group < N_NEURON_USED && !heads) {
            bad = true;
            return true;
        }
        n_used  = heads ? std::max(1, std::min(N_NEURON_USED, n_head/4)) : N_NEURON_USED;
        if (il < last_il) {
            pass++;
        }
        last_il = il;
        k_of[il] = n_used;
        auto & out = cols[il];
        if (at_pass[il] == pass) {
            // a later node of the same layer in the same pass is nearer the block's real hidden state: it replaces
            if (n_cols[il] < n_tok) {
                bad = true;
                return true;
            }
            out.resize(out.size() - n_tok*n_used);
            acts[il].resize(acts[il].size() - n_tok);
            n_cols[il] -= (int32_t) n_tok;
        }
        at_pass[il] = pass;
        fbuf.resize(n*n_tok);
        ggml_backend_tensor_get(t, fbuf.data(), 0, fbuf.size()*sizeof(float));
        rank.resize(n_group);
        for (int64_t i = 0; i < n_tok; i++) {
            const float * v = fbuf.data() + i*n;
            double all = 0.0;
            for (int32_t g = 0; g < n_group; g++) {
                const int64_t b = g*n_run, e = std::min(n, b + n_run);
                double sum = 0.0;
                for (int64_t j = b; j < e; j++) {
                    sum += (double) v[j]*v[j];
                }
                all += sum;
                rank[g] = { (float) sum, g };
            }
            acts[il].push_back((float) (all/(double) n));
            std::partial_sort(rank.begin(), rank.begin() + n_used, rank.end(), [](const auto & a, const auto & b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int32_t j = 0; j < n_used; j++) {
                out.push_back(rank[j].second);
            }
        }
        n_cols[il] += (int32_t) n_tok;
        return true;
    }

    // Lamplight 0647: the layer of a node named "<prefix><layer>" and nothing else, or -1. ggml names what is made from a
    // node after it ("ffn_moe_topk-3 (cont)", "ffn_moe_topk-3 (reshaped)"): a brain that uses its picks a second time
    // (Ergo's norm per expert) had them counted twice, so no trace came back
    static int node_layer(const char * name, const char * prefix) {
        const size_t n = strlen(prefix);
        if (strncmp(name, prefix, n) != 0 || name[n] < '0' || name[n] > '9') {
            return -1;
        }
        char * end = nullptr;
        const long il = strtol(name + n, &end, 10);
        return *end == '\0' ? (int) il : -1;
    }

    // the picked experts' router-weighted outputs of one layer for the tokens of this ubatch, right after their picks
    bool eval_mass(struct ggml_tensor * t, int il) {
        if (mass_bad || bad) {
            return true;
        }
        if (t->src[0] != nullptr && t->src[0]->op == GGML_OP_REPEAT) {
            mass_bad = true; // the weights went onto the input (llama4), so this node is not an expert's output
            return true;
        }
        const int64_t n = t->ne[0], k = t->ne[1], n_tok = t->ne[2];
        if (n_tok == 0) {
            return true;
        }
        if (il < 0 || il >= (int) cols.size() || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[3] != 1 ||
                k != k_of[il] || (int64_t) norms[il].size() + k*n_tok != (int64_t) cols[il].size()) {
            mass_bad = true;
            return true;
        }
        fbuf.resize(n*k*n_tok);
        ggml_backend_tensor_get(t, fbuf.data(), 0, fbuf.size()*sizeof(float));
        for (int64_t i = 0; i < k*n_tok; i++) {
            const float * v = fbuf.data() + i*n;
            double sum = 0.0;
            for (int64_t j = 0; j < n; j++) {
                sum += (double) v[j]*v[j];
            }
            norms[il].push_back((float) std::sqrt(sum));
        }
        return true;
    }

    static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
        auto * tr = (server_expert_trace *) user_data;
        if (tr->neurons || tr->heads) {
            static const char kqv[] = "kqv_out-";
            const int il = tr->heads ? (strncmp(t->name, kqv, sizeof(kqv) - 1) == 0 && t->name[sizeof(kqv) - 1] >= '0' && t->name[sizeof(kqv) - 1] <= '9' ? atoi(t->name + sizeof(kqv) - 1) : -1)
                                     : neuron_layer(t->name);
            if (il < 0) {
                return ask ? false : true;
            }
            if (ask) {
                return tr->on;
            }
            std::lock_guard<std::mutex> lock(tr->mutex);
            return tr->on ? tr->eval_neurons(t, il) : true;
        }
        // (the per-expert views of the node, which carry its name, are left alone)
        const int wl = tr->mass && t->view_src == nullptr ? node_layer(t->name, "ffn_moe_weighted-") : -1;
        if (wl >= 0) {
            if (ask) {
                return tr->on;
            }
            std::lock_guard<std::mutex> lock(tr->mutex);
            return tr->on ? tr->eval_mass(t, wl) : true;
        }
        static const char prefix[] = "ffn_moe_topk-";
        const int il = node_layer(t->name, prefix);
        if (il < 0) {
            return ask ? false : true;
        }
        if (ask) {
            if (!tr->on) {
                return false;
            }
            if (!tr->keep) {
                return true;
            }
            std::lock_guard<std::mutex> lock(tr->mutex);
            tr->pending.push_back(t); // read with the rest at the last layer
            return il >= tr->last_moe_il;
        }
        std::lock_guard<std::mutex> lock(tr->mutex);
        if (!tr->on) {
            tr->pending.clear();
            return true;
        }
        if (!tr->keep) {
            tr->pending.assign(1, t);
        }
        // every layer waiting to be read, fetched together with one wait
        const size_t n = tr->pending.size();
        std::vector<struct ggml_tensor *> srcs(n, nullptr);
        std::vector<void *> dsts(n, nullptr);
        std::vector<size_t> sizes(n, 0);
        tr->pbuf.resize(std::max(tr->pbuf.size(), n));
        bool ok = true;
        for (size_t j = 0; j < n; j++) {
            struct ggml_tensor * p = tr->pending[j];
            struct ggml_tensor * src = p->view_src ? p->view_src : p;
            const int pil = atoi(p->name + sizeof(prefix) - 1);
            const int64_t k = p->ne[0], n_tok = p->ne[1], stride = src->ne[0];
            // the node is a view of the first k rows of the argsort, [k, n_tokens] over [n_expert, n_tokens]
            if (pil < 0 || pil >= (int) tr->cols.size() || p->type != GGML_TYPE_I32 || src->type != GGML_TYPE_I32 ||
                    k <= 0 || stride < k || src->ne[1] != n_tok || p->ne[2] != 1 || p->ne[3] != 1 || p->view_offs != 0 ||
                    (tr->k_of[pil] != 0 && tr->k_of[pil] != k)) {
                ok = false;
                break;
            }
            tr->pbuf[j].resize(stride*n_tok);
            srcs[j]  = src;
            dsts[j]  = tr->pbuf[j].data();
            sizes[j] = tr->pbuf[j].size()*sizeof(int32_t);
        }
        if (!ok) {
            tr->bad = true;
            tr->pending.clear();
            return true;
        }
        if (tr->keep && tr->ctx) {
            llama_get_tensors(tr->ctx, srcs.data(), dsts.data(), sizes.data(), (int32_t) n);
        } else {
            for (size_t j = 0; j < n; j++) {
                if (sizes[j] > 0) {
                    ggml_backend_tensor_get(srcs[j], dsts[j], 0, sizes[j]);
                }
            }
        }
        for (size_t j = 0; j < n; j++) {
            const struct ggml_tensor * p = tr->pending[j];
            const int pil = atoi(p->name + sizeof(prefix) - 1);
            const int64_t k = p->ne[0], n_tok = p->ne[1], stride = (p->view_src ? p->view_src : p)->ne[0];
            tr->k_of[pil] = (int32_t) k;
            tr->n_used = std::max(tr->n_used, (int32_t) k);
            auto & out = tr->cols[pil];
            const auto & b = tr->pbuf[j];
            for (int64_t i = 0; i < n_tok; i++) {
                out.insert(out.end(), b.begin() + i*stride, b.begin() + i*stride + k);
            }
            tr->n_cols[pil] += (int32_t) n_tok;
            tr->last_moe_il = std::max(tr->last_moe_il, (int32_t) pil);
        }
        tr->pending.clear();
        return true;
    }
};

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t decision_order = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
        int32_t tree_up = 0; // Lamplight 0262: rows up to the parent in a tree round (llama_batch_ext_set_tree_up)
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // Lamplight 0262: a tree round is in the batch, 0414: one of every slot that drew a tree, beside chains and prompts
    bool has_tree = false;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        has_tree          = false;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_decision_order(int32_t idx, int32_t order) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_order = order;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().decision_order = t.decision_order;
            view.tokens.back().tree_up        = t.tree_up;
        }
    }
};

struct server_slot {
    int id;

    // Lamplight 0440 refusal-gate-threshold: the gate's counts when this reply's prompt was done (-1: not yet)
    int64_t refusal_prompt_tok  = -1;
    int64_t refusal_prompt_open = 0;

    // Lamplight 0449 refusal-gate-latch. How this slot's memory was read: 0 with the gate shut, 1 latched from the
    // start (its prompt tripped at refusal_kv_trip), 2 shut only up to refusal_kv_trip (an answer token tripped there)
    int32_t   refusal_kv_mode  = 0;
    llama_pos refusal_kv_trip  = -1;
    int32_t   refusal_kv_place = -1;
    // this reply: 0 not latched, 1 latched by its prompt, 2 latched in its answer, 3 tripped in its answer, kept stock
    int32_t   refusal_latched     = 0;
    llama_pos refusal_trip_pos    = -1;
    int32_t   refusal_trip_place  = -1;
    bool      refusal_reread      = false; // the prompt is being read again, latched
    llama_pos refusal_answer_scan = -1;    // answer positions from here on are not checked yet (-1: prompt not done)

    // Lamplight 0570 ckpt-fork: save a context checkpoint once this many prompt tokens are read (-1: no such place)
    int32_t ckpt_fork_pos = -1;
    bool    tell_room = false; // Lamplight 0634: a new prompt, its length not told to the chat memory yet

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    // Lamplight 0262: the parent of each guess in spec_draft when the drafter drew a tree (-1: the anchor); empty for a chain
    std::vector<int32_t> spec_tree_parents;
    // Lamplight 0414: the words the walk of this slot's tree sampled (server_context::tree_rounds_settle), until post_decode()
    // sends them; spec_i_batch then lists the kept rows only
    llama_tokens spec_tree_words;
    int32_t      spec_tree_depth = 0; // the longest path of guesses the tree offered
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;

    // Lamplight 0034 (LLAMA_SPEC_GATE=rate): drafting pauses while too few drafted words are kept. The share kept is
    // averaged over the last drafts; below the rate, the slot writes without drafts for a while (8 words, doubling up
    // to 256 each time it is still low), then tries one draft again. 0 = off.
    float   spec_gate_avg     = -1.0f; // the averaged share of drafted words kept, -1 before the first draft
    int32_t spec_gate_skip    = 0;     // words left to write without drafts
    int32_t spec_gate_backoff = 8;
    int32_t spec_gate_steps   = 0;     // drafts checked since the last pause
    guppi_guess::seat guess;           // Lamplight 0632: this reply's guess limit
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    std::string session_owner; // Lamplight 0268: the session key of the request it last ran ("" = none)

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    // Lamplight: the prompt's own odds (prompt_odds), filled as the prompt is read. Row r is prompt token from + r:
    // own[r] its log-probability, top_ids/top the k likeliest tokens at that place, most likely first.
    struct prompt_odds_rows {
        int32_t k    = 0;
        int32_t from = 1;
        int32_t n    = 0;
        int32_t got  = 0;
        std::vector<int32_t> ids;
        std::vector<float>   own;
        std::vector<int32_t> top_ids;
        std::vector<float>   top;
        std::vector<uint8_t> have;

        void clear() { *this = prompt_odds_rows(); }
    } podds;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }
        if (refusal_kv_mode != 0) {
            return false; // Lamplight 0449: memory read with the refusal gate latched is not shared
        }

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.drop(std::prev(prompt_cache.states.end()));
            return false;
        }

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::string & lora_key) {
        bool res = prompt_cache.load(prompt, tokens, lora_key, ctx_tgt, ctx_dft, id);
        if (!res || prompt_cache.replaced) {
            refusal_kv_mode = 0; // Lamplight 0449: only memory read with the gate shut is ever saved there
            refusal_kv_trip = -1;
        }
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();

        refusal_kv_mode = 0; // Lamplight 0449
        refusal_kv_trip = -1;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_gate_avg     = -1.0f; // Lamplight 0034: each reply starts drafting fresh
        spec_gate_skip    = 0;
        spec_gate_backoff = 8;
        spec_gate_steps   = 0;
        guess             = guppi_guess::seat(); // 0632

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_tree_parents.clear();
            spec_tree_words.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);
        llama_set_sampler_keep_logits(ctx_tgt, id, false); // Lamplight 0271

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.order.empty() || !other_slot.task->decision.order.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // Lamplight 0034
        if (spec_gate_skip > 0) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            if (!spec_tree_parents.empty()) {
                // Lamplight 0262: a tree round: its row 0 the anchor, row k guess k - 1 one deeper than its parent's row
                GGML_ASSERT(spec_tree_parents.size() == spec_draft.size());
                std::vector<llama_pos> depth(spec_draft.size() + 1, 0);
                add_ok &= batch.add(id, sampled, pos0, true, false);
                batch.tokens.back().tree_up = -1;
                for (size_t k = 1; k <= spec_draft.size(); ++k) {
                    const int32_t up_row = spec_tree_parents[k - 1] + 1;
                    GGML_ASSERT(up_row >= 0 && up_row < (int32_t) k);
                    depth[k] = depth[up_row] + 1;
                    add_ok &= batch.add(this->id, spec_draft[k - 1], pos0 + depth[k], true, false);
                    batch.tokens.back().tree_up = (int32_t) k - up_row;
                }
                batch.has_tree = true;
            } else {
                add_ok &= batch.add(id, sampled, pos0++, true, false);
                for (auto token : spec_draft) {
                    add_ok &= batch.add(this->id, token, pos0++, true, false);
                }
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            // Lamplight 0120
            if (common_sampler_mb_enabled()) {
                SLT_INF(*this, "mode-biased accept (LLAMA_SPEC_MB): %d of the %d accepted were kept past the exact rule\n",
                        (int) stats.n_draft_rescued, n_draft_accepted);
            }
            if (stats.mb_kl_n > 0) {
                const uint64_t fin = stats.mb_kl_n - stats.mb_kl_inf;
                SLT_INF(*this, "mode-biased drift (LLAMA_SPEC_MB_KL): mean KL %.6f nats over %d positions, %d with a token made impossible\n",
                        fin > 0 ? stats.mb_kl_sum / fin : 0.0, (int) stats.mb_kl_n, (int) stats.mb_kl_inf);
            }
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    // Lamplight 0034: LLAMA_SPEC_GATE, the share of drafted words that must be kept for drafting to go on (0 = off)
    float  spec_gate_rate   = 0.0f;
    size_t spec_gate_pauses = 0;
    guppi_guess guess_tune; // Lamplight 0632: LLAMA_SPEC_TUNE=1, how many words to guess a round
    int    spec_tree_width  = 0;     // Lamplight 0262: LLAMA_SPEC_TREE=<guesses a round>, 0 = chains
    bool   spec_tree_logged = false; // the first tree round is logged (every one with tracing)

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // Lamplight 0171: the settings of the first load, so POST /context can bring the picture reader or the guesser back
    common_params params_first;
    bool          have_params_first = false;

    std::vector<uint8_t> expert_keep; // empty = all experts on
    json dials_now = json::array();   // Lamplight dials as they were set, empty = everything at 1

    // Lamplight 0315 live-cvec: the control vector set through POST /control-vector (empty = none set live),
    // kept so a context remade by POST /context or a wake from sleep gets it again
    bool    cvec_live  = false; // true once set or cleared live: it then wins over --control-vector on a remade context
    std::vector<float> cvec_data;
    int32_t cvec_start = -1;
    int32_t cvec_end   = -1;
    json    cvec_now   = nullptr;
    // Lamplight 0616 cvec-refuse: does this model type's graph have places for a control vector, and for the dial
    bool    can_cvec    = false;
    bool    can_refusal = false;

    // Lamplight 0329 refusal-dial: the dial set through POST /context {"refusal": ...} (empty = off), kept so a
    // context remade by POST /context or a wake from sleep gets it again
    std::vector<float> refusal_dirs;   // n_place x n_embd
    std::vector<float> refusal_scales; // n_place
    bool    refusal_gated = true;
    std::vector<float> refusal_thr;    // n_place, Lamplight 0440 (empty = every threshold 0)
    bool    refusal_whole = false;     // Lamplight 0440: "cut": "whole"
    bool    refusal_latch = false;     // Lamplight 0449: "cut": "latch"
    bool    refusal_latch_answer = false; // Lamplight 0449: "latch_in_answer" (off until tested)
    json    refusal_now   = json {{"off", true}};
    server_expert_trace etrace;

    int32_t podds_in_batch = 0; // Lamplight: places scored for prompt_odds in the batch being filled

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    // Lamplight 0268 (LLAMA_SESSION_KEY=1, after FLYX core/session/prefix_cache, Apache-2.0): a request that names its
    // session goes to its own session's slot first, never takes or waits for another session's busy slot
    bool session_keys = false;

    // Lamplight 0270 (LLAMA_SUPERSEDE=1, after FLYX core/exec/scheduler.cpp, Apache-2.0): a new request for the same
    // session whose prompt continues a running or waiting one's (a retry, or a follow-up sent without waiting) ends it
    bool supersede = false;

    // Lamplight 0570: LLAMA_CKPT_FORK, see server_slot::ckpt_fork_pos
    bool ckpt_fork = false;

    // Lamplight 0578 (LLAMA_CKPT_MIN_PIECE=N): a prompt is not cut at a user message when the piece before it, since the
    // prompt's start or the last checkpoint, is shorter than N tokens. The checkpoint would save reading only those few
    // tokens again, and a step of its own can cost as much as a far bigger one (0: always cut)
    int32_t ckpt_min_piece = 0;

    // Lamplight 0269 (after FLYX SchedulerOptions queue_limit / queue_timeout_ms, Apache-2.0): at most queue_limit
    // requests wait for a slot (more: 503 "server busy"), none waits longer than queue_timeout_ms (503). 0 = no limit.
    int     queue_limit      = 0;
    int64_t queue_timeout_ms = 0;
    int64_t t_queue_checked  = 0;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    // Lamplight 0287: GUPPI's live part (LLAMA_GUPPI=1 with LLAMA_GUPPI_RAM=1 and/or LLAMA_GUPPI_GAME=1)
    guppi_live        gup;
    bool              gup_on = false;
    std::thread       gup_thread;
    std::atomic<bool> gup_stop { false };
    int               gup_manual = -1;   // POST /context {"guppi_game": true|false}; -1: GUPPI decides
    common_params     gup_card_params;   // what the brain ran with on the card, for coming back after a game
    json              gup_last = nullptr; // the last thing the live part did
    int               gup_spill_fixes = 0;
    int               gup_driver_gives = 0; // Lamplight 0392
    guppi_steps       gup_steps;           // Lamplight 0287: the step tuner
    llama_context *   gup_steps_ctx = nullptr;
    uint32_t          gup_steps_ub  = 0;
    int               gup_heat_level  = 0; // Lamplight 0287: the heat guard's rest level (0 none, 1 half speed, 2 a fifth)
    int64_t           gup_write_steps = 0;
    int64_t           gup_write_us    = 0;
    bool              gup_pause = true;  // a game pauses replies (LLAMA_GUPPI_GAME=cpu: they go on on the processor)
    std::vector<std::pair<server_slot, std::vector<uint8_t>>> gup_parked; // paused replies and their chat memory

    // a test file holding a number (MiB), or -1
    static double guppi_test_read(const char * key) {
        const char * path = getenv(key);
        if (path == nullptr || *path == '\0') {
            return -2;
        }
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            return -2;
        }
        double v = -1;
        if (fscanf(f, "%lf", &v) != 1) {
            v = -1;
        }
        fclose(f);
        return v;
    }

    // the lowest free memory over the cards, MiB (-1: no card)
    int64_t guppi_card_free_mib() const {
        const double t = guppi_test_read("LLAMA_GUPPI_TEST_CARD_FREE");
        if (t > -2) {
            return (int64_t) t;
        }
        int64_t lo = -1;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto ty = ggml_backend_dev_type(dev);
            if (ty != GGML_BACKEND_DEVICE_TYPE_GPU && ty != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            bool twin = false; // Lamplight 0630: a card that an earlier backend shows too is read once
            for (size_t k = 0; k < i && !twin; k++) {
                twin = guppi_same_card(ggml_backend_dev_get(k), dev);
            }
            if (twin) {
                continue;
            }
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            lo = lo < 0 ? (int64_t) (fr >> 20) : std::min(lo, (int64_t) (fr >> 20));
        }
        return lo;
    }

    // Lamplight 0392: the most card memory the Vulkan driver holds for this process outside our buffers, MiB, over the
    // cards (-1: not Vulkan, or the card can't tell); the test file stands in
    int64_t guppi_driver_mib() const {
        const double t = guppi_test_read("LLAMA_GUPPI_TEST_DRIVER");
        if (t > -2) {
            return (int64_t) t;
        }
        static const auto fn = [] {
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
            return reg ? (int64_t (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_driver_mib") : nullptr;
        }();
        if (fn == nullptr) {
            return -1;
        }
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
        int64_t hi = -1;
        for (size_t i = 0; reg != nullptr && i < ggml_backend_reg_dev_count(reg); i++) {
            hi = std::max(hi, fn((int) i));
        }
        return hi;
    }

    // free card memory now: the test file, else a fresh read of the cards
    int64_t guppi_free_now_mib() const {
        const double tf = guppi_test_read("LLAMA_GUPPI_TEST_FREE");
        return tf > -2 ? (int64_t) tf : guppi_card_free_mib();
    }

    // Lamplight 0335: after a whole-step warm-up (Vulkan) the card's real use shows, so the expert cache is made
    // smaller right at load until the card keeps the live guard's free memory plus headroom, before any prompt
    // (npc Dec 17: the live check fixed it when it had time, 49-72 tok/s writes; when the first prompt came first,
    // the read filled the card and the writes ran at 18-20)
    void guppi_settle_at_load() {
        const char * fs = getenv("LLAMA_WARMUP_FULL_STEP");
        const char * ff = getenv("LLAMA_GUPPI_FREE_FIX");
        if (fs == nullptr || atoi(fs) == 0 || (ff != nullptr && atoi(ff) == 0) || getenv("LLAMA_MOE_CACHE_FILL") == nullptr) {
            return;
        }
        const char * hr = getenv("LLAMA_GUPPI_SETTLE_HEADROOM_MIB");
        const int64_t headroom = hr && atoll(hr) >= 0 ? atoll(hr) : 512;
        for (int i = 0; i < 2; i++) {
            const int64_t free_now = guppi_free_now_mib();
            const int64_t want = (int64_t) llama_live_guard_margin_mib(ctx_tgt) + headroom;
            if (free_now < 0 || free_now >= want) {
                return;
            }
            const char * sp = getenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB");
            const int64_t spare = (sp ? atoll(sp) : 512) + (want - free_now);
#ifdef _WIN32
            _putenv_s("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(spare).c_str());
#else
            setenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(spare).c_str(), 1);
#endif
            json mv = json::object();
            const bool ok = guppi_move(params_base, mv);
            SRV_INF("guppi: after the whole-step warm-up the card has %lld MiB free (wants %lld); the expert cache now leaves %lld MiB free (context made again: %s)\n",
                    (long long) free_now, (long long) want, (long long) spare, ok ? "yes" : "FAILED");
            if (!ok) {
                return;
            }
        }
    }

    double guppi_ram_free_mib() const {
        const double t = guppi_test_read("LLAMA_GUPPI_TEST_RAM_FREE");
        if (t > -2) {
            return t;
        }
        double res = -1, avail = -1, commit = -1;
        llama_host_ram_mib(&res, &avail, &commit);
        return avail;
    }

    // Lamplight 0287: make the context again with next while slots are working. Each working slot's chat memory is
    // copied out of the old context and back into the new one, and the slot itself (its request, sampler, words so
    // far) is kept, so the reply goes on where it was. Drafts start fresh. False (and the old settings back) on failure.
    bool guppi_move(common_params next, json & info, bool park = false) {
        struct carried {
            int                  id;
            std::vector<uint8_t> state;
        };
        std::vector<carried> keep;
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            carried c;
            c.id = slot.id;
            const size_t n = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            c.state.resize(n);
            if (llama_state_seq_get_data_ext(ctx_tgt, c.state.data(), n, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != n) {
                info["why"] = "a working chat's memory couldn't be copied out";
                return false;
            }
            keep.push_back(std::move(c));
        }
        std::vector<server_slot> old = std::move(slots);
        slots.clear();
        common_params prev = params_base;
        const int64_t t0 = ggml_time_us();
        spec.reset();
        spec_init.reset();
        ctx_dft   = nullptr;
        model_dft = nullptr;
        const bool kept = llama_init->keep_model_for_next();
        destroy();
        bool ok = load_model(next);
        if (!ok) {
            // as 0171: the failed try may still hold the brain; let it go first so going back is a context change too
            spec.reset();
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
            if (llama_init) {
                llama_init->keep_model_for_next();
            }
            destroy();
            if (!load_model(prev)) {
                GGML_ABORT("failed to load the brain again after GUPPI's move");
            }
        }
        // put the working slots back, in the new context; or park them (a paused reply waits for the card)
        size_t n_restored = 0, n_lost = 0, n_parked = 0;
        auto put_back = [&](server_slot && s, std::vector<uint8_t> & state) {
            const int id = s.id;
            server_slot & fresh = slots[id];
            s.ctx_tgt = fresh.ctx_tgt;
            s.ctx_dft = fresh.ctx_dft;
            s.mem.init(fresh.ctx_tgt, fresh.ctx_dft);
            s.spec    = fresh.spec;
            s.n_ctx   = fresh.n_ctx;
            s.mctx    = fresh.mctx;
            s.spec_draft.clear();
            s.spec_draft_q.clear();
            s.spec_tree_parents.clear();
            s.spec_tree_words.clear();
            s.spec_i_batch.clear();
            s.spec_ckpt = {};
            s.i_batch = -1;
            lora_refresh(s.lora); // Lamplight 0596
            llama_set_sampler(ctx_tgt, id, nullptr); // host sampling for the rest of this reply
            const size_t got = llama_state_seq_set_data_ext(ctx_tgt, state.data(), state.size(), id, LLAMA_STATE_SEQ_FLAGS_NONE);
            slots[id] = std::move(s);
            if (got != state.size()) {
                n_lost++;
                send_error(slots[id], "GUPPI moved the brain and this chat's memory couldn't be put back; send it again", ERROR_TYPE_SERVER);
                slots[id].release();
            } else {
                n_restored++;
            }
        };
        for (auto & c : keep) {
            if (park) {
                gup_parked.emplace_back(std::move(old[c.id]), std::move(c.state));
                n_parked++;
            } else {
                put_back(std::move(old[c.id]), c.state);
            }
        }
        if (!park && !gup_parked.empty()) {
            for (auto & pk : gup_parked) {
                put_back(std::move(pk.first), pk.second);
            }
            gup_parked.clear();
        }
        info["jobs_paused"] = n_parked;
        info["ok"]          = ok;
        info["seconds"]     = (ggml_time_us() - t0)/1e6;
        info["jobs_kept"]   = n_restored;
        info["jobs_lost"]   = n_lost;
        info["brain_kept"]  = kept && llama_init && llama_init->model_was_kept();
        return ok;
    }

    // Lamplight 0634 (LLAMA_KV_GROW=1, else nothing): a new prompt's length is known before it is read, so a chat memory
    // that starts small grows once for it, not a step at a time in the middle of the read, and gets smaller again when the
    // chats got shorter. A little room for the reply too, so a chat near the edge doesn't stop for it while writing
    void chat_room_tell() {
        int64_t need = 0;
        for (const auto & slot : slots) {
            int64_t n = slot.prompt.n_tokens();
            if (slot.is_processing() && slot.task) {
                const int32_t reply = slot.task->params.n_predict;
                n = std::max<int64_t>(n, slot.task->n_tokens()) + (reply >= 0 ? std::min(reply, 2048) : 2048);
            }
            need += n;
        }
        llama_chat_room(ctx_tgt, (uint32_t) std::clamp<int64_t>(need, 0, llama_n_ctx(ctx_tgt)), true);
    }

    // Lamplight 0287: off the card for a game (to_card false) or back (true)
    void guppi_game_move(bool to_card, const std::string & why) {
        json info = json::object();
        const int64_t free_before = guppi_card_free_mib();
        common_params next;
        if (!to_card) {
            gup_card_params = params_base;
            next = params_base;
            next.n_gpu_layers    = 0;
            next.moe_cache_size  = 0;
            next.no_kv_offload   = true;
            next.fit_params      = false;
            next.mmproj_use_gpu  = false;
            next.speculative.draft.n_gpu_layers = 0;
            // no card backend at all: with op offload a context still made card working memory and a pool for long
            // reads (the desktop check: 4.2 GB stayed on the card "off" it)
            next.devices = { nullptr };
            const int nt = next.cpuparams.n_threads > 0 ? next.cpuparams.n_threads : (int) std::thread::hardware_concurrency();
            const char * gt = getenv("LLAMA_GUPPI_GAME_THREADS");
            next.cpuparams.n_threads = gt && atoi(gt) > 0 ? atoi(gt) : std::max(2, nt/2); // leave the game cores
            std::vector<std::pair<std::string, std::optional<std::string>>> keys_prev;
            context_change_more(json {{"guesser", false}}, next, keys_prev);
        } else {
            next = gup_card_params;
        }
        const bool ok = guppi_move(next, info, !to_card && gup_pause);
        const int64_t free_after = guppi_card_free_mib();
        if (ok && to_card) {
            for (auto & slot : slots) { // requests held during the game go now
                if (!slot.is_processing()) {
                    queue_tasks.pop_deferred_task(slot.id);
                }
            }
        }
        if (ok) {
            gup.in_game = !to_card;
            if (!to_card) {
                gup.released_mib = free_before >= 0 && free_after >= 0 ? std::max<int64_t>(0, free_after - free_before) : 0;
                // the warm tier's pins go too, so the game gets the RAM it needs; GUPPI pins again after
                const llama_warm_pin wp = llama_model_warm_pin(model_tgt, -((int64_t) 1 << 40));
                info["unpinned_mib"] = -wp.changed_mib;
            } else {
                gup.room_since = -1;
            }
            gup.rebase();
            gup.n_low = 0;
        }
        info["to_card"]        = to_card;
        info["why"]            = why;
        info["card_free_before_mib"] = free_before;
        info["card_free_after_mib"]  = free_after;
        SRV_INF("guppi: %s (%s): %s, %.2f s, %d working repl%s kept, %d paused, card free %lld -> %lld MiB\n",
                to_card ? "back on the card" : "off the card for a game", why.c_str(), ok ? "done" : "FAILED, old settings back",
                info.value("seconds", 0.0), info.value("jobs_kept", 0), info.value("jobs_kept", 0) == 1 ? "y" : "ies",
                info.value("jobs_paused", 0),
                (long long) free_before, (long long) free_after);
        gup_last = info;
    }

    // Lamplight 0287: one live step (every LLAMA_GUPPI_TICK_MS, 2000)
    json guppi_tick() {
        guppi_live_in in;
        in.now_ms        = ggml_time_us()/1000;
        const int chats_left = prompt_cache ? prompt_cache->keep_line(256) : 0; // Lamplight 0576: before the experts give RAM back
        in.ram_avail_mib = guppi_ram_free_mib();
        in.card_free_mib = guppi_card_free_mib();
        const llama_warm_pin wp = llama_model_warm_pin(model_tgt, 0);
        in.warm_pinned_mib = wp.pinned_mib;
        in.warm_more     = wp.n_ranked > wp.n_pinned;
        in.manual_game   = gup_manual;
        if (gup.rc_live) { // Lamplight 0386
            const llama_ram_cache_live rc = llama_moe_ram_cache_resize(ctx_tgt, 0);
            in.rc_now_mib = rc.on ? rc.now_mib : -1;
            in.rc_max_mib = rc.on ? rc.max_mib : -1;
        }
        if (gup.pin_live) { // Lamplight 0423
            const llama_pin_live pl = llama_pin_experts_live(ctx_tgt, 0);
            // a table under 1 MiB still counts (tiny brains in the tests)
            in.pin_home_mib   = !pl.on ? -1 : pl.home_mib > 0 ? pl.home_mib : pl.n_pieces > pl.n_mapped && pl.stuck_mib == 0 ? 1 : 0;
            in.pin_mapped_mib = !pl.on ?  0 : pl.n_mapped > 0 ? std::max<int64_t>(1, pl.mapped_mib) : 0;
            in.pin_ready      = pl.on && pl.ready;
        }
        in.heat_c        = gup.heat ? guppi_heat_c() : -1;
        in.write_steps   = gup_write_steps;
        in.write_ms      = gup_write_us / 1000.0;
        if (const double f = guppi_test_read("LLAMA_GUPPI_TEST_SLOW"); f > 0) {
            in.write_ms *= f; // tests only: steps look this many times slower (a throttling card)
        }
        gup_write_steps  = 0;
        gup_write_us     = 0;
        in.on_card       = !gup.in_game;
        for (auto & slot : slots) {
            in.busy = in.busy || slot.is_processing();
        }
        const guppi_live_out out = gup.tick(in);
        json did = json::object();
        if (chats_left > 0) {
            did["saved_chats_left"] = chats_left;
        }
        {
            // strain drops the step tuner to the tiny step for a while (heat, the card's edge, a spill)
            llama_live_guard_state st = {};
            llama_live_guard_get(ctx_tgt, &st);
            const char * sl = getenv("LLAMA_GUPPI_SPILL_MIB");
            const int64_t limit = sl && atoll(sl) > 0 ? atoll(sl) : 256;
            const bool strain = out.heat_level > 0 || (st.on && (st.hot || st.spill_mib > limit));
            if (strain && gup_steps.on && (gup_steps.cur != gup_steps.lo || gup_steps.settled)) {
                gup_steps.strain(in.now_ms, 30000);
                SRV_INF("guppi: step tuner: strain (%s), reading at step %u for 30 s, then ramping again\n",
                        out.heat_level > 0 ? "heat" : st.hot ? "the card is slowed" : "spill", gup_steps.lo);
                did["step_strain"] = true;
            }
        }
        if (out.heat_level != gup_heat_level) {
            SRV_INF("guppi: heat level %d -> %d (%s; %.0f C, step %.1f ms, best %.1f ms)%s\n", gup_heat_level, out.heat_level,
                    gup.heat_why.c_str(), in.heat_c, gup.last_step_ms, gup.best_step_ms,
                    out.heat_level == 0 ? ": full speed" : out.heat_level == 1 ? ": resting between steps, half speed" : ": resting 4x between steps");
            did["heat_level"] = out.heat_level;
            did["heat_c"]     = in.heat_c;
            gup_heat_level    = out.heat_level;
        }
        // the card spilled into shared RAM (Windows; the live guard reads it): the expert cache gave the working memory
        // too little room. Keep that much more free and make the context again, while nothing works (at most twice).
        if (!gup.in_game && !in.busy && gup_spill_fixes < 2 && getenv("LLAMA_MOE_CACHE_FILL") != nullptr) {
            int64_t spill = -1;
            int64_t away = -1; // Lamplight 0572: card memory that landed in the PC's RAM though the card had room
            const double ts = guppi_test_read("LLAMA_GUPPI_TEST_SPILL");
            if (ts > -2) {
                spill = (int64_t) ts;
            } else {
                llama_live_guard_state st = {};
                llama_live_guard_get(ctx_tgt, &st);
                spill = st.on ? st.spill_mib : -1;
                away  = st.on ? st.away_mib : -1;
            }
            const double ta = guppi_test_read("LLAMA_GUPPI_TEST_AWAY");
            if (ta > -2) {
                away = (int64_t) ta;
            }
            const char * sl = getenv("LLAMA_GUPPI_SPILL_MIB");
            const int64_t limit = sl && atoll(sl) > 0 ? atoll(sl) : 256;
            // Lamplight 0335: a card short of its kept free memory while nothing works counts too (Vulkan, npc Dec 17:
            // the card filled to 0-230 MiB free at the first whole step, with no spill yet); the test key stands in
            int64_t short_mib = 0;
            const char * ff = getenv("LLAMA_GUPPI_FREE_FIX");
            if (spill <= limit && (ff == nullptr || atoi(ff) != 0)) {
                const int64_t free_now = guppi_free_now_mib();
                const int64_t keep = (int64_t) llama_live_guard_margin_mib(ctx_tgt);
                if (spill <= limit && free_now >= 0 && keep > 0 && free_now < keep) {
                    short_mib = keep - free_now;
                }
            }
            // a card with room to spare didn't spill: on Vulkan under Windows the host-side buffers count as shared
            // memory (~450 MiB on the desktop right after load, Dec 17, with 1-2 GB of the card free)
            if (spill > limit) {
                const int64_t free_now = guppi_free_now_mib();
                const int64_t keep = (int64_t) llama_live_guard_margin_mib(ctx_tgt);
                if (free_now >= 0 && free_now >= keep + 512) {
                    spill = 0;
                }
            }
            if (spill <= limit && short_mib == 0 && away > limit) { // making it again is the cure, more free memory isn't
                gup_spill_fixes++;
                json mv = json::object();
                const bool ok = guppi_move(params_base, mv);
                did["away_mib"] = away;
                did["remade"]   = ok;
                SRV_INF("guppi: %lld MiB meant for the card sat in the PC's RAM; context made again: %s\n", (long long) away, ok ? "yes" : "FAILED");
                gup.rebase();
                gup_last = did;
                return did;
            }
            if (spill > limit || short_mib > 0) {
                const char * sp = getenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB");
                const int64_t spare = (sp ? atoll(sp) : 512) + (spill > limit ? spill : short_mib) + 256;
#ifdef _WIN32
                _putenv_s("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(spare).c_str());
#else
                setenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(spare).c_str(), 1);
#endif
                gup_spill_fixes++;
                json mv = json::object();
                const bool ok = guppi_move(params_base, mv);
                did["spill_mib"]   = spill;
                did["short_mib"]   = short_mib;
                did["spare_mib"]   = spare;
                did["remade"]      = ok;
                did["moe_cache_mib_now"] = params_base.moe_cache_size >> 20;
                if (spill > limit) {
                    SRV_INF("guppi: the card spilled %lld MiB into shared RAM; the expert cache now leaves %lld MiB free (context made again: %s)\n",
                            (long long) spill, (long long) spare, ok ? "yes" : "FAILED");
                } else {
                    SRV_INF("guppi: the card was %lld MiB short of the free memory it keeps; the expert cache now leaves %lld MiB free (context made again: %s)\n",
                            (long long) short_mib, (long long) spare, ok ? "yes" : "FAILED");
                }
                gup.rebase();
                gup_last = did;
                return did;
            }
        }
        // Lamplight 0392 guppi-vk-driver-share: on Vulkan the driver takes 1-3.5 GB of the card outside every buffer of ours,
        // once, early in the first long read (npc Dec 21, 0385 trace; Windows NVIDIA), so the fill leaves 0383's spare free
        // for it. Once that share is in (LLAMA_GUPPI_VK_DRIVER_SEEN_MIB, 1536) and the card has more free than it keeps
        // plus headroom plus what the share may still grow by (up to LLAMA_GUPPI_VK_DRIVER_MAX_MIB, 3584), the rest goes
        // back to the expert cache while nothing works (context made again). If the share was gone after that, the old
        // spare comes back at once. Once a load. LLAMA_GUPPI_VK_DRIVER_GIVE=0 off. Tests: LLAMA_GUPPI_TEST_DRIVER (a file).
        if (!gup.in_game && !in.busy && gup_driver_gives == 0 && getenv("LLAMA_MOE_CACHE_FILL") != nullptr &&
            getenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB") != nullptr) {
            const char * dg = getenv("LLAMA_GUPPI_VK_DRIVER_GIVE");
            const int64_t share = (dg && atoi(dg) == 0) ? -1 : guppi_driver_mib();
            const char * ss = getenv("LLAMA_GUPPI_VK_DRIVER_SEEN_MIB");
            const char * sm = getenv("LLAMA_GUPPI_VK_DRIVER_MAX_MIB");
            const int64_t seen = ss && atoll(ss) > 0 ? atoll(ss) : 1536;
            const int64_t most = sm && atoll(sm) > 0 ? atoll(sm) : 3584;
            if (share >= seen) {
                const int64_t free_now = guppi_free_now_mib();
                const int64_t keep     = (int64_t) llama_live_guard_margin_mib(ctx_tgt);
                const char * hr = getenv("LLAMA_GUPPI_SETTLE_HEADROOM_MIB");
                const int64_t headroom = hr && atoll(hr) >= 0 ? atoll(hr) : 512;
                const int64_t give = free_now - keep - headroom - std::max<int64_t>(0, most - share);
                const int64_t spare = atoll(getenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB"));
                const int64_t spare_new = std::max<int64_t>(512, spare - give);
                gup_driver_gives = 1;
                if (free_now >= 0 && give >= 512 && spare - spare_new >= 512) {
                    auto set_spare = [](int64_t v) {
#ifdef _WIN32
                        _putenv_s("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(v).c_str());
#else
                        setenv("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(v).c_str(), 1);
#endif
                    };
                    set_spare(spare_new);
                    json mv = json::object();
                    bool ok = guppi_move(params_base, mv);
                    const int64_t share_after = guppi_driver_mib();
                    SRV_INF("guppi: the driver holds %lld MiB of the card outside our buffers and the card has %lld MiB free; the expert cache "
                            "now leaves %lld MiB free, not %lld (context made again: %s; the driver holds %lld MiB after)\n",
                            (long long) share, (long long) free_now, (long long) spare_new, (long long) spare, ok ? "yes" : "FAILED",
                            (long long) share_after);
                    did["driver_mib"]       = share;
                    did["driver_after_mib"] = share_after;
                    did["driver_give_mib"]  = spare - spare_new;
                    did["spare_mib"]        = spare_new;
                    did["remade"]           = ok;
                    if (ok && share_after >= 0 && share_after < seen) {
                        // the share went with the old context: it would come again with less room, so the old spare is back
                        set_spare(spare);
                        json mv2 = json::object();
                        ok = guppi_move(params_base, mv2);
                        SRV_INF("guppi: the driver's share went with the old context; the expert cache leaves %lld MiB free again (context made again: %s)\n",
                                (long long) spare, ok ? "yes" : "FAILED");
                        did["spare_mib"] = spare;
                        did["driver_undone"] = true;
                    }
                    did["moe_cache_mib_now"] = params_base.moe_cache_size >> 20;
                    gup.rebase();
                    gup_last = did;
                    return did;
                }
            }
        }
        if (out.rc_mib != 0) { // Lamplight 0386
            const llama_ram_cache_live rc = llama_moe_ram_cache_resize(ctx_tgt, out.rc_mib);
            did["ram_cache_changed_mib"] = rc.changed_mib;
            did["ram_cache_mib"]         = rc.now_mib;
        }
        if (out.pin_live_mib != 0) { // Lamplight 0423
            const llama_pin_live pl = llama_pin_experts_live(ctx_tgt, out.pin_live_mib);
            did["pin_moved_mib"]  = pl.changed_mib;
            did["pin_home_mib"]   = pl.home_mib;
            did["pin_mapped_mib"] = pl.mapped_mib;
            did["pin_mapped_tables"] = pl.n_mapped;
            if (pl.copying) {
                did["pin_copying"] = true; // 0498: tables are being read back
            }
            if (pl.stuck_mib > 0) {
                did["pin_stuck_mib"] = pl.stuck_mib;
            }
            if (pl.changed_mib == 0 && pl.why[0]) {
                did["pin_why"] = pl.why;
            }
            if (out.pin_live_mib < 0 && pl.changed_mib < 0) {
                const llama_ram_trim tr = llama_model_trim_ram(model_tgt, true); // the probe pages and any read since go too
                did["trimmed_mib"] = std::max(0.0, tr.resident_mib_before - tr.resident_mib_after);
            }
        }
        if (out.unpin_mib > 0) {
            const llama_warm_pin r = llama_model_warm_pin(model_tgt, -out.unpin_mib);
            did["unpinned_mib"] = -r.changed_mib;
        }
        if (out.pin_mib > 0) {
            const llama_warm_pin r = llama_model_warm_pin(model_tgt, out.pin_mib);
            did["pinned_mib"] = r.changed_mib;
        }
        if (out.trim) {
            const llama_ram_trim tr = llama_model_trim_ram(model_tgt, !gup.in_game);
            did["trimmed_mib"] = std::max(0.0, tr.resident_mib_before - tr.resident_mib_after);
            if (tr.asked_mib == 0 && !gup.ram) {
                gup.trim_live = false; // 0387: nothing of this brain is read through the map (pinned, or all on the card)
                did["trim_why"] = tr.why;
            }
        }
        if (out.game_start || out.game_end) {
            guppi_game_move(out.game_end, out.why);
            did["game_move"] = gup_last;
        }
        if (!did.empty()) {
            did["why"] = out.why;
            SRV_INF("guppi: %s\n", did.dump().c_str());
            gup_last = did;
        }
        return did;
    }

    json guppi_json() {
        json j = json::object();
        j["plan"] = guppi_plan_json();
        j["live"] = gup.to_json();
        j["live"]["on"] = gup_on;
        j["live"]["manual_game"] = gup_manual;
        j["live"]["card_free_mib"] = guppi_card_free_mib();
        j["live"]["ram_free_mib_now"] = guppi_ram_free_mib();
        const llama_warm_pin wp = llama_model_warm_pin(model_tgt, 0);
        j["live"]["warm_pinned_mib"] = wp.pinned_mib;
        j["live"]["warm_pinned"] = wp.n_pinned;
        j["live"]["warm_ranked"] = wp.n_ranked;
        {
            const llama_ram_cache_live rc = llama_moe_ram_cache_resize(ctx_tgt, 0); // Lamplight 0386
            j["live"]["ram_cache_mib"]     = rc.on ? rc.now_mib : -1;
            j["live"]["ram_cache_max_mib"] = rc.on ? rc.max_mib : -1;
        }
        if (const llama_moe_focus_state fs = llama_moe_focus_get(ctx_tgt); fs.on) { // Lamplight 0527
            j["live"]["focus"] = {
                {"learning",   fs.learning},
                {"tokens",     fs.tokens},
                {"choices",    fs.rounds},
                {"kept",       fs.n_kept},
                {"streamed",   fs.n_streamed},
                {"stopped",    fs.n_stopped},
                {"given_up",   fs.loss},
            };
        }
        j["live"]["guess"] = guess_tune.to_json(); // Lamplight 0632
        j["live"]["prompt_reuse"] = params_base.n_cache_reuse; // Lamplight 0633
        j["live"]["last"] = gup_last;
        j["live"]["steps"] = gup_steps.to_json(ggml_time_us()/1000);
        return j;
    }

    void guppi_start() {
        if (!guppi_enabled() || gup_on) {
            return;
        }
        gup.init_from_env();
        // Lamplight 0576 guppi-chats-line: saved chats keep GUPPI's free RAM too, not only the 512 MiB floor of 0121
        // (desktop 5070 Ti, Dec 26, four chats: 16 saved chats took free RAM to 1.2 GB). LLAMA_GUPPI_CHATS_LINE=0 off
        if (const char * cl = getenv("LLAMA_GUPPI_CHATS_LINE"); prompt_cache && gup.ram_free_mib > 0 && (cl == nullptr || strcmp(cl, "0") != 0)) {
            prompt_cache->ram_line_mib = gup.ram_free_mib;
            SRV_INF("guppi: the oldest saved chats leave RAM while less than %.0f MiB is free (LLAMA_GUPPI_CHATS_LINE=0 off)\n", gup.ram_free_mib);
        }
        if (const char * gm = getenv("LLAMA_GUPPI_GAME"); gm != nullptr && strcmp(gm, "cpu") == 0) {
            gup.game  = true;
            gup_pause = false;
        }
        const bool spill_watch = getenv("LLAMA_MOE_CACHE_FILL") != nullptr; // GUPPI filled the card: watch for spill
        if (!gup.ram && !gup.game && !spill_watch && !gup.heat && !gup.rc_live && !gup.trim_live && !gup.pin_live) {
            return;
        }
        gup_on = true;
        const char * te = getenv("LLAMA_GUPPI_TICK_MS");
        const int64_t every = te && atoll(te) > 0 ? atoll(te) : 2000;
        SRV_INF("guppi: live every %lld ms:%s%s\n", (long long) every,
                gup.ram  ? (" keeps " + std::to_string((int) gup.ram_free_mib) + " MiB of RAM free (unpins, pins, trims)").c_str() :
                gup.rc_live ? (" keeps " + std::to_string((int) gup.ram_free_mib) + " MiB of RAM free (the RAM cache gives RAM back and takes it again)").c_str() :
                gup.trim_live ? (" keeps " + std::to_string((int) gup.ram_free_mib) + " MiB of RAM free (mapped expert pages go back)").c_str() : "",
                gup.game ? (gup_pause ? " gives the card back to a game (replies pause)" : " gives the card back to a game (replies go on on the processor)") : "");
        if (spill_watch) {
            SRV_INF("%s", "guppi: watches the card for spill into shared RAM\n");
            guppi_settle_at_load();
        }
        if (gup.heat) {
            const double c = guppi_heat_c();
            SRV_INF("guppi: heat guard on: rests between steps from %.0f C (more from %.0f C) or when writing falls under %.0f%% of its best; %s\n",
                    gup.heat_hot_c, gup.heat_stop_c, 100*gup.heat_slow,
                    c >= 0 ? ("reading " + std::to_string((int) c) + " C now").c_str() : "no temperature readable here (speed watch only; LLAMA_GUPPI_HEAT_FILE can feed one)");
        }
        gup_thread = std::thread([this, every]() {
            while (!gup_stop.load()) {
                for (int64_t waited = 0; waited < every && !gup_stop.load(); waited += 50) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                if (gup_stop.load() || queue_tasks.is_sleeping()) {
                    continue;
                }
                server_task task(SERVER_TASK_TYPE_CONTEXT);
                task.id = queue_tasks.get_new_id();
                task.context_change = json {{"guppi_tick", true}};
                queue_tasks.post(std::move(task));
            }
        });
    }

    void guppi_stop() {
        gup_stop = true;
        if (gup_thread.joinable()) {
            gup_thread.join();
        }
    }

    void destroy() {
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // Lamplight 0017: Lamplight keys that are read when a context is made, so POST /context can change them
    static constexpr const char * CONTEXT_KEYS[] = {
        "LLAMA_KV_SPLIT", "LLAMA_MOE_CACHE_LEND", "LLAMA_MOE_CACHE_LEND_BEHIND", "LLAMA_MOE_CACHE_READ_LAYERS",
        "LLAMA_MOE_CACHE_CPU_READ", "LLAMA_MOE_CACHE_LEARN", "LLAMA_MOE_CACHE_LEARN_MARGIN",
        "LLAMA_KQ_MASK_BUILD", "LLAMA_KQ_MASK_POS", "LLAMA_SPEC_GATE",
    };

    static void context_key_put(const std::string & name, const std::optional<std::string> & value) {
#ifdef _WIN32
        _putenv_s(name.c_str(), value ? value->c_str() : ""); // an empty value removes it on Windows
#else
        if (value) {
            setenv(name.c_str(), value->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }

    static void context_keys_set(const std::vector<std::pair<std::string, std::optional<std::string>>> & keys) {
        for (const auto & [name, value] : keys) {
            context_key_put(name, value);
        }
    }

    static json context_keys_now() {
        json j = json::object();
        for (const char * k : CONTEXT_KEYS) {
            if (const char * v = getenv(k); v != nullptr && *v != '\0') {
                j[k] = v;
            }
        }
        return j;
    }

    // reads n_batch, n_ubatch, cache_type_k/v, moe_cache_cpu_share and engine_keys from a POST /context body into next;
    // sets the keys now and fills keys_prev with what they were, to put back if the new context fails
    std::string context_change_more(const json & c, common_params & next,
            std::vector<std::pair<std::string, std::optional<std::string>>> & keys_prev) const {
        auto type_of = [](const std::string & s, ggml_type & t) {
            for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
                const char * n = ggml_type_name((ggml_type) i);
                if (n != nullptr && s == n) {
                    t = (ggml_type) i;
                    return true;
                }
            }
            return false;
        };
        if (c.contains("n_batch")) {
            next.n_batch = c.at("n_batch").get<int32_t>();
            if (next.n_batch < 1) {
                return "n_batch must be 1 or more";
            }
        }
        if (c.contains("n_ubatch")) {
            next.n_ubatch = c.at("n_ubatch").get<int32_t>();
            if (next.n_ubatch < 1) {
                return "n_ubatch must be 1 or more";
            }
        }
        if (next.n_ubatch > next.n_batch) {
            next.n_batch = next.n_ubatch; // as at start: the step is never bigger than the batch
        }
        for (const char * which : { "cache_type_k", "cache_type_v" }) {
            if (c.contains(which)) {
                ggml_type & t = std::string(which) == "cache_type_k" ? next.cache_type_k : next.cache_type_v;
                if (!c.at(which).is_string() || !type_of(c.at(which).get<std::string>(), t)) {
                    return std::string(which) + " must be a cache type such as f16, q8_0 or q4_0";
                }
            }
        }
        if (c.contains("moe_cache_cpu_share")) {
            const float s = c.at("moe_cache_cpu_share").get<float>();
            if (!(s >= 0.0f && s <= 1.0f)) {
                return "moe_cache_cpu_share must be between 0 and 1";
            }
            next.moe_cache_cpu_share = s;
        }
        if (c.contains("engine_keys")) {
            const json & k = c.at("engine_keys");
            if (!k.is_object()) {
                return "engine_keys must be an object of key: value (null removes the key)";
            }
            for (const auto & [name, value] : k.items()) {
                if (std::find_if(std::begin(CONTEXT_KEYS), std::end(CONTEXT_KEYS), [&](const char * x) { return name == x; }) == std::end(CONTEXT_KEYS)) {
                    return "engine_keys: " + name + " can't be changed here";
                }
                if (!value.is_null() && !value.is_string() && !value.is_number()) {
                    return "engine_keys: " + name + " must be a string, a number or null";
                }
            }
            for (const auto & [name, value] : k.items()) {
                const char * old = getenv(name.c_str());
                keys_prev.emplace_back(name, old != nullptr ? std::optional<std::string>(old) : std::nullopt);
                context_key_put(name, value.is_null() ? std::nullopt :
                        std::optional<std::string>(value.is_string() ? value.get<std::string>() : value.dump()));
            }
        }
        // Lamplight 0171: settings that belong to the context (or sit beside the brain), so a switch keeps the brain
        // loaded: flash attention, where the KV lives, the picture reader and the guesser. Nothing changes unless
        // the body names them.
        if (c.contains("flash_attn")) {
            const json & f = c.at("flash_attn");
            const std::string v = f.is_boolean() ? (f.get<bool>() ? "on" : "off") : f.is_string() ? f.get<std::string>() : "";
            if (v == "on") {
                next.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (v == "off") {
                next.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else if (v == "auto") {
                next.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else {
                return "flash_attn must be on, off or auto";
            }
        }
        if (c.contains("kv_on_card")) {
            if (!c.at("kv_on_card").is_boolean()) {
                return "kv_on_card must be true or false";
            }
            next.no_kv_offload = !c.at("kv_on_card").get<bool>();
        }
        // a squeezed V cache is read only by flash attention: say so here rather than fail the switch
        if (next.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(next.cache_type_v)) {
            return "flash_attn off needs cache_type_v f16, bf16 or f32 (a squeezed V cache is read only by flash attention)";
        }
        if (c.contains("picture_reader")) {
            if (!c.at("picture_reader").is_boolean()) {
                return "picture_reader must be true or false";
            }
            if (!c.at("picture_reader").get<bool>()) {
                next.mmproj.path.clear();
            } else if (params_first.mmproj.path.empty()) {
                return "picture_reader: this brain was started without a picture reader (--mmproj)";
            } else {
                next.mmproj = params_first.mmproj;
            }
        }
        if (c.contains("guesser")) {
            if (!c.at("guesser").is_boolean()) {
                return "guesser must be true or false";
            }
            const bool first_mtp = std::find(params_first.speculative.types.begin(), params_first.speculative.types.end(),
                                             COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_first.speculative.types.end();
            // the MTP head's weights stay loaded either way: they are part of the brain's placement, and dropping
            // them would load the whole brain again
            next.load_mtp = params_first.load_mtp || first_mtp;
            if (!c.at("guesser").get<bool>()) {
                next.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
                next.speculative.draft.mparams = common_params_model();
            } else {
                next.speculative.types         = params_first.speculative.types;
                next.speculative.draft.mparams = params_first.speculative.draft.mparams;
            }
        }
        return "";
    }

    // Lamplight 0171: {"device": "CUDA0", "layers": [30, 31]}; no device = the first card. An empty list sends every
    // live-moved layer home.
    static std::string card_layers_parse(const json & j, ggml_backend_dev_t & dev, std::vector<int> & layers) {
        if (!j.is_object() || !j.contains("layers") || !j.at("layers").is_array()) {
            return "card_layers must be {\"device\": \"CUDA0\", \"layers\": [numbers]}";
        }
        if (j.contains("device")) {
            if (!j.at("device").is_string()) {
                return "card_layers.device must be a device name such as CUDA0 or Vulkan0";
            }
            dev = ggml_backend_dev_by_name(j.at("device").get<std::string>().c_str());
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                return "card_layers.device: no card named " + j.at("device").get<std::string>();
            }
        } else {
            for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; i++) {
                if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    dev = ggml_backend_dev_get(i);
                }
            }
            if (dev == nullptr) {
                return "card_layers: there is no card";
            }
        }
        for (const auto & v : j.at("layers")) {
            if (!v.is_number_integer() || v.get<int>() < 0) {
                return "card_layers.layers must be layer numbers (0 or more)";
            }
            if (std::find(layers.begin(), layers.end(), v.get<int>()) == layers.end()) {
                layers.push_back(v.get<int>());
            }
        }
        return "";
    }

    // moves layers between the card and home on the kept brain (no context alive). A move that fails is undone,
    // with every other move of this request, and the reason is given back; the rest of the switch goes on.
    static json card_layers_apply(llama_model * model, ggml_backend_dev_t dev, const std::vector<int> & want) {
        json out = json::object();
        if (model == nullptr) {
            out["error"] = "the brain could not stay loaded, so no layers moved";
            return out;
        }
        const int64_t t0 = ggml_time_us();
        const int n_layer = llama_model_n_layer(model);
        std::vector<std::pair<int, ggml_backend_dev_t>> undo; // what to put back if a move fails
        int64_t up = 0, home = 0;
        std::string err;
        for (int il = 0; il < n_layer && err.empty(); il++) { // homes first: they free room
            ggml_backend_dev_t now = llama_model_layer_moved_to(model, il);
            const bool wanted = std::find(want.begin(), want.end(), il) != want.end();
            if (now != nullptr && (!wanted || now != dev)) {
                char e[256] = "";
                const int64_t n = llama_model_layer_place(model, il, nullptr, e, sizeof(e));
                if (n < 0) {
                    err = e;
                } else {
                    home += n;
                    undo.emplace_back(il, now);
                }
            }
        }
        for (int il : want) {
            if (!err.empty()) {
                break;
            }
            if (il >= n_layer) {
                err = "layer " + std::to_string(il) + " is not in this brain (it has " + std::to_string(n_layer) + ")";
                break;
            }
            if (llama_model_layer_moved_to(model, il) == dev) {
                continue;
            }
            char e[256] = "";
            const int64_t n = llama_model_layer_place(model, il, dev, e, sizeof(e));
            if (n < 0) {
                err = e;
            } else if (n > 0) {
                up += n;
                undo.emplace_back(il, nullptr);
            }
        }
        if (!err.empty()) {
            for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
                char e[256] = "";
                if (llama_model_layer_place(model, it->first, nullptr, e, sizeof(e)) >= 0 && it->second != nullptr) {
                    llama_model_layer_place(model, it->first, it->second, e, sizeof(e));
                }
            }
            out["error"] = err + " (no layers moved)";
            SRV_WRN("card layers: %s, no layers moved\n", err.c_str());
        }
        out["device"]      = ggml_backend_dev_name(dev);
        out["mib_up"]      = err.empty() ? up >> 20 : 0;
        out["mib_home"]    = err.empty() ? home >> 20 : 0;
        out["seconds"]     = (ggml_time_us() - t0)/1e6;
        if (err.empty()) {
            SRV_INF("card layers: %lld MiB up, %lld MiB home in %.2f s\n", (long long) (up >> 20), (long long) (home >> 20),
                    (ggml_time_us() - t0)/1e6);
        }
        return out;
    }

    json card_layers_now() const {
        json j = json::array();
        if (model_tgt == nullptr) {
            return j;
        }
        for (int il = 0; il < llama_model_n_layer(model_tgt); il++) {
            if (ggml_backend_dev_t d = llama_model_layer_moved_to(model_tgt, il)) {
                j.push_back({{"layer", il}, {"device", ggml_backend_dev_name(d)}});
            }
        }
        return j;
    }

    // layers with weights still in RAM, and how much each would copy onto a card
    json layers_in_ram_now() const {
        json j = json::array();
        if (model_tgt == nullptr) {
            return j;
        }
        for (int il = 0; il < llama_model_n_layer(model_tgt); il++) {
            if (llama_model_layer_moved_to(model_tgt, il) != nullptr) {
                continue;
            }
            const size_t n = llama_model_layer_host_bytes(model_tgt, il);
            if (n > 0) {
                j.push_back({{"layer", il}, {"mib", (n + (1 << 20) - 1) >> 20}});
            }
        }
        return j;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        if (!have_params_first) { // Lamplight 0171: what the brain was started with, for POST /context to go back to
            params_first      = params;
            have_params_first = true;
        }
        spec_gate_rate = 0.0f; // Lamplight 0017: a context change may have turned the key off
        if (const char * g = getenv("LLAMA_SPEC_GATE"); g != nullptr && *g != '\0') {
            const float v = (float) atof(g);
            if (v > 0.0f && v < 1.0f) {
                spec_gate_rate = v;
                SRV_INF("drafts pause while fewer than %.0f%% of drafted words are kept (LLAMA_SPEC_GATE)\n", 100.0f*v);
            } else {
                SRV_WRN("!!! LLAMA_SPEC_GATE=%s NOT USED: it must be between 0 and 1\n", g);
            }
        }
        // Lamplight 0120: the mode-biased accept works where drafts are checked by rejection: a drafter that
        // samples (--spec-draft-sampling probabilistic) and a temperature above 0
        if (const char * m = getenv("LLAMA_SPEC_MB"); m != nullptr && *m != '\0') {
            if (!common_sampler_mb_enabled()) {
                SRV_WRN("!!! LLAMA_SPEC_MB=%s NOT USED: it must be 1\n", m);
            } else if (!params.speculative.draft.probabilistic) {
                SRV_WRN("%s", "!!! LLAMA_SPEC_MB=1 NOT USED: it needs --spec-draft-sampling probabilistic\n");
            } else {
                SRV_INF("%s", "mode-biased accept on (LLAMA_SPEC_MB): a rejected draft token is kept when the brain rates it at least as likely as its replacement; this changes words\n");
            }
        }
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        // Lamplight: room for the places a batch scores for prompt_odds, on top of the usual outputs
        params_base.prompt_odds_max = std::min(std::max(0, params_base.prompt_odds_max), params_base.n_batch);
        params_base.n_outputs_max += params_base.prompt_odds_max;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        // Lamplight 0616 cvec-refuse: a control vector or the dial on a model type whose graph has no place for them
        // would change nothing, so say so instead of taking it
        can_cvec    = common_can_control_vector(ctx_tgt);
        can_refusal = can_cvec || llama_adapter_cvec_has_place(ctx_tgt, 0) || llama_adapter_cvec_has_place(ctx_tgt, 1);
        if (!params_base.control_vectors.empty() && !can_cvec) {
            SRV_ERR("--control-vector: %s\n", cvec_cannot("a control vector").c_str());
            return false;
        }
        if (params_base.live_cvec && !can_cvec) {
            SRV_WRN("--live-control-vector: %s; POST /control-vector will answer an error\n", cvec_cannot("a control vector").c_str());
        }
        if (params_base.refusal_dial && !can_refusal) {
            SRV_WRN("--refusal-dial: %s; POST /context {\"refusal\"} will answer an error\n", cvec_cannot("the refusal dial").c_str());
        }

        vocab = llama_model_get_vocab(model_tgt);

        // Lamplight 0315 live-cvec: a context made again keeps the control vector that was set live
        if (cvec_live && cvec_data.empty()) {
            llama_set_adapter_cvec(ctx_tgt, nullptr, 0, llama_model_n_embd(model_tgt), -1, -1);
        } else if (cvec_live) {
            const int32_t n_embd_now = llama_model_n_embd(model_tgt);
            if (cvec_data.size() != (size_t) n_embd_now * (llama_model_n_layer(model_tgt) - 1) ||
                llama_set_adapter_cvec(ctx_tgt, cvec_data.data(), cvec_data.size(), n_embd_now, cvec_start, cvec_end) != 0) {
                SRV_WRN("%s", "the live control vector does not fit the new context, it is cleared\n");
                llama_set_adapter_cvec(ctx_tgt, nullptr, 0, n_embd_now, -1, -1);
                cvec_data.clear();
                cvec_now = nullptr;
            }
        }

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        // Lamplight 0287: buffers bigger than the card spill into shared RAM without a word (Dec 6: 18.9 GB on a
        // 16 GB card with --fit off, 2.2 tok/s). Always warned; refused with GUPPI or LLAMA_CARD_OVER=refuse.
        if (!guppi_card_check(ctx_tgt, ctx_dft, !has_draft)) {
            return false;
        }

        // Lamplight 0329 refusal-dial: a context made again keeps the dial that was set live
        if (!refusal_dirs.empty() && refusal_apply() != 0) {
            SRV_WRN("%s", "the refusal dial does not fit the new context, it is turned off\n");
            refusal_dirs.clear();
            refusal_scales.clear();
            refusal_thr.clear();
            refusal_latch = false;
            refusal_apply();
            refusal_now = json {{"off", true}};
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        // Lamplight 0633: prompt reuse is GUPPI's too, unless --cache-reuse says it. When something is taken out of the middle of a
        // prompt (an app that drops old messages to make room), the pieces of 256 tokens and more after it that were read before are
        // moved to their new place instead of read again (llama.cpp's --cache-reuse; Lightsmith and Bob passed it). Only where
        // a piece can be moved whole: not for brains with a delta-net or other running memory, whose state can't be cut in the
        // middle, nor with a sliding window or the picture reader. LLAMA_GUPPI_REUSE=0 off, =N sets the shortest piece.
        if (guppi_enabled() && params_base.n_cache_reuse == 0 && !params_base.is_by_hand("--cache-reuse") && mctx == nullptr &&
                llama_memory_can_shift(llama_get_memory(ctx_tgt)) && !llama_model_is_recurrent(model_tgt) && !llama_model_is_hybrid(model_tgt) &&
                llama_model_n_swa(model_tgt) == 0) {
            const char * e = getenv("LLAMA_GUPPI_REUSE");
            const int    n = e && *e ? atoi(e) : 256;
            char arch[64] = "";
            llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch));
            if (n > 0 && strcmp(arch, "qwen4exp") != 0) { // Qwen 4's picks of cells hang on where they were read
                params_base.n_cache_reuse = n;
                SRV_INF("guppi: prompt pieces of %d tokens and more that were read before are moved, not read again (LLAMA_GUPPI_REUSE=0 off)\n", n);
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        {
            const char * v = getenv("LLAMA_SESSION_KEY");
            session_keys = v && atoi(v) > 0;
            if (session_keys) {
                SRV_INF("%s", "session keys on (LLAMA_SESSION_KEY): a request that names its session keeps a slot of its own\n");
            }
        }
        {
            const char * v = getenv("LLAMA_CKPT_FORK");
            ckpt_fork = v && atoi(v) > 0;
            if (ckpt_fork) {
                SRV_INF("%s", "a context checkpoint is saved where a prompt parts from the one before it (LLAMA_CKPT_FORK)\n");
            }
        }
        {
            const char * v = getenv("LLAMA_CKPT_MIN_PIECE");
            ckpt_min_piece = v ? std::max(0, atoi(v)) : 0;
            if (ckpt_min_piece > 0) {
                SRV_INF("a prompt is not cut for a context checkpoint less than %d tokens after the last one (LLAMA_CKPT_MIN_PIECE)\n", ckpt_min_piece);
            }
        }
        {
            const char * v = getenv("LLAMA_SUPERSEDE");
            supersede = v && atoi(v) > 0;
            if (supersede && !session_keys) {
                SRV_WRN("%s", "LLAMA_SUPERSEDE=1 NOT USED: it needs LLAMA_SESSION_KEY=1\n");
                supersede = false;
            } else if (supersede) {
                SRV_INF("%s", "supersede on (LLAMA_SUPERSEDE): a new request for the same session ends the one it continues\n");
            }
            const char * ql = getenv("LLAMA_QUEUE_LIMIT");
            const char * qt = getenv("LLAMA_QUEUE_TIMEOUT_MS");
            queue_limit      = ql ? std::max(0, atoi(ql)) : 0;
            queue_timeout_ms = qt ? std::max<int64_t>(0, atoll(qt)) : 0;
            if (queue_limit > 0 || queue_timeout_ms > 0) {
                SRV_INF("waiting requests: at most %d (0 = any), each at most %" PRId64 " ms (0 = any) (LLAMA_QUEUE_LIMIT, LLAMA_QUEUE_TIMEOUT_MS)\n",
                        queue_limit, queue_timeout_ms);
            }
        }

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // Lamplight 0262: tree rounds (FLYX's tree verification, enwove/flyx, Apache-2.0): a drafter that can
        // (DFlash2, EAGLE, MTP) guesses a tree of LLAMA_SPEC_TREE words, checked in one pass. Off by default.
        spec_tree_width = 0;
        if (const char * t = getenv("LLAMA_SPEC_TREE"); t != nullptr && atoi(t) > 0) {
            int w = std::min(atoi(t), 254);
            const char * why = llama_tree_unsupported(ctx_tgt);
            if (why == nullptr && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                why = "this memory rolls back by checkpoints";
            }
            if (why == nullptr && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                w = std::min<int>(w, (int) llama_n_rs_seq(ctx_tgt) - 1); // the round's rows stay pending
                if (w < 1) {
                    why = "n_rs_seq is too small for a round";
                }
            }
            if (why != nullptr) {
                SRV_WRN("!!! LLAMA_SPEC_TREE=%s NOT USED: %s\n", t, why);
            } else {
                spec_tree_width = w;
                SRV_INF("tree rounds of up to %d guesses where the drafter can draw them (LLAMA_SPEC_TREE)\n", w);
            }
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        { // Lamplight 0632
            const char * e = getenv("LLAMA_SPEC_TUNE");
            const auto & types = params_base.speculative.types;
            guess_tune.init(e && atoi(e) != 0 && spec && ctx_dft && spec_tree_width == 0 && !params_base.speculative.has_synth() &&
                std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end() ? params_base.speculative.draft.n_max : 0);
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        guppi_start(); // Lamplight 0287 (LLAMA_GUPPI=1 with LLAMA_GUPPI_RAM=1 or LLAMA_GUPPI_GAME=1)

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        // Lamplight 0193 (after Avalon 525aff21), LLAMA_RESERVE_AT_LOAD=1: the reservation of the compute graphs that the
        // slots' setup asked for after the load is made now, so the first request does not pay for it. Off unless set
        if (const char * rv = getenv("LLAMA_RESERVE_AT_LOAD"); rv != nullptr && strcmp(rv, "1") == 0) {
            const int64_t t0 = ggml_time_us();
            llama_reserve_pending(ctx_tgt);
            if (ctx_dft) {
                llama_reserve_pending(ctx_dft);
            }
            SRV_INF("reserved at load: %.1f ms\n", (ggml_time_us() - t0) / 1000.0);
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        const auto        loras_new = loras_of(task); // Lamplight 0595
        const std::string lora_key  = lora_memory_key(loras_new);

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                // a busy slot is returned untouched, the caller defers the task
                if (ret->is_processing()) {
                    return ret;
                }

                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            }
        }

        // Lamplight 0268: a request that names its session chooses by its key (get_keyed_slot)
        const bool keyed = ret == nullptr && session_keys && !task.params.session_key.empty() && task.id_slot == -1;
        if (keyed) {
            ret = get_keyed_slot(task, update_cache);
            if (ret != nullptr && ret->is_processing()) {
                return ret; // its own session's slot is busy: the caller defers the task until it is free
            }
            if (ret == nullptr) {
                return nullptr; // no idle slot: deferred
            }
        }

        // find the slot that has at least n% prompt similarity
        if (!keyed && slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // Lamplight 0595: nor one whose memory was read with other LoRAs
                if (lora_memory_stale(slot, loras_new, lora_key)) {
                    SLT_TRC(slot, "%s", " - skipping, read with other LoRAs\n");
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                // empty slot: nothing to keep, avoid 0/0 (upstream #28992)
                const float f_keep = ret->prompt.tokens.size() > 0 ? (f_sim_best*task.tokens.size()) / ret->prompt.tokens.size() : 0.0f;

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            f_sim_best, slot_prompt_similarity, f_keep);
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == nullptr) {
            const auto free_slots = get_free_slots(1, -1);

            if (!free_slots.empty()) {
                ret = free_slots[0];

                SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt.n_tokens(), ret->t_last_used);

                update_cache = true;
            }
        }

        if (ret) {
            update_cache = update_cache && prompt_cache;

            // cache prompts only for the tasks that reuse them
            update_cache = update_cache && !task.is_stateless();

            // Lamplight 0595: a chat read with other LoRAs is about to go, so it is saved for when they come back
            update_cache = update_cache || (prompt_cache && !task.is_stateless() && lora_memory_stale(*ret, loras_new, lora_key));

            // upstream #28992 (Lamplight 0129): the checks above only say whether the slot's chat is worth saving;
            // the cache can still hold a better start for this task (another chat that shares the system prompt)
            update_cache = update_cache || (prompt_cache && !task.is_stateless() && prompt_cache->has_better(ret->prompt, task.tokens, lora_key));

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                if (!ret->prompt_load(*prompt_cache, task.tokens, lora_key)) {
                    ret->prompt_clear();

                    // Lamplight 0463 (upstream #30997): with a unified KV cache the restore can fail because idle slots
                    // still hold the cells it needs. The cache entry is kept on failure (0129's rule), so free those
                    // slots and retry once
                    if (params_base.kv_unified && params_base.cache_idle_slots) {
                        cache_idle_slots(ret->id);

                        SLT_INF(*ret, "%s", "retrying prompt restore after clearing idle slots\n");

                        if (!ret->prompt_load(*prompt_cache, task.tokens, lora_key)) {
                            ret->prompt_clear();
                        }
                    }
                }

                prompt_cache->update();

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end() && output[i].ptr != nullptr && !output[i].leaving) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // the LoRAs a request runs with: its own if given, otherwise the global ones
    std::vector<common_adapter_lora_info> loras_of(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    // Lamplight 0595: true if the slot's memory can't be used by a request with these LoRAs
    static bool lora_memory_stale(const server_slot & slot, const std::vector<common_adapter_lora_info> & next, const std::string & key) {
        if (slot.prompt.tokens.empty() || slot.prompt.lora == key) {
            return false;
        }
        // aLoRAs only: what was read before their start is the brain's own
        return are_lora_equal(slot.lora, next) || lora_should_clear_cache(slot.lora, next);
    }

    // Lamplight 0597: an id nobody holds any more is said, not skipped ("" = fine)
    std::string lora_ids_check(const std::map<int, float> & config) const {
        if (!params_base.live_lora) {
            return "";
        }
        for (const auto & [id, scale] : config) {
            const auto & l = params_base.lora_adapters;
            if (scale != 0.0f && (id < 0 || id >= (int) l.size() || l[id].ptr == nullptr || l[id].leaving)) {
                return "no LoRA with id " + std::to_string(id) + " is loaded (GET /lora-adapters lists them)";
            }
        }
        return "";
    }

    // Lamplight 0596: after a context was made again the adapters may live elsewhere; the working slots follow by number
    void lora_refresh(std::vector<common_adapter_lora_info> & l) const {
        for (size_t i = 0; i < l.size(); ++i) {
            const bool there = i < params_base.lora_adapters.size() && params_base.lora_adapters[i].ptr != nullptr;
            l[i].ptr = there ? params_base.lora_adapters[i].ptr : nullptr;
            if (!there) {
                l[i].scale = 0.0f;
            }
        }
    }

    // Lamplight 0597 live-lora: read a LoRA file into the running brain. It is one more entry at the end of the list, so
    // its id never moves. When GUPPI filled the card with experts, the context is made again with the LoRA in place: the
    // fill then takes what is left, and working replies go on where they were (guppi_move).
    std::string live_lora_load(const json & body, json & info) {
        const std::string path = body.at("load").get<std::string>();
        const float scale = json_value(body, "scale", 1.0f);
        if (!std::isfinite(scale)) {
            return "\"scale\" must be a number";
        }
        int64_t size_mib = 0;
        {
            // a wrong file is refused before anything moves
            const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            gguf_context_ptr g(gguf_init_from_file(path.c_str(), gp));
            if (!g) {
                return "\"" + path + "\" can't be read as a .gguf file";
            }
            const int64_t k = gguf_find_key(g.get(), "general.type");
            if (k < 0 || gguf_get_kv_type(g.get(), k) != GGUF_TYPE_STRING || std::string(gguf_get_val_str(g.get(), k)) != "adapter") {
                return "\"" + path + "\" is not a LoRA (.gguf made by convert_lora_to_gguf.py)";
            }
            size_t n = 0;
            for (int64_t i = 0; i < gguf_get_n_tensors(g.get()); i++) {
                n += gguf_get_tensor_size(g.get(), i);
            }
            size_mib = (int64_t) (n >> 20) + 1;
        }
        const int64_t t0 = ggml_time_us();
        common_adapter_lora_info la = { path, scale, "", "", nullptr };
        la.uid  = common_lora_next_uid();
        la.live = true;

        const char *  fill     = getenv("LLAMA_MOE_CACHE_FILL");
        const int64_t free_mib = guppi_free_now_mib();
        const bool    tight    = fill != nullptr && atoi(fill) != 0 && params_base.moe_cache_size > 0 && !gup.in_game &&
                                 free_mib >= 0 && free_mib < size_mib + (int64_t) llama_live_guard_margin_mib(ctx_tgt);
        const char * why = "the LoRA doesn't fit this brain or its memory; the server log says why";
        if (tight) {
            la.made_room = true;
            common_params next = params_base;
            next.lora_adapters.push_back(la);
            json mv = json::object();
            const bool ok = guppi_move(next, mv);
            info["room"] = mv;
            auto & l = params_base.lora_adapters;
            if (!ok || l.empty() || l.back().uid != la.uid || l.back().ptr == nullptr) {
                if (!l.empty() && l.back().uid == la.uid) {
                    l.pop_back();
                }
                return mv.contains("why") ? mv.at("why").get<std::string>() : why;
            }
        } else {
            if (!llama_init->lora_load(la)) {
                return why;
            }
            params_base.lora_adapters.push_back(la);
        }
        const auto & now = params_base.lora_adapters.back();
        info["id"]        = params_base.lora_adapters.size() - 1;
        info["path"]      = now.path;
        info["scale"]     = now.scale;
        info["task_name"] = now.task_name;
        info["size_mib"]  = size_mib;
        info["seconds"]   = (ggml_time_us() - t0)/1e6;
        SRV_INF("live LoRA %zu loaded: '%s', strength %g, %lld MiB%s\n", params_base.lora_adapters.size() - 1, now.path.c_str(),
                (double) now.scale, (long long) size_mib, now.made_room ? ", the expert cache made room" : "");
        return "";
    }

    // Lamplight 0597: free a LoRA. New requests stop using it at once; false while a working reply still does.
    bool live_lora_unload(size_t id, json & info) {
        auto & la = params_base.lora_adapters[id];
        la.leaving = true;
        la.scale   = 0.0f;
        auto uses = [&](const server_slot & s) { return id < s.lora.size() && s.lora[id].scale != 0.0f; };
        for (const auto & slot : slots) {
            if (slot.is_processing() && uses(slot)) {
                return false;
            }
        }
        for (const auto & pk : gup_parked) {
            if (uses(pk.first)) {
                return false;
            }
        }
        llama_synchronize(ctx_tgt);
        llama_set_adapters_lora(ctx_tgt, nullptr, 0, nullptr); // the next batch puts back the ones it needs
        const std::string mark = ";" + std::to_string(la.uid) + ":";
        auto forget = [&](server_slot & s) {
            if (id < s.lora.size()) {
                s.lora[id].ptr   = nullptr;
                s.lora[id].scale = 0.0f;
            }
        };
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.prompt.lora.find(mark) != std::string::npos) {
                slot.prompt_clear();
            }
            forget(slot);
        }
        for (auto & pk : gup_parked) {
            forget(pk.first);
        }
        const int  n_chats = prompt_cache ? prompt_cache->drop_lora(la.uid) : 0;
        const bool room    = la.made_room;
        llama_init->lora_free(la.ptr);
        info["id"]            = id;
        info["path"]          = la.path;
        info["chats_dropped"] = n_chats;
        SRV_INF("live LoRA %zu unloaded: '%s', %d saved chats read with it dropped\n", id, la.path.c_str(), n_chats);
        la = { "", 0.0f, "", "", nullptr };
        la.uid = common_lora_next_uid();
        if (room && !gup.in_game) {
            json mv = json::object(); // the expert cache takes its room back
            guppi_move(params_base, mv);
            info["room"] = mv;
        }
        return true;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        if (session_keys) {
            slot.session_owner = task.params.session_key; // Lamplight 0268: the key of the request it last ran
        }

        if (std::string err = lora_ids_check(task.params.lora); !err.empty()) { // Lamplight 0597
            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        // per-request lora if given, otherwise the global config
        // Lamplight 0463 (upstream #30367): a change of the global one clears the slot's cache too
        // Lamplight 0595: what counts is what the memory was read with; a saved chat that just came back has it right
        auto task_loras = loras_of(task);
        if (lora_memory_stale(slot, task_loras, lora_memory_key(task_loras))) {
            SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task_loras.size());
            slot.prompt.clear();
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = lora_memory_key(slot.lora); // Lamplight 0595

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            if (slot.tts.ctx.set_input(task.tts_inp.get()) != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // Lamplight: the prompt's odds read the logits on the host
            use_backend_sampling &= task.params.prompt_odds == 0;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            // Lamplight 0271 (LLAMA_GRAMMAR_CHECK=1): a grammar with backend sampling keeps the raw logits, so the host
            // can choose again when the grammar rejects the backend's token
            llama_set_sampler_keep_logits(ctx_tgt, slot.id, use_backend_sampling && common_sampler_grammar_check(slot.smpl.get()));

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // Lamplight: the prompt's odds need plain text (a token's position is its place in the prompt) and a model
        // that reads left to right
        if (task.params.prompt_odds > 0 && task.need_sampling()) {
            if (params_base.prompt_odds_max <= 0) {
                send_error(task, "prompt_odds is off: start the engine with --prompt-odds-max N (for example 128)", ERROR_TYPE_NOT_SUPPORTED);
                return false;
            }
            if (!llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt)) {
                send_error(task, "prompt_odds needs a model that reads left to right", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            for (size_t i = 0; i < task.tokens.size(); i++) {
                if (task.tokens[i] == LLAMA_TOKEN_NULL) {
                    send_error(task, "prompt_odds scores text only, and this prompt has an image or sound in it", ERROR_TYPE_INVALID_REQUEST);
                    return false;
                }
            }
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        expert_trace_begin(slot);
        prompt_odds_begin(slot);

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;
        if (!is_progress && !is_begin) {
            res->expert_trace_part = expert_trace_part(slot); // Lamplight: null unless asked for
        }

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;
        res->oaicompat_resp_tools = slot.task->params.oaicompat_resp_tools;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->stats.live_guard = live_guard_json(ctx_tgt); // Lamplight 0175
        res->stats.refusal_gate = refusal_gate_end(slot);  // Lamplight 0440
        if (res->stats.live_guard.is_object()) { // Lamplight 0278: the RAM side, for the conductor's logs
            double avail = -1.0;
            llama_host_ram_mib(nullptr, &avail, nullptr);
            res->stats.live_guard["free_ram_mib"]     = avail;
            res->stats.live_guard["prompt_cache_mib"] = prompt_cache ? prompt_cache->size() / 1048576.0 : 0.0;
        }
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);
        res->expert_trace    = expert_trace_end(slot, res->expert_trace_why);
        res->prompt_odds     = prompt_odds_end(slot);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;
        res->oaicompat_resp_tools = slot.task->params.oaicompat_resp_tools;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_batch);
            if (logits == nullptr) {
                send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                return;
            }
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            for (const llama_token label : decision.labels) {
                GGML_ASSERT(label >= 0 && label < n_vocab);
                res->scores.push_back(logits[label]);
            }
            if (!decision.label_groups.empty()) {
                std::vector<float> scores;
                size_t i = 0;
                for (const int32_t n : decision.label_groups) {
                    GGML_ASSERT(n > 0 && i + n <= res->scores.size());
                    scores.push_back(*std::max_element(res->scores.begin() + i, res->scores.begin() + i + n));
                    i += n;
                }
                res->scores = std::move(scores);
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): the scores are the first rows
            for (int32_t i = 0; i < decision.n_scores; i++) {
                const float * embd = i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    // Lamplight 0270: whether `newer` continues `older`'s prompt: it holds all of it but the generation prompt's
    // last few tokens (a retry holds all of it; a follow-up holds the conversation up to there)
    static bool lamplight_continues_prompt(const server_tokens & older, const server_tokens & newer) {
        const size_t n = older.size();
        if (n == 0) {
            return false;
        }
        const size_t lcp = older.get_common_prefix(newer);
        const size_t tail = 16; // the generation prompt (the assistant's opening and a thinking tag) at most
        return lcp + tail >= n && 2*lcp >= n;
    }

    // Lamplight 0270 (after FLYX Scheduler::submit, Apache-2.0, Copyright 2026 The flyx Authors): ends the running and
    // waiting requests of the same session whose prompt `task` continues. Their clients get an error that says so
    // (400, so a client does not send it again).
    void supersede_for(const server_task & task) {
        const std::string & key = task.params.session_key;
        if (key.empty() || task.is_child() || task.is_parent()) {
            return;
        }
        const std::string msg = "superseded: a newer request for the same session continues this one";
        for (auto & slot : slots) {
            if (!slot.is_processing() || slot.session_owner != key || !slot.task || slot.task->is_child() || slot.task->is_parent()) {
                continue;
            }
            if (!lamplight_continues_prompt(slot.task->tokens, task.tokens)) {
                continue;
            }
            SLT_INF(slot, "session key %.8s: a newer request continues this one, it ends (LLAMA_SUPERSEDE)\n", key.c_str());
            send_error(slot, msg, ERROR_TYPE_INVALID_REQUEST);
            slot.release();
        }
        auto gone = queue_tasks.take_deferred_if([&](const server_task & t) {
            return t.type == SERVER_TASK_TYPE_COMPLETION && t.params.session_key == key && !t.is_child() && !t.is_parent() &&
                   lamplight_continues_prompt(t.tokens, task.tokens);
        });
        for (auto & t : gone) {
            SRV_INF("session key %.8s: a waiting request is superseded, id_task = %d\n", key.c_str(), t.id);
            send_error(t, msg, ERROR_TYPE_INVALID_REQUEST);
        }
    }

    // Lamplight 0269: answers the requests that waited for a slot past queue_timeout_ms (503), once a second at most
    void expire_waiting() {
        if (queue_timeout_ms <= 0) {
            return;
        }
        const int64_t now = ggml_time_ms();
        if (now - t_queue_checked < 1000) {
            return;
        }
        t_queue_checked = now;
        auto gone = queue_tasks.take_deferred_if([&](const server_task & t) {
            return t.t_deferred_ms > 0 && now - t.t_deferred_ms > queue_timeout_ms;
        });
        for (auto & t : gone) {
            send_error(t, string_format("server busy: the request waited %.1f s for a slot", (now - t.t_deferred_ms) / 1000.0),
                       ERROR_TYPE_UNAVAILABLE);
        }
    }

    // Lamplight 0268 (after FLYX core/session/prefix_cache.cpp PrefixCache::history, Apache-2.0, Copyright 2026 The
    // flyx Authors). Slot choice for a request with a session key:
    //   1. the best of its own key's slots that its prompt continues (busy: the request waits for it);
    //   2. an idle slot of no key, or another key's idle slot whose whole history the prompt extends (a conversation
    //      the client resent under a new key), that the prompt continues;
    //   3. an idle slot to take over: its own key's that shares a real prefix (64 tokens or more), else the least
    //      recently used of other keys or none (empty ones first), its own key's other slots last.
    // It never takes or waits for another key's busy slot, so two sessions with the same prompt so far (agents with
    // one system prompt) keep a slot each. A prompt continues a slot when it keeps its whole history or at least half.
    server_slot * get_keyed_slot(const server_task & task, bool & update_cache) {
        const std::string & key = task.params.session_key;

        auto lcp_of = [&](const server_slot & slot) -> size_t {
            return slot.prompt.tokens.empty() ? 0 : slot.prompt.tokens.get_common_prefix(task.tokens);
        };
        auto continues = [&](const server_slot & slot, size_t lcp) {
            const size_t n = slot.prompt.tokens.size();
            return n > 0 && lcp > 0 && (lcp == n || 2*lcp >= n);
        };
        auto pick = [&](auto && eligible) -> std::pair<server_slot *, size_t> {
            server_slot * best = nullptr;
            size_t best_lcp = 0;
            for (server_slot & slot : slots) {
                if (!eligible(slot)) {
                    continue;
                }
                const size_t lcp = lcp_of(slot);
                // equal: an idle slot before a busy one, then the least recently used
                if (best == nullptr || lcp > best_lcp ||
                    (lcp == best_lcp && (best->is_processing() > slot.is_processing() ||
                                         (best->is_processing() == slot.is_processing() && slot.t_last_used < best->t_last_used)))) {
                    best     = &slot;
                    best_lcp = lcp;
                }
            }
            return { best, best_lcp };
        };
        auto chose = [&](server_slot * slot, size_t lcp, const char * how) {
            const size_t n = slot->prompt.tokens.size();
            const float f_keep = n > 0 ? float(lcp) / n : 0.0f;
            SLT_INF(*slot, "selected slot by session key %.8s (%s), lcp = %zu, f_keep = %.3f\n", key.c_str(), how, lcp, f_keep);
            if (f_keep < 0.5f) {
                update_cache = true;
            }
            return slot;
        };

        {
            auto [own, lcp] = pick([&](const server_slot & slot) { return slot.session_owner == key; });
            if (own != nullptr && continues(*own, lcp)) {
                if (own->is_processing()) {
                    SLT_DBG(*own, "session key %.8s: its own slot is busy, the request waits for it\n", key.c_str());
                    return own;
                }
                return chose(own, lcp, "its own history");
            }
        }
        {
            auto [open, lcp] = pick([&](const server_slot & slot) {
                if (slot.is_processing() || slot.session_owner == key) {
                    return false;
                }
                return slot.session_owner.empty() || lcp_of(slot) == slot.prompt.tokens.size();
            });
            if (open != nullptr && continues(*open, lcp)) {
                return chose(open, lcp, open->session_owner.empty() ? "a history of no session" : "the whole history of another session");
            }
        }

        server_slot * best = nullptr;
        size_t best_lcp = 0;
        // rank: own key with a real prefix (by its length), then other keys or none (empty first, least recently used),
        // then the key's own other slots
        auto rank = [&](const server_slot & slot, size_t lcp) -> std::tuple<int, size_t, int, int64_t> {
            const bool own = slot.session_owner == key;
            if (own && lcp >= 64) {
                return { 2, lcp, 0, -slot.t_last_used };
            }
            return { own ? 0 : 1, 0, slot.prompt.tokens.empty() ? 1 : 0, -slot.t_last_used };
        };
        for (server_slot & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }
            const size_t lcp = lcp_of(slot);
            if (best == nullptr || rank(slot, lcp) > rank(*best, best_lcp)) {
                best     = &slot;
                best_lcp = lcp;
            }
        }
        if (best == nullptr) {
            return nullptr;
        }
        update_cache = true;
        SLT_INF(*best, "selected slot by session key %.8s (a slot to take over), n_tokens = %d, t_last = %" PRId64 "\n",
                key.c_str(), best->prompt.n_tokens(), best->t_last_used);
        return best;
    }

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
        }

        std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            return a->t_last_used < b->t_last_used;
        });

        free_slots.resize(std::min(free_slots.size(), n_slots_needed));

        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin();
                slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                it != slot.prompt.checkpoints.end(); ) {
            const auto & cur = **it;
            if (cur.id_task != id_task && last >= 0 && cur.n_tokens <= last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = cur.n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    // Lamplight 0287: a game has the card and replies pause: hold the request until the card is back
                    if (gup.in_game && gup_pause) {
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    if (supersede && task.t_deferred_ms == 0) {
                        supersede_for(task); // Lamplight 0270
                    }

                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr || slot->is_processing()) {
                        // Lamplight 0269: a new request past the queue limit is refused (503)
                        if (queue_limit > 0 && task.t_deferred_ms == 0 && (int) queue_tasks.queue_tasks_deferred_size() >= queue_limit) {
                            send_error(task, string_format("server busy: %d requests waiting", (int) queue_tasks.queue_tasks_deferred_size()),
                                       ERROR_TYPE_UNAVAILABLE);
                            break;
                        }
                    }

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    // Lamplight 0449: how the memory was read with the refusal gate goes beside the file; none = shut
                    {
                        const std::string side = filepath + ".refusal";
                        if (slot->refusal_kv_mode != 0) {
                            std::ofstream f(side, std::ios::trunc);
                            f << slot->refusal_kv_mode << ' ' << slot->refusal_kv_trip << ' ' << slot->refusal_kv_place << '\n';
                            if (!f) {
                                send_error(task, "Unable to save slot: refusal gate state", ERROR_TYPE_SERVER);
                                break;
                            }
                        } else {
                            std::remove(side.c_str());
                        }
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    // Lamplight 0449: the memory's refusal gate mode, saved beside the file (none = read shut)
                    {
                        std::ifstream f(filepath + ".refusal");
                        int32_t mode = 0, trip = -1, place = -1;
                        slot->refusal_kv_mode  = 0;
                        slot->refusal_kv_trip  = -1;
                        slot->refusal_kv_place = -1;
                        if (f && (f >> mode >> trip >> place) && mode >= 0 && mode <= 2) {
                            slot->refusal_kv_mode  = mode;
                            slot->refusal_kv_trip  = trip;
                            slot->refusal_kv_place = place;
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        if (lora.ptr == nullptr || lora.leaving) {
                            continue; // Lamplight 0597: unloaded
                        }
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            i,
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    if (std::string err = lora_ids_check(task.set_lora); !err.empty()) { // Lamplight 0597
                        send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_LIVE_LORA: // Lamplight 0597
                {
                    if (!params_base.live_lora) {
                        send_error(task, "loading and unloading LoRAs live is off: start llama-server with --live-lora "
                                         "(or LAMPLIGHT_LIVE_LORA=1)", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    json info = {{"success", true}};
                    std::string err;
                    if (task.live_lora.contains("load")) {
                        err = live_lora_load(task.live_lora, info);
                    } else {
                        const int64_t id = task.live_lora.at("unload").get<int64_t>();
                        const auto &  l  = params_base.lora_adapters;
                        if (id < 0 || id >= (int64_t) l.size() || l[id].ptr == nullptr) {
                            err = "no LoRA with id " + std::to_string(id) + " is loaded (GET /lora-adapters lists them)";
                        } else if (!live_lora_unload((size_t) id, info)) {
                            // a reply still uses it: tried again each time a slot gets free
                            SRV_INF("live LoRA %lld goes as soon as the replies that use it are done\n", (long long) id);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }
                    if (!err.empty()) {
                        send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = std::move(info);
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_EXPERT_MASK:
                {
                    if (!task.expert_mask.is_null()) {
                        std::string err = set_expert_mask(task.expert_mask);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = expert_mask_json();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_CONTEXT:
                {
                    // Lamplight 0287: GUPPI. {"guppi_tick": true} is its own timer (no answer); {"guppi": true}
                    // answers with what it chose and does; {"guppi_game": true|false|"auto"} says a game started or
                    // ended (sticky until "auto"). All run at once, between two decode steps, even mid-reply.
                    if (task.context_change.contains("guppi_tick")) {
                        guppi_tick();
                        break;
                    }
                    if (task.context_change.contains("guppi") || task.context_change.contains("guppi_game")) {
                        if (task.context_change.contains("guppi_game")) {
                            const json & g = task.context_change.at("guppi_game");
                            if (g.is_boolean()) {
                                gup_manual = g.get<bool>() ? 1 : 0;
                            } else if (g.is_string() && g.get<std::string>() == "auto") {
                                gup_manual = -1;
                            } else {
                                send_error(task, "guppi_game is true, false or \"auto\"", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            if (!gup.game) {
                                send_error(task, "guppi_game needs LLAMA_GUPPI=1 and LLAMA_GUPPI_GAME=1", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            guppi_tick();
                        }
                        auto res = std::make_unique<server_task_result_expert_mask>();
                        res->id   = task.id;
                        res->data = guppi_json();
                        queue_results.send(std::move(res));
                        break;
                    }
                    // Lamplight 0329 refusal-dial: {"refusal": {...}} turns the gated projection on, changes or turns it
                    // off without a reload; refused (not queued) while a slot is busy. It must come alone.
                    if (task.context_change.contains("refusal")) {
                        std::string err;
                        if (!params_base.refusal_dial) {
                            send_error(task, "the refusal dial is off: start llama-server with --refusal-dial "
                                             "(or LAMPLIGHT_REFUSAL_DIAL=1)", ERROR_TYPE_NOT_SUPPORTED);
                            break;
                        }
                        // Lamplight 0616: turning it off is always fine
                        if (!can_refusal && task.context_change.at("refusal") != json {{"off", true}}) {
                            send_error(task, cvec_cannot("the refusal dial"), ERROR_TYPE_NOT_SUPPORTED);
                            break;
                        }
                        if (task.context_change.size() != 1) {
                            err = "\"refusal\" goes alone in its own POST /context";
                        } else {
                            err = set_refusal(task.context_change.at("refusal"));
                        }
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        auto res = std::make_unique<server_task_result_expert_mask>();
                        res->id   = task.id;
                        res->data = json {
                            {"n_ctx",   llama_n_ctx(ctx_tgt)},
                            {"refusal", refusal_now},
                        };
                        queue_results.send(std::move(res));
                        break;
                    }
                    // Lamplight 0201: {"trim_ram": "experts" | "all" | true} drops the brain's mapped weight pages from
                    // the working set (lossless; they come back from the file on the next touch). Alone it runs at once,
                    // between two decode steps, without waiting for the slots or making the context again.
                    json trim_info = nullptr;
                    if (task.context_change.contains("trim_ram")) {
                        const json & tv = task.context_change.at("trim_ram");
                        bool experts_only = true;
                        bool want = true;
                        if (tv.is_object()) {
                            // Lamplight 0286: {"unpin": N} gives the coldest N MiB of the warm tier back, {"pin": N}
                            // pins the next ranked experts (up to N MiB more, above the headroom)
                            const bool un = tv.contains("unpin");
                            const json & nv = un ? tv.at("unpin") : (tv.contains("pin") ? tv.at("pin") : json());
                            if (!nv.is_number() || nv.get<double>() < 0 || tv.size() != 1) {
                                send_error(task, "trim_ram takes {\"unpin\": MiB} or {\"pin\": MiB}", ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            const int64_t mib = (int64_t) nv.get<double>();
                            const llama_warm_pin wp = llama_model_warm_pin(model_tgt, un ? -mib : mib);
                            trim_info = json {
                                {"ok",          wp.ok},
                                {"what",        un ? "unpin" : "pin"},
                                {"asked_mib",   mib},
                                {"changed_mib", wp.changed_mib},
                                {"pinned_mib",  wp.pinned_mib},
                                {"experts",     wp.n_experts},
                                {"pinned",      wp.n_pinned},
                                {"ranked",      wp.n_ranked},
                            };
                            if (wp.why[0]) {
                                trim_info["why"] = wp.why;
                            }
                            want = false;
                        } else if (tv.is_boolean()) {
                            want = tv.get<bool>();
                        } else if (tv.is_string() && (tv.get<std::string>() == "experts" || tv.get<std::string>() == "all")) {
                            experts_only = tv.get<std::string>() == "experts";
                        } else {
                            send_error(task, "trim_ram is \"experts\", \"all\", true (experts), {\"unpin\": MiB} or {\"pin\": MiB}", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        if (want) {
                            const llama_ram_trim tr = llama_model_trim_ram(model_tgt, experts_only);
                            trim_info = json {
                                {"ok",                  tr.ok},
                                {"what",                experts_only ? "experts" : "all"},
                                {"asked_mib",           tr.asked_mib},
                                {"freed_mib",           std::max(0.0, tr.resident_mib_before - tr.resident_mib_after)},
                                {"resident_mib_before", tr.resident_mib_before},
                                {"resident_mib_after",  tr.resident_mib_after},
                                {"free_ram_mib_before", tr.avail_mib_before},
                                {"free_ram_mib_after",  tr.avail_mib_after},
                                {"commit_mib",          tr.commit_mib},
                            };
                            if (tr.why[0]) {
                                trim_info["why"] = tr.why;
                            }
                        }
                        if (task.context_change.size() == 1) {
                            auto res = std::make_unique<server_task_result_expert_mask>();
                            res->id   = task.id;
                            res->data = json {
                                {"n_ctx",    llama_n_ctx(ctx_tgt)},
                                {"trim_ram", trim_info},
                            };
                            queue_results.send(std::move(res));
                            break;
                        }
                        task.context_change.erase("trim_ram");
                    }
                    // Lamplight 0278: {"cache_ram_mib": N} sets the size of the RAM cache of chats (--cache-ram) live. A
                    // smaller size gives back the oldest chats at once (to the disk cache with 0253, else they go and the
                    // chat is read again next time: lossless); 0 keeps none; a bigger size only lets it grow again. Alone
                    // it runs at once, between two decode steps, like trim_ram. The answer says what it held before and
                    // after, and free RAM, so the conductor can log what this rung gave back.
                    json cache_info = nullptr;
                    if (task.context_change.contains("cache_ram_mib")) {
                        const json & cv = task.context_change.at("cache_ram_mib");
                        if (!cv.is_number_integer() || cv.get<int64_t>() < 0) {
                            send_error(task, "cache_ram_mib is a whole number of MiB, 0 or more", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        const int64_t want_mib  = cv.get<int64_t>();
                        const double  held_b    = prompt_cache ? prompt_cache->size() / 1048576.0 : 0.0;
                        double        avail_b   = -1.0;
                        llama_host_ram_mib(nullptr, &avail_b, nullptr);
                        if (!prompt_cache && want_mib > 0) {
                            prompt_cache = std::make_unique<server_prompt_cache>((int32_t) want_mib, (size_t) llama_n_ctx(ctx_tgt));
                        }
                        if (prompt_cache) {
                            // 0 would mean "no limit" to the cache itself, so "keep none" is one byte: nothing fits
                            prompt_cache->limit_size = want_mib > 0 ? (size_t) want_mib << 20 : 1;
                            prompt_cache->update();
                        }
                        params_base.cache_ram_mib = (int32_t) want_mib;
                        const double held_a  = prompt_cache ? prompt_cache->size() / 1048576.0 : 0.0;
                        double       avail_a = -1.0;
                        llama_host_ram_mib(nullptr, &avail_a, nullptr);
                        cache_info = json {
                            {"limit_mib",           want_mib},
                            {"held_mib_before",     held_b},
                            {"held_mib_after",      held_a},
                            {"freed_mib",           std::max(0.0, held_b - held_a)},
                            {"entries",             prompt_cache ? prompt_cache->states.size() : 0},
                            {"free_ram_mib_before", avail_b},
                            {"free_ram_mib_after",  avail_a},
                        };
                        SRV_INF("cache_ram_mib: RAM cache of chats now %lld MiB, held %.0f -> %.0f MiB\n", (long long) want_mib, held_b, held_a);
                        if (task.context_change.size() == 1) {
                            auto res = std::make_unique<server_task_result_expert_mask>();
                            res->id   = task.id;
                            res->data = json {
                                {"n_ctx",        llama_n_ctx(ctx_tgt)},
                                {"prompt_cache", cache_info},
                            };
                            if (!trim_info.is_null()) {
                                res->data["trim_ram"] = trim_info; // both rungs at once
                            }
                            queue_results.send(std::move(res));
                            break;
                        }
                        task.context_change.erase("cache_ram_mib");
                    }
                    // Lamplight 0035: wait until no slot is busy, then make the context again
                    bool busy = false;
                    for (auto & slot : slots) {
                        busy = busy || slot.is_processing();
                    }
                    if (busy) {
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    const json & c = task.context_change;
                    common_params next = params_base;
                    if (c.contains("n_ctx")) {
                        next.n_ctx = c.at("n_ctx").get<int32_t>();
                    }
                    if (c.contains("moe_cache_mib")) {
                        next.moe_cache_size = (size_t) std::max<int64_t>(0, c.at("moe_cache_mib").get<int64_t>()) << 20;
                    }
                    if (next.n_ctx < 0) {
                        send_error(task, "n_ctx must be 0 (the brain's own) or more", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    // Lamplight 0017: the rest of the context's settings, and the Lamplight keys read when it is made
                    std::vector<std::pair<std::string, std::optional<std::string>>> keys_prev;
                    {
                        const std::string err = context_change_more(c, next, keys_prev);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    // Lamplight 0171: the layers to have on a card on top of where they were loaded
                    bool               live_want = false;
                    ggml_backend_dev_t live_dev  = nullptr;
                    std::vector<int>   live_set;
                    if (c.contains("card_layers")) {
                        const std::string err = card_layers_parse(c.at("card_layers"), live_dev, live_set);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        live_want = true;
                    }
                    const int32_t n_ctx_old = llama_n_ctx(ctx_tgt);
                    const uint32_t n_ub_old = llama_n_ubatch(ctx_tgt); // Lamplight 0175
                    // Lamplight 0175 ramp (LLAMA_LIVE_GUARD_RAMP=1 with the guard): a step more than twice the old one
                    // is not made at once. A gentle first rung (double the old step) is made and the card's free memory
                    // read, which gives what each step of working memory costs on this card; then the biggest step
                    // that keeps the margin is worked out and made at once, in whole tiles, any size up to the asked
                    // step in whole tiles of 128 (3328, not just 2048 or 4096), with one correction down if the card had less than worked
                    // out. So a card near its edge is never driven to 0 MiB free (the laptop A/B: step 4096 at once
                    // left 0 MiB free and the guard fell all the way back to 512).
                    bool    ramp    = false;
                    int64_t free_at_old = -1;
                    if (!live_want && next.n_ubatch > (int32_t) n_ub_old * 2) {
                        const char * rv = getenv("LLAMA_LIVE_GUARD_RAMP");
                        if (rv != nullptr && rv[0] == '1') {
                            free_at_old = llama_live_guard_free_mib(ctx_tgt);
                            ramp = free_at_old >= 0;
                        }
                    }
                    const int32_t asked_ub = next.n_ubatch;
                    if (ramp) {
                        next.n_ubatch = (int32_t) n_ub_old * 2;
                    }
                    const int64_t t0 = ggml_time_us();
                    common_params prev = params_base;
                    // Lamplight 0086: the drafts go first, as in destroy(). An MTP draft still points at the main
                    // context (its rows on the card) and lets go of them when it is freed; freeing it after
                    // keep_model_for_next() has dropped the main context touched freed memory and stopped the engine
                    // (GGML_ASSERT(backend) on the first step switch with draft-mtp on the card).
                    spec.reset();
                    spec_init.reset();
                    ctx_dft   = nullptr;
                    model_dft = nullptr;
                    const bool kept = llama_init->keep_model_for_next();
                    destroy();
                    json live_info = json::object();
                    if (live_want) {
                        live_info = card_layers_apply(kept ? common_kept_model() : nullptr, live_dev, live_set);
                    }
                    bool ok = load_model(next);
                    std::string note;
                    if (!ok) {
                        // back to what worked; the brain may have to load again
                        note = "the new settings failed, the old ones are back";
                        context_keys_set(keys_prev); // Lamplight 0017
                        // Lamplight 0171: the failed try still holds the brain (only its context failed). Before, the
                        // old settings loaded the brain a second time beside it, ran out of card memory and stopped
                        // the engine (a 16 GB card, flash attention off at step 2048: the bigger working memory didn't
                        // fit). Now the try is let go first and its brain kept, so going back is a context change too.
                        spec.reset();
                        spec_init.reset();
                        ctx_dft   = nullptr;
                        model_dft = nullptr;
                        const bool kept_back = llama_init && llama_init->keep_model_for_next();
                        if (kept_back && live_want) {
                            // layers this request moved up may be what took the room: all go home before going back
                            json home = card_layers_apply(common_kept_model(), live_dev, {});
                            if (home.contains("error")) {
                                SRV_WRN("card layers: going home after a failed switch: %s\n", home["error"].get<std::string>().c_str());
                            }
                            note += ", and the layers moved onto the card are home";
                        }
                        destroy();
                        if (!load_model(prev)) {
                            GGML_ABORT("failed to load the brain again after a context change");
                        }
                    }
                    // Lamplight 0175 (LLAMA_LIVE_GUARD=1): a bigger step that leaves a card under the guard's margin
                    // is undone at once, the way Bob's GUPPI stepped back (conductor.js stepBack), so the engine never
                    // runs a step whose working memory pushes the card into shared memory. Not with card_layers in the
                    // same request: moving layers is its own choice about the room.
                    json guard_info = json::object();
                    json ramp_info  = json::array();
                    if (ok && ramp) {
                        const uint32_t margin = llama_live_guard_margin_mib(ctx_tgt);
                        const uint32_t rung1  = (uint32_t) next.n_ubatch;
                        const int64_t  fr1    = llama_live_guard_free_mib(ctx_tgt);
                        ramp_info.push_back(json {{"n_ubatch", rung1}, {"free_mib", fr1}});
                        uint32_t kept_ub = rung1;
                        bool     moved   = false; // the context now differs from the kept step
                        // makes the context at step u; false when it can't be made at all
                        auto make = [&](uint32_t u) -> bool {
                            common_params p = next;
                            p.n_ubatch = (int32_t) u;
                            spec.reset();
                            spec_init.reset();
                            ctx_dft   = nullptr;
                            model_dft = nullptr;
                            if (llama_init) {
                                llama_init->keep_model_for_next();
                            }
                            destroy();
                            return load_model(p);
                        };
                        if (fr1 >= 0 && fr1 < (int64_t) margin) {
                            kept_ub = n_ub_old; // no room even for the first rung
                            moved   = true;
                        } else if (fr1 >= 0) {
                            // MiB per step: what the first rung cost over the old step (at least 1/16 MiB, so a card
                            // that showed no change is still not run past its free memory in one go)
                            // whole tiles: the card's big matrix kernels work 128 tokens at a time (CUDA's widest
                            // MMQ tile, Vulkan's large tiles), so a step in 128s leaves no tile half used;
                            // LLAMA_LIVE_GUARD_STEP_TILE sets another (32 is Vulkan's smallest tile)
                            const char *  tv   = getenv("LLAMA_LIVE_GUARD_STEP_TILE");
                            const int64_t tile = std::max<int64_t>(1, tv != nullptr && atoi(tv) > 0 ? atoi(tv) : 128);
                            const double per = std::max(1.0/16, (double) (free_at_old - fr1) / (double) (rung1 - n_ub_old));
                            auto fit = [&](int64_t fr_at, uint32_t at) -> uint32_t {
                                const double room = (double) (fr_at - (int64_t) margin);
                                int64_t u = (int64_t) at + (int64_t) (room / per);
                                u = std::min<int64_t>(u, asked_ub);
                                if (u < (int64_t) asked_ub) {
                                    u = u / tile * tile;
                                }
                                return (uint32_t) std::max<int64_t>(u, 0);
                            };
                            uint32_t target = fit(fr1, rung1);
                            for (int tries = 0; tries < 2 && target > kept_ub; tries++) {
                                if (!make(target)) {
                                    ramp_info.push_back(json {{"n_ubatch", target}, {"made", false}});
                                    moved = true;
                                    break;
                                }
                                const int64_t fr = llama_live_guard_free_mib(ctx_tgt);
                                ramp_info.push_back(json {{"n_ubatch", target}, {"free_mib", fr}});
                                if (fr < 0 || fr >= (int64_t) margin) {
                                    kept_ub = target;
                                    moved   = false;
                                    break;
                                }
                                // short of the margin: one correction down by what is missing, at the measured cost
                                moved = true;
                                const int64_t  missing = (int64_t) margin - fr;
                                const int64_t  down    = (int64_t) std::ceil((double) missing / per);
                                const int64_t  u       = ((int64_t) target - down) / tile * tile;
                                target = (uint32_t) std::max<int64_t>(u, 0);
                            }
                        }
                        const bool short_of_asked = kept_ub < (uint32_t) asked_ub;
                        if (moved) {
                            if (kept_ub == n_ub_old) {
                                context_keys_set(keys_prev); // Lamplight 0017
                                spec.reset();
                                spec_init.reset();
                                ctx_dft   = nullptr;
                                model_dft = nullptr;
                                if (llama_init) {
                                    llama_init->keep_model_for_next();
                                }
                                destroy();
                                if (!load_model(prev)) {
                                    GGML_ABORT("failed to load the brain again after the live guard ramp");
                                }
                            } else if (!make(kept_ub)) {
                                GGML_ABORT("failed to load the brain again after the live guard ramp");
                            }
                        }
                        if (short_of_asked) {
                            SRV_WRN("live guard (0175): ramp: step %u keeps the card's %u MiB margin (asked %d)\n", kept_ub, margin, asked_ub);
                        }
                        guard_info = json {
                            {"stepped_back", short_of_asked},
                            {"asked_ubatch", asked_ub},
                            {"kept_ubatch",  kept_ub},
                            {"free_mib",     llama_live_guard_free_mib(ctx_tgt)},
                            {"margin_mib",   margin},
                            {"ramp",         ramp_info},
                        };
                    } else if (ok && !live_want && llama_live_guard_free_mib(ctx_tgt) >= 0 && llama_n_ubatch(ctx_tgt) > n_ub_old) {
                        const int64_t  fr     = llama_live_guard_free_mib(ctx_tgt);
                        const uint32_t margin = llama_live_guard_margin_mib(ctx_tgt);
                        const uint32_t asked  = llama_n_ubatch(ctx_tgt);
                        if (fr < (int64_t) margin) {
                            SRV_WRN("live guard (0175): !!! step %u leaves %lld MiB free on a card (keeps %u), so it goes back to %u\n",
                                    asked, (long long) fr, margin, n_ub_old);
                            context_keys_set(keys_prev); // Lamplight 0017
                            spec.reset();
                            spec_init.reset();
                            ctx_dft   = nullptr;
                            model_dft = nullptr;
                            llama_init->keep_model_for_next();
                            destroy();
                            if (!load_model(prev)) {
                                GGML_ABORT("failed to load the brain again after the live guard stepped back");
                            }
                            guard_info = json {
                                {"stepped_back", true},
                                {"asked_ubatch", asked},
                                {"free_mib",     fr},
                                {"margin_mib",   margin},
                            };
                        } else {
                            guard_info = json {{"stepped_back", false}, {"free_mib", fr}, {"margin_mib", margin}};
                        }
                    }
                    SRV_INF("context %d -> %d tokens in %.2f s, brain %s\n", n_ctx_old, (int) llama_n_ctx(ctx_tgt),
                            (ggml_time_us() - t0)/1e6, kept ? "offered to stay loaded" : "loaded again");
                    // Lamplight 0047: each card's free memory once the new context is made, so a test (or Bob) can
                    // see how much room a switch left
                    json devices = json::array();
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                            continue;
                        }
                        size_t free = 0, total = 0;
                        ggml_backend_dev_memory(dev, &free, &total);
                        SRV_INF("context change: %s has %zu MiB free of %zu MiB, MoE cache %zu MiB\n", ggml_backend_dev_name(dev),
                                free >> 20, total >> 20, params_base.moe_cache_size >> 20);
                        devices.push_back({{"name", ggml_backend_dev_name(dev)}, {"free_mib", free >> 20}, {"total_mib", total >> 20}});
                    }
                    if (!ok) {
                        send_error(task, note, ERROR_TYPE_SERVER);
                        break;
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = json {
                        {"n_ctx_old",  n_ctx_old},
                        {"n_ctx",      llama_n_ctx(ctx_tgt)},
                        {"n_ctx_slot", n_ctx_slot()},
                        {"n_batch",    llama_n_batch(ctx_tgt)},
                        {"n_ubatch",   llama_n_ubatch(ctx_tgt)},
                        {"cache_type_k", ggml_type_name(params_base.cache_type_k)},
                        {"cache_type_v", ggml_type_name(params_base.cache_type_v)},
                        {"moe_cache_cpu_share", params_base.moe_cache_cpu_share},
                        {"engine_keys", context_keys_now()},
                        {"seconds",    (ggml_time_us() - t0)/1e6},
                        {"moe_cache_mib", params_base.moe_cache_size >> 20}, // Lamplight 0047
                        {"devices",    devices},                            // Lamplight 0047
                        // Lamplight 0171
                        {"flash_attn", params_base.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" :
                                       params_base.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : "auto"},
                        {"kv_on_card", !params_base.no_kv_offload},
                        {"picture_reader", mctx != nullptr},
                        {"guesser",    spec != nullptr},
                        {"brain_kept", kept && llama_init && llama_init->model_was_kept()},
                        {"card_layers", card_layers_now()},     // Lamplight 0171
                        {"layers_in_ram", layers_in_ram_now()}, // Lamplight 0171
                        {"card_layers_change", live_info},      // Lamplight 0171
                        {"live_guard", guard_info},             // Lamplight 0175
                    };
                    if (!trim_info.is_null()) {
                        res->data["trim_ram"] = trim_info;  // Lamplight 0201
                    }
                    if (!cache_info.is_null()) {
                        res->data["prompt_cache"] = cache_info; // Lamplight 0278
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_DIALS:
                {
                    if (!task.dials.is_null()) {
                        std::string err = set_dials(task.dials);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = json {
                        {"n_layer",  llama_model_n_layer(model_tgt)},
                        {"n_expert", llama_model_n_expert(model_tgt)},
                        {"n_head",   llama_model_n_head(model_tgt)},
                        {"dials",    dials_now},
                    };
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_CVEC: // Lamplight 0315 live-cvec
                {
                    if (!params_base.live_cvec) {
                        send_error(task, "the live control vector is off: start llama-server with --live-control-vector "
                                         "(or LAMPLIGHT_LIVE_CONTROL_VECTOR=1)", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    // Lamplight 0616: reading and clearing are always fine
                    if (!can_cvec && (task.cvec.contains("file") || task.cvec.contains("entries"))) {
                        send_error(task, cvec_cannot("a control vector"), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    if (!task.cvec.is_null()) {
                        std::string err = set_cvec(task.cvec);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = json {
                        {"n_layer",        llama_model_n_layer(model_tgt)},
                        {"n_embd",         llama_model_n_embd(model_tgt)},
                        {"control_vector", cvec_now},
                        {"at_load",        !params_base.control_vectors.empty() && !cvec_live}, // a --control-vector still in use
                    };
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_EXPERT_USED:
                {
                    if (!task.expert_used.is_null()) {
                        std::string err = set_expert_used(task.expert_used);
                        if (!err.empty()) {
                            send_error(task, err, ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                    }
                    auto res = std::make_unique<server_task_result_expert_mask>();
                    res->id   = task.id;
                    res->data = expert_used_json();
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    // Lamplight dials. body: {"dials": null or []} = everything back to 1, or
    // {"dials": [{"kind": "expert" | "head" | "attn" | "ffn", "layer": 0.., "index": 0.. (expert, head), "scale": 0..8}, ...]}
    std::string set_dials(const json & body) {
        if (!body.is_object() || !body.contains("dials")) {
            return "body must be an object with \"dials\"";
        }
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return "a slot is busy, set the dials when the server is idle";
            }
        }

        const json & list = body.at("dials");
        std::vector<llama_dial> dials;
        json kept = json::array();

        if (!list.is_null()) {
            if (!list.is_array()) {
                return "\"dials\" must be null or an array";
            }
            for (const auto & d : list) {
                if (!d.is_object() || !d.contains("kind") || !d.at("kind").is_string() || !d.contains("layer") || !d.at("layer").is_number_integer() || !d.contains("scale") || !d.at("scale").is_number()) {
                    return "each dial needs \"kind\", \"layer\" and \"scale\"";
                }
                const std::string kind = d.at("kind").get<std::string>();
                llama_dial x;
                x.kind  = kind == "expert" ? LLAMA_DIAL_EXPERT : kind == "head" ? LLAMA_DIAL_HEAD : kind == "attn" ? LLAMA_DIAL_ATTN : kind == "ffn" ? LLAMA_DIAL_FFN : -1;
                x.layer = d.at("layer").get<int32_t>();
                x.index = d.contains("index") && d.at("index").is_number_integer() ? d.at("index").get<int32_t>() : 0;
                x.scale = d.at("scale").get<float>();
                if (x.kind < 0) {
                    return "\"kind\" must be expert, head, attn or ffn";
                }
                if (!(x.scale >= 0.0f && x.scale <= 8.0f)) {
                    return "\"scale\" must be from 0 to 8";
                }
                dials.push_back(x);
                kept.push_back({{"kind", kind}, {"layer", x.layer}, {"index", x.index}, {"scale", x.scale}});
            }
        }

        if (llama_set_dials(ctx_tgt, dials.empty() ? nullptr : dials.data(), dials.size()) != 0) {
            return "invalid dials: a layer, expert or head the model does not have";
        }
        dials_now = std::move(kept);

        // cached prompts were computed with the old dials
        for (auto & slot : slots) {
            slot.prompt_clear();
        }
        if (prompt_cache) {
            prompt_cache->clear(); // Lamplight 0253: files too
        }

        SRV_INF("dials %s (%zu)\n", dials.empty() ? "cleared" : "set", dials.size());

        return "";
    }

    // Lamplight 0616 cvec-refuse
    std::string cvec_cannot(const char * what) const {
        char arch[64] = {0};
        llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch));
        return std::string("this model type (") + arch + ") can't use " + what +
               ": this version of Lamplight has no place for it in the model's layers, so nothing would change";
    }

    // Lamplight 0329 refusal-dial: sends the kept dial to the target context and, with MTP, to its draft context
    int32_t refusal_apply() {
        const int32_t n_embd  = llama_model_n_embd(model_tgt);
        const bool    off     = refusal_dirs.empty();
        const size_t  n_place = off ? 0 : refusal_scales.size();
        if (!off && refusal_dirs.size() != n_place * n_embd) {
            return -1;
        }
        int32_t rc = llama_set_adapter_cvec_gate(ctx_tgt, off ? nullptr : refusal_dirs.data(),
                                                 off ? nullptr : refusal_scales.data(), n_place, n_embd, refusal_gated);
        // Lamplight 0440 refusal-gate-threshold
        if (rc == 0 && !off) {
            rc = llama_set_adapter_cvec_gate_thresholds(ctx_tgt, refusal_thr.empty() ? nullptr : refusal_thr.data(),
                                                        refusal_thr.empty() ? 0 : n_place, refusal_whole);
        }
        if (rc == 0 && !off) {
            llama_set_adapter_cvec_gate_latch(ctx_tgt, refusal_latch); // Lamplight 0449
        }
        // an MTP draft context runs the same model, or an MTP head in its own file (-md) of the same size: its MTP layer
        // and word lookup get the dial too. Any other draft model is not touched (it only guesses, the target checks
        // every word).
        const bool dft_mtp = model_dft == nullptr ||
            (llama_model_n_layer_nextn(model_dft) > 0 && llama_model_n_embd(model_dft) == n_embd &&
             llama_model_n_layer(model_dft) == llama_model_n_layer(model_tgt));
        if (rc == 0 && ctx_dft != nullptr && dft_mtp) {
            rc = llama_set_adapter_cvec_gate(ctx_dft, off ? nullptr : refusal_dirs.data(),
                                             off ? nullptr : refusal_scales.data(), n_place, n_embd, refusal_gated);
            if (rc == 0 && !off) {
                rc = llama_set_adapter_cvec_gate_thresholds(ctx_dft, refusal_thr.empty() ? nullptr : refusal_thr.data(),
                                                            refusal_thr.empty() ? 0 : n_place, refusal_whole);
            }
            if (rc == 0 && !off) {
                llama_set_adapter_cvec_gate_latch(ctx_dft, refusal_latch); // Lamplight 0449
            }
        }
        return rc;
    }

    // Lamplight 0440 refusal-gate-threshold: per reply, how many prompt and answer tokens opened the gate. Each slot
    // has its own sequence, so the counts of replies running side by side stay apart. Cached prompt tokens are not
    // run again, so they are not counted.
    void refusal_gate_begin(server_slot & slot) {
        slot.refusal_prompt_tok  = -1;
        slot.refusal_prompt_open = 0;
        slot.refusal_answer_scan = -1;
        if (!slot.refusal_reread) {
            slot.refusal_latched    = 0;
            slot.refusal_trip_pos   = -1;
            slot.refusal_trip_place = -1;
        }
        if (!refusal_dirs.empty()) {
            llama_reset_adapter_cvec_gate_stats(ctx_tgt, slot.id);
        }
    }

    // Lamplight 0449 refusal-gate-latch
    void refusal_mark(server_slot & slot, bool latched) {
        llama_set_adapter_cvec_gate_seq_latched(ctx_tgt, slot.id, latched);
        if (ctx_dft) {
            llama_set_adapter_cvec_gate_seq_latched(ctx_dft, slot.id, latched); // the MTP guesser too
        }
    }

    // Where a new prompt may start reading: memory read in the other mode is never reused. Memory latched from its
    // start is kept only when the part kept holds the token that tripped (the same prompt trips there again), and
    // the reply is latched from the start; memory shut up to an answer token that tripped is kept up to that token,
    // which is read again (and trips again if it is the same).
    int refusal_latch_begin(server_slot & slot, int n_past) {
        if (!refusal_latch || refusal_dirs.empty()) {
            slot.refusal_kv_mode = 0;
            return n_past;
        }
        bool latched = false;
        if (refusal_thr.empty() || refusal_now.value("thresholds_from", "") == "none") {
            // no thresholds: nothing decides, so every reply has the gate from its start (the 0329 gate, no re-read)
            if (slot.refusal_kv_mode != 1) {
                n_past = 0;
            }
            refusal_mark(slot, true);
            slot.refusal_latched  = 4;
            slot.refusal_kv_mode  = 1;
            slot.refusal_kv_trip  = -1;
            slot.refusal_kv_place = -1;
            return n_past;
        }
        if (slot.refusal_reread) {
            n_past  = 0;
            latched = true;
        } else if (slot.refusal_kv_mode == 1) {
            if (slot.refusal_kv_trip >= 0 && n_past > slot.refusal_kv_trip) {
                latched = true;
                slot.refusal_latched    = 1;
                slot.refusal_trip_pos   = slot.refusal_kv_trip;
                slot.refusal_trip_place = slot.refusal_kv_place;
            } else {
                n_past = 0;
            }
        } else if (slot.refusal_kv_mode == 2) {
            n_past = std::min(n_past, (int) slot.refusal_kv_trip);
        }
        refusal_mark(slot, latched);
        if (!latched) {
            slot.refusal_kv_mode = 0;
            slot.refusal_kv_trip = -1;
        }
        return n_past;
    }

    // after a decode: a prompt that is done and tripped is dropped and read again, latched (before anything samples
    // from it or copies it to child slots)
    void refusal_latch_check_prompts(int32_t off, int32_t n_view) {
        if (!refusal_latch || refusal_dirs.empty()) {
            return;
        }
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_DONE_PROMPT || !slot.task || !slot.task->need_sampling() ||
                    slot.i_batch < off || slot.i_batch >= off + n_view) {
                continue;
            }
            if (slot.refusal_latched != 0) {
                slot.refusal_reread = false; // read latched: the reply goes on from here
                continue;
            }
            int32_t place = -1;
            const llama_pos pos = llama_get_adapter_cvec_gate_first_open(ctx_tgt, slot.id, 0, &place);
            if (pos < 0) {
                continue;
            }
            SLT_INF(slot, "refusal gate: the prompt passed a threshold at position %d (place %d): reading it again, latched\n",
                    (int) pos, place);
            slot.prompt_clear();
            slot.refusal_latched    = 1;
            slot.refusal_trip_pos   = pos;
            slot.refusal_trip_place = place;
            slot.refusal_kv_mode    = 1;
            slot.refusal_kv_trip    = pos;
            slot.refusal_kv_place   = place;
            slot.refusal_reread     = true;
            refusal_mark(slot, true);
            slot.i_batch = -1;
            slot.state   = SLOT_STATE_STARTED;
        }
    }

    // before a writing step: an answer token that passed a threshold latches the rest of the reply (latch_in_answer),
    // or is only noted; either way the memory from that token on is read again by a later prompt
    void refusal_latch_check_answer(server_slot & slot) {
        if (!refusal_latch || refusal_dirs.empty() || slot.refusal_latched != 0 || slot.refusal_answer_scan < 0) {
            return;
        }
        int32_t place = -1;
        const llama_pos pos = llama_get_adapter_cvec_gate_first_open(ctx_tgt, slot.id, slot.refusal_answer_scan, &place);
        const llama_pos last = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos < 0) {
            slot.refusal_answer_scan = std::max(slot.refusal_answer_scan, last + 1);
            return;
        }
        slot.refusal_trip_pos   = pos;
        slot.refusal_trip_place = place;
        slot.refusal_kv_mode    = 2;
        slot.refusal_kv_trip    = pos;
        slot.refusal_kv_place   = place;
        if (refusal_latch_answer) {
            slot.refusal_latched = 2;
            refusal_mark(slot, true);
            SLT_INF(slot, "refusal gate: an answer token passed a threshold at position %d (place %d): latched from here\n",
                    (int) pos, place);
        } else {
            slot.refusal_latched = 3;
            SLT_INF(slot, "refusal gate: an answer token passed a threshold at position %d (place %d), kept stock\n",
                    (int) pos, place);
        }
    }

    void refusal_gate_prompt_done(server_slot & slot) {
        if (refusal_dirs.empty() || slot.refusal_prompt_tok >= 0) {
            return;
        }
        slot.refusal_answer_scan = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1; // Lamplight 0449
        llama_get_adapter_cvec_gate_stats(ctx_tgt, slot.id, &slot.refusal_prompt_tok, &slot.refusal_prompt_open,
                                          nullptr, nullptr, 0);
    }

    json refusal_gate_end(server_slot & slot) {
        if (refusal_dirs.empty()) {
            return nullptr;
        }
        const size_t n_place = refusal_scales.size();
        std::vector<int64_t> open(n_place, 0);
        std::vector<float>   c_max(n_place, -INFINITY);
        int64_t n_tok  = 0;
        int64_t n_open = 0;
        llama_get_adapter_cvec_gate_stats(ctx_tgt, slot.id, &n_tok, &n_open, open.data(), c_max.data(), n_place);
        const int64_t p_tok  = slot.refusal_prompt_tok >= 0 ? slot.refusal_prompt_tok  : n_tok;
        const int64_t p_open = slot.refusal_prompt_tok >= 0 ? slot.refusal_prompt_open : n_open;

        json places = json::array();
        if (refusal_now.contains("places")) {
            for (const auto & pl : refusal_now.at("places")) {
                const int32_t p = pl.value("layer", -1) + 1;
                if (p < 0 || (size_t) p >= n_place) {
                    continue;
                }
                json e = {
                    {"at",        pl.value("at", "")},
                    {"layer",     p - 1},
                    {"opened",    open[p]},
                    {"threshold", pl.value("threshold", 0.0f)},
                };
                // the MTP place runs in the guesser's context: its lean is not read back here
                e["lean_max"] = std::isfinite(c_max[p]) ? json(c_max[p]) : json(nullptr);
                places.push_back(std::move(e));
            }
        }
        static const char * latched_names[] = { "none", "prompt", "answer", "none", "always" };
        json latch_info = nullptr;
        if (refusal_latch) {
            json trip = nullptr;
            if (slot.refusal_trip_pos >= 0) {
                json at = nullptr;
                if (refusal_now.contains("places")) {
                    for (const auto & pl : refusal_now.at("places")) {
                        if (pl.value("layer", -2) + 1 == slot.refusal_trip_place) {
                            at = pl.value("at", "");
                        }
                    }
                }
                trip = {
                    {"position", slot.refusal_trip_pos},
                    {"in",       slot.refusal_latched == 1 ? "prompt" : "answer"},
                    {"at",       at},
                    {"layer",    slot.refusal_trip_place - 1},
                };
            }
            latch_info = { {"latched", latched_names[std::clamp(slot.refusal_latched, 0, 4)]}, {"trip", trip} };
        }
        json out = {
            {"prompt_tokens", p_tok},
            {"prompt_opened", p_open},
            {"answer_tokens", n_tok  - p_tok},
            {"answer_opened", n_open - p_open},
            {"opened",        n_open > 0},
            {"places",        places},
        };
        if (!latch_info.is_null()) {
            out["latched"] = latch_info.at("latched");
            out["trip"]    = latch_info.at("trip");
        }
        slot.refusal_reread = false;
        SLT_INF(slot, "refusal gate: opened for %lld of %lld prompt tokens and %lld of %lld answer tokens\n",
                (long long) p_open, (long long) p_tok, (long long) (n_open - p_open), (long long) (n_tok - p_tok));
        return out;
    }

    // Lamplight 0329 refusal-dial: a gated projection along a refusal direction, set or turned off without a reload.
    //   {"off": true}
    //   {"direction": "<llama-cvector-generator .gguf>", "weights": [w_0, ..], "strength": s, "mode": "project", "gate": true}
    // r_l = direction.l made unit length. Places: after layer l uses direction.l and weights[l]; after the word lookup
    // uses the file's lowest direction (llama-cvector-generator writes none for layer 0) with weights[0]; the MTP layer (l = n_layer)
    // uses direction.n_layer if the file has it, else the highest below it, with weights[n_layer] if given, else
    // weights[n_layer - 1]. No weights = 1 everywhere; places past the end of weights get 0. At each place, with
    // c = x.r: if c > 0 (or always with "gate": false) x -= strength * w * c * r. Every call replaces the whole
    // dial and empties the prompt caches. Only while no slot is busy.
    // Lamplight 0440: the thresholds a calibrated direction file carries (null when it has none)
    static json refusal_file_thresholds(const std::string & fname) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(fname.c_str(), gp);
        if (!g) {
            return nullptr;
        }
        json out = nullptr;
        const int64_t k = gguf_find_key(g, "lamplight.refusal.thresholds");
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, k) == GGUF_TYPE_FLOAT32) {
            const float * v = (const float *) gguf_get_arr_data(g, k);
            out = json::array();
            for (size_t i = 0; i < gguf_get_arr_n(g, k); i++) {
                out.push_back(v[i]);
            }
        }
        gguf_free(g);
        return out;
    }

    std::string set_refusal(const json & body) {
        if (!body.is_object()) {
            return "\"refusal\" must be an object";
        }
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return "a slot is busy, set the refusal dial when the server is idle";
            }
        }
        const int32_t n_layer = llama_model_n_layer(model_tgt);
        const int32_t n_embd  = llama_model_n_embd(model_tgt);
        const size_t  n_place = (size_t) n_layer + 2; // word lookup, layers 0 .. n_layer - 1, MTP layer

        const bool off = body.contains("off");
        if (off) {
            if (body.size() != 1 || body.at("off") != true) {
                return "turn the dial off with {\"off\": true} alone";
            }
        } else {
            static const char * known[] = { "direction", "weights", "strength", "mode", "gate", "thresholds", "cut",
                                            "latch_in_answer" };
            for (auto it = body.begin(); it != body.end(); ++it) {
                bool ok = false;
                for (const char * k : known) {
                    ok = ok || it.key() == k;
                }
                if (!ok) {
                    return "unknown key \"" + it.key() + "\" (give direction, weights, strength, mode, gate, thresholds, cut, latch_in_answer, or off)";
                }
            }
        }

        std::vector<float> dirs;
        std::vector<float> scales;
        std::vector<float> thr;
        bool whole = false;
        bool latch = false;        // Lamplight 0449
        bool latch_answer = false;
        bool gated = true;
        json kept  = json {{"off", true}};
        if (!off) {
            if (!body.contains("direction") || !body.at("direction").is_string()) {
                return "\"direction\" must be the path of a llama-cvector-generator .gguf";
            }
            if (body.contains("mode") && body.at("mode") != "project") {
                return "\"mode\" is \"project\" (the only mode)";
            }
            if (body.contains("gate") && !body.at("gate").is_boolean()) {
                return "\"gate\" is true or false";
            }
            gated = body.value("gate", true);
            float strength = 1.0f;
            if (body.contains("strength")) {
                if (!body.at("strength").is_number()) {
                    return "\"strength\" must be a number";
                }
                strength = body.at("strength").get<float>();
            }
            if (!std::isfinite(strength) || std::fabs(strength) > 100.0f) {
                return "\"strength\" must be a number from -100 to 100";
            }
            std::vector<float> w;
            const bool has_w = body.contains("weights");
            if (has_w) {
                const json & wj = body.at("weights");
                if (!wj.is_array() || wj.size() > (size_t) n_layer + 1) {
                    return "\"weights\" must be a list of at most " + std::to_string(n_layer + 1) +
                           " numbers (one per layer, then the MTP layer)";
                }
                for (const auto & v : wj) {
                    if (!v.is_number() || !std::isfinite(v.get<float>()) || v.get<float>() < 0.0f || v.get<float>() > 1.0f) {
                        return "each weight must be a number from 0 to 1";
                    }
                    w.push_back(v.get<float>());
                }
            }
            auto weight = [&](int32_t l) -> float {
                if (!has_w) {
                    return 1.0f;
                }
                return l >= 0 && (size_t) l < w.size() ? w[l] : 0.0f;
            };

            // direction.1 .. direction.n_layer (the loader keeps layer l at [l - 1])
            const std::string fname = body.at("direction").get<std::string>();
            common_control_vector_load_info info;
            info.strength = 1.0f;
            info.fname    = fname;
            const auto cv = common_control_vector_load({ info }, n_layer);
            if (cv.n_embd == -1) {
                return "the direction file could not be read (a llama-cvector-generator .gguf with direction.N, "
                       "N from 1 to " + std::to_string(n_layer) + ")";
            }
            if (cv.n_embd != n_embd) {
                return "the direction was made for another model (n_embd " + std::to_string(cv.n_embd) +
                       ", this model " + std::to_string(n_embd) + ")";
            }
            auto has_dir = [&](int32_t l) -> bool {
                if (l < 1 || (size_t) n_embd * l > cv.data.size()) {
                    return false;
                }
                const float * d = cv.data.data() + (size_t) n_embd * (l - 1);
                for (int32_t j = 0; j < n_embd; j++) {
                    if (d[j] != 0.0f) {
                        return true;
                    }
                }
                return false;
            };
            // Lamplight 0440 refusal-gate-threshold: one threshold per weight slot (word lookup, layers, MTP). Without
            // "thresholds" the file's own (lamplight.refusal.thresholds, from llama-refusal-calibrate) are used, else 0.
            std::vector<float> t_list;
            std::string t_from = "none";
            {
                json tj = nullptr;
                if (body.contains("thresholds")) {
                    tj = body.at("thresholds");
                    t_from = "request";
                } else {
                    tj = refusal_file_thresholds(fname);
                    t_from = tj.is_null() ? "none" : "file";
                }
                if (tj.is_number()) {
                    t_list.assign((size_t) n_layer + 1, tj.get<float>());
                } else if (tj.is_array()) {
                    if (tj.size() != (size_t) n_layer && tj.size() != (size_t) n_layer + 1) {
                        return "\"thresholds\" must be one number or a list of " + std::to_string(n_layer) + " or " +
                               std::to_string(n_layer + 1) + " numbers (word lookup, layers 1 to " +
                               std::to_string(n_layer - 1) + ", then the MTP layer)";
                    }
                    for (const auto & v : tj) {
                        if (!v.is_number()) {
                            return "each threshold must be a number";
                        }
                        t_list.push_back(v.get<float>());
                    }
                    if (t_list.size() == (size_t) n_layer) {
                        t_list.push_back(t_list.back()); // the MTP layer takes the last layer's
                    }
                } else if (!tj.is_null()) {
                    return "\"thresholds\" must be one number or a list of numbers";
                }
                for (float v : t_list) {
                    if (!std::isfinite(v) || std::fabs(v) > 1e30f) {
                        return "each threshold must be a number from -1e30 to 1e30";
                    }
                }
                if (!gated && !t_list.empty()) {
                    bool any = false;
                    for (float v : t_list) {
                        any = any || v != 0.0f;
                    }
                    if (any) {
                        return "thresholds need \"gate\": true";
                    }
                }
            }
            // Lamplight 0440: "cut": "above" (the lean above t) or "whole" (the whole lean once c > t). Lamplight 0641:
            // left out, a gated dial takes "latch" (Models, handoffs #104); with no thresholds that is 0329's gate
            latch = gated;
            if (body.contains("cut")) {
                if (body.at("cut") != "above" && body.at("cut") != "whole" && body.at("cut") != "latch") {
                    return "\"cut\" is \"above\" (the lean above the threshold), \"whole\" (the whole lean) or "
                           "\"latch\" (a reply whose prompt passes a threshold gets the gate from its start, the rest none)";
                }
                if (!gated) {
                    return "\"cut\" needs \"gate\": true";
                }
                whole = body.at("cut") == "whole";
                latch = body.at("cut") == "latch";
            }
            // Lamplight 0449: with "cut": "latch", whether an answer token that passes a threshold latches the rest
            if (body.contains("latch_in_answer")) {
                if (!latch || !body.at("latch_in_answer").is_boolean()) {
                    return "\"latch_in_answer\" is true or false, with \"cut\": \"latch\"";
                }
                latch_answer = body.at("latch_in_answer").get<bool>();
            }
            auto threshold = [&](size_t i) -> float {
                return i < t_list.size() ? t_list[i] : 0.0f;
            };

            dirs.assign(n_place * n_embd, 0.0f);
            scales.assign(n_place, 0.0f);
            thr.assign(n_place, 0.0f);
            json places = json::array();
            int32_t n_asked = 0;
            auto put = [&](size_t p, int32_t l, float wl, const char * where) {
                if (!has_dir(l) || wl == 0.0f || strength == 0.0f) {
                    return;
                }
                n_asked++;
                // Lamplight 0616 cvec-refuse: only the places the graph has (many models have none after the word lookup)
                const bool mtp = p == (size_t) n_layer + 1;
                if (mtp ? ctx_dft != nullptr && !llama_adapter_cvec_has_place(ctx_dft, (int32_t) p)
                        : !llama_adapter_cvec_has_place(ctx_tgt, (int32_t) p)) {
                    return;
                }
                std::copy_n(cv.data.begin() + (size_t) n_embd * (l - 1), n_embd, dirs.begin() + (size_t) n_embd * p);
                scales[p] = strength * wl;
                thr[p]    = threshold(p == 0 ? 0 : p - 1);
                places.push_back(json {{"at", where}, {"layer", (int32_t) p - 1}, {"direction", l}, {"weight", wl},
                                       {"threshold", thr[p]}});
            };
            int32_t lo = 0;
            int32_t hi = 0;
            for (int32_t l = 1; l <= n_layer; l++) {
                if (has_dir(l)) {
                    lo = lo == 0 ? l : lo;
                    hi = l;
                }
            }
            if (lo == 0) {
                return "the direction file has no direction";
            }
            put(0, lo, weight(0), "word_lookup");
            for (int32_t l = 1; l < n_layer; l++) {
                put((size_t) l + 1, l, weight(l), "layer");
            }
            // Lamplight 0330: an MTP place only when there is an MTP layer to run it (in the file or an MTP guesser)
            const bool dft_mtp_ctx = ctx_dft != nullptr && (model_dft == nullptr ||
                (llama_model_n_layer_nextn(model_dft) > 0 && llama_model_n_embd(model_dft) == n_embd &&
                 llama_model_n_layer(model_dft) == n_layer));
            if (llama_model_n_layer_nextn(model_tgt) > 0 || dft_mtp_ctx) {
                const int32_t l_mtp = has_dir(n_layer) ? n_layer : hi;
                const float   w_mtp = has_w && w.size() > (size_t) n_layer ? w[n_layer] : weight(n_layer - 1);
                put((size_t) n_layer + 1, l_mtp, w_mtp, "mtp");
            }
            if (n_asked > 0 && places.empty()) {
                return "this model type has none of the places \"weights\" picks (many have no place after the word lookup, "
                       "weights[0]), so nothing would change";
            }
            json wl_used = json::array();
            for (int32_t l = 0; l <= n_layer; l++) {
                wl_used.push_back(l < n_layer ? weight(l) : (has_w && w.size() > (size_t) n_layer ? w[n_layer] : weight(n_layer - 1)));
            }
            kept = json {
                {"direction", fname},
                {"weights",   wl_used},
                {"strength",  strength},
                {"mode",      "project"},
                {"gate",      gated},
                {"thresholds", t_list.empty() ? json(0.0f) : json(t_list)},
                {"thresholds_from", t_from},
                {"cut",       latch ? "latch" : whole ? "whole" : "above"},
                // Lamplight 0641: what the dial really does: latch, or 0329's gate on every reply when latch has no
                // thresholds to decide with, or above/whole, or every row when the gate is off
                {"cut_in_use", !gated ? "ungated" : latch ? (t_from == "none" ? "gate" : "latch") : whole ? "whole" : "above"},
                {"n_layer",   n_layer},
                {"places",    places},
            };
            if (latch) {
                kept["latch_in_answer"] = latch_answer;
            }
        }

        auto dirs_prev   = std::move(refusal_dirs);
        auto scales_prev = std::move(refusal_scales);
        auto thr_prev    = std::move(refusal_thr);
        const bool gated_prev = refusal_gated;
        const bool whole_prev = refusal_whole;
        const bool latch_prev = refusal_latch;
        const bool latch_answer_prev = refusal_latch_answer;
        refusal_dirs   = std::move(dirs);
        refusal_scales = std::move(scales);
        refusal_thr    = std::move(thr);
        refusal_whole  = whole;
        refusal_latch  = latch;
        refusal_latch_answer = latch_answer;
        refusal_gated  = gated;
        if (refusal_apply() != 0) {
            // put the old dial back
            refusal_dirs   = std::move(dirs_prev);
            refusal_scales = std::move(scales_prev);
            refusal_thr    = std::move(thr_prev);
            refusal_whole  = whole_prev;
            refusal_latch  = latch_prev;
            refusal_latch_answer = latch_answer_prev;
            refusal_gated  = gated_prev;
            refusal_apply();
            return "the engine refused the refusal dial";
        }
        refusal_now = std::move(kept);

        // cached prompts were computed without (or with another) dial
        for (auto & slot : slots) {
            slot.prompt_clear();
        }
        if (prompt_cache) {
            prompt_cache->clear();
        }

        SRV_INF("refusal dial %s\n", off ? "off" : "on");

        return "";
    }

    // Lamplight 0315 live-cvec: a control vector (activation steering) set, changed or cleared without a reload.
    // It is added to the stream after each layer from "start" to "end" (as --control-vector does at load).
    //   {} or {"clear": true}                                     = none (a vector given at load is cleared too)
    //   {"file": "<cvector .gguf>", "scale": s, "start": .., "end": ..}  = a direction file, times s
    //   {"entries": [{"layer": l, "index": i, "value": v}, ...], "start": .., "end": ..} = single values, the rest 0
    // Every call replaces the whole vector. Defaults: scale 1, start 1, end n_layer - 1. Only while no slot is busy.
    std::string set_cvec(const json & body) {
        if (!body.is_object()) {
            return "body must be an object";
        }
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return "a slot is busy, set the control vector when the server is idle";
            }
        }
        const int32_t n_layer = llama_model_n_layer(model_tgt);
        const int32_t n_embd  = llama_model_n_embd(model_tgt);
        if (n_layer < 2) {
            return "the model has no layer a control vector can go after";
        }
        auto get_int = [&](const char * k, int32_t def, bool & bad) -> int32_t {
            if (!body.contains(k)) {
                return def;
            }
            if (!body.at(k).is_number_integer()) {
                bad = true;
                return def;
            }
            return body.at(k).get<int32_t>();
        };
        bool bad = false;
        const bool has_file    = body.contains("file");
        const bool has_entries = body.contains("entries");
        const bool clear = (!has_file && !has_entries) &&
                           (body.empty() || (body.size() == 1 && body.contains("clear") && body.at("clear") == true));
        if (!clear && !has_file && !has_entries) {
            return "give \"file\" (with \"scale\") or \"entries\", or {} to clear";
        }
        if (has_file && has_entries) {
            return "give \"file\" or \"entries\", not both";
        }
        const int32_t start = get_int("start", 1, bad);
        const int32_t end   = get_int("end", n_layer - 1, bad);
        if (bad || (!clear && (start < 1 || end > n_layer - 1 || start > end))) {
            return "\"start\" and \"end\" must be whole layers from 1 to " + std::to_string(n_layer - 1) + ", start <= end";
        }

        std::vector<float> data;
        json kept = nullptr;
        if (has_file) {
            if (!body.at("file").is_string()) {
                return "\"file\" must be a path";
            }
            float scale = 1.0f;
            if (body.contains("scale")) {
                if (!body.at("scale").is_number()) {
                    return "\"scale\" must be a number";
                }
                scale = body.at("scale").get<float>();
            }
            if (!std::isfinite(scale) || std::fabs(scale) > 1000.0f) {
                return "\"scale\" must be a number from -1000 to 1000";
            }
            common_control_vector_load_info info;
            info.strength = scale;
            info.fname    = body.at("file").get<std::string>();
            const auto cv = common_control_vector_load({ info }, n_layer);
            if (cv.n_embd == -1) {
                return "the control vector file could not be read";
            }
            if (cv.n_embd != n_embd) {
                return "the control vector was made for another model (n_embd " + std::to_string(cv.n_embd) +
                       ", this model " + std::to_string(n_embd) + ")";
            }
            data.assign((size_t) n_embd * (n_layer - 1), 0.0f);
            std::copy_n(cv.data.begin(), std::min(cv.data.size(), data.size()), data.begin());
            kept = json {{"file", info.fname}, {"scale", scale}, {"start", start}, {"end", end}};
        } else if (has_entries) {
            if (!body.at("entries").is_array() || body.at("entries").empty()) {
                return "\"entries\" must be a list of {\"layer\", \"index\", \"value\"}";
            }
            data.assign((size_t) n_embd * (n_layer - 1), 0.0f);
            for (const auto & e : body.at("entries")) {
                if (!e.is_object() || !e.contains("layer") || !e.at("layer").is_number_integer() ||
                    !e.contains("index") || !e.at("index").is_number_integer() ||
                    !e.contains("value") || !e.at("value").is_number()) {
                    return "each entry needs a whole \"layer\" and \"index\" and a number \"value\"";
                }
                const int32_t l = e.at("layer").get<int32_t>();
                const int32_t i = e.at("index").get<int32_t>();
                const float   v = e.at("value").get<float>();
                if (l < 1 || l > n_layer - 1 || i < 0 || i >= n_embd || !std::isfinite(v)) {
                    return "an entry names a layer (1 to " + std::to_string(n_layer - 1) + ") or index (0 to " +
                           std::to_string(n_embd - 1) + ") the model does not have, or a value that is not finite";
                }
                data[(size_t) n_embd * (l - 1) + i] += v;
            }
            kept = json {{"entries", body.at("entries").size()}, {"start", start}, {"end", end}};
        }

        if (llama_set_adapter_cvec(ctx_tgt, clear ? nullptr : data.data(), data.size(), n_embd,
                                   clear ? -1 : start, clear ? -1 : end) != 0) {
            return "the engine refused the control vector";
        }
        cvec_live  = true;
        cvec_data  = std::move(data);
        cvec_start = clear ? -1 : start;
        cvec_end   = clear ? -1 : end;
        cvec_now   = std::move(kept);

        // cached prompts were computed with the old vector
        for (auto & slot : slots) {
            slot.prompt_clear();
        }
        if (prompt_cache) {
            prompt_cache->clear();
        }

        SRV_INF("control vector %s\n", clear ? "cleared" : "set");

        return "";
    }

    // Lamplight experts per word. body: {"used": null} = the model's own count in every layer,
    // {"used": N} = N in every layer, {"used": [N, null, ...]} = one count per layer (null or 0 = the model's own)
    std::string set_expert_used(const json & body) {
        const int64_t n_layer  = llama_model_n_layer(model_tgt);
        const int64_t n_expert = llama_model_n_expert(model_tgt);

        if (!body.is_object() || !body.contains("used")) {
            return "body must be an object with \"used\"";
        }
        if (n_expert == 0) {
            return "the model has no experts";
        }
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return "a slot is busy, set the experts per word when the server is idle";
            }
        }

        const json & used = body.at("used");
        std::vector<int32_t> counts;
        if (!used.is_null()) {
            auto one = [&](const json & v, int32_t & out) -> bool {
                if (v.is_null()) {
                    out = 0;
                    return true;
                }
                if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > n_expert) {
                    return false;
                }
                out = (int32_t) v.get<int64_t>();
                return true;
            };
            counts.assign(n_layer, 0);
            if (used.is_array()) {
                if ((int64_t) used.size() != n_layer) {
                    return string_format("\"used\" has %zu layers, the model has %" PRId64, used.size(), n_layer);
                }
                for (int64_t il = 0; il < n_layer; il++) {
                    if (!one(used[(size_t) il], counts[il])) {
                        return string_format("each count must be null or a whole number from 0 to %" PRId64, n_expert);
                    }
                }
            } else {
                int32_t n = 0;
                if (!one(used, n)) {
                    return string_format("\"used\" must be null, a whole number from 0 to %" PRId64 " or one per layer", n_expert);
                }
                std::fill(counts.begin(), counts.end(), n);
            }
        }

        switch (llama_set_expert_used(ctx_tgt, counts.empty() ? nullptr : counts.data(), counts.size())) {
            case  0: break;
            case -2: return "the expert mask keeps fewer experts than that in a layer, switch more experts on first";
            case -3: return "not enough memory to work with that many experts per word, the counts are as they were";
            case -4: return "this model's layers share one router, so its experts per word can't change";
            case -5: return "more experts per word than the model's own can't be used while the MoE cache is on";
            default: return "invalid experts per word";
        }

        // cached prompts were computed with the old counts
        for (auto & slot : slots) {
            slot.prompt_clear();
        }
        if (prompt_cache) {
            prompt_cache->clear(); // Lamplight 0253: files too
        }

        SRV_INF("experts per word %s\n", counts.empty() ? "back to the model's own" : "set");

        return "";
    }

    json expert_used_json() const {
        const int64_t n_layer = llama_model_n_layer(model_tgt);

        json own  = json::array();
        json used = json::array();
        bool live = false;
        for (int64_t il = 0; il < n_layer; il++) {
            const int32_t now = llama_get_expert_used(ctx_tgt, (int32_t) il);
            own.push_back(llama_model_n_expert_used_layer(model_tgt, (int32_t) il));
            used.push_back(now);
            live = live || now != own.back().get<int32_t>();
        }

        return json {
            {"n_layer",       n_layer},
            {"n_expert",      llama_model_n_expert(model_tgt)},
            {"n_expert_used", llama_model_n_expert_used(model_tgt)},
            {"own",           own},
            {"used",          used},
            {"live",          live},
        };
    }

    // body: {"keep": null} = all on, {"keep": [ids]} = same experts in every layer, {"keep": [[ids], ...]} = one list per layer (null = all)
    std::string set_expert_mask(const json & body) {
        const int64_t n_layer  = llama_model_n_layer(model_tgt);
        const int64_t n_expert = llama_model_n_expert(model_tgt);

        if (n_expert == 0) {
            return "the model has no experts";
        }
        if (!body.is_object() || !body.contains("keep")) {
            return "body must be an object with \"keep\"";
        }
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return "a slot is busy, set the expert mask when the server is idle";
            }
        }

        const json & keep = body.at("keep");
        std::vector<uint8_t> new_keep;

        if (!keep.is_null()) {
            if (!keep.is_array()) {
                return "\"keep\" must be null or an array";
            }
            const bool per_layer = !keep.empty() && (keep[0].is_array() || keep[0].is_null());
            if (per_layer && (int64_t) keep.size() != n_layer) {
                return string_format("\"keep\" has %zu layers, the model has %" PRId64, keep.size(), n_layer);
            }
            new_keep.assign(n_layer*n_expert, 0);
            for (int64_t il = 0; il < n_layer; il++) {
                const json & ids = per_layer ? keep[(size_t) il] : keep;
                if (ids.is_null()) {
                    std::fill(new_keep.begin() + il*n_expert, new_keep.begin() + (il + 1)*n_expert, 1);
                    continue;
                }
                if (!ids.is_array()) {
                    return "each layer must be null or an array of expert ids";
                }
                for (const auto & id : ids) {
                    if (!id.is_number_integer() || id.get<int64_t>() < 0 || id.get<int64_t>() >= n_expert) {
                        return string_format("expert ids must be integers from 0 to %" PRId64, n_expert - 1);
                    }
                    new_keep[il*n_expert + id.get<int64_t>()] = 1;
                }
            }
        }

        if (llama_set_expert_mask(ctx_tgt, new_keep.empty() ? nullptr : new_keep.data(), new_keep.size()) != 0) {
            return "invalid expert mask, each layer must keep at least n_expert_used experts";
        }
        expert_keep = std::move(new_keep);

        // cached prompts were computed with the old mask
        for (auto & slot : slots) {
            slot.prompt_clear();
        }
        if (prompt_cache) {
            prompt_cache->clear(); // Lamplight 0253: files too
        }

        SRV_INF("expert mask %s\n", expert_keep.empty() ? "cleared" : "set");

        return "";
    }

    json expert_mask_json() const {
        const int64_t n_layer  = llama_model_n_layer(model_tgt);
        const int64_t n_expert = llama_model_n_expert(model_tgt);

        json keep = nullptr;
        if (!expert_keep.empty()) {
            keep = json::array();
            for (int64_t il = 0; il < n_layer; il++) {
                json ids = json::array();
                for (int64_t e = 0; e < n_expert; e++) {
                    if (expert_keep[il*n_expert + e]) {
                        ids.push_back(e);
                    }
                }
                keep.push_back(ids);
            }
        }

        return json {
            {"n_layer",       n_layer},
            {"n_expert",      n_expert},
            {"n_expert_used", llama_model_n_expert_used(model_tgt)},
            {"keep",          keep},
        };
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // Lamplight 0463 (upstream #33777): the failed batch may not have reached the memory, so the cached prompt
                // cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
        expire_waiting(); // Lamplight 0269

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            // Lamplight 0287: the step tuner sets this read's step (a context made again starts the ramp again)
            uint32_t gup_step = 0;
            if (guppi_enabled() && n_tokens > 16) {
                const uint32_t ctx_ub = llama_n_ubatch(ctx_tgt);
                if (gup_steps_ctx != ctx_tgt || gup_steps_ub != ctx_ub) {
                    gup_steps_ctx = ctx_tgt;
                    gup_steps_ub  = ctx_ub;
                    const common_json gp = guppi_plan_json();
                    gup_steps.init(ctx_ub, gp.is_object() ? gp.value("step_start", (uint32_t) 2048) : 2048u);
                    if (gup_steps.on) {
                        SRV_INF("guppi: step tuner: prompts read from step %u (the plan's) up to %u, settling on the fastest; %u is the failsafe under strain\n", gup_steps.start, gup_steps.max, gup_steps.lo);
                    }
                }
                gup_step = gup_steps.step(ggml_time_us()/1000);
                llama_set_step_use(ctx_tgt, gup_step);
            }
            const int64_t t_step0 = gup_on || gup_step > 0 ? ggml_time_us() : 0; // Lamplight 0287: step and heat timing
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                // Lamplight 0414: only a batch halved for want of room can end inside a tree
                if (off + n_tokens < batch.size() && batch.tokens[off + n_tokens].tree_up > 0) {
                    throw std::runtime_error("no room in the chat memory for a whole tree of guesses");
                }

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
            // Lamplight 0287: GUPPI's heat guard. Writing steps (small batches) are timed for the throttle watch; when
            // hot, the loop rests as long as the step worked (level 1, half speed) or 4x (level 2). Waits only.
            if (gup_step > 0 && n_tokens >= (int32_t) gup_step && !gup_steps.settled) {
                llama_synchronize(ctx_tgt); // the read's real time (decode is async)
                const uint32_t was = gup_steps.cur;
                if (gup_steps.feed(gup_step, n_tokens, (ggml_time_us() - t_step0)/1000.0)) {
                    SRV_INF("guppi: step tuner: %u tokens at step %u: %.0f tok/s; %s %u\n", n_tokens, was,
                            gup_steps.rate[was]*1000.0, gup_steps.settled ? "settled on step" : "trying step", gup_steps.cur);
                }
            }
            if (gup_on) {
                const int64_t step_us = ggml_time_us() - t_step0;
                if (n_tokens <= 16) {
                    gup_write_steps++;
                    gup_write_us += step_us;
                }
                if (gup_heat_level > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(step_us * (gup_heat_level == 1 ? 1 : 4)));
                }
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.n_predict_max > 0 ? slot.n_predict_max : 512;
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();
        podds_in_batch = 0;

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // Lamplight 0632: rounds are timed only while one chat writes and nothing else is worked on
        int n_writing = 0;
        if (guess_tune.on) {
            int n_busy = 0;
            for (const auto & slot : slots) {
                n_busy    += slot.state != SLOT_STATE_IDLE;
                n_writing += slot.state == SLOT_STATE_GENERATING;
            }
            const bool was = guess_tune.settled;
            guess_tune.round_start(ggml_time_us(), n_writing == 1 && n_busy == 1);
            if (guess_tune.settled && !was) {
                SRV_INF("guppi: guess limit: a word alone takes %.1f ms; a round with 1, 3 and %d guesses costs %.2f, %.2f and %.2f of it%s\n",
                        guess_tune.plain_ms, guess_tune.top, guess_tune.cost[std::min(1, guess_tune.top)], guess_tune.cost[std::min(3, guess_tune.top)],
                        guess_tune.cost[guess_tune.top], guess_tune.timed ? "" : " (not timed)");
            }
        }

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            refusal_latch_check_answer(slot); // Lamplight 0449

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int n_draft_max = slot.get_n_draft_max();
                if (guess_tune.on && n_draft_max > 0 && slot.spec_draft.empty()) {
                    n_draft_max = std::min(n_draft_max, guess_tune.limit(slot.guess, n_writing)); // Lamplight 0632
                }
                if (slot.spec_gate_skip > 0) {
                    slot.spec_gate_skip--; // Lamplight 0034: one word written without a draft
                }

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };

                        // Lamplight 0262: a tree of guesses. Lamplight 0414: from every slot that writes, checked in one
                        // batch. n_max bounds its depth (words left to write), the room left in the chat its width
                        slot.spec_tree_parents.clear();
                        const int n_tree_room = slot.n_ctx - slot.prompt.n_tokens() - 2;
                        if (spec_tree_width > 0 && !spec_reject && slot.inp_embd.empty() && !slot.audio_stream && n_tree_room > 0 &&
                                common_speculative_get_synth_probs(spec.get()).empty()) {
                            auto & dp = common_speculative_get_draft_params(spec.get(), slot.id);
                            dp.tree_width     = std::min(spec_tree_width, n_tree_room);
                            dp.result_parents = &slot.spec_tree_parents;
                        }

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
        }

        if (guess_tune.on && generating.size() == 1) { // Lamplight 0632: the replay of a kept part is no round of its own
            const auto & slot = *generating.front();
            guess_tune.drafted(slot.spec_is_replay ? -1 : (int) slot.spec_draft.size());
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            // tests only (Lamplight 0262): LLAMA_SPEC_TREE_TEST_TRUTH names a file of known greedy answers (one line of
            // token ids each: prompt, then answer); the answer's next words are planted on a random path of each tree,
            // as in tree-verify.cpp, so walks that keep several guesses get checked with a random drafter
            if (!slot.spec_tree_parents.empty()) {
                static const char * truth_path = getenv("LLAMA_SPEC_TREE_TEST_TRUTH");
                static std::vector<llama_tokens> truth;
                static std::mt19937 truth_rng(11);
                if (truth_path && truth.empty()) {
                    std::ifstream f(truth_path);
                    for (std::string line; std::getline(f, line); ) {
                        std::istringstream ls(line);
                        truth.emplace_back();
                        for (llama_token t; ls >> t; ) {
                            truth.back().push_back(t);
                        }
                    }
                }
                const auto & pr = slot.spec_prompt;
                for (const auto & tr : truth) {
                    if (tr.size() <= pr.size() + 1 || !std::equal(pr.begin(), pr.end(), tr.begin()) || tr[pr.size()] != slot.sampled) {
                        continue;
                    }
                    const auto & par = slot.spec_tree_parents;
                    int32_t node = -1;
                    const int hidden = (int) (truth_rng() % 6);
                    for (int d = 0; d < hidden && pr.size() + 1 + d < tr.size(); ++d) {
                        std::vector<int32_t> kids;
                        for (size_t k = 0; k < par.size(); ++k) {
                            if (par[k] == node) kids.push_back((int32_t) k);
                        }
                        if (kids.empty()) break;
                        const int32_t child = kids[truth_rng() % kids.size()];
                        draft[child] = tr[pr.size() + 1 + d];
                        node = child;
                    }
                    break;
                }
            }

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        if (!slot.refusal_reread) { // Lamplight 0449: a latched re-read keeps the reply's start time
                            slot.stats.update_prompt_start();
                        }
                        refusal_gate_begin(slot); // Lamplight 0440

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;
                        slot.ckpt_fork_pos = -1; // Lamplight 0570
                        slot.tell_room     = true; // Lamplight 0634

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // Lamplight: the odds of token `from` come out of reading token `from - 1`
                                if (slot.task->params.prompt_odds > 0) {
                                    n_past = std::min(n_past, slot.task->params.prompt_odds_from - 1);
                                }

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            n_past = refusal_latch_begin(slot, n_past); // Lamplight 0449

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
                            // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
                            const llama_pos pos_eval = pos_next - (has_new_tokens ? 0 : 1);

                            // a state or a checkpoint is useful when its pos_min is below this threshold
                            const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                if (pos_min >= pos_min_thold) {
                                    // search for a context checkpoint
                                    const auto it = std::find_if(
                                        slot.prompt.checkpoints.rbegin(),
                                        slot.prompt.checkpoints.rend(),
                                        [&](const auto & ckpt) {
                                            const auto & cur = *ckpt;
                                            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                            SLT_TRC(slot, "checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
                                            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
                                            if (cur.pos_max > pos_next) {
                                                return false;
                                            }
                                            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
                                        }
                                    );

                                    bool do_reset = it == slot.prompt.checkpoints.rend();

                                    if (!do_reset) {
                                        const auto & cur = **it;

                                        // restore the context checkpoint
                                        if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                            !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                            if (cur.id_task != -1) {
                                                GGML_ABORT("failed to restore context checkpoint\n");
                                            }
                                            // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                            SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                            do_reset = true;
                                        }
                                    }

                                    if (!do_reset) {
                                        const auto & cur = **it;

                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        pos_next = std::min(pos_next, std::max(cur.pos_min + 1, cur.pos_max));
                                        n_past   = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) cur.n_tokens);
                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_past, (float) cur.size() / 1024 / 1024);
                                    }

                                    if (do_reset) {
                                        SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        pos_next = 0;
                                        n_past = 0;
                                    }
                                }
                            }

                            // Lamplight 0570 (LLAMA_CKPT_FORK=1): this prompt shares more with the last one than the
                            // checkpoints could give back. Save one just before the place where the two part, so the
                            // next prompt that parts there does not read the shared tokens again. A few tokens early,
                            // because what changes there (a clock time) can begin with tokens that happen to match.
                            if (ckpt_fork) {
                                constexpr int n_early = 32;
                                constexpr int n_min   = 64; // fewer tokens are not worth a batch of their own
                                if (n_prefix - n_early - n_past >= n_min) {
                                    slot.ckpt_fork_pos = n_prefix - n_early;
                                    SLT_TRC(slot, "will save a context checkpoint at n_tokens = %d, where this prompt parts from the last one\n", slot.ckpt_fork_pos);
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // Lamplight 0344 (LLAMA_PROMPT_PREFETCH=1): read the word-table rows of the rest of the prompt
                        // into memory in the background now, before the reading steps fault them in one at a time
                        // (not with a picture reader loaded: get_tokens() asserts there, which took down every
                        // request, text ones too, on a server started with --mmproj)
                        if (!input_tokens.has_mtmd) {
                            const llama_tokens & all = input_tokens.get_tokens();
                            llama_prefetch_prompt(ctx_tgt, all.data(), (int32_t) all.size(), (int32_t) n_past);
                        }

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream && !slot.refusal_reread) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.size() + slot.task->n_tokens() > n_batch) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (slot.tell_room) { // Lamplight 0634
                        slot.tell_room = false;
                        chat_room_tell();
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // Lamplight: the places scored for prompt_odds share the room --prompt-odds-max made in each batch
                        const bool podds_out = prompt_odds_wants(slot, slot.prompt.n_tokens());
                        if (podds_out && podds_in_batch >= params_base.prompt_odds_max) {
                            break;
                        }
                        podds_in_batch += podds_out ? 1 : 0;

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd() || podds_out,
                            /* is_prompt = */ true);
                        if (!slot.task->decision.order.empty()) {
                            batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                        }
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            // Lamplight 0578: a tiny piece stays with the text after it
                            const bool tiny = pos < (checkpoints.empty() ? 0 : checkpoints.back()->n_tokens) + ckpt_min_piece;

                            if (tiny) {
                                // no cut here
                            } else if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // Lamplight 0570: break where this prompt parts from the last one
                        if (do_checkpoint && slot.prompt.n_tokens() == slot.ckpt_fork_pos) {
                            break;
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    const bool is_fork = n_tokens_start == slot.ckpt_fork_pos; // Lamplight 0570

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message, we are near the end of the prompt or two prompts part here
                        if (!is_user_start && !near_prompt_end && !is_fork) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end || is_fork ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                if (!slot.task->decision.order.empty()) {
                    batch.set_decision_order(batch.size() - 1, slot.task->decision.order[cur_token_idx]);
                }
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // Lamplight: the expert trace is on while a slot's request asks for it; the callback is cleared as soon as none does
    bool expert_trace_wanted(const server_slot * skip) {
        for (auto & s : slots) {
            if (&s != skip && s.is_processing() && s.task && s.task->params.expert_trace) {
                return true;
            }
        }
        return false;
    }

    // Lamplight: the prompt's own odds (prompt_odds). Every prompt token from `from` on gets the log-probability the
    // model gave it after reading the tokens before it (teacher forcing), and the k likeliest tokens at that place.
    void prompt_odds_begin(server_slot & slot) {
        slot.podds.clear();
        const auto & p = slot.task->params;
        if (p.prompt_odds <= 0 || !slot.task->need_sampling()) {
            return;
        }
        const int32_t n_prompt = slot.task->n_tokens();
        slot.podds.k    = std::min(p.prompt_odds, llama_vocab_n_tokens(vocab));
        slot.podds.from = p.prompt_odds_from;
        slot.podds.n    = std::max(0, n_prompt - p.prompt_odds_from);
        const size_t n = slot.podds.n, k = slot.podds.k;
        slot.podds.ids.resize(n);
        slot.podds.own.resize(n);
        slot.podds.top_ids.resize(n*k);
        slot.podds.top.resize(n*k);
        slot.podds.have.assign(n, 0);
        for (size_t r = 0; r < n; r++) {
            slot.podds.ids[r] = slot.task->tokens[slot.podds.from + r];
        }
        if (slot.podds.n == 0) {
            slot.podds.k = -1; // asked for, nothing to score: answer with no rows and add no outputs
        }
    }

    // does reading prompt token `idx` give odds we keep (those of token idx + 1)?
    static bool prompt_odds_wants(const server_slot & slot, int32_t idx) {
        const int32_t r = idx + 1 - slot.podds.from;
        return slot.podds.k > 0 && r >= 0 && r < slot.podds.n;
    }

    // one place: the k likeliest tokens (by logit, the same order as by odds) and the log of the softmax's sum
    static void prompt_odds_row(const float * lg, int32_t n_vocab, int32_t k, llama_token own,
                                int32_t * top_ids, float * top, float * own_lp) {
        std::vector<std::pair<float, int32_t>> heap;
        heap.reserve(k + 1);
        float mx = -INFINITY;
        for (int32_t v = 0; v < n_vocab; v++) {
            const float x = lg[v];
            mx = std::max(mx, x);
            if ((int32_t) heap.size() < k) {
                heap.emplace_back(x, v);
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            } else if (x > heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<>());
                heap.back() = { x, v };
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            }
        }
        double sum = 0.0;
        for (int32_t v = 0; v < n_vocab; v++) {
            sum += std::exp((double) (lg[v] - mx));
        }
        const float lse = mx + (float) std::log(sum);
        std::sort_heap(heap.begin(), heap.end(), std::greater<>()); // most likely first
        for (int32_t i = 0; i < k; i++) {
            top_ids[i] = heap[i].second;
            top[i]     = heap[i].first - lse;
        }
        *own_lp = lg[own] - lse;
    }

    // after a sub-batch: the rows its outputs give, worked out over a few threads (a big vocab is ~250k floats a row)
    void prompt_odds_read(server_slot & slot, const common_batch & view, int32_t n_view) {
        auto & o = slot.podds;
        std::vector<std::pair<const float *, int32_t>> todo; // (logits, row)
        for (int32_t j = 0; j < n_view && j < view.size(); j++) {
            const auto & t = view.tokens[j];
            if (!t.output || t.seq_id != slot.id) {
                continue;
            }
            const int32_t r = t.pos[0] + 1 - o.from;
            if (r < 0 || r >= o.n || o.have[r]) {
                continue;
            }
            const float * lg = llama_get_logits_ith(slot.ctx_tgt, j);
            if (lg != nullptr) {
                todo.emplace_back(lg, r);
            }
        }
        if (todo.empty()) {
            return;
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const int32_t k = o.k;
        auto work = [&](size_t first, size_t step) {
            for (size_t i = first; i < todo.size(); i += step) {
                const int32_t r = todo[i].second;
                prompt_odds_row(todo[i].first, n_vocab, k, o.ids[r], &o.top_ids[(size_t) r*k], &o.top[(size_t) r*k], &o.own[r]);
            }
        };
        const size_t n_thr = std::min<size_t>({ (size_t) std::max(1, params_base.cpuparams.n_threads), (size_t) 16, (todo.size() + 7) / 8 });
        std::vector<std::thread> pool;
        for (size_t t = 1; t < n_thr; t++) {
            pool.emplace_back(work, t, n_thr);
        }
        work(0, n_thr);
        for (auto & th : pool) {
            th.join();
        }
        for (const auto & d : todo) {
            o.have[d.second] = 1;
        }
        o.got += (int32_t) todo.size();
    }

    // {from, n, k, ids, own, top_ids, top, missing}: row r is prompt token from + r. missing counts rows never read
    // (should be 0); a row that was missed has own 0 and no top tokens.
    json prompt_odds_end(server_slot & slot) {
        auto & o = slot.podds;
        if (o.k == 0) {
            return nullptr;
        }
        const int32_t k = std::max(0, o.k);
        json top_ids = json::array(), top = json::array();
        for (int32_t r = 0; r < o.n; r++) {
            if (!o.have[r]) {
                top_ids.push_back(json::array());
                top.push_back(json::array());
                continue;
            }
            top_ids.push_back(std::vector<int32_t>(o.top_ids.begin() + (size_t) r*k, o.top_ids.begin() + (size_t) (r + 1)*k));
            top.push_back(std::vector<float>(o.top.begin() + (size_t) r*k, o.top.begin() + (size_t) (r + 1)*k));
        }
        json out = {
            { "from",    o.from },
            { "n",       o.n },
            { "k",       k },
            { "ids",     o.ids },
            { "own",     o.own },
            { "top_ids", std::move(top_ids) },
            { "top",     std::move(top) },
            { "missing", o.n - o.got },
        };
        o.clear();
        return out;
    }

    void expert_trace_begin(server_slot & slot) {
        const bool want = slot.task->params.expert_trace;
        if (!want && !etrace.on) {
            return;
        }
        if (expert_trace_wanted(&slot)) {
            return; // another request is being traced, the streams go on
        }
        llama_set_eval_callback(ctx_tgt, nullptr, nullptr); // waits for pending work
        {
            std::lock_guard<std::mutex> lock(etrace.mutex);
            etrace.on = want;
            etrace.heads   = want && slot.task->params.expert_trace_heads;
            etrace.n_head  = llama_model_n_head(model_tgt);
            etrace.neurons = !etrace.heads && llama_model_n_expert(model_tgt) <= 0;
            etrace.mass    = want && !etrace.heads && !etrace.neurons && slot.task->params.expert_trace_mass;
            etrace.clear(want ? llama_model_n_layer(model_tgt) : 0);
        }
        {
            // Lamplight: with experts, read the picks once per step (see server_expert_trace::keep). 0551: mass, neurons
            // and heads too, worked out on the card. LLAMA_EXPERT_TRACE=stop: those the old way, stopping at every layer
            const char * e    = getenv("LLAMA_EXPERT_TRACE");
            const bool   stop = e != nullptr && strcmp(e, "stop") == 0;
            std::lock_guard<std::mutex> lock(etrace.mutex);
            etrace.ctx  = ctx_tgt;
            etrace.keep = want && (!stop || (!etrace.neurons && !etrace.heads && !etrace.mass));
        }
        if (!llama_set_keep_trace(ctx_tgt, !etrace.keep ? LLAMA_KEEP_TRACE_NONE : etrace.heads ? LLAMA_KEEP_TRACE_HEADS :
                etrace.neurons ? LLAMA_KEEP_TRACE_NEURONS : etrace.mass ? LLAMA_KEEP_TRACE_MASS : LLAMA_KEEP_TRACE_EXPERTS)) {
            SRV_WRN("%s", "the card has no room for the trace or can't work it out: read by stopping at every layer, so the words may differ a little\n");
            std::lock_guard<std::mutex> lock(etrace.mutex);
            etrace.keep = false;
        }
        // with the picks kept, the context copies them out itself after each micro-batch: no eval callback, so the
        // graph is computed whole, the fused router kernel and CUDA graphs stay on, and the words don't change
        if (want && !etrace.keep) {
            llama_set_eval_callback(ctx_tgt, server_expert_trace::cb_eval, &etrace);
        }
    }

    // rows = every token this slot read, in order: {"t": the token's text, "e": [[expert ids] per layer]}.
    // The first n_prompt rows are the prompt; the rest are the answer's own tokens being read back. The experts
    // lit while reading a token are the ones that wrote the next one; "last" is the final token written (never read).
    json expert_trace_end(server_slot & slot, std::string & why) {
        json out = nullptr;
        if (!slot.task->params.expert_trace) {
            return out;
        }
        if (!etrace.on) {
            why = "the trace was not on for this request";
            return out;
        }
        llama_synchronize(ctx_tgt);
        {
            std::lock_guard<std::mutex> lock(etrace.mutex);
            bool ok = !etrace.bad && etrace.n_used > 0;

            int32_t n_layer_seen = 0;
            int32_t n_output = 0;
            for (const auto & tag : etrace.tags) {
                n_output += tag.output ? 1 : 0;
            }
            // a layer saw every token, or (the last layer, which is only computed where an output is wanted)
            // only the tokens with an output
            std::vector<uint8_t> outputs_only(etrace.cols.size(), 0);
            for (size_t il = 0; il < etrace.cols.size(); il++) {
                if (etrace.n_cols[il] == 0) {
                    continue; // a layer without a router
                }
                n_layer_seen++;
                if (etrace.n_cols[il] == (int32_t) etrace.tags.size()) {
                    continue;
                }
                outputs_only[il] = 1;
                ok = ok && etrace.n_cols[il] == n_output;
            }
            if (ok && n_layer_seen > 0) {
                const int32_t k = etrace.n_used; // the most any layer picked (a layer's own count can differ, see k_of)
                json rows = json::array();
                // for experts: how often each layer picked each expert for this slot's tokens ("layers"), and with
                // mass the sum of those picks' weighted output sizes ("mass"), in the shape the Forge writes
                const bool experts = !etrace.neurons && !etrace.heads;
                const int32_t n_exp = llama_model_n_expert(model_tgt);
                bool with_mass = experts && etrace.mass && !etrace.mass_bad;
                for (size_t il = 0; with_mass && il < etrace.cols.size(); il++) {
                    with_mass = etrace.norms[il].size() == etrace.cols[il].size();
                }
                std::vector<std::vector<int64_t>> picks(etrace.cols.size());
                std::vector<std::vector<double>>  msum(etrace.cols.size());
                for (size_t il = 0; experts && il < etrace.cols.size(); il++) {
                    if (etrace.n_cols[il] != 0) {
                        picks[il].assign(n_exp, 0);
                        msum[il].assign(n_exp, 0.0);
                    }
                }
                int32_t n_prompt = 0;
                size_t i_output = 0; // index among the tokens with an output
                for (size_t i = 0; i < etrace.tags.size(); i++) {
                    const size_t i_out = i_output;
                    i_output += etrace.tags[i].output ? 1 : 0;
                    if (etrace.tags[i].id_slot != slot.id) {
                        continue;
                    }
                    n_prompt += etrace.tags[i].is_prompt ? 1 : 0;
                    json e = json::array();
                    json a = json::array(); // how hard each layer worked for this token (neurons and heads only)
                    const bool with_acts = etrace.neurons || etrace.heads;
                    for (size_t il = 0; il < etrace.cols.size(); il++) {
                        if (etrace.n_cols[il] == 0 || (outputs_only[il] && !etrace.tags[i].output)) {
                            e.push_back(json::array());
                            if (with_acts) {
                                a.push_back(0.0f);
                            }
                            continue;
                        }
                        const size_t at = outputs_only[il] ? i_out : i;
                        const auto b = etrace.cols[il].begin() + at*etrace.k_of[il];
                        e.push_back(std::vector<int32_t>(b, b + etrace.k_of[il]));
                        if (experts) {
                            for (int32_t j = 0; j < etrace.k_of[il]; j++) {
                                const int32_t id = b[j];
                                if (id >= 0 && id < n_exp) {
                                    picks[il][id]++;
                                    if (with_mass) {
                                        msum[il][id] += etrace.norms[il][at*etrace.k_of[il] + j];
                                    }
                                }
                            }
                        }
                        if (with_acts) {
                            a.push_back(at < etrace.acts[il].size() ? etrace.acts[il][at] : 0.0f);
                        }
                    }
                    const llama_token tok = etrace.tags[i].token;
                    rows.push_back(json {
                        {"t", tok == LLAMA_TOKEN_NULL ? std::string() : common_token_to_piece(ctx_tgt, tok, true)},
                        {"e", std::move(e)},
                    });
                    if (with_acts) {
                        rows.back()["a"] = std::move(a);
                    }
                }
                const int32_t n_gen = slot.stats.n_gen;
                out = json {
                    {"n_layer",       (int32_t) etrace.cols.size()},
                    {"kind",          etrace.heads ? "heads" : etrace.neurons ? "neurons" : "experts"},
                    {"n_expert",      etrace.neurons || etrace.heads ? etrace.n_group : llama_model_n_expert(model_tgt)},
                    {"n_ff",          etrace.n_ff},
                    {"n_expert_used", k},
                    {"n_prompt",      n_prompt},
                    {"rows",          std::move(rows)},
                    {"last",          n_gen > 0 && slot.sampled != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, slot.sampled, true) : std::string()},
                };
                if (experts) {
                    json layers = json::array(), mass = json::array();
                    for (size_t il = 0; il < picks.size(); il++) {
                        if (picks[il].empty()) {
                            layers.push_back(nullptr);
                            mass.push_back(nullptr);
                            continue;
                        }
                        layers.push_back(picks[il]);
                        json m = json::array();
                        for (double v : msum[il]) {
                            m.push_back(std::round(v*1e6)/1e6);
                        }
                        mass.push_back(std::move(m));
                    }
                    out["experts"] = n_exp;
                    out["layers"]  = std::move(layers);
                    if (etrace.mass) {
                        out["mass"] = with_mass ? std::move(mass) : json(nullptr);
                        if (!with_mass) {
                            out["mass_why"] = etrace.mass_bad ? "this brain weighs what goes into its experts, not what comes out, so there is no mass to add up" : "a layer's sizes didn't line up with its picks";
                        }
                    }
                }
            }
        }
        if (out.is_null()) { // Lamplight 0644: say why instead of leaving it out
            std::lock_guard<std::mutex> lock(etrace.mutex);
            // Lamplight 0647: GroveMoE and Metis 16 go through a layer's router more than once for a token
            bool twice = !etrace.keep && !etrace.tags.empty();
            for (size_t il = 0; twice && il < etrace.n_cols.size(); il++) {
                twice = etrace.n_cols[il] == 0 || etrace.n_cols[il] > (int32_t) etrace.tags.size();
            }
            why = etrace.bad && !etrace.why.empty() ? etrace.why : etrace.n_used <= 0 ? "no layer of this model gave anything to trace" :
                twice ? "this model's layers pick experts more than once for a token, which can't be followed by stopping at every layer" :
                "a layer's picks didn't line up with the tokens read";
        }
        if (!expert_trace_wanted(&slot)) {
            llama_set_eval_callback(ctx_tgt, nullptr, nullptr);
            llama_set_keep_expert_ids(ctx_tgt, false);
            std::lock_guard<std::mutex> lock(etrace.mutex);
            etrace.on = false;
            etrace.keep = false;
            etrace.clear(0);
        }
        return out;
    }

    // Lamplight, streamed trace: the rows this slot read since the last piece, in the same form as the final trace's
    // rows, with where they start ("from", counted in this slot's rows) and how many of all the rows so far are the
    // prompt. Null when not asked for, or when the trace went bad (two requests at once, a failed decode).
    json expert_trace_part(server_slot & slot) {
        json out = nullptr;
        if (!slot.task->params.expert_trace || !slot.task->params.expert_trace_stream || !slot.task->params.stream || !etrace.on) {
            return out;
        }
        // Lamplight 0018: a piece every N written words only (the first word always gets one, so a viewer lights up
        // at once). No piece, no wait for the card: the rows in between stay counted and go in the next piece.
        const int32_t every = std::clamp<int32_t>(slot.task->params.expert_trace_every, 1, (int32_t) server_expert_trace::part_max_rows);
        if (every > 1 && slot.stats.n_gen > 1 && slot.stats.n_gen % every != 0) {
            return out;
        }
        llama_synchronize(ctx_tgt);
        std::lock_guard<std::mutex> lock(etrace.mutex);
        if (etrace.bad || etrace.n_used <= 0 || etrace.sent_tag >= etrace.tags.size()) {
            return out;
        }
        for (; etrace.seen_tag < etrace.tags.size(); etrace.seen_tag++) {
            const auto & tag = etrace.tags[etrace.seen_tag];
            etrace.seen_out    += tag.output ? 1 : 0;
            etrace.seen_prompt += tag.id_slot == slot.id && tag.is_prompt ? 1 : 0;
        }
        const size_t n_output = etrace.seen_out;
        // as at the end: a layer has seen every token so far, or (the last layer) only the tokens with an output
        std::vector<uint8_t> outputs_only(etrace.cols.size(), 0);
        for (size_t il = 0; il < etrace.cols.size(); il++) {
            if (etrace.n_cols[il] == 0 || etrace.n_cols[il] == (int32_t) etrace.tags.size()) {
                continue;
            }
            if (etrace.n_cols[il] != (int32_t) n_output) {
                return out; // a layer is behind (still computing, or a shape we don't follow): wait for the next piece
            }
            outputs_only[il] = 1;
        }
        const int32_t k = etrace.n_used;
        const bool with_acts = etrace.neurons || etrace.heads;
        json rows = json::array();
        const int32_t n_prompt = etrace.seen_prompt;
        // the slot's new rows; when there are more than part_max_rows, skip the early ones (still counted in "from")
        size_t n_new = 0;
        for (size_t i = etrace.sent_tag; i < etrace.tags.size(); i++) {
            n_new += etrace.tags[i].id_slot == slot.id ? 1 : 0;
        }
        const size_t n_skip = n_new > etrace.part_max_rows ? n_new - etrace.part_max_rows : 0;
        size_t skipped = 0;
        size_t i_output = etrace.sent_out;
        for (size_t i = etrace.sent_tag; i < etrace.tags.size(); i++) {
            const size_t i_out = i_output;
            i_output += etrace.tags[i].output ? 1 : 0;
            if (etrace.tags[i].id_slot != slot.id) {
                continue;
            }
            if (skipped < n_skip) {
                skipped++;
                continue;
            }
            json e = json::array();
            json a = json::array();
            for (size_t il = 0; il < etrace.cols.size(); il++) {
                if (etrace.n_cols[il] == 0 || (outputs_only[il] && !etrace.tags[i].output)) {
                    e.push_back(json::array());
                    if (with_acts) {
                        a.push_back(0.0f);
                    }
                    continue;
                }
                const size_t at = outputs_only[il] ? i_out : i;
                if ((at + 1)*etrace.k_of[il] > etrace.cols[il].size()) {
                    return out; // not there yet
                }
                const auto b = etrace.cols[il].begin() + at*etrace.k_of[il];
                e.push_back(std::vector<int32_t>(b, b + etrace.k_of[il]));
                if (with_acts) {
                    a.push_back(at < etrace.acts[il].size() ? etrace.acts[il][at] : 0.0f);
                }
            }
            const llama_token tok = etrace.tags[i].token;
            rows.push_back(json {
                {"t", tok == LLAMA_TOKEN_NULL ? std::string() : common_token_to_piece(ctx_tgt, tok, true)},
                {"e", std::move(e)},
            });
            if (with_acts) {
                rows.back()["a"] = std::move(a);
            }
        }
        out = json {
            {"n_layer",       (int32_t) etrace.cols.size()},
            {"kind",          etrace.heads ? "heads" : etrace.neurons ? "neurons" : "experts"},
            {"n_expert",      etrace.neurons || etrace.heads ? etrace.n_group : llama_model_n_expert(model_tgt)},
            {"n_ff",          etrace.n_ff},
            {"n_expert_used", k},
            {"n_prompt",      n_prompt},
            {"from",          etrace.sent_rows + (int32_t) n_skip},
            {"rows",          rows},
        };
        etrace.sent_rows += (int32_t) (n_skip + rows.size());
        etrace.sent_tag   = etrace.tags.size();
        etrace.sent_out   = i_output;
        return out;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (etrace.on) {
            std::lock_guard<std::mutex> lock(etrace.mutex);
            if (ret == 1) {
                // Lamplight 0644: no free place in the chat memory for the whole batch. Nothing was computed (the places are
                // looked up before the first graph), and the same tokens are read again in smaller batches: the trace goes on
            } else if (ret != 0) {
                etrace.bad = true;
                etrace.why = "a read failed while it was computed";
            } else {
                for (int i = off; i < off + batch.view.size(); ++i) {
                    // with more than one request in a batch, llama may compute the tokens in another order
                    // than they were submitted, so the trace is only given to a request that ran alone
                    if (batch.tokens[i].id_slot != batch.tokens[off].id_slot) {
                        etrace.bad = true;
                        etrace.why = "another request was read in the same step, so the tokens can't be told apart: ask one at a time";
                    }
                    etrace.tags.push_back({ batch.tokens[i].id_slot, batch.tokens[i].token, batch.tokens[i].is_prompt, batch.tokens[i].output });
                }
                if (etrace.keep) {
                    // the picks of every micro-batch of this decode, in the order computed, as the callback gave them
                    for (int il = 0; il < (int) etrace.cols.size(); il++) {
                        const int32_t * ids = nullptr;
                        int32_t k = 0;
                        const int32_t n = llama_get_kept_expert_ids(ctx_tgt, il, &ids, &k);
                        if (n < 0 || (n > 0 && etrace.k_of[il] != 0 && etrace.k_of[il] != k)) {
                            etrace.bad = true;
                            break;
                        }
                        if (n > 0) {
                            etrace.k_of[il] = k;
                            etrace.n_used   = std::max(etrace.n_used, k);
                            etrace.cols[il].insert(etrace.cols[il].end(), ids, ids + (size_t) n*k);
                            etrace.n_cols[il] += n;
                        }
                        if (n <= 0 || !(etrace.mass || etrace.neurons || etrace.heads)) {
                            continue;
                        }
                        // Lamplight 0551: the values that go with them
                        const float * vals = nullptr;
                        int32_t kv = 0;
                        const int32_t nv = llama_get_kept_trace_values(ctx_tgt, il, &vals, &kv);
                        if (etrace.mass) {
                            if (nv == n && kv == k) {
                                etrace.norms[il].insert(etrace.norms[il].end(), vals, vals + (size_t) nv*kv);
                            } else {
                                etrace.mass_bad = etrace.mass_bad || nv == 0; // no weighted outputs in this brain's graph
                            }
                        } else if (nv == n && kv == 1) {
                            etrace.acts[il].insert(etrace.acts[il].end(), vals, vals + nv);
                        } else {
                            etrace.bad = true;
                            break;
                        }
                    }
                    if (etrace.neurons || etrace.heads) {
                        int32_t n_width = 0, n_group = 0;
                        llama_get_kept_trace_shape(ctx_tgt, &n_width, &n_group);
                        etrace.n_ff    = std::max(etrace.n_ff, n_width);
                        etrace.n_group = std::max(etrace.n_group, n_group);
                    }
                }
            }
        }
        if (etrace.keep) {
            llama_clear_kept_expert_ids(ctx_tgt);
        }

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        // Lamplight 0262, 0414: the trees are walked first, so the drafter catches up on the kept rows only, all slots in one go
        if (batch.has_tree) {
            tree_rounds_settle(off);
        }
        if (spec) {
            // Lamplight 0584: the prompt positions of each slot that come after this batch
            std::vector<int32_t> n_rest;
            if (common_speculative_prompt_skip(spec.get())) {
                n_rest.assign(slots.size(), 0);
                for (const auto & slot : slots) {
                    if (slot.state == SLOT_STATE_PROCESSING_PROMPT && slot.task) {
                        n_rest[slot.id] = std::max<int32_t>(0, slot.task->tokens.pos_next() - slot.prompt.tokens.pos_next());
                    }
                }
            }
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view, n_rest.empty() ? nullptr : &n_rest);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // Lamplight 0449: a prompt that tripped is read again, latched, before it is sampled or copied
        refusal_latch_check_prompts(off, (int32_t) batch.view.size());

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    // Lamplight 0414 server-tree-slots: right after a decode, walk every slot's tree (0262's rule: sample the row, go on to
    // the child that guessed that word), keep its path in the memory, then drop all rejected rows from the batch's
    // outputs and from batch.view in one go. What reads the batch after this sees chains that were kept whole.
    void tree_rounds_settle(int32_t off) {
        const int32_t n_view = batch.view.size();
        std::vector<uint8_t> gone(n_view, 0);
        bool any = false;

        const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
        for (auto & slot : slots) {
            if (slot.spec_tree_parents.empty() || slot.spec_i_batch.empty() ||
                    slot.spec_i_batch[0] < off || slot.spec_i_batch[0] >= off + n_view) {
                continue;
            }
            const auto &  parents = slot.spec_tree_parents;
            const int32_t row0    = slot.spec_i_batch[0] - off;
            const int32_t n_draft = (int32_t) slot.spec_draft.size();
            GGML_ASSERT((int32_t) parents.size() == n_draft && !slot.spec_is_replay && slot.spec_tree_words.empty());

            std::vector<int32_t> path = { 0 }; // rows of the round
            std::vector<int32_t> kept;         // the guesses among them
            bool eog = false;
            try {
                scoped_timer timer(t_sampl, n_sampl);
                while (true) {
                    const llama_token tok = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, row0 + path.back());
                    common_sampler_accept(slot.smpl.get(), tok, true);
                    slot.spec_tree_words.push_back(tok);
                    eog = llama_vocab_is_eog(vocab, tok);
                    int32_t next = -1;
                    for (int32_t k = 0; k < n_draft && !eog; ++k) {
                        if (parents[k] + 1 == path.back() && slot.spec_draft[k] == tok) {
                            next = k;
                            break;
                        }
                    }
                    if (next < 0) {
                        break;
                    }
                    kept.push_back(next);
                    path.push_back(next + 1);
                }
            } catch (const std::exception & e) {
                // as in iterate(): this slot alone fails; its rows leave the batch below
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                path.resize(1); // the anchor stays: what the memory holds and what the slot thinks it holds agree
                llama_tree_commit(slot.ctx_tgt, slot.id, path.data(), 1);
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
                slot.release();
                std::fill(gone.begin() + row0, gone.begin() + row0 + n_draft + 1, 1);
                any = true;
                continue;
            }

            if (!llama_tree_commit(slot.ctx_tgt, slot.id, path.data(), (int32_t) path.size())) {
                throw std::runtime_error("failed to commit a tree round");
            }
            common_speculative_tree_kept(spec.get(), slot.id, kept, !eog);

            std::fill(gone.begin() + row0, gone.begin() + row0 + n_draft + 1, 1);
            slot.spec_i_batch.clear();
            for (const int32_t r : path) {
                gone[row0 + r] = 0;
                slot.spec_i_batch.push_back(off + row0 + r);
            }
            any = true;

            slot.spec_tree_depth = spec_round_shape{ parents }.depth();
            if (!spec_tree_logged || trace > 0) {
                spec_tree_logged = true;
                const int n_kids0 = (int) std::count(parents.begin(), parents.end(), -1);
                SLT_INF(slot, "tree round: %d guesses, %d after the anchor, %zu kept, up to %d deep\n", n_draft, n_kids0, kept.size(), slot.spec_tree_depth);
            }
            slot.spec_tree_parents.clear();
        }
        if (!any) {
            return;
        }

        std::vector<int32_t> drop;
        std::vector<int32_t> new_row(n_view, -1);
        int32_t n_new = 0;
        for (int32_t r = 0; r < n_view; ++r) {
            if (gone[r]) {
                drop.push_back(r);
                continue;
            }
            if (n_new != r) {
                batch.view.tokens[n_new] = std::move(batch.view.tokens[r]);
            }
            batch.view.tokens[n_new].tree_up = 0;
            new_row[r] = n_new++;
        }
        if (!llama_tree_compact(ctx_tgt, drop.data(), (int32_t) drop.size())) {
            throw std::runtime_error("failed to drop the rejected rows of a tree round");
        }
        batch.view.tokens.resize(n_new);

        const auto move = [&](int32_t & i) {
            if (i >= off && i < off + n_view) {
                GGML_ASSERT(new_row[i - off] >= 0);
                i = off + new_row[i - off];
            }
        };
        for (auto & slot : slots) {
            move(slot.i_batch);
            for (auto & i : slot.spec_i_batch) {
                move(i);
            }
        }
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // Lamplight: the prompt's odds, from every output of this slot in this sub-batch
            if (slot.podds.k > 0 && (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT)) {
                prompt_odds_read(slot, batch.view, n_batch_tokens);
            }

            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                refusal_gate_prompt_done(slot); // Lamplight 0440
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == (slot.spec_tree_words.empty() ? n_draft + 1 : slot.spec_tree_words.size()));
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                const bool is_tree = !slot.spec_tree_words.empty();
                if (is_tree) {
                    accepted = std::move(slot.spec_tree_words); // Lamplight 0414: walked in tree_rounds_settle()
                    slot.spec_tree_words.clear();
                } else if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                    // Lamplight 0120: the mode-biased accept's counts for this check
                    const auto mbs = common_sampler_mb_take();
                    slot.stats.n_draft_rescued += mbs.n_rescued;
                    slot.stats.mb_kl_n         += mbs.kl_n;
                    slot.stats.mb_kl_inf       += mbs.kl_inf;
                    slot.stats.mb_kl_sum       += mbs.kl_sum;
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                GGML_ASSERT(accepted.size() >= 1);

                // Lamplight 0034: a new draft (not the replay of a kept part) counts toward the gate
                if (guess_tune.on && !slot.spec_is_replay && !is_tree) {
                    guess_tune.kept(slot.guess, (int) n_draft, (int) accepted.size() - 1); // Lamplight 0632
                }
                if (spec_gate_rate > 0.0f && !slot.spec_is_replay && !guess_tune.in_charge()) {
                    // of a tree, only one path can be kept: its share is of the longest one
                    const float kept = (float) (accepted.size() - 1) / (float) (is_tree ? slot.spec_tree_depth : n_draft);
                    slot.spec_gate_avg = slot.spec_gate_avg < 0.0f ? kept : 0.75f*slot.spec_gate_avg + 0.25f*kept;
                    slot.spec_gate_steps++;
                    // the first draft after a pause decides alone, otherwise wait for 4 drafts
                    if (slot.spec_gate_avg < spec_gate_rate && (slot.spec_gate_steps >= 4 || slot.spec_gate_backoff > 8)) {
                        SLT_INF(slot, "drafts paused for %d words: %.0f%% of drafted words kept, under %.0f%% (pause %zu)\n",
                                slot.spec_gate_backoff, 100.0f*slot.spec_gate_avg, 100.0f*spec_gate_rate, spec_gate_pauses + 1);
                        slot.spec_gate_skip    = slot.spec_gate_backoff;
                        slot.spec_gate_backoff = std::min(256, slot.spec_gate_backoff*2);
                        slot.spec_gate_steps   = 0;
                        slot.spec_gate_avg     = -1.0f;
                        spec_gate_pauses++;
                    } else if (slot.spec_gate_avg >= spec_gate_rate && slot.spec_gate_steps >= 4) {
                        slot.spec_gate_backoff = 8;
                    }
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        // Lamplight 0287: GUPPI's YaRN (LLAMA_GUPPI_YARN=1) stretches the brain's own size
        int train = llama_model_n_ctx_train(model_tgt);
        if (params_base.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && params_base.rope_freq_scale > 0.0f &&
            params_base.rope_freq_scale < 1.0f && guppi_enabled()) {
            train = (int) (train / params_base.rope_freq_scale);
        }
        return std::min(res, train);
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::unload_failed() {
    impl->spec.reset();
    impl->spec_init.reset();
    impl->ctx_dft   = nullptr;
    impl->model_dft = nullptr;
    impl->destroy();
    impl->have_params_first = false;
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->guppi_stop(); // Lamplight 0287
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
        /* can_refusal             */ impl->can_refusal,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // Lamplight 0268 (LLAMA_SESSION_KEY=1): the session the client names, as a digest
            static const bool session_keys_on = [] { const char * v = getenv("LLAMA_SESSION_KEY"); return v && atoi(v) > 0; }();
            if (session_keys_on) {
                task.params.session_key = lamplight_session_key(req.headers, data);
            }

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;
            if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && data.contains(SERVER_RESP_TOOL_MAP_KEY)) {
                task.params.oaicompat_resp_tools = data.at(SERVER_RESP_TOOL_MAP_KEY); // Lamplight 0172
            }

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "refusal_dial",                params.refusal_dial && meta.can_refusal }, // Lamplight 0329: POST /context {"refusal": ...} works (0616: on this model)
        { "guppi",                       guppi_enabled() },     // Lamplight 0631: GUPPI picks what the user left open; its plan: POST /context {"guppi": true}
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto res = create_response();
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (decision.is_joint()) {
                // one result with the scores of all the questions, in order
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[0].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                i_score += question.options.size();
                n_tokens = result->n_tokens;
            }
            for (size_t variant = 0; !decision.is_joint() && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    // Lamplight 0597 live-lora: POST /lora-adapters/load and /lora-adapters/unload (an error unless --live-lora)
    auto live_lora_handler = [this](const server_http_req & req, json what) {
        auto res = create_response();
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_LIVE_LORA);
            task.id = rd.get_new_id();
            task.live_lora = std::move(what);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };

    this->post_lora_load = [this, live_lora_handler](const server_http_req & req) {
        const json body = json::parse(req.body);
        if (!body.is_object() || !body.contains("path") || !body.at("path").is_string() || (body.contains("scale") && !body.at("scale").is_number())) {
            auto res = create_response();
            res->error(format_error_response("send {\"path\": \"file.gguf\", \"scale\": 1}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        return live_lora_handler(req, json {{"load", body.at("path")}, {"scale", json_value(body, "scale", 1.0f)}});
    };

    this->post_lora_unload = [this, live_lora_handler](const server_http_req & req) {
        const json body = json::parse(req.body);
        if (!body.is_object() || !body.contains("id") || !body.at("id").is_number_integer()) {
            auto res = create_response();
            res->error(format_error_response("send {\"id\": n}, a number from GET /lora-adapters", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        return live_lora_handler(req, json {{"unload", body.at("id")}});
    };

    auto expert_mask_handler = [this](const server_http_req & req, json body) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_EXPERT_MASK);
            task.id = rd.get_new_id();
            task.expert_mask = std::move(body);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };

    auto dials_handler = [this](const server_http_req & req, json body) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_DIALS);
            task.id = rd.get_new_id();
            task.dials = std::move(body);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };

    // Lamplight 0035: POST /context {"n_ctx": N, "moe_cache_mib": M} makes the context again with the new size once no
    // slot is busy; the brain stays loaded when its placement doesn't change. The chats' caches are emptied (save and
    // restore slots around it to keep them).
    this->post_context = [this](const server_http_req & req) {
        auto res = create_response();
        json body = json::parse(req.body.empty() ? "{}" : req.body);
        static const char * known[] = { "n_ctx", "moe_cache_mib", "n_batch", "n_ubatch", "cache_type_k", "cache_type_v",
                                         "moe_cache_cpu_share", "engine_keys", // Lamplight 0017 added all but the first two
                                         "flash_attn", "kv_on_card", "picture_reader", "guesser", // Lamplight 0171
                                         "card_layers", // Lamplight 0171
                                         "trim_ram", // Lamplight 0201
                                         "guppi", "guppi_game", // Lamplight 0287
                                         "refusal", // Lamplight 0329
                                         "cache_ram_mib" }; // Lamplight 0278
        bool any = false;
        for (const char * k : known) {
            any = any || (body.is_object() && body.contains(k));
        }
        if (!any) {
            res->error(format_error_response("give one or more of n_ctx, moe_cache_mib, n_batch, n_ubatch, cache_type_k, "
                                             "cache_type_v, moe_cache_cpu_share, engine_keys, flash_attn, kv_on_card, picture_reader, guesser, card_layers, trim_ram, guppi, guppi_game, refusal, cache_ram_mib",
                                             ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTEXT);
            task.id = rd.get_new_id();
            task.context_change = std::move(body);
            rd.post_task(std::move(task));
        }
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    // Lamplight 0315 live-cvec: GET/POST /control-vector (answers an error unless --live-control-vector)
    auto cvec_handler = [this](const server_http_req & req, json body) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CVEC);
            task.id = rd.get_new_id();
            task.cvec = std::move(body);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };

    this->get_control_vector = [cvec_handler](const server_http_req & req) {
        return cvec_handler(req, nullptr);
    };

    this->post_control_vector = [cvec_handler](const server_http_req & req) {
        json body = json::parse(req.body.empty() ? "{}" : req.body);
        if (body.is_null()) {
            body = json::object();
        }
        return cvec_handler(req, std::move(body));
    };

    this->get_dials = [dials_handler](const server_http_req & req) {
        return dials_handler(req, nullptr);
    };

    this->post_dials = [dials_handler](const server_http_req & req) {
        json body = json::parse(req.body);
        if (body.is_null()) {
            body = json::object();
        }
        return dials_handler(req, std::move(body));
    };

    auto expert_used_handler = [this](const server_http_req & req, json body) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_EXPERT_USED);
            task.id = rd.get_new_id();
            task.expert_used = std::move(body);
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };

    this->get_experts_per_word = [expert_used_handler](const server_http_req & req) {
        return expert_used_handler(req, nullptr);
    };

    this->post_experts_per_word = [expert_used_handler](const server_http_req & req) {
        json body = json::parse(req.body);
        if (body.is_null()) {
            body = json::object();
        }
        return expert_used_handler(req, std::move(body));
    };

    this->get_expert_mask = [expert_mask_handler](const server_http_req & req) {
        return expert_mask_handler(req, nullptr);
    };

    this->post_expert_mask = [expert_mask_handler](const server_http_req & req) {
        json body = json::parse(req.body);
        if (body.is_null()) {
            body = json::object();
        }
        return expert_mask_handler(req, std::move(body));
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    const std::string tts_prompt = common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE mono samples; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate);
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
