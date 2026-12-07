// Lamplight 0301 round-diff: which op makes a guess-ahead round differ from decoding its tokens one at a time.
//
// Context A reads the prompt, writes RD_GEN tokens greedily, then writes 8 more one at a time while every graph
// node's output is kept. Context B (same model, same prompt, same tokens) writes the same RD_GEN tokens, then checks
// those 8 inputs as one round of N (2, 4, 8) and keeps every node's output. Each node's row for token j in the round
// is compared bit for bit with token j's node alone; the first node that differs (graph order) is printed. After the
// round, B rolls its memory back to the first N/2 tokens and writes on one token at a time, comparing logits with A:
// that is the engine's rollback path for drafts it did not keep.
// With GGML_VK_EXACT_ROUNDS=1 (Vulkan) or the CUDA exact keys, every line should read "exact".
//
// usage: llama-round-diff -m model.gguf -f prompt.txt [-ngl 99 -fa on -c 4096 -dev Vulkan0]
// env: RD_GEN (default 120), RD_FILTER (regex on node names, default all), RD_MAX_REPORT (default 12),
//      RD_CAPTURE=0 (no node capture: graphs fuse as in the server; logits and rollback only)
// Note: capturing a node splits the graph there, so fused ops run unfused; run both ways.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <vector>

struct node_val {
    int64_t ne[4];
    long seq = 0;   // position in the graph run
    std::vector<float> v;
};

struct capture {
    bool on = false;
    std::regex filter;
    bool use_filter = false;
    long seq = 0;
    std::vector<std::string> order;                     // first-seen order (graph order)
    std::map<std::string, std::vector<node_val>> vals;  // per name: one entry per graph run
};

static bool keep_name(const capture & c, const char * name) {
    if (name == nullptr || *name == '\0') return false;
    if (strncmp(name, "node_", 5) == 0 || strncmp(name, "leaf_", 5) == 0) return false;   // auto names are not stable
    if (strstr(name, " (view)") || strstr(name, " (permuted)") || strstr(name, " (transposed)") || strstr(name, " (reshaped)")) return false;
    if (c.use_filter && !std::regex_search(name, c.filter)) return false;
    return true;
}

static bool g_capture = true;   // RD_CAPTURE=0: no node capture, so ops fuse as in the server (logits only)

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * c = (capture *) user_data;
    if (!c->on || !g_capture) return ask ? false : true;
    const bool want = t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && keep_name(*c, t->name);
    if (ask) return want;
    if (!want) return true;
    node_val nv;
    nv.seq = c->seq++;
    for (int i = 0; i < 4; ++i) nv.ne[i] = t->ne[i];
    nv.v.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, nv.v.data(), 0, ggml_nbytes(t));
    auto it = c->vals.find(t->name);
    if (it == c->vals.end()) {
        c->order.push_back(t->name);
        c->vals[t->name].push_back(std::move(nv));
    } else {
        it->second.push_back(std::move(nv));
    }
    return true;
}

static int greedy(llama_context * ctx, int idx) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const float * l = llama_get_logits_ith(ctx, idx);
    const int n = llama_vocab_n_tokens(vocab);
    int best = 0;
    for (int i = 1; i < n; ++i) if (l[i] > l[best]) best = i;
    return best;
}

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, bool all_logits) {
    common_batch b(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.add(toks[i], pos0 + (llama_pos) i, 0, all_logits || i + 1 == toks.size());
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
}

// compare token j's slice of a round node (tokens along one dim) with token j's node alone; returns differing floats
static long diff_slice(const node_val & round, const node_val & alone, int j, int N, bool & shape_ok) {
    int td = -1;
    for (int k = 1; k < 4; ++k) {
        if (alone.ne[k] == 1 && round.ne[k] == N) {
            bool rest = true;
            for (int q = 0; q < 4; ++q) if (q != k && alone.ne[q] != round.ne[q]) rest = false;
            if (rest) { td = k; break; }
        }
    }
    shape_ok = td >= 0;
    if (!shape_ok) return 0;
    long bad = 0;
    const int64_t * ne = round.ne;
    for (int64_t i3 = 0; i3 < ne[3]; ++i3) for (int64_t i2 = 0; i2 < ne[2]; ++i2) for (int64_t i1 = 0; i1 < ne[1]; ++i1) {
        const int64_t idx[4] = {0, i1, i2, i3};
        if (idx[td] != j) continue;
        int64_t a[4] = {0, i1, i2, i3}; a[td] = 0;
        const float * pr = round.v.data() + ((i3 * ne[2] + i2) * ne[1] + i1) * ne[0];
        const float * pa = alone.v.data() + ((a[3] * alone.ne[2] + a[2]) * alone.ne[1] + a[1]) * alone.ne[0];
        if (memcmp(pr, pa, ne[0] * sizeof(float)) != 0) {
            for (int64_t i0 = 0; i0 < ne[0]; ++i0) if (memcmp(pr + i0, pa + i0, sizeof(float)) != 0) ++bad;
        }
    }
    return bad;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const int n_gen = getenv("RD_GEN") ? atoi(getenv("RD_GEN")) : 120;
    const int max_report = getenv("RD_MAX_REPORT") ? atoi(getenv("RD_MAX_REPORT")) : 12;
    const int NMAX = 8;
    g_capture = !(getenv("RD_CAPTURE") && atoi(getenv("RD_CAPTURE")) == 0);

    capture cap;
    if (getenv("RD_FILTER")) { cap.filter = std::regex(getenv("RD_FILTER")); cap.use_filter = true; }
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cap;
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * A = init->context();
    if (!model || !A) { LOG_ERR("failed to init\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prompt = common_tokenize(A, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (prompt.empty()) { LOG_ERR("empty prompt (-p or -f)\n"); return 1; }
    printf("round-diff: prompt %zu tokens, %d written before the round, rounds of 2/4/8\n", prompt.size(), n_gen);

    // A: prompt, n_gen greedy tokens, then NMAX more one at a time with every node kept
    if (!decode(A, prompt, 0, false)) { LOG_ERR("prompt failed\n"); return 1; }
    llama_pos pos = (llama_pos) prompt.size();
    std::vector<llama_token> gen;
    llama_token next = greedy(A, -1);
    for (int i = 0; i < n_gen; ++i) {
        gen.push_back(next);
        if (!decode(A, {next}, pos++, false)) { LOG_ERR("decode failed\n"); return 1; }
        next = greedy(A, -1);
    }
    const llama_pos pos_round = pos;
    std::vector<llama_token> rin;               // the round's inputs
    std::vector<std::vector<float>> logits_a;   // A's logits after each round input, then after each rollback step
    const int n_vocab = llama_vocab_n_tokens(vocab);
    cap.on = true;
    for (int j = 0; j < NMAX + 4; ++j) {
        rin.push_back(next);
        if (!decode(A, {next}, pos++, false)) { LOG_ERR("decode failed\n"); return 1; }
        const float * l = llama_get_logits_ith(A, -1);
        logits_a.emplace_back(l, l + n_vocab);
        next = greedy(A, -1);
        if (j + 1 == NMAX) cap.on = false;      // keep nodes for the first NMAX only
    }
    cap.on = false;
    capture alone = std::move(cap);
    cap = capture(); if (alone.use_filter) { cap.filter = alone.filter; cap.use_filter = true; }
    printf("round-diff: KV at the round: %d positions; %zu node names kept\n", (int) pos_round, alone.order.size());

    llama_context_params cparams = common_context_params_to_llama(params);
    int total_bad_rounds = 0;
    for (int N : {2, 4, 8}) {
        llama_context * B = llama_init_from_model(model, cparams);
        if (!B) { LOG_ERR("context B failed\n"); return 1; }
        llama_pos pb = 0;
        decode(B, prompt, pb, false); pb += (llama_pos) prompt.size();
        for (llama_token t : gen) decode(B, {t}, pb++, false);
        cap.vals.clear(); cap.order.clear(); cap.seq = 0; cap.on = true;
        std::vector<llama_token> round(rin.begin(), rin.begin() + N);
        if (!decode(B, round, pb, true)) { LOG_ERR("round decode failed\n"); return 1; }
        cap.on = false;
        // logits of the round vs alone
        int logit_bad = 0;
        for (int j = 0; j < N; ++j) {
            const float * l = llama_get_logits_ith(B, j);
            if (memcmp(l, logits_a[j].data(), n_vocab * sizeof(float)) != 0) ++logit_bad;
        }
        // nodes, graph order of the round
        int nodes_bad = 0, nodes_cmp = 0, nodes_skip = 0;
        std::string first_bad;
        struct hit { long seq; std::string name; int64_t ne[4]; long bad; int tok; };
        std::vector<hit> hits;
        for (const std::string & name : cap.order) {
            auto ia = alone.vals.find(name);
            const auto & rv = cap.vals[name];
            if (ia == alone.vals.end() || rv.empty()) { ++nodes_skip; continue; }
            // a name can run several times a graph (rare); compare occurrence by occurrence
            const size_t per_graph = rv.size();
            if (ia->second.size() < per_graph * (size_t) N) { ++nodes_skip; continue; }
            for (size_t occ = 0; occ < per_graph; ++occ) {
                long bad = 0; bool shape_ok = true; int bad_tok = -1;
                for (int j = 0; j < N; ++j) {
                    bool ok = true;
                    long b = diff_slice(rv[occ], ia->second[j * per_graph + occ], j, N, ok);
                    if (!ok) { shape_ok = false; break; }
                    if (b && bad_tok < 0) bad_tok = j;
                    bad += b;
                }
                if (!shape_ok) { ++nodes_skip; continue; }
                ++nodes_cmp;
                if (bad) {
                    ++nodes_bad;
                    hits.push_back({rv[occ].seq, name, {rv[occ].ne[0], rv[occ].ne[1], rv[occ].ne[2], rv[occ].ne[3]}, bad, bad_tok});
                }
            }
        }
        std::sort(hits.begin(), hits.end(), [](const hit & a, const hit & b) { return a.seq < b.seq; });
        if (!hits.empty()) first_bad = hits[0].name;
        for (int h = 0; h < (int) hits.size() && h < max_report; ++h) {
            printf("  N=%d  #%-5ld %-40s ne=[%lld,%lld,%lld,%lld]  %ld floats differ (first at token %d)\n", N, hits[h].seq, hits[h].name.c_str(),
                   (long long) hits[h].ne[0], (long long) hits[h].ne[1], (long long) hits[h].ne[2], (long long) hits[h].ne[3], hits[h].bad, hits[h].tok);
        }
        // rollback: keep the first N/2 tokens of the round, write on one at a time, compare logits with A
        const int keep = N / 2;
        llama_memory_t mem = llama_get_memory(B);
        bool rb = llama_memory_seq_rm(mem, 0, pb + keep, -1);
        int rb_bad = -1;
        if (rb) {
            rb_bad = 0;
            llama_pos pr = pb + keep;
            for (int j = keep; j < keep + 4 && j < (int) rin.size(); ++j) {
                // every step here is captured as A's were (a capture splits the graph, which changes fusion),
                // and the first step's nodes are compared with A's same step
                const bool watch = j == keep;
                cap.vals.clear(); cap.order.clear(); cap.seq = 0; cap.on = j < NMAX;
                decode(B, {rin[j]}, pr++, false);
                cap.on = false;
                if (watch && g_capture) {
                    std::vector<std::pair<long, std::string>> rbh;
                    for (const std::string & name : cap.order) {
                        auto ia = alone.vals.find(name);
                        const auto & bv = cap.vals[name];
                        const size_t per_graph = bv.size();
                        if (ia == alone.vals.end() || ia->second.size() < (size_t) (j + 1) * per_graph) continue;
                        for (size_t occ = 0; occ < per_graph; ++occ) {
                            const node_val & a = ia->second[j * per_graph + occ];
                            if (a.v.size() != bv[occ].v.size() || memcmp(a.v.data(), bv[occ].v.data(), a.v.size() * sizeof(float)) != 0) {
                                rbh.push_back({bv[occ].seq, name});
                            }
                        }
                    }
                    std::sort(rbh.begin(), rbh.end());
                    for (int h = 0; h < (int) rbh.size() && h < max_report; ++h) {
                        printf("  rollback N=%d step 1: #%-5ld %s differs\n", N, rbh[h].first, rbh[h].second.c_str());
                    }
                }
                const float * l = llama_get_logits_ith(B, -1);
                if (memcmp(l, logits_a[j].data(), n_vocab * sizeof(float)) != 0) ++rb_bad;
            }
        }
        printf("round-diff N=%d: logits %s (%d of %d tokens differ); nodes %d of %d differ, %d not comparable%s%s; rollback to %d kept: %s\n",
               N, logit_bad ? "DIFFER" : "exact", logit_bad, N, nodes_bad, nodes_cmp, nodes_skip,
               first_bad.empty() ? "" : "; first: ", first_bad.c_str(), keep,
               !rb ? "not supported by this memory" : (rb_bad ? "DIFFERS" : "exact"));
        if (rb && rb_bad) printf("  rollback: %d of 4 next tokens' logits differ from writing them one at a time\n", rb_bad);
        if (logit_bad || nodes_bad || (rb && rb_bad)) ++total_bad_rounds;
        llama_free(B);
    }
    printf("round-diff: %s\n", total_bad_rounds ? "DIFFERS (see the first node above)" : "OK, rounds and rollback exact");
    llama_backend_free();
    return total_bad_rounds ? 2 : 0;
}
