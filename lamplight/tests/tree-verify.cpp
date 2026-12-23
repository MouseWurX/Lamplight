// Lamplight 0260 test driver: tree rounds (llama_batch_ext_set_tree_up, llama_tree_commit, llama_tree_compact).
// After FLYX's golden test (enwove/flyx, Apache-2.0, docs/design/tree-verification.md section 4): plain greedy
// decoding's continuation is hidden on a random path inside random trees of 3, 7 or 15 drafts; every round is
// verified in one pass, walked from its root, committed and compacted, and the next round goes on from there.
// The words must be plain decoding's, every accepted row's odds must match plain decoding's row (within `tol`: the
// processor's multi-row products may round differently from one row), and the rows kept after compaction must be
// the rows the walk read. Built and run by tree-verify.py.
//   tree-verify <brain.gguf> <flash 0|1> <prompt words> <words to write> <seed> [tol]
// Lamplight 0412: TREE_SEQS=N runs N conversations with different prompts, each with its own tree, in the same batches;
// TREE_GROW=N decodes each round N rows a step (the root alone first), later steps growing the open round (up <= -2).
#include "llama.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN || getenv("TREE_VERBOSE")) {
        fputs(text, stderr);
    }
}

static int argmax(const float * v, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[b]) {
            b = i;
        }
    }
    return b;
}

static llama_context * make_ctx(llama_model * model, bool flash, int n_seqs) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 1024*n_seqs;
    cp.n_batch    = 256;
    cp.n_ubatch   = 256;
    cp.n_seq_max  = n_seqs;
    cp.kv_unified = getenv("TREE_UNIFIED") != nullptr;
    cp.n_rs_seq   = 16; // delta-net brains: a tree round of 16 rows stays pending (LLAMA_RS_REPLAY=1)
    cp.n_threads  = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}

static bool decode(llama_context * ctx, llama_batch_ext * b) {
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    if (rc != 0) {
        fprintf(stderr, "decode failed: %d\n", rc);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <brain.gguf> <flash 0|1> <prompt words> <words to write> <seed> [tol]\n", argv[0]);
        return 2;
    }
    const bool  flash    = atoi(argv[2]) != 0;
    const int   n_prompt = atoi(argv[3]);
    const int   n_gen    = atoi(argv[4]);
    const int   seed     = atoi(argv[5]);
    const float tol      = argc > 6 ? (float) atof(argv[6]) : 1e-5f;

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const char * env_seqs = getenv("TREE_SEQS");
    const char * env_grow = getenv("TREE_GROW");
    const int  n_seqs = env_seqs ? std::max(1, atoi(env_seqs)) : 1;
    const int  grow   = env_grow ? atoi(env_grow) : 0;
    const bool chain  = getenv("TREE_CHAIN") != nullptr; // the chain twin: the same rounds as plain chains

    std::mt19937 rng(seed);

    // one conversation: its prompt, plain decoding's words and odds, and what the tree rounds wrote
    struct conv {
        std::vector<llama_token>        prompt;
        std::vector<llama_token>        plain;
        std::vector<std::vector<float>> plain_logits;
        std::vector<llama_token>        out;

        // the round in flight
        int g0 = 0, base = 0;
        std::vector<int>                parent, depth, idx; // idx: the row's place in the batch that decoded it
        std::vector<llama_token>        tok;
        std::vector<std::vector<float>> rows;               // odds of every row of the round
        std::vector<int32_t>            path;
    };
    std::vector<conv> convs(n_seqs);
    for (int s = 0; s < n_seqs; ++s) {
        convs[s].prompt.resize(n_prompt + 5*s);
        for (auto & t : convs[s].prompt) {
            t = 10 + (int) (rng() % (uint32_t) std::min(n_vocab - 10, 5000));
        }
    }

    const auto add = [](llama_batch_ext * b, llama_token t, llama_pos p, llama_seq_id s, bool out) {
        const int idx = llama_batch_ext_add_token(b, s, t);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, out);
        return idx;
    };
    const auto row = [&](llama_context * ctx, int i) {
        const float * lg = llama_get_logits_ith(ctx, i);
        return std::vector<float>(lg, lg + n_vocab);
    };
    // every prompt in one batch; returns each conversation's first odds
    const auto read_prompts = [&](llama_context * ctx, llama_batch_ext * b, std::vector<std::vector<float>> & first) {
        llama_batch_ext_clear(b);
        std::vector<int> last(n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            const int n = (int) convs[s].prompt.size();
            for (int i = 0; i < n; ++i) {
                last[s] = add(b, convs[s].prompt[i], i, s, i == n - 1);
            }
        }
        if (!decode(ctx, b)) return false;
        for (int s = 0; s < n_seqs; ++s) {
            first.push_back(row(ctx, last[s]));
        }
        return true;
    };

    // plain greedy decoding, one word a step
    {
        llama_context * ctx = make_ctx(model, flash, n_seqs);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        std::vector<std::vector<float>> first;
        if (!read_prompts(ctx, b, first)) return 1;
        for (int s = 0; s < n_seqs; ++s) {
            convs[s].plain_logits.push_back(first[s]);
            convs[s].plain.push_back(argmax(first[s].data(), n_vocab));
        }
        for (int g = 1; g <= n_gen; ++g) {
            llama_batch_ext_clear(b);
            for (int s = 0; s < n_seqs; ++s) {
                add(b, convs[s].plain.back(), (int) convs[s].prompt.size() + g - 1, s, true);
            }
            if (!decode(ctx, b)) return 1;
            for (int s = 0; s < n_seqs; ++s) {
                convs[s].plain_logits.push_back(row(ctx, s));
                convs[s].plain.push_back(argmax(convs[s].plain_logits.back().data(), n_vocab));
            }
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
    }

    // tree rounds
    llama_context * ctx = make_ctx(model, flash, n_seqs);
    const char * why = llama_tree_unsupported(ctx);
    if (!why && grow > 0 && !llama_tree_can_grow(ctx)) {
        why = "an open round can't grow";
    }
    if (why) {
        printf("SKIP: tree rounds unsupported here: %s\n", why);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    {
        std::vector<std::vector<float>> first;
        if (!read_prompts(ctx, b, first)) return 1;
        for (int s = 0; s < n_seqs; ++s) {
            convs[s].out.push_back(argmax(first[s].data(), n_vocab));
        }
    }

    double max_diff = 0.0;
    int rounds = 0, rows_total = 0, accepted_total = 0, fails = 0;
    const int widths[3] = { 3, 7, 15 };

    while (true) {
        std::vector<int> live;
        for (int s = 0; s < n_seqs; ++s) {
            if ((int) convs[s].out.size() <= n_gen) live.push_back(s);
        }
        if (live.empty()) {
            break;
        }
        for (const int s : live) {
            conv & c = convs[s];
            const int n = widths[rng() % 3] + 1; // the root and its drafts
            c.base = (int) c.prompt.size() + (int) c.out.size() - 1; // the root's position
            c.g0   = (int) c.out.size(); // plain[g0] is what the root's row must give

            // a random tree; then plain decoding's next words hidden on one path of random length
            c.parent.assign(n, -1);
            c.depth .assign(n, 0);
            c.idx   .assign(n, -1);
            c.tok   .assign(n, 0);
            c.rows  .assign(n, {});
            c.tok[0] = c.out.back();
            for (int k = 1; k < n; ++k) {
                c.parent[k] = chain ? k - 1 : (int) (rng() % (uint32_t) k);
                c.depth[k]  = c.depth[c.parent[k]] + 1;
                c.tok[k]    = 10 + (int) (rng() % (uint32_t) std::min(n_vocab - 10, 5000));
            }
            // the hidden path: a random child at each depth, its token overwritten with plain's
            int node = 0;
            const int hidden = (int) (rng() % 6);
            for (int d = 0; d < hidden; ++d) {
                std::vector<int> kids;
                for (int k = 1; k < n; ++k) {
                    if (c.parent[k] == node) kids.push_back(k);
                }
                if (kids.empty() || c.g0 + d >= (int) c.plain.size()) break;
                const int child = kids[rng() % kids.size()];
                c.tok[child] = c.plain[c.g0 + d];
                // siblings must differ from it
                for (int k = 1; k < n; ++k) {
                    if (k != child && c.parent[k] == node && c.tok[k] == c.tok[child]) c.tok[k] = c.tok[child] + 1;
                }
                node = child;
            }
        }

        // one batch, or (grow) the roots, then a few rows of every tree a step. A row and its parent may share a step:
        // up <= -2 names the parent by its place in the round either way
        for (int step = 0, done = 0; done < (int) live.size(); ++step) {
            llama_batch_ext_clear(b);
            std::vector<std::pair<int, int>> in; // conversation, row
            done = 0;
            for (const int s : live) {
                conv & c = convs[s];
                const int n   = (int) c.tok.size();
                const int beg = grow == 0 || step == 0 ? 0 : std::min(n, 1 + (step - 1)*grow);
                const int end = grow == 0 ? n : std::min(n, 1 + step*grow);
                for (int k = beg; k < end; ++k) {
                    const int idx = add(b, c.tok[k], c.base + c.depth[k], s, true);
                    const int up  = k == 0 ? -1 : grow > 0 ? -2 - c.parent[k] : k - c.parent[k];
                    if (!llama_batch_ext_set_tree_up(b, idx, up)) {
                        fprintf(stderr, "set_tree_up failed\n");
                        return 1;
                    }
                    c.idx[k] = idx;
                    in.push_back({s, k});
                }
                done += end == n;
            }
            if (!in.empty()) {
                if (!decode(ctx, b)) return 1;
                for (const auto & [s, k] : in) {
                    convs[s].rows[k] = row(ctx, convs[s].idx[k]);
                }
            }
        }

        std::vector<int32_t> drop;
        std::vector<std::pair<int, int>> kept; // batch order
        for (const int s : live) {
            conv & c = convs[s];
            const int n = (int) c.tok.size();
            // walk from the root
            c.path = { 0 };
            int cur = 0;
            while (true) {
                const float * lg = c.rows[cur].data();
                const int gi = c.g0 + (int) c.path.size() - 1;
                if (gi < (int) c.plain_logits.size()) {
                    double d = 0.0;
                    for (int v = 0; v < n_vocab; ++v) {
                        d = std::max(d, (double) std::fabs(lg[v] - c.plain_logits[gi][v]));
                    }
                    if (d > tol && getenv("TREE_VERBOSE")) {
                        fprintf(stderr, "round %d, conversation %d, row %d (depth %d, position %d): odds off by %.3g\n",
                                rounds, s, cur, c.depth[cur], c.base + c.depth[cur], d);
                    }
                    max_diff = std::max(max_diff, d);
                }
                const llama_token t = argmax(lg, n_vocab);
                c.out.push_back(t);
                int next = -1;
                for (int k = 1; k < n; ++k) {
                    if (c.parent[k] == cur && c.tok[k] == t) { next = k; break; }
                }
                if (next < 0 || (int) c.out.size() > n_gen) break;
                c.path.push_back(next);
                cur = next;
            }
            for (int k = 0; k < n; ++k) {
                if (std::find(c.path.begin(), c.path.end(), k) == c.path.end()) {
                    drop.push_back(c.idx[k]);
                } else {
                    kept.push_back({s, k});
                }
            }
            if (!llama_tree_commit(ctx, s, c.path.data(), (int32_t) c.path.size())) {
                fprintf(stderr, "llama_tree_commit failed\n");
                return 1;
            }
            const int last = c.base + (int) c.path.size() - 1;
            if (llama_memory_seq_pos_max(llama_get_memory(ctx), s) != last) {
                fprintf(stderr, "round %d: memory ends at %d, expected %d\n", rounds, llama_memory_seq_pos_max(llama_get_memory(ctx), s), last);
                fails++;
            }
            rows_total     += n;
            accepted_total += (int) c.path.size() - 1;
        }
        if (grow == 0) {
            if (!llama_tree_compact(ctx, drop.data(), (int32_t) drop.size())) {
                fprintf(stderr, "llama_tree_compact failed\n");
                return 1;
            }
            // compaction: row i of the batch is now the i-th kept row
            for (size_t i = 0; i < kept.size(); ++i) {
                const auto [s, k] = kept[i];
                if (memcmp(llama_get_logits_ith(ctx, (int32_t) i), convs[s].rows[k].data(), sizeof(float)*n_vocab) != 0) {
                    fprintf(stderr, "round %d: compacted row %zu is not row %d of conversation %d\n", rounds, i, k, s);
                    fails++;
                }
            }
        }
        rounds++;
    }

    const int total = n_seqs*(n_gen + 1);
    int same = 0;
    for (const auto & c : convs) {
        for (int i = 0; i <= n_gen; ++i) {
            same += c.out[i] == c.plain[i];
        }
    }
    printf("rounds %d, rows %d, drafts kept %d, same words %d/%d, max |odds diff| %.3g, row/memory errors %d\n",
           rounds, rows_total, accepted_total, same, total, max_diff, fails);

    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);

    const bool ok = same == total && max_diff <= tol && fails == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
