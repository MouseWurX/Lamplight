// Lamplight 0260 test driver: tree rounds (llama_batch_ext_set_tree_up, llama_tree_commit, llama_tree_compact).
// After FLYX's golden test (enwove/flyx, Apache-2.0, docs/design/tree-verification.md section 4): plain greedy
// decoding's continuation is hidden on a random path inside random trees of 3, 7 or 15 drafts; every round is
// verified in one pass, walked from its root, committed and compacted, and the next round goes on from there.
// The words must be plain decoding's, every accepted row's odds must match plain decoding's row (within `tol`: the
// processor's multi-row products may round differently from one row), and the rows kept after compaction must be
// the rows the walk read. Built and run by tree-verify.py.
//   tree-verify <brain.gguf> <flash 0|1> <prompt words> <words to write> <seed> [tol]
#include "llama.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static llama_context * make_ctx(llama_model * model, bool flash) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 1024;
    cp.n_batch    = 256;
    cp.n_ubatch   = 256;
    cp.n_seq_max  = 1;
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

    std::mt19937 rng(seed);
    std::vector<llama_token> prompt(n_prompt);
    for (auto & t : prompt) {
        t = 10 + (int) (rng() % (uint32_t) std::min(n_vocab - 10, 5000));
    }

    // plain greedy decoding, one word a step
    std::vector<llama_token> plain;
    std::vector<std::vector<float>> plain_logits;
    {
        llama_context * ctx = make_ctx(model, flash);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        for (int i = 0; i < n_prompt; ++i) {
            const int idx = llama_batch_ext_add_token(b, 0, prompt[i]);
            llama_pos p = i;
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, i == n_prompt - 1);
        }
        if (!decode(ctx, b)) return 1;
        const float * lg = llama_get_logits_ith(ctx, n_prompt - 1);
        plain_logits.emplace_back(lg, lg + n_vocab);
        plain.push_back(argmax(lg, n_vocab));
        for (int g = 1; g <= n_gen; ++g) {
            llama_batch_ext_clear(b);
            const int idx = llama_batch_ext_add_token(b, 0, plain.back());
            llama_pos p = n_prompt + g - 1;
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, true);
            if (!decode(ctx, b)) return 1;
            lg = llama_get_logits_ith(ctx, 0);
            plain_logits.emplace_back(lg, lg + n_vocab);
            plain.push_back(argmax(lg, n_vocab));
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
    }

    // tree rounds
    llama_context * ctx = make_ctx(model, flash);
    if (const char * why = llama_tree_unsupported(ctx)) {
        printf("SKIP: tree rounds unsupported here: %s\n", why);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (int i = 0; i < n_prompt; ++i) {
        const int idx = llama_batch_ext_add_token(b, 0, prompt[i]);
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, i == n_prompt - 1);
    }
    if (!decode(ctx, b)) return 1;

    std::vector<llama_token> out;
    out.push_back(argmax(llama_get_logits_ith(ctx, n_prompt - 1), n_vocab));

    double max_diff = 0.0;
    int rounds = 0, rows_total = 0, accepted_total = 0, fails = 0;
    const int widths[3] = { 3, 7, 15 };

    while ((int) out.size() <= n_gen) {
        const int W = widths[rng() % 3];
        const int n = W + 1; // the root and W drafts
        const int base = n_prompt + (int) out.size() - 1; // the root's position
        const int g0 = (int) out.size(); // plain[g0] is what the root's row must give

        // a random tree; then plain decoding's next words hidden on one path of random length
        std::vector<int> parent(n, -1), depth(n, 0);
        std::vector<llama_token> tok(n);
        tok[0] = out.back();
        const bool chain = getenv("TREE_CHAIN") != nullptr; // the chain twin: the same rounds as plain chains
        for (int k = 1; k < n; ++k) {
            parent[k] = chain ? k - 1 : (int) (rng() % (uint32_t) k);
            depth[k]  = depth[parent[k]] + 1;
            tok[k]    = 10 + (int) (rng() % (uint32_t) std::min(n_vocab - 10, 5000));
        }
        // the hidden path: a random child at each depth, its token overwritten with plain's
        int node = 0;
        int hidden = (int) (rng() % 6);
        for (int d = 0; d < hidden; ++d) {
            std::vector<int> kids;
            for (int k = 1; k < n; ++k) {
                if (parent[k] == node) kids.push_back(k);
            }
            if (kids.empty() || g0 + d >= (int) plain.size()) break;
            const int child = kids[rng() % kids.size()];
            tok[child] = plain[g0 + d];
            // siblings must differ from it
            for (int k = 1; k < n; ++k) {
                if (k != child && parent[k] == node && tok[k] == tok[child]) tok[k] = tok[child] + 1;
            }
            node = child;
        }

        llama_batch_ext_clear(b);
        for (int k = 0; k < n; ++k) {
            const int idx = llama_batch_ext_add_token(b, 0, tok[k]);
            llama_pos p = base + depth[k];
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, true);
            if (!llama_batch_ext_set_tree_up(b, idx, k == 0 ? -1 : k - parent[k])) {
                fprintf(stderr, "set_tree_up failed\n");
                return 1;
            }
        }
        if (!decode(ctx, b)) return 1;

        // walk from the root
        std::vector<int32_t> path = { 0 };
        std::vector<std::vector<float>> path_rows;
        int cur = 0;
        while (true) {
            const float * lg = llama_get_logits_ith(ctx, cur);
            const int gi = g0 + (int) path.size() - 1;
            if (gi < (int) plain_logits.size()) {
                for (int v = 0; v < n_vocab; ++v) {
                    max_diff = std::max(max_diff, (double) std::fabs(lg[v] - plain_logits[gi][v]));
                }
            }
            path_rows.emplace_back(lg, lg + n_vocab);
            const llama_token t = argmax(lg, n_vocab);
            out.push_back(t);
            int next = -1;
            for (int k = 1; k < n; ++k) {
                if (parent[k] == cur && tok[k] == t) { next = k; break; }
            }
            if (next < 0 || (int) out.size() > n_gen) break;
            path.push_back(next);
            cur = next;
        }

        std::vector<int32_t> drop;
        for (int k = 0; k < n; ++k) {
            if (std::find(path.begin(), path.end(), k) == path.end()) drop.push_back(k);
        }
        if (!llama_tree_commit(ctx, 0, path.data(), (int32_t) path.size())) {
            fprintf(stderr, "llama_tree_commit failed\n");
            return 1;
        }
        if (!llama_tree_compact(ctx, drop.data(), (int32_t) drop.size())) {
            fprintf(stderr, "llama_tree_compact failed\n");
            return 1;
        }
        // compaction: row i is now the i-th row of the path
        for (size_t i = 0; i < path.size(); ++i) {
            const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
            if (memcmp(lg, path_rows[i].data(), sizeof(float) * n_vocab) != 0) {
                fprintf(stderr, "round %d: compacted row %zu is not the walked row %d\n", rounds, i, path[i]);
                fails++;
            }
        }
        if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != base + (int) path.size() - 1) {
            fprintf(stderr, "round %d: memory ends at %d, expected %d\n", rounds,
                    llama_memory_seq_pos_max(llama_get_memory(ctx), 0), base + (int) path.size() - 1);
            fails++;
        }
        rounds++;
        rows_total += n;
        accepted_total += (int) path.size() - 1;
    }

    int same = 0;
    for (int i = 0; i <= n_gen; ++i) {
        same += out[i] == plain[i];
    }
    printf("rounds %d, rows %d, drafts kept %d, same words %d/%d, max |odds diff| %.3g, row/memory errors %d\n",
           rounds, rows_total, accepted_total, same, n_gen + 1, max_diff, fails);

    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);

    const bool ok = same == n_gen + 1 && max_diff <= tol && fails == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
