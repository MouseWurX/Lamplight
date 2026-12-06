// Lamplight round-graph: which step of the brain's graph gives a row different bits in a round of N words than when
// that word is decoded alone (what a guess-ahead check must not do: the kept words must be plain decoding's).
//   round-graph <model.gguf> [N=8] [--nodes] [-ngl 99]
// Reads a fixed prompt, decodes N words one at a time (plain, greedy), then reads the same prompt again in a second
// context and checks those N words in one round. Without --nodes it compares only the logits (the graph runs as it
// does in the server, every fusion on). With --nodes it also keeps every float32 step's rows (the scheduler then
// runs node by node, so fusions can drop out) and prints the first steps whose rows differ, by layer and op.
// Env keys (GGML_CUDA_EXACT_ROUNDS, GGML_CUDA_FLYX_ROUNDS, ...) are the caller's.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

struct node_rows {
    std::string name, op, key;               // key: the name, or for an unnamed step its op and how many came before
    int64_t ne[4];
    int tok_dim;                              // the dim that counts the batch's words (-1: none)
    std::vector<std::vector<float>> rows;     // one slice per word
};

struct capture {
    bool on = false;
    int n_tokens = 0;                         // words in the batch being captured
    std::vector<node_rows> nodes;             // in graph order
    std::map<std::string, int> count;         // steps seen per key in this batch
    std::string last;                         // the last named step's key
};

// copies the slice for word t along dim d of a float32 tensor (any strides)
static std::vector<float> slice(const ggml_tensor * t, const std::vector<uint8_t> & buf, int d, int64_t w) {
    std::vector<float> out;
    int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    int64_t lo[4] = {0, 0, 0, 0};
    if (d >= 0) { lo[d] = w; ne[d] = w + 1; }
    for (int64_t i3 = lo[3]; i3 < ne[3]; ++i3)
    for (int64_t i2 = lo[2]; i2 < ne[2]; ++i2)
    for (int64_t i1 = lo[1]; i1 < ne[1]; ++i1)
    for (int64_t i0 = lo[0]; i0 < ne[0]; ++i0) {
        size_t off = i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        float v; memcpy(&v, buf.data() + off, sizeof v); out.push_back(v);
    }
    return out;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    capture * c = (capture *) ud;
    if (!c->on || t->type != GGML_TYPE_F32) return false;
    if (ask) return true;
    int d = -1;
    for (int k = 3; k >= 0; --k) if (t->ne[k] == c->n_tokens) { d = k; break; }
    if (c->n_tokens == 1) { d = -1; for (int k = 3; k >= 1; --k) if (t->ne[k] == 1) { d = k; break; } }
    size_t bytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(bytes);
    ggml_backend_tensor_get(t, buf.data(), 0, bytes);
    node_rows n;
    n.name = t->name; n.op = ggml_op_desc(t);
    const bool unnamed = strncmp(t->name, "node_", 5) == 0;
    const std::string base = unnamed ? n.op + " after " + c->last : n.name;
    n.key = base + "#" + std::to_string(c->count[base]++);
    if (!unnamed) c->last = n.key;
    for (int k = 0; k < 4; ++k) n.ne[k] = t->ne[k];
    n.tok_dim = d;
    if (c->n_tokens == 1) {
        n.rows.push_back(slice(t, buf, -1, 0));
    } else if (d >= 0) {
        for (int w = 0; w < c->n_tokens; ++w) n.rows.push_back(slice(t, buf, d, w));
    }
    c->nodes.push_back(std::move(n));
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [N=8] [--nodes] [-ngl 99]\n", argv[0]); return 2; }
    int N = 8, ngl = 99; bool nodes = false;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--nodes")) nodes = true;
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) ngl = atoi(argv[++i]);
        else N = atoi(argv[i]);
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const char * text = "Write a short Python function that returns the n-th Fibonacci number, then explain it in two sentences.";
    std::vector<llama_token> prompt(512);
    int np = llama_tokenize(vocab, text, (int) strlen(text), prompt.data(), (int) prompt.size(), true, true);
    if (np <= 0) return 1;
    prompt.resize(np);

    capture cap;
    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (nodes) { cp.cb_eval = cb; cp.cb_eval_user_data = &cap; }
        return llama_init_from_model(model, cp);
    };
    auto argmax = [&](const float * l) { int b = 0; for (int i = 1; i < n_vocab; ++i) if (l[i] > l[b]) b = i; return b; };

    // plain: the prompt, then N words one at a time
    llama_context * a = make_ctx();
    if (!a) return 1;
    {
        llama_batch b = llama_batch_init(np, 0, 1);
        for (int i = 0; i < np; ++i) { b.token[i] = prompt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == np - 1; }
        b.n_tokens = np;
        if (llama_decode(a, b)) return 1;
        llama_batch_free(b);
    }
    std::vector<llama_token> words;
    std::vector<std::vector<float>> logits_a;
    std::vector<std::vector<node_rows>> nodes_a;
    llama_token next = argmax(llama_get_logits_ith(a, -1));
    for (int w = 0; w < N; ++w) {
        words.push_back(next);
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = next; b.pos[0] = np + w; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
        cap.on = nodes; cap.n_tokens = 1; cap.nodes.clear(); cap.count.clear(); cap.last = "start";
        if (llama_decode(a, b)) return 1;
        llama_synchronize(a);
        cap.on = false;
        nodes_a.push_back(cap.nodes);
        const float * l = llama_get_logits_ith(a, 0);
        logits_a.emplace_back(l, l + n_vocab);
        next = argmax(l);
        llama_batch_free(b);
    }
    llama_free(a);

    // round: the same prompt, then the N words in one batch
    llama_context * r = make_ctx();
    if (!r) return 1;
    {
        llama_batch b = llama_batch_init(np, 0, 1);
        for (int i = 0; i < np; ++i) { b.token[i] = prompt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == np - 1; }
        b.n_tokens = np;
        if (llama_decode(r, b)) return 1;
        llama_batch_free(b);
    }
    {
        llama_batch b = llama_batch_init(N, 0, 1);
        for (int w = 0; w < N; ++w) { b.token[w] = words[w]; b.pos[w] = np + w; b.n_seq_id[w] = 1; b.seq_id[w][0] = 0; b.logits[w] = 1; }
        b.n_tokens = N;
        cap.on = nodes; cap.n_tokens = N; cap.nodes.clear(); cap.count.clear(); cap.last = "start";
        if (llama_decode(r, b)) return 1;
        llama_synchronize(r);
        cap.on = false;
        llama_batch_free(b);
    }
    int bad_logits = 0, top_changes = 0;
    for (int w = 0; w < N; ++w) {
        const float * l = llama_get_logits_ith(r, w);
        float md = 0; for (int i = 0; i < n_vocab; ++i) md = std::max(md, std::fabs(l[i] - logits_a[w][i]));
        bad_logits += md != 0.0f;
        top_changes += argmax(l) != argmax(logits_a[w].data());
        printf("word %d: logits max diff %.3g%s\n", w, md, argmax(l) != argmax(logits_a[w].data()) ? " (top word changes)" : "");
    }
    printf("round-graph: %d of %d rows differ from plain, %d top words change\n", bad_logits, N, top_changes);

    if (nodes) {
        // match the round's steps to each plain step by name and order of appearance
        int shown = 0, n_bad = 0;
        std::map<std::string, int> bad_ops;
        for (const node_rows & nr : cap.nodes) {
            if (nr.rows.empty()) continue;
            int w_bad = -1; float md = 0;
            for (int w = 0; w < N; ++w) {
                const node_rows * na = nullptr;
                for (const node_rows & x : nodes_a[w]) if (x.key == nr.key) { na = &x; break; }
                if (!na || na->rows.empty() || na->rows[0].size() != nr.rows[w].size()) continue;
                bool same_shape = true; // the plain step's shape is the round's with one word
                for (int k = 0; k < 4; ++k) same_shape &= na->ne[k] == (k == nr.tok_dim ? 1 : nr.ne[k]);
                if (!same_shape) continue;
                for (size_t i = 0; i < nr.rows[w].size(); ++i) {
                    float d = std::fabs(nr.rows[w][i] - na->rows[0][i]);
                    if (d > md || (std::isnan(d) && md == 0)) md = d;
                    if (nr.rows[w][i] != na->rows[0][i] && w_bad < 0) w_bad = w;
                }
            }
            if (w_bad >= 0) {
                ++n_bad; bad_ops[nr.op]++;
                if (shown++ < 25) printf("  differs: %-40s %-14s ne=[%lld,%lld,%lld,%lld] first word %d, max diff %.3g\n",
                    nr.key.c_str(), nr.op.c_str(), (long long) nr.ne[0], (long long) nr.ne[1], (long long) nr.ne[2],
                    (long long) nr.ne[3], w_bad, md);
            }
        }
        printf("round-graph nodes: %d of %zu steps differ; by op:", n_bad, cap.nodes.size());
        for (auto & kv : bad_ops) printf(" %s=%d", kv.first.c_str(), kv.second);
        printf("\n");
    }
    llama_free(r);
    llama_model_free(model);
    return bad_logits ? 1 : 0;
}
