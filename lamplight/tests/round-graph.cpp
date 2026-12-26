// Lamplight round-graph: which step of the brain's graph gives a row different bits in a round of N words than when
// that word is decoded alone (what a guess-ahead check must not do: the kept words must be plain decoding's).
//   round-graph <model.gguf> [N=8] [--nodes] [-ngl 99]
//   round-graph <model.gguf> --spec K R [--prompt FILE] [-ngl 99]
// Reads a fixed prompt, decodes N words one at a time (plain, greedy), then reads the same prompt again in a second
// context and checks those N words in one round. Without --nodes it compares only the logits (the graph runs as it
// does in the server, every fusion on). With --nodes it also keeps every float32 step's rows (the scheduler then
// runs node by node, so fusions can drop out) and prints the first steps whose rows differ, by layer and op.
// --spec walks K plain words and checks them as a guess-ahead loop does: rounds of up to R words, keeping 1..R of
// each (a fixed pattern) and removing the rest from memory (recurrent layers roll back, LLAMA_RS_REPLAY=1 as the
// server's runs), then the next round from the first word not kept. It prints the first round whose kept rows differ.
// Env keys (GGML_CUDA_EXACT_ROUNDS, GGML_CUDA_FLYX_ROUNDS, ...) are the caller's.
// Build (from the top folder, against a shared build in B): g++ -O2 -std=c++17 -Illama.cpp/include -Illama.cpp/ggml/include
//   lamplight/tests/round-graph.cpp -L$B/bin -lllama -lggml -lggml-base -Wl,-rpath,$B/bin -o round-graph
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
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
    int N = 8, ngl = 99; bool nodes = false; int spec_k = 0, spec_r = 4; const char * pfile = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--nodes")) nodes = true;
        else if (!strcmp(argv[i], "--spec") && i + 2 < argc) { spec_k = atoi(argv[++i]); spec_r = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) pfile = argv[++i];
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

    std::string text = "Write a short Python function that returns the n-th Fibonacci number, then explain it in two sentences.";
    if (pfile) {
        FILE * f = fopen(pfile, "rb");
        if (!f) { fprintf(stderr, "can't read %s\n", pfile); return 2; }
        text.clear(); char buf[4096]; size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
        fclose(f);
        text = "Summarize this in a few bullet points:\n\n" + text;
    }
    std::vector<llama_token> prompt(text.size() + 16);
    int np = llama_tokenize(vocab, text.c_str(), (int) text.size(), prompt.data(), (int) prompt.size(), true, true);
    if (np <= 0) return 1;
    prompt.resize(np);

    if (spec_k > 0) {
        if (spec_r < 1 || spec_r > 16) { fprintf(stderr, "R must be 1..16\n"); return 2; }
        auto ctx_of = [&](uint32_t n_rs) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_seq_max = 1; cp.n_rs_seq = n_rs;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            return llama_init_from_model(model, cp);
        };
        auto read_prompt = [&](llama_context * c) {
            llama_batch b = llama_batch_init(np, 0, 1);
            for (int i = 0; i < np; ++i) { b.token[i] = prompt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == np - 1; }
            b.n_tokens = np;
            const int rc = llama_decode(c, b);
            llama_batch_free(b);
            return rc == 0;
        };
        auto argmax = [&](const float * l) { int b = 0; for (int i = 1; i < n_vocab; ++i) if (l[i] > l[b]) b = i; return b; };
        // plain, one word at a time
        llama_context * a = ctx_of(0);
        if (!a || !read_prompt(a)) return 1;
        std::vector<llama_token> words;
        std::vector<std::vector<float>> la;
        llama_token next = argmax(llama_get_logits_ith(a, -1));
        for (int w = 0; w < spec_k; ++w) {
            words.push_back(next);
            llama_batch b = llama_batch_init(1, 0, 1);
            b.token[0] = next; b.pos[0] = np + w; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
            if (llama_decode(a, b)) return 1;
            llama_batch_free(b);
            const float * l = llama_get_logits_ith(a, 0);
            la.emplace_back(l, l + n_vocab);
            next = argmax(l);
        }
        llama_free(a);
        // the guess-ahead walk
        llama_context * r = ctx_of((uint32_t) spec_r);
        if (!r || !read_prompt(r)) return 1;
        llama_memory_t mem = llama_get_memory(r);
        int p = 0, round = 0, first_bad = -1, bad_rows = 0, top_changes = 0;
        while (p < spec_k) {
            const int n = std::min(spec_r, spec_k - p);
            const int keep = 1 + (round * 5 + round / 3) % n;   // a fixed spread of kept counts
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int w = 0; w < n; ++w) { b.token[w] = words[p + w]; b.pos[w] = np + p + w; b.n_seq_id[w] = 1; b.seq_id[w][0] = 0; b.logits[w] = 1; }
            b.n_tokens = n;
            if (llama_decode(r, b)) { fprintf(stderr, "decode failed at word %d\n", p); return 1; }
            llama_batch_free(b);
            for (int w = 0; w < keep; ++w) {
                const float * l = llama_get_logits_ith(r, w);
                float md = 0; for (int i = 0; i < n_vocab; ++i) md = std::max(md, std::fabs(l[i] - la[p + w][i]));
                if (md != 0.0f) {
                    ++bad_rows;
                    const bool tc = argmax(l) != argmax(la[p + w].data());
                    top_changes += tc;
                    if (first_bad < 0) {
                        first_bad = p + w;
                        printf("first differing kept row: word %d (round %d of %d words, row %d, previous round kept %s), max diff %.3g%s\n",
                               p + w, round, n, w, round == 0 ? "-" : "some", md, tc ? " (top word changes)" : "");
                    }
                }
            }
            if (keep < n && !llama_memory_seq_rm(mem, 0, np + p + keep, -1)) {
                fprintf(stderr, "rollback refused at word %d (needs LLAMA_RS_REPLAY=1 on delta-net brains)\n", p + keep);
                return 1;
            }
            p += keep; ++round;
        }
        printf("round-graph spec: %d words in %d rounds of up to %d, %d kept rows differ from plain, %d top words change\n",
               spec_k, round, spec_r, bad_rows, top_changes);
        llama_free(r);
        llama_model_free(model);
        return bad_rows ? 1 : 0;
    }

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
