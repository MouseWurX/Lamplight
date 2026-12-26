// Lamplight 0549 eval-tap test driver (built and run by eval-tap.py; also the card measurement): what watching a model does to it.
// The same text is read several times and every run is compared with a plain one that nobody watches:
//   plain2   plain again: what the card changes from run to run by itself
//   tap-mm   the inputs of every matrix product copied out beside the run (what llama-imatrix collects, LLAMA_COLLECT=copy)
//   stop-mm  the same, collected with llama.cpp's stops (LLAMA_COLLECT=stop)
//   tap-lay  every layer's output and expert picks beside the run (llama-act-dump, llama-cvector-generator)
//   stop-lay the same with stops
// For every run: are the odds of every word the same bytes as plain's, how many first choices differ, the KL divergence.
// For the pairs: how far apart the collected values are (sums of squares per weight, expert picks, layer outputs).
//   eval-tap-step <model.gguf> <text file> <device or none> <chunks> <tokens a chunk> [tokens a step]
// Exit 1 if watching with a tap changed the odds while plain2 is the same as plain, or a tap value could not be copied.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct seen {
    std::map<std::string, std::vector<double>>  sum2;   // per weight (and expert): the sum of squares per column
    std::map<std::string, std::vector<double>>  picked; // per weight: rows per expert
    std::map<std::string, std::vector<float>>   rows;   // per layer: its output, token after token
    std::map<std::string, std::vector<int32_t>> ids;    // per layer: its picks, k a token, sorted
    int64_t n_missing = 0;
    int64_t n_values  = 0;
    bool    layers    = false; // else the inputs of the matrix products
    std::vector<uint8_t> buf, buf2;
};

static bool starts(const char * s, const char * p) { return strncmp(s, p, strlen(p)) == 0; }

static const uint8_t * fetch(const ggml_tensor * t, std::vector<uint8_t> & buf) {
    buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    return buf.data();
}

static bool on_node(ggml_tensor * t, bool ask, void * ud) {
    seen & S = *(seen *) ud;
    if (S.layers) {
        const bool out = starts(t->name, "l_out-") || starts(t->name, "l_last-");
        const bool top = starts(t->name, "ffn_moe_topk-");
        if (ask) {
            return (out && t->type == GGML_TYPE_F32) || (top && t->type == GGML_TYPE_I32);
        }
        S.n_values++;
        if (!t->buffer) {
            S.n_missing++;
            return true;
        }
        const uint8_t * d = fetch(t, S.buf);
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                const uint8_t * r = d + i1*t->nb[1] + i2*t->nb[2];
                if (out) {
                    auto & v = S.rows[t->name];
                    v.insert(v.end(), (const float *) r, (const float *) r + t->ne[0]);
                } else {
                    auto & v = S.ids[t->name];
                    v.insert(v.end(), (const int32_t *) r, (const int32_t *) r + t->ne[0]);
                    std::sort(v.end() - t->ne[0], v.end());
                }
            }
        }
        return true;
    }
    if (ask) {
        return (t->op == GGML_OP_MUL_MAT_ID || (t->op == GGML_OP_MUL_MAT && starts(t->src[0]->name, "blk."))) && t->src[1]->type == GGML_TYPE_F32;
    }
    S.n_values++;
    const ggml_tensor * x = t->src[1];
    const ggml_tensor * q = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    if (!x->buffer || (q && !q->buffer)) {
        S.n_missing++;
        return true;
    }
    const int64_t n = x->ne[0], n_as = q ? t->src[0]->ne[2] : 1;
    const uint8_t * d = fetch(x, S.buf);
    const uint8_t * e = q ? fetch(q, S.buf2) : nullptr;
    auto & sum = S.sum2[t->src[0]->name];
    auto & cnt = S.picked[t->src[0]->name];
    sum.resize(n*n_as);
    cnt.resize(n_as);
    auto add = [&](const uint8_t * row, int64_t as) {
        const float * v = (const float *) row;
        double * s = sum.data() + as*n;
        for (int64_t j = 0; j < n; j++) {
            s[j] += (double) v[j]*v[j];
        }
        cnt[as]++;
    };
    if (q) {
        for (int64_t i = 0; i < x->ne[2]; i++) {
            for (int64_t k = 0; k < q->ne[0]; k++) {
                add(d + (k % x->ne[1])*x->nb[1] + i*x->nb[2], *(const int32_t *) (e + i*q->nb[1] + k*q->nb[0]));
            }
        }
    } else {
        for (int64_t i = 0; i < x->ne[1]*x->ne[2]*x->ne[3]; i++) {
            add(d + (i % x->ne[1])*x->nb[1] + (i/x->ne[1] % x->ne[2])*x->nb[2] + (i/x->ne[1]/x->ne[2])*x->nb[3], 0);
        }
    }
    return true;
}

static double quantile(std::vector<double> v, double q) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (q*v.size()))];
}

static void compare(const char * what, const seen & a, const seen & b) {
    if (!a.layers) {
        std::vector<double> gap, col;
        double moved = 0, picks = 0;
        size_t same = 0;
        std::string worst;
        for (const auto & kv : a.sum2) {
            const auto & x = kv.second;
            const auto & y = b.sum2.at(kv.first);
            double d = 0, s = 0;
            for (size_t j = 0; j < x.size(); j++) {
                d += (x[j] - y[j])*(x[j] - y[j]);
                s += x[j]*x[j];
                if (x[j] > 0) {
                    col.push_back(std::fabs(x[j] - y[j])/x[j]);
                }
            }
            gap.push_back(std::sqrt(d/std::max(s, 1e-300)));
            if (gap.back() >= quantile(gap, 1)) {
                worst = kv.first;
            }
            same += x == y;
            const auto & p = a.picked.at(kv.first);
            const auto & r = b.picked.at(kv.first);
            for (size_t j = 0; p.size() > 1 && j < p.size(); j++) {
                moved += std::fabs(p[j] - r[j])/2;
                picks += p[j];
            }
        }
        printf("VALUES %s: %zu weights, %zu with the same sums; gap of a weight's sums of squares: median %.2e, worst %.2e (%s); of one column: median %.2e, 99%% under %.2e, worst %.2e; expert rows moved %.0f of %.0f\n",
               what, gap.size(), same, quantile(gap, 0.5), quantile(gap, 1), worst.c_str(), quantile(col, 0.5), quantile(col, 0.99), quantile(col, 1), moved, picks);
        return;
    }
    std::vector<double> rows;
    size_t n_same = 0, n_pick_rows = 0, n_pick_diff = 0;
    for (const auto & kv : a.rows) {
        const auto & x = kv.second;
        const auto & y = b.rows.at(kv.first);
        const size_t w = 64; // the row width does not matter for a gap per stretch of values
        n_same += x == y;
        for (size_t i = 0; i + w <= std::min(x.size(), y.size()); i += w) {
            double d = 0, s = 0;
            for (size_t j = i; j < i + w; j++) {
                d += (double) (x[j] - y[j])*(x[j] - y[j]);
                s += (double) x[j]*x[j];
            }
            rows.push_back(std::sqrt(d/std::max(s, 1e-300)));
        }
    }
    for (const auto & kv : a.ids) {
        const auto & y = b.ids.at(kv.first);
        n_pick_rows += kv.second.size();
        std::vector<int32_t> x = kv.second;
        for (size_t i = 0; i < x.size(); i++) {
            n_pick_diff += i >= y.size() || x[i] != y[i];
        }
    }
    printf("VALUES %s: %zu layers, %zu the same bytes; gap of 64 neighbouring values: median %.2e, 99%% under %.2e, worst %.2e; places in the sorted expert picks that differ %zu of %zu\n",
           what, a.rows.size(), n_same, quantile(rows, 0.5), quantile(rows, 0.99), quantile(rows, 1), n_pick_diff, n_pick_rows);
}

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <model.gguf> <text file> <device or none> <chunks> <tokens a chunk> [tokens a step]\n", argv[0]);
        return 2;
    }
    const int n_chunks = atoi(argv[4]), n_ctx = atoi(argv[5]), n_step = argc > 6 ? atoi(argv[6]) : n_ctx;
    ggml_backend_load_all();
    llama_log_set(log_cb, nullptr);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    if (strcmp(argv[3], "none") != 0) {
        devs[0] = ggml_backend_dev_by_name(argv[3]);
        if (!devs[0]) {
            fprintf(stderr, "no device %s\n", argv[3]);
            return 2;
        }
        const char * ngl = getenv("EVAL_TAP_NGL"); // fewer layers on the card, for a brain that does not fit it
        mp.n_gpu_layers = ngl ? atoi(ngl) : 999;
    } else {
        mp.n_gpu_layers = 0;
    }
    mp.devices = devs;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::stringstream ss;
    ss << std::ifstream(argv[2]).rdbuf();
    const std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 8);
    toks.resize(std::max(0, llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), true, false)));
    if ((int) toks.size() < n_chunks*n_ctx) {
        fprintf(stderr, "the text has only %zu tokens\n", toks.size());
        return 2;
    }

    enum { PLAIN, PLAIN2, TAP_MM, STOP_MM, TAP_LAY, STOP_LAY, N_RUNS };
    const char * names[N_RUNS] = { "plain", "plain2", "tap-mm", "stop-mm", "tap-lay", "stop-lay" };
    std::vector<seen> S(N_RUNS);
    std::vector<float> plain;
    bool same[N_RUNS] = {}, tap_ok = true;
    for (int r = 0; r < N_RUNS; r++) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx   = n_ctx;
        cp.n_batch = n_ctx;
        cp.n_ubatch = n_step;
        S[r].layers = r >= TAP_LAY;
        if (r >= TAP_MM) {
            cp.cb_eval           = on_node;
            cp.cb_eval_user_data = &S[r];
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            return 2;
        }
        if (r == TAP_MM || r == TAP_LAY) {
            if (!llama_set_eval_tap(ctx, r == TAP_MM ? GGML_EVAL_TAP_SRC(1) | GGML_EVAL_TAP_SRC(2) : GGML_EVAL_TAP_NODE)) {
                fprintf(stderr, "this device has no eval tap\n");
                return 2;
            }
        }
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);
        size_t n_bytes_diff = 0, n_first = 0;
        double kld = 0, secs = 0;
        for (int c = 0; c < n_chunks; c++) {
            llama_memory_clear(llama_get_memory(ctx), true);
            batch.n_tokens = n_ctx;
            for (int i = 0; i < n_ctx; i++) {
                batch.token[i]     = toks[(size_t) c*n_ctx + i];
                batch.pos[i]       = i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "%s: decode failed\n", names[r]);
                return 2;
            }
            llama_synchronize(ctx);
            secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (int i = 0; i < n_ctx; i++) {
                const float * l = llama_get_logits_ith(ctx, i);
                if (r == PLAIN) {
                    plain.insert(plain.end(), l, l + n_vocab);
                    continue;
                }
                const float * p = plain.data() + ((size_t) c*n_ctx + i)*n_vocab;
                if (memcmp(l, p, n_vocab*sizeof(float)) == 0) {
                    continue;
                }
                n_bytes_diff++;
                n_first += std::max_element(l, l + n_vocab) - l != std::max_element(p, p + n_vocab) - p;
                const float ml = *std::max_element(l, l + n_vocab), mp2 = *std::max_element(p, p + n_vocab);
                double zl = 0, zp = 0, k = 0;
                for (int j = 0; j < n_vocab; j++) {
                    zl += std::exp((double) l[j] - ml);
                    zp += std::exp((double) p[j] - mp2);
                }
                for (int j = 0; j < n_vocab; j++) {
                    const double lp = (double) p[j] - mp2 - std::log(zp), ll = (double) l[j] - ml - std::log(zl);
                    k += std::exp(lp)*(lp - ll);
                }
                kld += k;
            }
        }
        const int n_tok = n_chunks*n_ctx;
        same[r] = n_bytes_diff == 0;
        if (r != PLAIN) {
            printf("ODDS %s vs plain: %s, words with other odds %zu of %d, other first choice %zu, mean KLD %.2e", names[r], same[r] ? "SAME" : "DIFFERENT", n_bytes_diff, n_tok, n_first, kld/n_tok);
        } else {
            printf("ODDS plain: %d words", n_tok);
        }
        printf(", %.2f s", secs);
        if (r >= TAP_MM) {
            printf(", %lld values, %lld not there", (long long) S[r].n_values, (long long) S[r].n_missing);
        }
        printf("\n");
        fflush(stdout);
        if (r == TAP_MM || r == TAP_LAY) {
            tap_ok = tap_ok && (same[r] || !same[PLAIN2]) && S[r].n_missing == 0 && S[r].n_values > 0;
        }
        llama_batch_free(batch);
        llama_free(ctx);
    }
    compare("tap-mm vs stop-mm", S[TAP_MM], S[STOP_MM]);
    compare("tap-lay vs stop-lay", S[TAP_LAY], S[STOP_LAY]);
    printf("%s\n", tap_ok ? "TAP OK" : "TAP FAILED");
    llama_model_free(model);
    return tap_ok ? 0 : 1;
}
