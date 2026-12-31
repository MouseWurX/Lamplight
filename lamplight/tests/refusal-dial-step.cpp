// Lamplight 0329 refusal-dial: checks the gated projection inside the engine against the formula, place by place.
//   refusal-dial-step <model.gguf> <layer output name: l_out | l_last> [extra: -ngl N]
// One prompt is read with the dial off (every place's stream kept), then with the dial at one place only; the stream at
// that place must be x - s * max(0, x.r) * r (or x - s * (x.r) * r ungated) of the stream read with the dial off, rows
// where x.r <= 0 untouched (gated), the place before unchanged; off and strength 0 give the plain scores bit for bit.
// Lamplight 0440 refusal-gate-threshold: with a threshold t the stream must be x - s * max(0, x.r - t) * r, rows with
// x.r <= t untouched; the gate's counts (llama_get_adapter_cvec_gate_stats) match the rows that opened, per token;
// a gate held shut everywhere (t above every lean) and t = 0 everywhere (= 0329) give the scores bit for bit.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static std::map<std::string, std::vector<float>> g_seen;
static std::string g_lname;
static int64_t g_embd = 0;

static bool want(const char * name) {
    if (strcmp(name, "model.input_embed") == 0) {
        return true;
    }
    const size_t n = g_lname.size();
    return strncmp(name, g_lname.c_str(), n) == 0 && name[n] == '-' && name[n + 1] >= '0' && name[n + 1] <= '9' &&
           strchr(name + n + 1, ' ') == nullptr;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (ask) {
        return want(t->name);
    }
    if (want(t->name) && t->type == GGML_TYPE_F32) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        // Lamplight 0615: Mistral 5 Nano keeps its streams first, [n_stream, n_embd*T]: turn them to rows of n_embd
        if (t->ne[0] != g_embd && t->ne[1] % g_embd == 0) {
            const int64_t hc = t->ne[0], rows = t->ne[1] / g_embd;
            std::vector<float> w(v.size());
            for (int64_t r = 0; r < rows; r++) {
                for (int64_t j = 0; j < g_embd; j++) {
                    for (int64_t h = 0; h < hc; h++) {
                        w[(r*hc + h)*g_embd + j] = v[(r*g_embd + j)*hc + h];
                    }
                }
            }
            v = std::move(w);
        }
        g_seen[t->name] = std::move(v);
    }
    return true;
}

static int fails = 0;
static void check(const std::string & name, bool ok, const std::string & why = "") {
    printf("%s %s%s\n", ok ? "PASS" : "FAIL", name.c_str(), (!ok && !why.empty()) ? (" (" + why + ")").c_str() : "");
    fflush(stdout);
    fails += !ok;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf l_out|l_last [ngl]\n", argv[0]);
        return 2;
    }
    g_lname = argv[2];
    const int ngl = argc > 3 ? atoi(argv[3]) : 0;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 2;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_seq_max = 2; // Lamplight 0449: two sequences in one batch
    cp.n_threads_batch = 2;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot make a context\n");
        return 2;
    }

    const int n_layer = llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);
    g_embd = n_embd;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t n_place = (size_t) n_layer + 2;
    printf("n_layer %d, n_embd %d\n", n_layer, n_embd);

    std::vector<llama_token> toks;
    for (int i = 0; i < 12; i++) {
        toks.push_back(5 + (i * 7) % std::max(8, n_vocab - 10));
    }

    bool all_logits = true;
    auto run = [&]() -> std::vector<float> {
        g_seen.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); i++) {
            b.token[i] = toks[i];
            b.pos[i] = (llama_pos) i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = all_logits || i + 1 == toks.size(); // every row kept to the end (no crop before the last layer)
        }
        b.n_tokens = (int) toks.size();
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed\n");
            exit(2);
        }
        llama_batch_free(b);
        const float * lg = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(lg, lg + n_vocab);
    };

    const auto base = run();
    const auto seen0 = g_seen;
    auto name_of = [&](size_t p) -> std::string {
        return p == 0 ? std::string("model.input_embed") : g_lname + "-" + std::to_string((int) p - 1);
    };
    {
        int have = 0;
        for (size_t p = 0; p < (size_t) n_layer + 1; p++) {
            have += seen0.count(name_of(p)) ? 1 : 0;
        }
        check("every place's stream is seen (" + std::to_string(have) + " of " + std::to_string(n_layer + 1) + ")",
              have == n_layer + 1);
    }

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> dirs(n_place * n_embd);
    for (auto & v : dirs) {
        v = nd(rng);
    }

    // thr_q: < 0 = no thresholds (0329); else t = that quantile of the place's leans (Lamplight 0440)
    // whole: once c > t the whole lean comes out, x - s*c*r
    auto expect_at = [&](size_t p, float s, bool gated, const std::string & tag, float thr_q = -1.0f, bool whole = false) {
        // a direction from the stream itself (first row minus last row), so rows fall on both sides of the gate
        if (seen0.count(name_of(p))) {
            const auto & x = seen0.at(name_of(p));
            const size_t rows = x.size() / n_embd;
            if (rows >= 2) {
                for (int j = 0; j < n_embd; j++) {
                    dirs[(size_t) n_embd * p + j] = x[j] - x[(rows - 1) * n_embd + j] + 0.1f * nd(rng);
                }
            }
        }
        std::vector<float> scales(n_place, 0.0f);
        scales[p] = s;
        if (llama_set_adapter_cvec_gate(ctx, dirs.data(), scales.data(), n_place, n_embd, gated) != 0) {
            check(tag + ": the engine takes the dial", false);
            return;
        }
        double t = 0.0;
        if (thr_q >= 0.0f && seen0.count(name_of(p))) {
            const auto & x = seen0.at(name_of(p));
            const float * rr = dirs.data() + (size_t) n_embd * p;
            double nn0 = 0;
            for (int j = 0; j < n_embd; j++) {
                nn0 += (double) rr[j] * rr[j];
            }
            std::vector<double> cs;
            for (size_t i = 0; i < x.size() / n_embd; i++) {
                double c = 0;
                for (int j = 0; j < n_embd; j++) {
                    c += (double) x[i * n_embd + j] * rr[j];
                }
                cs.push_back(c / std::sqrt(nn0));
            }
            std::sort(cs.begin(), cs.end());
            // halfway between two leans, so no row sits on the threshold itself
            const size_t k = std::max<size_t>(1, std::min(cs.size() - 1, (size_t) (thr_q * cs.size())));
            t = 0.5 * (cs[k - 1] + cs[k]);
            std::vector<float> thr(n_place, 0.0f);
            thr[p] = (float) t;
            if (llama_set_adapter_cvec_gate_thresholds(ctx, thr.data(), n_place, whole) != 0) {
                check(tag + ": the engine takes the thresholds", false);
                return;
            }
        }
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        run();
        const std::string nm = name_of(p);
        if (!seen0.count(nm) || !g_seen.count(nm)) {
            check(tag + ": stream seen", false, nm);
            return;
        }
        const auto & x0 = seen0.at(nm);
        const auto & x1 = g_seen.at(nm);
        const float * r = dirs.data() + (size_t) n_embd * p;
        double nn = 0;
        for (int j = 0; j < n_embd; j++) {
            nn += (double) r[j] * r[j];
        }
        const double inv = 1.0 / std::sqrt(nn);
        const size_t rows = x0.size() / n_embd;
        double worst = 0, scale_ref = 1e-6;
        size_t n_pos = 0, n_untouched_bad = 0;
        const size_t per = rows / toks.size();
        std::vector<int> tok_open(toks.size(), 0);
        for (size_t i = 0; i < rows; i++) {
            const float * a = x0.data() + i * n_embd;
            const float * b = x1.data() + i * n_embd;
            double c = 0;
            for (int j = 0; j < n_embd; j++) {
                c += (double) a[j] * r[j] * inv;
            }
            const double k = !gated ? c : whole ? (c > t ? c : 0.0) : std::max(0.0, c - t);
            n_pos += c > t;
            if (per > 0 && c > t && i / per < toks.size()) {
                tok_open[i / per] = 1;
            }
            for (int j = 0; j < n_embd; j++) {
                const double want_v = a[j] - s * k * r[j] * inv;
                worst = std::max(worst, std::fabs(want_v - b[j]));
                scale_ref = std::max(scale_ref, std::fabs(want_v));
                if (gated && c <= t && a[j] != b[j]) {
                    n_untouched_bad++;
                }
            }
        }
        const double rel = worst / scale_ref;
        char buf[160];
        snprintf(buf, sizeof(buf), "worst %.3g of %.3g, %zu of %zu rows had x.r > 0", worst, scale_ref, n_pos, rows);
        const std::string tf = whole ? "[x.r > t](x.r)" : thr_q >= 0.0f ? "max(0, x.r - t)" : "max(0, x.r)";
        check(tag + ": " + nm + " = x - s*" + (gated ? tf : "(x.r)") + "*r (" + buf + ")", rel < 2e-4, buf);
        if (gated) {
            const std::string tn = thr_q >= 0.0f ? "t" : "0";
            check(tag + ": rows with x.r <= " + tn + " untouched", n_untouched_bad == 0,
                  std::to_string(n_untouched_bad) + " values moved");
            check(tag + ": some rows on each side of the gate", n_pos > 0 && n_pos < rows);
            // Lamplight 0440: the gate's own counts
            std::vector<int64_t> open(n_place, -1);
            std::vector<float>   cmax(n_place, 0.0f);
            int64_t n_tok = -1, n_open = -1;
            llama_get_adapter_cvec_gate_stats(ctx, 0, &n_tok, &n_open, open.data(), cmax.data(), n_place);
            int want_open = 0;
            for (int v : tok_open) {
                want_open += v;
            }
            check(tag + ": counted " + std::to_string(n_tok) + " tokens through the gate", n_tok == (int64_t) toks.size());
            check(tag + ": counted " + std::to_string(open[p]) + " tokens opened (rows say " + std::to_string(want_open) + ")",
                  open[p] == want_open);
            check(tag + ": tokens opened anywhere = opened here", n_open == open[p]);
            int64_t n_tok1 = -1;
            llama_get_adapter_cvec_gate_stats(ctx, 1, &n_tok1, nullptr, nullptr, nullptr, 0);
            check(tag + ": another sequence counts nothing", n_tok1 == 0);
        }
        if (p > 0) {
            const std::string prev = name_of(p - 1);
            check(tag + ": the place before (" + prev + ") unchanged", g_seen.count(prev) && g_seen.at(prev) == seen0.at(prev));
        }
    };

    expect_at(0, 0.8f, true, "word lookup");
    expect_at(2, 0.8f, true, "after layer 1");
    expect_at(1 + n_layer / 2, 1.5f, true, "middle layer");
    expect_at((size_t) n_layer, 0.5f, true, "last layer");
    expect_at(1 + n_layer / 2, 1.0f, false, "middle layer ungated");
    // Lamplight 0440 refusal-gate-threshold
    expect_at(0, 0.8f, true, "word lookup, threshold", 0.5f);
    expect_at(1 + n_layer / 2, 1.5f, true, "middle layer, threshold", 0.6f);
    expect_at((size_t) n_layer, 0.5f, true, "last layer, threshold", 0.3f);
    expect_at(0, 0.8f, true, "word lookup, threshold, whole", 0.5f, true);
    expect_at(1 + n_layer / 2, 1.0f, true, "middle layer, threshold, whole", 0.6f, true);

    {
        std::vector<float> scales(n_place, 0.0f);
        llama_set_adapter_cvec_gate(ctx, dirs.data(), scales.data(), n_place, n_embd, true);
        check("strength 0 everywhere = plain scores bit for bit", run() == base);
        std::vector<float> all(n_place, 1.0f);
        llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd, true);
        const auto on = run();
        double d = 0;
        for (int i = 0; i < n_vocab; i++) {
            d = std::max(d, (double) std::fabs(on[i] - base[i]));
        }
        check("dial on everywhere moves the scores", d > 0);
        llama_set_adapter_cvec_gate(ctx, nullptr, nullptr, 0, n_embd, true);
        check("dial off again = plain scores bit for bit", run() == base);
        check("wrong n_embd refused", llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd + 1, true) != 0);
        check("refused call leaves the dial off (plain)", run() == base);

        // Lamplight 0440: a gate held shut everywhere, and t = 0 (the 0329 gate)
        llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd, true);
        std::vector<float> zero(n_place, 0.0f);
        llama_set_adapter_cvec_gate_thresholds(ctx, zero.data(), n_place, false);
        check("thresholds 0 = the 0329 gate bit for bit", run() == on);
        std::vector<float> shut(n_place, 1e30f);
        llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        check("gate held shut everywhere = plain scores bit for bit", run() == base);
        llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, true);
        check("gate held shut everywhere, whole = plain scores bit for bit", run() == base);
        llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        run();
        int64_t n_tok = -1, n_open = -1;
        std::vector<float> cmax(n_place, 0.0f);
        llama_get_adapter_cvec_gate_stats(ctx, 0, &n_tok, &n_open, nullptr, cmax.data(), n_place);
        check("held shut: tokens counted, none opened", n_tok == (int64_t) toks.size() && n_open == 0);
        int seen_max = 0;
        for (size_t p = 0; p <= (size_t) n_layer; p++) {
            seen_max += std::isfinite(cmax[p]) ? 1 : 0;
        }
        check("held shut: a highest lean read at every place (" + std::to_string(seen_max) + ")", seen_max == n_layer + 1);
        all_logits = false; // the last layer cut to the one output row
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        const auto base_last = [&]() {
            llama_set_adapter_cvec_gate(ctx, nullptr, nullptr, 0, n_embd, true);
            return run();
        }();
        auto gstr = [](double v) { char b[32]; snprintf(b, sizeof(b), "%.3g", v); return std::string(b); };
        auto max_diff = [&](const std::vector<float> & x, const std::vector<float> & y) {
            double d = 0;
            for (size_t i = 0; i < x.size() && i < y.size(); i++) {
                d = std::max(d, (double) std::fabs(x[i] - y[i]));
            }
            return d;
        };
        {
            // a control: the same run twice with the dial off (a backend that is not the same run to run fails here too)
            const auto again = run();
            check("one output row, dial off twice = the same scores bit for bit", again == base_last,
                  "max diff " + gstr(max_diff(again, base_last)));
        }
        llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd, true);
        llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        const auto shut_last = run();
        check("held shut, one output row = plain scores bit for bit", shut_last == base_last,
              "max diff " + gstr(max_diff(shut_last, base_last)));
        if (shut_last != base_last) {
            // find the place: held shut at one place only
            for (size_t p = 0; p < n_place; p++) {
                std::vector<float> one(n_place, 0.0f);
                one[p] = 1.0f;
                llama_set_adapter_cvec_gate(ctx, dirs.data(), one.data(), n_place, n_embd, true);
                llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
                const auto r1 = run();
                printf("INFO held shut at place %zu only, one output row: %s (max diff %g)\n", p,
                       r1 == base_last ? "same" : "differs", max_diff(r1, base_last));
            }
            llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd, true);
            llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
            llama_reset_adapter_cvec_gate_stats(ctx, -1);
            run();
        }
        llama_get_adapter_cvec_gate_stats(ctx, 0, &n_tok, &n_open, nullptr, nullptr, 0);
        check("held shut, one output row: tokens counted, none opened", n_tok == (int64_t) toks.size() && n_open == 0);
        all_logits = true;
        check("thresholds for the wrong place count refused", llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place - 1, false) != 0);
        llama_set_adapter_cvec_gate(ctx, nullptr, nullptr, 0, n_embd, true);
        check("dial off after thresholds = plain scores bit for bit", run() == base);

        // Lamplight 0449 refusal-gate-latch: nothing latched = plain; a latched sequence = the 0329 gate; two
        // sequences in one batch each keep their own state
        llama_set_adapter_cvec_gate(ctx, dirs.data(), all.data(), n_place, n_embd, true);
        llama_set_adapter_cvec_gate_thresholds(ctx, shut.data(), n_place, false);
        llama_set_adapter_cvec_gate_latch(ctx, true);
        check("latch, nothing latched = plain scores bit for bit", run() == base);
        all_logits = false;
        check("latch, nothing latched, one output row = plain scores bit for bit", run() == base_last);
        all_logits = true;
        llama_set_adapter_cvec_gate_seq_latched(ctx, 0, true);
        check("latch, sequence latched = the 0329 gate bit for bit", run() == on);
        llama_set_adapter_cvec_gate_seq_latched(ctx, 0, false);
        check("latch, mark taken off = plain scores bit for bit", run() == base);

        auto run2 = [&](bool other = false) -> std::pair<std::vector<float>, std::vector<float>> {
            llama_memory_clear(llama_get_memory(ctx), true);
            const int n = (int) toks.size();
            llama_batch b = llama_batch_init(2 * n, 0, 1);
            for (int s = 0; s < 2; s++) {
                for (int i = 0; i < n; i++) {
                    const int k = s * n + i;
                    // other: the second sequence reads other tokens (a control: what a different neighbour does)
                    b.token[k] = other && s == 1 ? (toks[i] + 1) % n_vocab : toks[i];
                    b.pos[k] = i;
                    b.n_seq_id[k] = 1;
                    b.seq_id[k][0] = s;
                    b.logits[k] = i + 1 == n;
                }
            }
            b.n_tokens = 2 * n;
            if (llama_decode(ctx, b) != 0) {
                fprintf(stderr, "decode failed (two sequences)\n");
                exit(2);
            }
            llama_batch_free(b);
            const float * a = llama_get_logits_ith(ctx, n - 1);
            const float * c2 = llama_get_logits_ith(ctx, 2 * n - 1);
            return { std::vector<float>(a, a + n_vocab), std::vector<float>(c2, c2 + n_vocab) };
        };
        llama_set_adapter_cvec_gate_seq_latched(ctx, -1, false);
        const auto both_plain = run2();
        llama_set_adapter_cvec_gate_seq_latched(ctx, 1, true);
        llama_reset_adapter_cvec_gate_stats(ctx, -1);
        const auto one = run2();
        llama_set_adapter_cvec_gate_seq_latched(ctx, 0, true);
        const auto both = run2();
        llama_set_adapter_cvec_gate_seq_latched(ctx, -1, false);
        const auto ctrl = run2(true);
        llama_set_adapter_cvec_gate_seq_latched(ctx, 0, true);
        llama_set_adapter_cvec_gate_seq_latched(ctx, 1, true);
        // Lamplight 0580: on some backends a sequence's scores move in the last bits with what its neighbour in the
        // batch holds, with no dial at all (the control: the neighbour reads other tokens). There, the unlatched one
        // may move as much as that, no more; elsewhere it must be plain bit for bit.
        const double d_ctrl = max_diff(ctrl.first, both_plain.first);
        const double d_one  = max_diff(one.first, both_plain.first);
        if (d_ctrl > 0) {
            printf("INFO two sequences, one batch: with no dial, another neighbour moves the first one by %.3g here\n", d_ctrl);
        }
        check(d_ctrl > 0 ? "two sequences, one batch: the unlatched one = plain, within what another neighbour does"
                         : "two sequences, one batch: the unlatched one = plain bit for bit",
              d_ctrl > 0 ? d_one <= 4 * d_ctrl : one.first == both_plain.first,
              "max diff " + gstr(d_one) + ", another neighbour " + gstr(d_ctrl));
        check("two sequences, one batch: the latched one moves", one.second != both_plain.second);
        check("two sequences, one batch: the latched one is the same whatever its neighbour", one.second == both.second,
              "max diff " + gstr(max_diff(one.second, both.second)));
        check("two sequences, one batch, both latched: the same scores", both.first == both.second);
        llama_set_adapter_cvec_gate_latch(ctx, false);
        llama_set_adapter_cvec_gate(ctx, nullptr, nullptr, 0, n_embd, true);
        check("dial off after latch = plain scores bit for bit", run() == base);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf(fails ? "STEP FAILS %d\n" : "STEP ALL PASS\n", fails);
    return fails ? 1 : 0;
}
