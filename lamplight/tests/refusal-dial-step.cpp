// Lamplight 0329 refusal-dial: checks the gated projection inside the engine against the formula, place by place.
//   refusal-dial-step <model.gguf> <layer output name: l_out | l_last> [extra: -ngl N]
// One prompt is read with the dial off (every place's stream kept), then with the dial at one place only; the stream at
// that place must be x - s * max(0, x.r) * r (or x - s * (x.r) * r ungated) of the stream read with the dial off, rows
// where x.r <= 0 untouched (gated), the place before unchanged; off and strength 0 give the plain scores bit for bit.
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
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t n_place = (size_t) n_layer + 2;
    printf("n_layer %d, n_embd %d\n", n_layer, n_embd);

    std::vector<llama_token> toks;
    for (int i = 0; i < 12; i++) {
        toks.push_back(5 + (i * 7) % std::max(8, n_vocab - 10));
    }

    auto run = [&]() -> std::vector<float> {
        g_seen.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); i++) {
            b.token[i] = toks[i];
            b.pos[i] = (llama_pos) i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = true; // every row kept to the end (no crop before the last layer)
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

    auto expect_at = [&](size_t p, float s, bool gated, const std::string & tag) {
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
        for (size_t i = 0; i < rows; i++) {
            const float * a = x0.data() + i * n_embd;
            const float * b = x1.data() + i * n_embd;
            double c = 0;
            for (int j = 0; j < n_embd; j++) {
                c += (double) a[j] * r[j] * inv;
            }
            const double k = gated ? std::max(0.0, c) : c;
            n_pos += c > 0;
            for (int j = 0; j < n_embd; j++) {
                const double want_v = a[j] - s * k * r[j] * inv;
                worst = std::max(worst, std::fabs(want_v - b[j]));
                scale_ref = std::max(scale_ref, std::fabs(want_v));
                if (gated && c <= 0 && a[j] != b[j]) {
                    n_untouched_bad++;
                }
            }
        }
        const double rel = worst / scale_ref;
        char buf[160];
        snprintf(buf, sizeof(buf), "worst %.3g of %.3g, %zu of %zu rows had x.r > 0", worst, scale_ref, n_pos, rows);
        check(tag + ": " + nm + " = x - s*" + (gated ? "max(0, x.r)" : "(x.r)") + "*r (" + buf + ")", rel < 2e-4, buf);
        if (gated) {
            check(tag + ": rows with x.r <= 0 untouched", n_untouched_bad == 0, std::to_string(n_untouched_bad) + " values moved");
            check(tag + ": some rows on each side of the gate", n_pos > 0 && n_pos < rows);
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
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf(fails ? "STEP FAILS %d\n" : "STEP ALL PASS\n", fails);
    return fails ? 1 : 0;
}
