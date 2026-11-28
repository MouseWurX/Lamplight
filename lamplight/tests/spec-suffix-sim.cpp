// Lamplight 0153 replay: how many target steps ngram-suffix and ngram-mod need on recorded agent jobs (greedy).
// Build: g++ -O2 -std=c++17 -Icommon lamplight/tests/spec-suffix-sim.cpp common/ngram-suffix.cpp common/ngram-mod.cpp
// Input: a stream from spec-suffix-stream.py. Add --per-chat to empty the store at every chat.
// Replays a token stream (mkstream.py) and counts how many target steps each drafter needs, assuming the brain
// writes exactly the recorded text (greedy): a step accepts the longest matching prefix of the draft plus one token.
#include "ngram-suffix.h"
#include "ngram-mod.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct ev { int kind; std::vector<int32_t> t; };

struct stats { long long gen = 0, steps = 0, drafted = 0, accepted = 0, calls = 0; };

static void report(const char * name, const stats & s) {
    printf("%-28s tokens/step %.3f  drafted %lld  accepted %lld (%.1f%%)  steps %lld\n", name,
           (double) s.gen / s.steps, s.drafted, s.accepted, s.drafted ? 100.0*s.accepted/s.drafted : 0.0, s.steps);
}

int main(int argc, char ** argv) {
    FILE * f = fopen(argv[1], "rb");
    std::vector<ev> evs;
    int hdr[2];
    while (fread(hdr, 4, 2, f) == 2) {
        ev e; e.kind = hdr[0]; e.t.resize(hdr[1]);
        if (hdr[1] && fread(e.t.data(), 4, hdr[1], f) != (size_t) hdr[1]) break;
        evs.push_back(std::move(e));
    }
    const bool cross = !(argc > 2 && strcmp(argv[2], "--per-chat") == 0);

    // configs
    struct sufcfg { const char * name; common_ngram_suffix_params p; };
    std::vector<sufcfg> scfg;
    { common_ngram_suffix_params p; scfg.push_back({"suffix default", p}); }
    { common_ngram_suffix_params p; p.min_match = 4; scfg.push_back({"suffix min4", p}); }
    { common_ngram_suffix_params p; p.min_match = 6; scfg.push_back({"suffix min6", p}); }
    { common_ngram_suffix_params p; p.factor = 2.0f; scfg.push_back({"suffix factor2", p}); }
    { common_ngram_suffix_params p; p.factor = 0.5f; scfg.push_back({"suffix factor0.5", p}); }
    { common_ngram_suffix_params p; p.min_prob = 0.7f; scfg.push_back({"suffix prob0.7", p}); }
    { common_ngram_suffix_params p; p.min_prob = 0.3f; scfg.push_back({"suffix prob0.3", p}); }
    { common_ngram_suffix_params p; p.n_max = 16; scfg.push_back({"suffix nmax16", p}); }

    for (auto & c : scfg) {
        common_ngram_suffix s(c.p);
        stats st;
        std::vector<int32_t> hist, d;
        int chat = 0;
        for (auto & e : evs) {
            if (e.kind == 2) { hist.clear(); ++chat; if (!cross) s.reset(); continue; }
            if (e.kind == 0) { hist.insert(hist.end(), e.t.begin(), e.t.end()); s.append(chat, e.t.data(), e.t.size()); continue; }
            size_t i = 0;
            while (i < e.t.size()) {
                // the step's input: history so far (its last token is the one just sampled)
                s.draft(hist.data(), hist.size(), d);
                size_t acc = 0;
                while (acc < d.size() && i + acc < e.t.size() && d[acc] == e.t[i + acc]) ++acc;
                size_t take = std::min(acc + 1, e.t.size() - i);
                st.drafted += d.size(); st.accepted += acc; st.steps++;
                hist.insert(hist.end(), e.t.begin() + i, e.t.begin() + i + take);
                s.append(chat, e.t.data() + i, take);
                i += take;
            }
            st.gen += e.t.size();
        }
        report(c.name, st);
    }

    // ngram-mod as upstream drafts (llama.cpp's --spec-default) and a looser one
    struct modcfg { const char * name; int n_match, n_min, n_max; };
    for (modcfg mc : { modcfg{"ngram-mod default 24/48/64", 24, 48, 64}, modcfg{"ngram-mod 12/4/32", 12, 4, 32}, modcfg{"ngram-mod 8/2/16", 8, 2, 16} }) {
        common_ngram_mod mod(mc.n_match, 4*1024*1024);
        const size_t n = mod.get_n();
        stats st;
        std::vector<int32_t> hist;
        size_t added = 0;
        auto add_upto = [&](size_t end) { for (; added + n <= end; ++added) mod.add(hist.data() + added); };
        for (auto & e : evs) {
            if (e.kind == 2) { hist.clear(); added = 0; if (!cross) mod.reset(); continue; }
            if (e.kind == 0) { hist.insert(hist.end(), e.t.begin(), e.t.end()); add_upto(hist.size()); continue; }
            size_t i = 0;
            std::vector<int32_t> r;
            while (i < e.t.size()) {
                r.clear();
                if (hist.size() >= n) {
                    r.assign(hist.end() - n, hist.end());
                    for (int k = 0; k < mc.n_max; ++k) {
                        int32_t t = mod.get(r.data() + k);
                        if (t == common_ngram_mod::EMPTY) { if (k < mc.n_min) r.resize(n); break; }
                        r.push_back(t);
                    }
                    r.erase(r.begin(), r.begin() + n);
                }
                size_t acc = 0;
                while (acc < r.size() && i + acc < e.t.size() && r[acc] == e.t[i + acc]) ++acc;
                size_t take = std::min(acc + 1, e.t.size() - i);
                st.drafted += r.size(); st.accepted += acc; st.steps++;
                hist.insert(hist.end(), e.t.begin() + i, e.t.begin() + i + take);
                add_upto(hist.size() - 1);
                i += take;
            }
            st.gen += e.t.size();
        }
        report(mc.name, st);
    }
    return 0;
}
