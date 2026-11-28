// Lamplight 0154 replay: tree guesses (ngram-suffix with other paths) against plain suffix guesses, on recorded jobs.
// Build: g++ -O2 -std=c++17 -Icommon lamplight/tests/spec-tree-sim.cpp common/ngram-suffix.cpp -o spec-tree-sim
// Input: a stream from spec-suffix-stream.py (words as stand-in tokens), the store kept across chats. Greedy: the
// brain writes exactly the recorded text; a check keeps the longest run of the main path, or of another path that
// leaves it where the text does, plus one token. Prints tokens per check and how many tokens each check sends
// through the brain (the draft, plus each other path: all of it for a brain with a running state like Inkling,
// only the part after it leaves the draft for plain attention).
#include "ngram-suffix.h"
#include <cstdio>
#include <cstring>
#include <vector>

struct ev { int kind; std::vector<int32_t> t; };

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: spec-tree-sim <stream.bin>\n"); return 1; }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    std::vector<ev> evs;
    int hdr[2];
    while (fread(hdr, 4, 2, f) == 2) {
        ev e; e.kind = hdr[0]; e.t.resize(hdr[1]);
        if (hdr[1] && fread(e.t.data(), 4, hdr[1], f) != (size_t) hdr[1]) break;
        evs.push_back(std::move(e));
    }
    struct cfg { const char * name; int n_alt; float alt_min; };
    for (cfg c : { cfg{"suffix (no tree)", 0, 0.2f}, cfg{"tree 1 path, min 0.2", 1, 0.2f}, cfg{"tree 2 paths, min 0.2", 2, 0.2f},
                   cfg{"tree 3 paths, min 0.2", 3, 0.2f}, cfg{"tree 3 paths, min 0.1", 3, 0.1f}, cfg{"tree 3 paths, min 0.3", 3, 0.3f} }) {
        common_ngram_suffix s;
        long long gen = 0, steps = 0, sent_dup = 0, sent_share = 0, won = 0, alts = 0;
        std::vector<int32_t> hist, d;
        std::vector<std::vector<int32_t>> a;
        int chat = 0;
        for (auto & e : evs) {
            if (e.kind == 2) { hist.clear(); ++chat; continue; }
            if (e.kind == 0) { hist.insert(hist.end(), e.t.begin(), e.t.end()); s.append(chat, e.t.data(), e.t.size()); continue; }
            size_t i = 0;
            while (i < e.t.size()) {
                if (c.n_alt > 0) {
                    s.draft_tree(hist.data(), hist.size(), d, a, c.n_alt, c.alt_min);
                } else {
                    s.draft(hist.data(), hist.size(), d);
                    a.clear();
                }
                // as the server: other paths cut to the draft's length, those that leave it
                size_t best = 0; bool alt_won = false;
                while (best < d.size() && i + best < e.t.size() && d[best] == e.t[i + best]) ++best;
                sent_dup += 1 + d.size(); sent_share += 1 + d.size();
                for (auto & p : a) {
                    if (p.size() > d.size()) p.resize(d.size());
                    size_t fk = 0; while (fk < p.size() && p[fk] == d[fk]) ++fk;
                    if (fk == p.size()) continue;
                    alts++;
                    sent_dup += 1 + d.size(); sent_share += p.size() - fk;
                    size_t acc = 0;
                    while (acc < p.size() && i + acc < e.t.size() && p[acc] == e.t[i + acc]) ++acc;
                    if (acc > best) { best = acc; alt_won = true; }
                }
                won += alt_won;
                const size_t take = std::min(best + 1, e.t.size() - i);
                steps++;
                hist.insert(hist.end(), e.t.begin() + i, e.t.begin() + i + take);
                s.append(chat, e.t.data() + i, take);
                i += take;
            }
            gen += e.t.size();
        }
        printf("%-24s tokens/check %.3f  checks %lld  other paths %lld  won %lld  sent/check: whole %.2f, shared %.2f\n",
               c.name, (double) gen / steps, steps, alts, won, (double) sent_dup / steps, (double) sent_share / steps);
    }
    return 0;
}
