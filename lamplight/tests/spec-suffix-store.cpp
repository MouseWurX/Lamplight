// Lamplight 0556: the repeat guesser's store (common/ngram-suffix.*), without a brain.
//   g++ -std=c++17 -O2 -Wall -Wextra -Illama.cpp/common lamplight/tests/spec-suffix-store.cpp llama.cpp/common/ngram-suffix.cpp -o /tmp/sss && /tmp/sss
#include "ngram-suffix.h"

#include <chrono>
#include <cstdio>
#include <random>

using store_t = common_ngram_suffix;
using toks_t  = std::vector<int32_t>;

static int fails = 0;
static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

static toks_t rnd(std::mt19937 & g, int n, int vocab = 50000) {
    toks_t t(n);
    for (auto & x : t) x = (int32_t) (g() % vocab);
    return t;
}

// the guesses that equal text[at...], up to the first wrong one
static int right(const std::vector<store_t::guess> & out, const toks_t & text, size_t at) {
    int n = 0;
    while (n < (int) out.size() && at + n < text.size() && out[n].tok == text[at + n]) ++n;
    return n;
}

int main() {
    std::mt19937 g(5);
    std::vector<store_t::guess> out;

    {
        store_t s(1 << 16);
        const toks_t a = rnd(g, 500);
        store_t::cursor c1, c2;
        s.read(c1, a.data(), a.size());
        s.draft(c1, 15, out);
        check(out.empty(), "text that never came before gets no guess");
        const toks_t lead = rnd(g, 40);
        s.read(c2, lead.data(), lead.size());
        s.write(c2, a.data() + 100, 5);
        s.draft(c2, 15, out);
        check(right(out, a, 105) == 15 && out[0].len == 5 && out[14].len == 19, "another chat's text is guessed from 5 tokens on, 15 ahead");
        s.write(c2, a.data() + 105, 2);
        s.draft(c2, 3, out);
        check(out.size() == 3 && right(out, a, 107) == 3 && out[0].len == 7, "no more guesses than asked for");
    }
    {
        // four chats write by turns, one to four tokens each: each one's own repeats are still found whole
        store_t s(1 << 16);
        std::vector<toks_t> text(4);
        std::vector<store_t::cursor> c(4);
        for (auto & t : text) {
            t = rnd(g, 300);
            t.insert(t.end(), t.begin(), t.begin() + 200);
        }
        size_t at[4] = { 0, 0, 0, 0 };
        int hit = 0, seen = 0;
        for (bool more = true; more;) {
            more = false;
            for (int k = 0; k < 4; ++k) {
                const size_t n = std::min<size_t>(1 + g() % 4, text[k].size() - at[k]);
                if (n == 0) continue;
                more = true;
                s.write(c[k], text[k].data() + at[k], n);
                at[k] += n;
                if (at[k] >= 310 && at[k] + 15 <= text[k].size()) {
                    s.draft(c[k], 15, out);
                    hit += right(out, text[k], at[k]);
                    seen += 15;
                }
            }
        }
        check(seen > 0 && hit == seen, "chats that write by turns: every repeat is guessed whole");
    }
    {
        // a chat's next turn: the thinking is cut out of the history, the rest is sent again
        store_t s(1 << 16);
        store_t::cursor c, d;
        const toks_t sys = rnd(g, 2000), think = rnd(g, 300), answer = rnd(g, 400), user = rnd(g, 50);
        toks_t t1 = sys;
        s.read(c, t1.data(), t1.size());
        s.write(c, think.data(), think.size());
        s.write(c, answer.data(), answer.size());
        const size_t before = s.n_added();
        toks_t t2 = sys;
        t2.insert(t2.end(), answer.begin(), answer.end());
        t2.insert(t2.end(), user.begin(), user.end());
        s.read(c, t2.data(), t2.size());
        check(s.n_added() - before < 16 + 50 + 1 + 16, "text sent again is not stored again");
        check(c.toks == t2, "the chat's own text is kept as it is");
        const size_t b2 = s.n_added();
        s.read(d, t2.data(), t2.size());
        check(s.n_added() - b2 <= 16, "nor when another chat sends it");
        s.write(d, think.data() + 20, 6);
        s.draft(d, 15, out);
        check(right(out, think, 26) == 15, "what was cut from a chat can still be guessed");
    }
    {
        // a loop with a short period runs past the chat's own end
        store_t s(1 << 12);
        store_t::cursor c;
        toks_t loop;
        for (int i = 0; i < 24; ++i) loop.push_back(100 + i % 4);
        s.write(c, loop.data(), loop.size());
        s.draft(c, 15, out);
        bool ok = out.size() == 15;
        for (size_t i = 0; i < out.size(); ++i) ok = ok && out[i].tok == 100 + (int) (i % 4);
        check(ok, "a loop of 4 tokens is guessed 15 ahead");
    }
    {
        // votes: x y z is followed by 1 three times and by 2 once
        store_t s(1 << 12);
        store_t::cursor c;
        for (const int last : { 1, 1, 2, 1 }) {
            const toks_t lead = rnd(g, 10);
            s.write(c, lead.data(), lead.size());
            const toks_t t = { 7, 8, 9, last };
            s.write(c, t.data(), t.size());
        }
        const toks_t t = { 99999, 7, 8, 9 };
        s.write(c, t.data(), t.size());
        s.draft(c, 1, out);
        check(out.size() == 1 && out[0].tok == 1 && out[0].share > 0.7f && out[0].share < 0.8f, "the matches vote");
    }
    {
        // a ring far too small: old text goes, nothing breaks, the newest is still found
        store_t s(1024);
        std::vector<store_t::cursor> c(3);
        bool ok = true;
        for (int r = 0; r < 3000; ++r) {
            auto & x = c[g() % 3];
            const toks_t t = rnd(g, 1 + g() % 40, 12);
            if (g() % 20 == 0) {
                toks_t cut(x.toks.begin(), x.toks.begin() + x.toks.size()/2);
                cut.insert(cut.end(), t.begin(), t.end());
                s.read(x, cut.data(), cut.size());
                ok = ok && x.toks == cut;
            } else {
                s.write(x, t.data(), t.size());
            }
            s.draft(x, 15, out);
            ok = ok && out.size() <= 15 && x.toks.size() == x.nodes.size();
        }
        check(ok && s.size() == 1024, "a full ring of 1024 under 3 chats that get cut and rewritten");
        store_t::cursor n;
        const toks_t a = rnd(g, 200), lead = rnd(g, 20);
        s.write(n, a.data(), a.size());
        store_t::cursor m;
        s.write(m, lead.data(), lead.size());
        s.write(m, a.data() + 50, 9);
        s.draft(m, 15, out);
        check(right(out, a, 59) == 15, "and it still finds what came last");
    }
    {
        store_t s;
        store_t::cursor c, d;
        toks_t a = rnd(g, 65536, 3000);
        auto t0 = std::chrono::steady_clock::now();
        s.read(c, a.data(), a.size());
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) {
            s.write(c, a.data() + 1000 + i, 1);
            s.draft(c, 15, out);
        }
        auto t2 = std::chrono::steady_clock::now();
        auto us = [](auto x, auto y) { return std::chrono::duration<double, std::micro>(y - x).count(); };
        printf("INFO %zu MB, 64K tokens read in %.1f ms, a round's guess in %.2f us\n", s.bytes()/1000000, us(t0, t1)/1000, us(t1, t2)/2000);
        check(us(t1, t2)/2000 < 200, "a guess costs next to nothing");
    }
    printf(fails ? "%d FAILED\n" : "ALL PASS\n", fails);
    return fails != 0;
}
