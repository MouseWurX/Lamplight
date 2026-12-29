// Lamplight 0632 test: guppi_guess, how many words to guess a round, driven with made-up times and texts. No model needed.
//   g++ -std=c++17 -O1 -I llama.cpp/tools/server -I llama.cpp/common -I llama.cpp/include -I llama.cpp/ggml/include \
//       -I llama.cpp/vendor lamplight/tests/guess-limit.cpp -o /tmp/guess-limit -L llama.cpp/build/bin -lllama-server-impl \
//       -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,llama.cpp/build/bin && /tmp/guess-limit
#include "server-guppi.h"

#include <cstdio>
#include <random>

static int fails = 0;
static void check(const char * name, bool ok, double why = 0) {
    printf("%s %s (%.3f)\n", ok ? "PASS" : "FAIL", name, why);
    fails += !ok;
}

struct bench {
    double plain, first, more; // ms: a word alone, what the first guess adds, each further one
    double cost(int n) const { return n == 0 ? plain : plain + first + more*(n - 1); }
};

// writes n_words words where each guess is right with chance q; answers words per ms, and the mean length of a round
static double write(guppi_guess & g, const bench & b, double q, int n_words, int64_t & now, double * len = nullptr, int fixed = -1, int chats = 1) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0, 1);
    guppi_guess::seat s;
    double ms = 0, sum = 0;
    int words = 0, rounds = 0;
    while (words < n_words) {
        g.round_start(now, chats == 1);
        const int n = fixed >= 0 ? fixed : std::min(g.top, g.limit(s, chats));
        g.drafted(n);
        int kept = 0;
        while (kept < n && u(rng) < q) { kept++; }
        g.kept(s, n, kept);
        const double t = b.cost(n);
        now += (int64_t) (t*1000);
        ms += t; sum += n; words += kept + 1; rounds++;
    }
    if (len) { *len = sum/rounds; }
    return words/ms;
}

int main() {
    const struct { const char * name; bench b; int top; double q; double lo, hi; } rows[] = {
        { "dense brain on a card, code",             { 17, 4, 2 },   7, 0.92, 4.5, 7.0 },
        { "dense brain on a card, a summary",        { 17, 4, 2 },   7, 0.60, 1.0, 4.0 },
        { "each guess costs a word: none pays",      { 17, 17, 17 }, 3, 0.60, 0.0, 0.7 },
        { "each guess costs a word, code: few pay",  { 17, 9, 14 },  3, 0.95, 0.8, 3.0 },
    };
    for (const auto & r : rows) {
        guppi_guess g;
        g.init(r.top);
        int64_t now = 1000000;
        write(g, r.b, r.q, 400, now);
        check("  settled within 400 words", g.settled && g.timed);
        double len = 0;
        const double got = write(g, r.b, r.q, 6000, now, &len);
        double best = 0;
        for (int n = 0; n <= r.top; ++n) {
            guppi_guess f; int64_t t = 0;
            best = std::max(best, write(f, r.b, r.q, 6000, t, nullptr, n));
        }
        check(r.name, len >= r.lo && len <= r.hi, len);
        check("  at least 93% of the best fixed length's speed", got >= 0.93*best, got/best);
        double len2 = 0;
        write(g, r.b, r.q, 6000, now, &len2);
        check("  the same reply again: the same rounds", len2 == len, len2);
    }
    {   // a hiccup in a few rounds doesn't move the costs
        guppi_guess a, b;
        a.init(7); b.init(7);
        int64_t ta = 0, tb = 0;
        write(a, { 17, 4, 2 }, 0.8, 400, ta);
        guppi_guess::seat s;
        for (int i = 0; !b.settled && i < 400; ++i) {
            b.round_start(tb, true);
            const int n = b.limit(s, 1);
            b.drafted(n);
            tb += (int64_t) (1000*(bench{ 17, 4, 2 }.cost(n) + (i % 10 == 7 ? 60 : 0)));
        }
        check("hiccups are left out", b.settled && a.cost[7] == b.cost[7] && a.cost[3] == b.cost[3], b.cost[7]);
    }
    {   // several chats: never timed, the given costs come in the end or 3 guesses stay
        guppi_guess g;
        g.init(7);
        int64_t now = 0;
        double len = 0;
        write(g, { 17, 4, 2 }, 0.8, 500, now, &len, -1, 4);
        check("chats writing together are not timed and take 3", !g.settled && len == 3, len);
    }
    {
        guppi_guess g;
        g.init(0);
        guppi_guess::seat s;
        check("off: no limit", !g.on && g.limit(s, 1) == guppi_guess::MOST);
    }
    printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
