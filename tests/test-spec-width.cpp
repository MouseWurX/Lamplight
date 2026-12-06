// Lamplight 0224: the guess-count chooser (tools/server/spec-width.h) on simulated rounds.
// Round costs are the ones measured on an RTX 5070 Ti (Qwen3.8-27B UD-IQ3_XXS, MTP): 0 guesses 16.9 ms,
// 1: 21.6, 2: 25.5, 3: 29.9, 4: 32.6, 6: 38.5 (5 and 7+ on the line through their neighbours).
#include "../tools/server/spec-width.h"

#include <cstdio>
#include <random>

static double true_cost(int w) {
    static const double c[] = { 16.9, 21.6, 25.5, 29.9, 32.6, 35.55, 38.5 };
    return w <= 6 ? c[w] : 38.5 + 2.95 * (w - 6);
}

// words per ms of a fixed width with acceptance a at every position
static double fixed_rate(int w, double a) {
    double e = 1.0, p = 1.0;
    for (int i = 0; i < w; ++i) { p *= a; e += p; }
    return e / true_cost(w);
}

static int run(double a, int w_max, int expect_lo, int expect_hi, const char * name, double noise = 0.1) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    spec_width_costs costs;
    costs.resize(w_max);
    std::vector<double> prior(w_max, 0.7);
    spec_width_chooser ch;
    ch.reset(w_max, &prior);
    int64_t now = 0;
    double words = 0.0;
    std::vector<int> hist(w_max + 1, 0);
    const int rounds = 2000;
    for (int r = 0; r < rounds; ++r) {
        const int w = ch.step(costs, w_max, now);
        hist[w]++;
        int kept = 0;
        while (kept < w && u(rng) < a) kept++;
        if (w > 0) ch.acc.add(w, kept);
        words += 1 + kept;
        now += (int64_t) (true_cost(w) * 1000.0 * (1.0 - noise/2 + noise * u(rng)));
    }
    int best_w = 0;
    for (int w = 1; w <= w_max; ++w) if (fixed_rate(w, a) > fixed_rate(best_w, a)) best_w = w;
    const double rate = words / (now / 1000.0), best = fixed_rate(best_w, a);
    int mode = 0;
    for (int w = 1; w <= w_max; ++w) if (hist[w] > hist[mode]) mode = w;
    const bool ok = mode >= expect_lo && mode <= expect_hi && rate >= 0.95 * best;
    printf("%-5s a=%.2f: chose %d most (%d of %d rounds), %.4f words/ms vs best fixed width %d %.4f (%.1f%%) %s\n",
           name, a, mode, hist[mode], rounds, rate, best_w, best, 100.0 * rate / best, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += run(0.95, 15, 7, 15, "code");   // long guesses pay (the best is flat past 8)
    fails += run(0.90, 15, 5, 9, "code2");
    fails += run(0.60, 15, 1, 3, "chat");    // short guesses
    fails += run(0.20, 15, 0, 1, "cold");    // guessing barely pays
    fails += run(0.90, 15, 4, 9, "noisy", 0.5); // round times off by up to 25% (another program on the card)
    printf(fails ? "FAILED %d\n" : "all passed\n", fails);
    return fails;
}
