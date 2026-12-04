// Lamplight 0224 spec-width: how many words a round guesses, chosen each round (LLAMA_SPEC_WIDTH=auto).
//
// Idea and rule from FLYX (github.com/enwove/flyx, Apache-2.0, core/speculation/controller.h, SpecController):
// pick the round with the most expected words per millisecond. A round of w guesses gives
// E(w) = 1 + sum_{k=1..w} prod_{i<k} a_i words, a_i being the chance guess i is kept when the ones before it were
// (a moving average by position), and costs c(w) ms (measured on this machine, rounds of that width timed from
// one round's start to the next, so the guessing, the check and any replay all count). Widths not measured yet
// come from a line through the measured ones (see spec_width_costs::at). Every kTurn rounds the width next to the best
// one is tried, so its cost and the guesses past the usual width stay known. The code is ours.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct spec_width_costs {
    // ms a round by width (0 = no guesses), moving average; shared by the slots (the card's cost, not the text's)
    std::vector<double> ms;
    std::vector<int>    n;

    void resize(int w_max) {
        ms.resize(w_max + 1, -1.0);
        n.resize(w_max + 1, 0);
    }

    void add(int w, double t) {
        if (w < 0 || w >= (int) ms.size() || t <= 0.0) {
            return;
        }
        ms[w] = ms[w] < 0.0 ? t : 0.8*ms[w] + 0.2*t;
        n[w]++;
    }

    // the cost of width w: a least-squares line through every measured width (each weighted by its rounds, the
    // slope at least 2% of the mean cost a guess, as a guess never costs nothing), blended with width w's own average
    // by n/(n+30), and never below a narrower width's. Per-width averages alone let early noise lock the choice (a
    // first try of this rule on the test PC settled on 2 guesses after 3 noisy rounds of 3). -1 when nothing is measured.
    double line_at(int w) const {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = 0; i < (int) ms.size(); ++i) {
            if (ms[i] <= 0.0) continue;
            const double k = std::min(n[i], 50);
            sw += k; sx += k*i; sy += k*ms[i]; sxx += k*i*i; sxy += k*i*ms[i];
        }
        if (sw <= 0.0) {
            return -1.0;
        }
        const double mx = sx/sw, my = sy/sw, vx = sxx/sw - mx*mx;
        double slope = vx > 1e-9 ? (sxy/sw - mx*my) / vx : 0.0;
        slope = std::max(slope, 0.02*my);
        return std::max(1e-3, my + slope*(w - mx));
    }

    double at(int w) const {
        double prev = -1.0;
        for (int i = 0; i <= w && i < (int) ms.size(); ++i) {
            const double l = line_at(i);
            if (l < 0.0) {
                return -1.0;
            }
            double c = l;
            if (ms[i] > 0.0) {
                const double b = n[i] / (n[i] + 30.0);
                c = b*ms[i] + (1.0 - b)*l;
            }
            prev = std::max(prev, c);
        }
        if (w >= (int) ms.size()) {
            prev = std::max(prev, line_at(w));
        }
        return prev;
    }
};

struct spec_width_accept {
    static constexpr double kPrior = 2.0;  // the prior counts as this many rounds
    static constexpr double kKeep  = 0.95; // counts kept a round (about the last 20 rounds)

    std::vector<double> hits, seen, prior;

    void resize(int w_max, double p0 = 0.7) {
        hits.assign(w_max, 0.0);
        seen.assign(w_max, 0.0);
        prior.resize(w_max, p0);
    }

    double at(int i) const {
        return (kPrior*prior[i] + hits[i]) / (kPrior + seen[i]);
    }

    // a round guessed n_draft words and n_kept of them were kept: guesses up to the first miss were seen
    void add(int n_draft, int n_kept) {
        for (size_t i = 0; i < hits.size(); ++i) {
            hits[i] *= kKeep;
            seen[i] *= kKeep;
        }
        for (int i = 0; i < n_draft && i < (int) hits.size(); ++i) {
            if (i > n_kept) {
                break;
            }
            seen[i] += 1.0;
            if (i < n_kept) {
                hits[i] += 1.0;
            }
        }
    }
};

struct spec_width_chooser {
    static constexpr int kTurn = 16; // every kTurn rounds a width next to the best is tried

    int     w_max   = 0;
    int     rounds  = 0;
    int     w_last  = -1;   // the width of the round being timed (-1: none)
    int64_t t_last  = -1;   // when it started (us)
    bool    up_next = true; // which neighbour the next trial takes
    spec_width_accept acc;

    void reset(int w_max_, const std::vector<double> * prior = nullptr) {
        w_max  = w_max_;
        rounds = 0;
        w_last = -1;
        t_last = -1;
        acc.resize(w_max);
        if (prior) {
            for (int i = 0; i < w_max && i < (int) prior->size(); ++i) {
                acc.prior[i] = (*prior)[i];
            }
        }
    }

    double expected(int w) const {
        double e = 1.0, p = 1.0;
        for (int i = 0; i < w; ++i) {
            p *= acc.at(i);
            e += p;
        }
        return e;
    }

    // the best width up to cap by expected words per ms (cap 0: no guesses)
    int best(const spec_width_costs & c, int cap) const {
        cap = std::min(cap, w_max);
        int    w_best = std::min(cap, 3);
        double r_best = -1.0;
        for (int w = 0; w <= cap; ++w) {
            const double ms = c.at(w);
            if (ms <= 0.0) {
                continue;
            }
            const double r = expected(w) / ms;
            if (r > r_best) {
                r_best = r;
                w_best = w;
            }
        }
        return w_best;
    }

    // called once a round before guessing (not for a replay): times the last round, returns this round's width
    int step(spec_width_costs & c, int cap, int64_t now_us) {
        if (w_last >= 0 && t_last >= 0) {
            c.add(w_last, (now_us - t_last) / 1000.0);
        }
        t_last = now_us;
        rounds++;
        cap = std::min(cap, w_max);
        int w;
        if (c.at(0) <= 0.0 && rounds == 2) {
            w = 0; // one round without guesses, to know what writing alone costs
        } else if (c.n.size() > 1 && rounds <= 1) {
            w = std::min(cap, 3);
        } else {
            w = best(c, cap);
            if (rounds % kTurn == 0) {
                const int n = up_next ? w + 1 : w - 1;
                up_next = !up_next;
                if (n >= 0 && n <= cap) {
                    w = n;
                }
            }
        }
        w_last = w;
        return w;
    }

    // what the round actually guessed (a drafter can stop early), so its time counts for that width
    void drafted(int n) {
        w_last = n;
    }
};
