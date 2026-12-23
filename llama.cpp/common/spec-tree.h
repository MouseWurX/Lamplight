// Lamplight 0261 dflash2-trees: a drafter's guesses as a tree (its chain first, then branches best first).
//
// Ported from FLYX (github.com/enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors; ops/draft/ref.h
// best_first_tree, docs/design/tree-verification.md). FLYX's rule, kept as is:
//
//   * a drafter scores k candidates at each of `depths` places after the round's anchor; a child c of node u
//     (depth(u) < depths) has log-odds score(u, depth(u), c) - log sum_c' exp(score(u, depth(u), c')), and
//     value(child) = value(u) + that (the anchor's value is 0);
//   * the trunk: guesses 0 .. min(width, depths) - 1 are the chain a plain walk drafts, each the best child of the
//     guess before it (ties: the lower candidate);
//   * every later guess is the best-valued child not yet taken of a node already in the tree (ties: the child of the
//     node that entered first, then the lower candidate);
//   * when no child is left (k = 1 and width > depths), the guess is the anchor's first candidate again (a
//     duplicate, which the round rejects with its sibling).
//
// The trunk comes first because a drafter's softmax can rate its chain's later guesses far below how often they are
// kept (FLYX's note: DFlash2 on the 27B, a best-first tree of 15 kept fewer guesses than the chain of 7).
//
// One change from FLYX: our DFlash2 lattice scores a candidate by the index of the candidate before it (its place
// in the earlier depth's top k; 0 for the anchor), not by its token, so `score` takes that index.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// The shape of a guess round: `n` guesses, guess i continues guess parents[i] (-1: the round's anchor). A chain is
// parents[i] = i - 1. Rows of the check: the anchor, then the guesses, so guess i's row is i + 1 and its parent row
// parents[i] + 1 (lane 1's round chooser reads `width` and `depth`).
struct spec_round_shape {
    std::vector<int32_t> parents;

    int width() const { return (int) parents.size(); }

    // the longest root-to-leaf run of guesses
    int depth() const {
        std::vector<int> d(parents.size(), 0);
        int best = 0;
        for (size_t i = 0; i < parents.size(); ++i) {
            d[i] = parents[i] < 0 ? 1 : d[parents[i]] + 1;
            best = std::max(best, d[i]);
        }
        return best;
    }

    bool is_chain() const {
        for (size_t i = 0; i < parents.size(); ++i) {
            if (parents[i] != (int32_t) i - 1) {
                return false;
            }
        }
        return true;
    }
};

// width guesses from `depths` places of k candidates each; cand(d, c) is candidate c's token at depth d (0: the one
// right after the anchor), score(p, d, c) its score when the guess before it is candidate p of depth d - 1 (p = 0
// after the anchor). Writes drafts[0..width) and parents[0..width).
template <class Cand, class Score>
void spec_best_first_tree(int width, int depths, int k, Cand cand, Score score, int32_t * drafts, int32_t * parents) {
    const double none = -std::numeric_limits<double>::infinity();
    // node n (0: the anchor, i + 1: guess i) has its children at pool[n*k + c]
    std::vector<double>  pool((size_t) (width + 1) * k, none);
    std::vector<int32_t> cidx((size_t) width + 1, 0), depth((size_t) width + 1, 0);
    std::vector<double>  value((size_t) width + 1, 0.0);
    std::vector<double>  s((size_t) k);
    const int trunk = std::min(width, depths);
    for (int n = 0; n < width; ++n) {
        if (depth[n] < depths) {
            const int d = depth[n];
            double m = none;
            for (int c = 0; c < k; ++c) {
                s[c] = score(cidx[n], d, c);
                m = std::max(m, s[c]);
            }
            double z = 0.0;
            for (int c = 0; c < k; ++c) {
                z += std::exp(s[c] - m);
            }
            const double lz = std::log(z);
            for (int c = 0; c < k; ++c) {
                pool[(size_t) n*k + c] = value[n] + s[c] - m - lz;
            }
        }
        // the trunk: node n's children only (node n is the trunk's last); then every node's
        const int from = n < trunk ? n*k : 0;
        int best = -1;
        for (int i = from; i < (n + 1)*k; ++i) {
            if (pool[i] != none && (best < 0 || pool[i] > pool[best])) {
                best = i;
            }
        }
        const int r = n + 1;
        if (best < 0) {
            parents[n] = -1;
            cidx[r]    = 0;
            value[r]   = none;
            depth[r]   = 1;
        } else {
            const int u = best / k;
            parents[n] = u - 1;
            cidx[r]    = best % k;
            value[r]   = pool[best];
            depth[r]   = depth[u] + 1;
            pool[best] = none;
        }
        drafts[n] = cand(depth[r] - 1, cidx[r]);
    }
}

// Lamplight 0413 mtp-trees: trees grown a step at a time by a drafter that has to run a guess
// before it can say what follows it (an MTP head), likeliest branches first.
//
// Ported from FLYX PR 557 (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors; ops/draft/ref.h tree_edge,
// core/speculation/tree_calibration.*, core/speculation/confidence.* PlattScaler). FLYX's rule, kept as is:
//
//   * an edge (a guess after its parent) is worth log sigmoid(a_d*logit(q) + b_d): the chance that the check keeps the
//     guess once it has kept its parent. q is the guess's share of its parent's candidates, d the parent's depth;
//   * a guess is worth the sum of its path's edges, and the tree is the `width` best-valued guesses, no forced chain;
//   * (a_d, b_d) start at the identity (log q) and are fitted online, depth by depth, from every guess the check put
//     to the test: the children of the anchor and of every kept guess, kept (1) or not (0).
//
// Ours: the calibration is a reply's own and starts anew with it, so that the same request drafts the same trees.
struct spec_tree_calibration {
    static constexpr int   n_depths    = 32;
    static constexpr float logit_clamp = 12.0f;

    struct platt {
        float slope = 1.0f, bias = 0.0f;
        float h00 = 2.0f, h01 = 0.0f, h11 = 2.0f;

        void observe(float x, float y) {
            const float z    = std::clamp(bias + slope*x, -20.0f, 20.0f);
            const float pk   = 1.0f/(1.0f + std::exp(-z));
            const float err  = y - pk;
            const float var  = std::max(pk*(1.0f - pk), 0.05f);
            const float keep = 0.985f; // how fast old rounds fade
            const float reg  = 2.0f;
            const float pull = 0.01f;  // toward the identity
            h00 = keep*h00 + var;
            h01 = keep*h01 + var*x;
            h11 = keep*h11 + var*x*x;
            const float a00 = h00 + reg, a01 = h01, a11 = h11 + reg;
            const float g0  = err - pull*bias;
            const float g1  = err*x - pull*(slope - 1.0f);
            const float det = a00*a11 - a01*a01;
            if (!(det > 1e-6f)) {
                return;
            }
            float db = (a11*g0 - a01*g1)/det;
            const float next = slope + (a00*g1 - a01*g0)/det;
            const float lim  = std::clamp(next, slope_min, slope_max);
            if (lim != next) {
                db = (g0 - a01*(lim - slope))/a00;
            }
            slope = lim;
            bias  = std::clamp(bias + db, -4.0f, 4.0f);
        }
    };

    static constexpr float slope_min = 0.05f;
    static constexpr float slope_max = 4.0f;

    std::array<platt, n_depths> depth;
    int64_t n_samples = 0;

    static float logit(float q) {
        if (!(q > 0.0f)) return -logit_clamp;
        if (!(q < 1.0f)) return  logit_clamp;
        return std::clamp(std::log(q) - std::log1p(-q), -logit_clamp, logit_clamp);
    }

    // log of the chance that a guess of share q is kept once its parent, at depth d (0: the anchor), is
    double edge(int d, float q) const {
        const auto & f = depth[std::min(d, n_depths - 1)];
        return -std::log1p(std::exp(-((double) f.slope*logit(q) + f.bias)));
    }

    // a checked round: guess i continues guess parents[i] (-1: the anchor) with share q[i]; path: the kept guesses,
    // from the anchor down; end_tested: the children of the last kept guess were put to the test too (false when the
    // reply ended there)
    void observe(const std::vector<int32_t> & parents, const std::vector<float> & q, const int32_t * path, int32_t n_path, bool end_tested) {
        const int32_t n = (int32_t) std::min(parents.size(), q.size());
        std::vector<int32_t> d(n, 0);
        std::vector<uint8_t> kept(n, 0);
        for (int32_t i = 0; i < n_path; ++i) {
            if (path[i] >= 0 && path[i] < n) {
                kept[path[i]] = 1;
            }
        }
        const int32_t last = n_path > 0 ? path[n_path - 1] : -1;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t p = parents[i];
            d[i] = p < 0 ? 0 : d[p] + 1;
            if ((p >= 0 && !kept[p]) || (p == last && !end_tested) || !(q[i] > 0.0f)) {
                continue;
            }
            depth[std::min(d[i], n_depths - 1)].observe(logit(q[i]), kept[i] ? 1.0f : 0.0f);
            ++n_samples;
        }
    }
};

// The tree of one sequence while its drafter runs. Rows are the drafter's own: row 0 the anchor, then the guesses it ran.
struct spec_tree_grower {
    struct node {
        int32_t token;
        int32_t parent; // the guess before it (-1: the anchor)
        int32_t depth;  // its parent's depth: 0 after the anchor
        float   q;      // its share of its parent's candidates
        double  value;  // log of the chance that the check gets to it and keeps it
        int32_t row;    // the drafter's row that ran it, -1 if none yet
    };
    std::vector<node> nodes;
    int32_t n_rows = 1;
    double  floor  = -INFINITY; // Lamplight 0415: log of the least chance worth a row; what follows such a guess is worth less still

    // a row's candidates become guesses: parent -1 (the anchor's row) or the guess that ran
    void add(const spec_tree_calibration & cal, int32_t parent, int32_t token, float q) {
        const int32_t d = parent < 0 ? 0 : nodes[parent].depth + 1;
        const double  v = (parent < 0 ? 0.0 : nodes[parent].value) + cal.edge(d, q);
        if (v >= floor) {
            nodes.push_back({ token, parent, d, q, v, -1 });
        }
    }

    // guesses best first; a parent is always worth more than its children, and comes before them on a tie
    std::vector<int32_t> ranked() const {
        std::vector<int32_t> order(nodes.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = (int32_t) i;
        }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return nodes[a].value > nodes[b].value; });
        return order;
    }

    // the guesses to run next: the `beam` best that have not run, or none once every guess of the best `width` has
    // (nothing that follows the others can enter the tree). Gives them their rows.
    std::vector<int32_t> next(int32_t beam, int32_t width) {
        std::vector<int32_t> res;
        const auto order = ranked();
        for (size_t i = 0; i < order.size() && (int32_t) res.size() < beam; ++i) {
            if (res.empty() && (int32_t) i >= width) {
                break;
            }
            if (nodes[order[i]].row < 0) {
                res.push_back(order[i]);
            }
        }
        for (const int32_t n : res) {
            nodes[n].row = n_rows++;
        }
        return res;
    }

    // the tree: the `width` best guesses, first the chain of best children from the anchor, then the others best first
    void finish(int32_t width, std::vector<int32_t> & tokens, std::vector<int32_t> & parents, std::vector<float> & q) const {
        auto order = ranked();
        order.resize(std::min<size_t>(order.size(), (size_t) std::max(0, width)));
        std::vector<int32_t> chain, rest;
        for (const int32_t n : order) { // best first: the first child met is the best one
            if (nodes[n].parent == (chain.empty() ? -1 : chain.back())) {
                chain.push_back(n);
            } else {
                rest.push_back(n);
            }
        }
        chain.insert(chain.end(), rest.begin(), rest.end());
        std::vector<int32_t> at(nodes.size(), -1);
        tokens.clear();
        parents.clear();
        q.clear();
        for (const int32_t n : chain) {
            at[n] = (int32_t) tokens.size();
            tokens.push_back(nodes[n].token);
            parents.push_back(nodes[n].parent < 0 ? -1 : at[nodes[n].parent]);
            q.push_back(nodes[n].q);
        }
    }
};
