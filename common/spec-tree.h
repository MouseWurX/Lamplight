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
