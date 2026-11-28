#include "ngram-suffix.h"

#include <algorithm>

common_ngram_suffix::common_ngram_suffix(const common_ngram_suffix_params & p) : params(p) {}

uint64_t common_ngram_suffix::hash_key(const tok_t * t) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < KEY; ++i) {
        h ^= (uint64_t) (uint32_t) t[i];
        h *= 1099511628211ull;
    }
    return h;
}

void common_ngram_suffix::reset() {
    corpus.clear();
    index.clear();
    last_source = -2;
}

void common_ngram_suffix::boundary() {
    if (!corpus.empty() && corpus.back() != SEP) {
        corpus.push_back(SEP);
    }
}

// index every key that ends at or after start (keys never span a boundary)
void common_ngram_suffix::index_from(size_t start) {
    const size_t n = corpus.size();
    size_t first = start >= (size_t) KEY ? start - KEY + 1 : 0;
    for (size_t i = first; i + KEY <= n; ++i) {
        bool ok = true;
        for (int k = 0; k < KEY; ++k) {
            if (corpus[i + k] == SEP) { ok = false; break; }
        }
        if (!ok) {
            continue;
        }
        auto & v = index[hash_key(&corpus[i])];
        v.push_back((uint32_t) (i + KEY));
        // keep the most recent places only; the oldest are dropped in a block now and then
        const size_t cap = (size_t) std::max(4, params.n_cand) * 4;
        if (v.size() > cap) {
            v.erase(v.begin(), v.begin() + (v.size() - cap / 2));
        }
    }
}

void common_ngram_suffix::compact() {
    const size_t keep = corpus.size() / 2;
    std::vector<tok_t> rest(corpus.end() - keep, corpus.end());
    corpus.clear();
    corpus.push_back(SEP);
    corpus.insert(corpus.end(), rest.begin(), rest.end());
    index.clear();
    index_from(0);
}

void common_ngram_suffix::append(int source, const tok_t * toks, size_t n) {
    if (n == 0) {
        return;
    }
    if (source != last_source) {
        boundary();
        last_source = source;
    }
    const size_t start = corpus.size();
    corpus.insert(corpus.end(), toks, toks + n);
    index_from(start);
    if (corpus.size() > params.corpus_max) {
        compact();
    }
}

int common_ngram_suffix::draft(const tok_t * ctx, size_t n_ctx, std::vector<tok_t> & out) const {
    out.clear();
    if (n_ctx < (size_t) KEY) {
        return 0;
    }
    const auto it = index.find(hash_key(ctx + n_ctx - KEY));
    if (it == index.end()) {
        return 0;
    }
    const auto & pos = it->second;
    const size_t n = corpus.size();

    struct cand { uint32_t p; int len; };
    std::vector<cand> cs;
    cs.reserve(params.n_cand);
    for (size_t k = pos.size(); k-- > 0 && (int) cs.size() < params.n_cand;) {
        const uint32_t p = pos[k];
        if (p >= n || corpus[p] == SEP) {
            continue; // nothing follows it (the current tail itself, or a chat's end)
        }
        // how far the match really goes back (the key's hash could collide, so the key is checked too)
        int len = 0;
        while (len < params.max_back && (size_t) len < n_ctx && (size_t) len < p) {
            const tok_t a = corpus[p - 1 - len];
            if (a == SEP || a != ctx[n_ctx - 1 - len]) {
                break;
            }
            ++len;
        }
        if (len >= KEY) {
            cs.push_back({ p, len });
        }
    }
    if (cs.empty()) {
        return 0;
    }
    std::stable_sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) { return a.len > b.len; });
    const int best = cs[0].len;
    if (best < params.min_match) {
        return 0;
    }
    // the matches at least half as long as the best one vote, weighted by their length
    while ((int) cs.size() > 1 && cs.back().len * 2 < best) {
        cs.pop_back();
    }
    const int limit = std::min(params.n_max, std::max(1, (int) (params.factor * (float) best)));
    std::vector<std::pair<tok_t, int>> tally;
    for (int d = 0; d < limit && !cs.empty(); ++d) {
        tally.clear();
        int total = 0;
        for (const auto & c : cs) {
            const size_t q = (size_t) c.p + d;
            const tok_t t = q < n ? corpus[q] : SEP;
            if (t == SEP) {
                continue;
            }
            total += c.len;
            bool found = false;
            for (auto & e : tally) {
                if (e.first == t) { e.second += c.len; found = true; break; }
            }
            if (!found) {
                tally.push_back({ t, c.len });
            }
        }
        if (total == 0) {
            break;
        }
        auto top = std::max_element(tally.begin(), tally.end(), [](const auto & a, const auto & b) { return a.second < b.second; });
        if ((float) top->second < params.min_prob * (float) total) {
            break;
        }
        const tok_t t = top->first;
        out.push_back(t);
        cs.erase(std::remove_if(cs.begin(), cs.end(), [&](const cand & c) {
            const size_t q = (size_t) c.p + d;
            return q >= n || corpus[q] != t;
        }), cs.end());
    }
    return out.empty() ? 0 : best;
}

// Lamplight 0154: tree guesses from the same store. The candidates are those of draft(); the vote is the same, but
// at a split the runner-up's candidates write their own path from there (no further splits on it).
int common_ngram_suffix::gather(const tok_t * ctx, size_t n_ctx, std::vector<cand> & cs) const {
    cs.clear();
    if (n_ctx < (size_t) KEY) {
        return 0;
    }
    const auto it = index.find(hash_key(ctx + n_ctx - KEY));
    if (it == index.end()) {
        return 0;
    }
    const auto & pos = it->second;
    const size_t n = corpus.size();
    for (size_t k = pos.size(); k-- > 0 && (int) cs.size() < params.n_cand;) {
        const uint32_t p = pos[k];
        if (p >= n || corpus[p] == SEP) {
            continue;
        }
        int len = 0;
        while (len < params.max_back && (size_t) len < n_ctx && (size_t) len < p) {
            const tok_t a = corpus[p - 1 - len];
            if (a == SEP || a != ctx[n_ctx - 1 - len]) {
                break;
            }
            ++len;
        }
        if (len >= KEY) {
            cs.push_back({ p, len });
        }
    }
    if (cs.empty()) {
        return 0;
    }
    std::stable_sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) { return a.len > b.len; });
    const int best = cs[0].len;
    if (best < params.min_match) {
        cs.clear();
        return 0;
    }
    while ((int) cs.size() > 1 && cs.back().len * 2 < best) {
        cs.pop_back();
    }
    return best;
}

void common_ngram_suffix::follow(std::vector<cand> & cs, int d, int limit, std::vector<tok_t> & path,
                                 std::vector<std::vector<tok_t>> * alts, int n_alt, float alt_min) const {
    const size_t n = corpus.size();
    std::vector<std::pair<tok_t, int>> tally;
    auto keep_only = [&](std::vector<cand> & v, int dd, tok_t t) {
        v.erase(std::remove_if(v.begin(), v.end(), [&](const cand & c) {
            const size_t q = (size_t) c.p + dd;
            return q >= n || corpus[q] != t;
        }), v.end());
    };
    for (; d < limit && !cs.empty(); ++d) {
        tally.clear();
        int total = 0;
        for (const auto & c : cs) {
            const size_t q = (size_t) c.p + d;
            const tok_t t = q < n ? corpus[q] : SEP;
            if (t == SEP) {
                continue;
            }
            total += c.len;
            bool found = false;
            for (auto & e : tally) {
                if (e.first == t) { e.second += c.len; found = true; break; }
            }
            if (!found) {
                tally.push_back({ t, c.len });
            }
        }
        if (total == 0) {
            break;
        }
        // the top two, the earliest first on a tie (as max_element in draft())
        std::stable_sort(tally.begin(), tally.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        const bool top_ok = (float) tally[0].second >= params.min_prob * (float) total;
        const bool alt_ok = alts && (int) alts->size() < n_alt && tally.size() > 1 &&
                            (float) tally[1].second >= alt_min * (float) total &&
                            (top_ok || (float) (tally[0].second + tally[1].second) >= params.min_prob * (float) total);
        if (!top_ok && !alt_ok) {
            break;
        }
        if (alt_ok) {
            std::vector<cand> cs2 = cs;
            keep_only(cs2, d, tally[1].first);
            std::vector<tok_t> alt = path;
            alt.push_back(tally[1].first);
            follow(cs2, d + 1, limit, alt, nullptr, 0, alt_min);
            alts->push_back(std::move(alt));
        }
        path.push_back(tally[0].first);
        keep_only(cs, d, tally[0].first);
    }
}

int common_ngram_suffix::draft_tree(const tok_t * ctx, size_t n_ctx, std::vector<tok_t> & out,
                                    std::vector<std::vector<tok_t>> & alts, int n_alt, float alt_min) const {
    out.clear();
    alts.clear();
    std::vector<cand> cs;
    const int best = gather(ctx, n_ctx, cs);
    if (best == 0) {
        return 0;
    }
    const int limit = std::min(params.n_max, std::max(1, (int) (params.factor * (float) best)));
    follow(cs, 0, limit, out, n_alt > 0 ? &alts : nullptr, n_alt, alt_min);
    return out.empty() ? 0 : best;
}
