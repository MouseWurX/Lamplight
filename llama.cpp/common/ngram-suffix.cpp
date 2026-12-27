#include "ngram-suffix.h"

#include <algorithm>

common_ngram_suffix::common_ngram_suffix(size_t n_tokens) {
    size_t cap = 1024;
    while (cap < n_tokens && cap < ((size_t) 1 << 28)) {
        cap *= 2;
    }
    ring.resize(cap);
    head_long.assign(cap, 0);
    head_short.assign(cap, 0);
    mask = (uint32_t) cap - 1;
}

size_t common_ngram_suffix::bytes() const {
    return ring.size()*sizeof(node) + (head_long.size() + head_short.size())*sizeof(uint32_t);
}

void common_ngram_suffix::clear() {
    std::fill(head_long.begin(),  head_long.end(),  0);
    std::fill(head_short.begin(), head_short.end(), 0);
    top = 0;
}

uint32_t common_ngram_suffix::hash(const tok_t * t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) {
        h = (h ^ (uint32_t) t[i])*0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    return (uint32_t) (h >> 16);
}

uint32_t common_ngram_suffix::back_of(uint32_t i) const {
    const uint32_t b = at(i).back;
    return b < i && live(b) ? b : 0;
}

uint32_t common_ngram_suffix::next_of(uint32_t i) const {
    const uint32_t x = at(i).next;
    return x > i && live(x) ? x : 0;
}

int common_ngram_suffix::match_back(uint32_t i, const tok_t * toks, size_t n) const {
    int len = 0;
    for (uint32_t b = back_of(i); b != 0 && len < MAX_BACK && (size_t) len < n; b = back_of(b)) {
        if (at(b).tok != toks[n - 1 - len]) {
            break;
        }
        ++len;
    }
    return len;
}

void common_ngram_suffix::push(cursor & c, tok_t t) {
    if (top == UINT32_MAX - 1) {
        // numbers run out after 4 billion tokens: start over (the chats' nodes are stale until they are read again)
        clear();
    }
    const uint32_t i = ++top;
    ++added;

    // the slot's old node may still be the newest in its key's list: a number that isn't live ends a walk, so it stays
    node & x = ring[i & mask];
    x = { t, 0, 0, 0, 0 };

    const size_t n = c.toks.size();
    if (n > 0 && c.nodes.back() < i && live(c.nodes.back())) {
        x.back = c.nodes.back();
        ring[x.back & mask].next = i;
    }
    if (n >= (size_t) KEY_LONG) {
        uint32_t & h = head_long[hash(c.toks.data() + n - KEY_LONG, KEY_LONG) & mask];
        x.same_long = h;
        h = i;
    }
    if (n >= (size_t) KEY_SHORT) {
        uint32_t & h = head_short[hash(c.toks.data() + n - KEY_SHORT, KEY_SHORT) & mask];
        x.same_short = h;
        h = i;
    }
    c.toks.push_back(t);
    c.nodes.push_back(i);
}

void common_ngram_suffix::write(cursor & c, const tok_t * toks, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        push(c, toks[i]);
    }
}

void common_ngram_suffix::read(cursor & c, const tok_t * toks, size_t n) {
    size_t same = 0;
    while (same < c.toks.size() && same < n && c.toks[same] == toks[same]) {
        ++same;
    }
    // text the ring has dropped since is stored again
    for (size_t i = 0; i < same; ++i) {
        if (!live(c.nodes[i])) {
            same = i;
            break;
        }
    }
    c.toks.resize(same);
    c.nodes.resize(same);

    for (size_t i = same; i < n; ++i) {
        uint32_t found = 0;
        // go on along a text that is in the store already
        if (i > 0 && live(c.nodes.back())) {
            const uint32_t x = next_of(c.nodes.back());
            if (x != 0 && at(x).tok == toks[i]) {
                found = x;
            }
        }
        // or get on one
        if (found == 0 && i >= (size_t) JUMP && n - i >= (size_t) JUMP) {
            int walk = 0;
            uint32_t prev = UINT32_MAX;
            for (uint32_t x = head_long[hash(toks + i - KEY_LONG, KEY_LONG) & mask];
                 live(x) && x < prev && walk < 4 && found == 0; prev = x, x = at(x).same_long, ++walk) {
                int ahead = 0;
                for (uint32_t y = x; y != 0 && ahead < JUMP && at(y).tok == toks[i + ahead]; y = next_of(y)) {
                    ++ahead;
                }
                if (ahead == JUMP && match_back(x, toks, i) >= JUMP) {
                    found = x;
                }
            }
        }
        if (found != 0) {
            c.toks.push_back(toks[i]);
            c.nodes.push_back(found);
        } else {
            push(c, toks[i]);
        }
    }
}

void common_ngram_suffix::draft(const cursor & c, int n_max, std::vector<guess> & out) const {
    out.clear();
    const size_t  n    = c.toks.size();
    const tok_t * toks = c.toks.data();
    if (n < (size_t) KEY_SHORT || n_max <= 0) {
        return;
    }

    struct cand {
        uint32_t node; // the token it votes for next; 0: past the chat's own end, own counts through the guesses
        int      own;
        int      len;
    };
    cand cs[N_CAND];
    int  n_cs = 0;
    int  best = 0;

    auto look = [&](bool is_long) {
        const int key = is_long ? KEY_LONG : KEY_SHORT;
        if (n < (size_t) key) {
            return;
        }
        int      walk = 0;
        uint32_t prev = UINT32_MAX;
        const auto & head = is_long ? head_long : head_short;
        for (uint32_t x = head[hash(toks + n - key, key) & mask]; live(x) && x < prev && walk < N_WALK && n_cs < N_CAND;
             prev = x, x = is_long ? at(x).same_long : at(x).same_short, ++walk) {
            const int len = match_back(x, toks, n);
            if (len >= key) { // the hash may lie
                cs[n_cs++] = { x, 0, len };
                best = std::max(best, len);
            }
        }
    };
    look(true);
    if (n_cs == 0) {
        look(false);
    }
    if (n_cs == 0) {
        return;
    }

    // matches at least half as long as the best one vote, each with its length
    {
        int k = 0;
        for (int i = 0; i < n_cs; ++i) {
            if (cs[i].len*2 >= best) {
                cs[k++] = cs[i];
            }
        }
        n_cs = k;
    }

    const uint32_t end = c.nodes.back();
    for (int d = 0; d < n_max && n_cs > 0; ++d) {
        tok_t t[N_CAND];
        int   total = 0;
        for (int i = 0; i < n_cs; ++i) {
            t[i] = cs[i].node != 0 ? at(cs[i].node).tok : out[cs[i].own].tok;
            total += cs[i].len;
        }
        int top_v = 0;
        int top_i = 0;
        for (int i = 0; i < n_cs; ++i) {
            int v = 0;
            for (int j = 0; j < n_cs; ++j) {
                v += t[j] == t[i] ? cs[j].len : 0;
            }
            if (v > top_v) { // a tie goes to the newest
                top_v = v;
                top_i = i;
            }
        }
        const tok_t pick = t[top_i];
        out.push_back({ pick, best + d, (float) top_v/(float) total });

        int k = 0;
        for (int i = 0; i < n_cs; ++i) {
            if (t[i] != pick) {
                continue;
            }
            cand x = cs[i];
            if (x.node == 0) {
                x.own++;
            } else if (x.node == end) {
                x.node = 0; // the chat repeats itself with a short period: its next tokens are the guesses themselves
                x.own  = 0;
            } else if ((x.node = next_of(x.node)) == 0) {
                continue; // that text ends here
            }
            cs[k++] = x;
        }
        n_cs = k;
    }
}
