#pragma once
//
// Lamplight 0556: the repeat guesser (--spec-type ngram-suffix). Idea: suffix decoding (Snowflake's Arctic Inference,
// Apache-2.0, as in vLLM); the code is ours.
//
// One store, in RAM only, of the tokens the server has read or written since it started, shared by all its chats. To
// guess, the last tokens of a chat are looked up, each earlier place they occur is followed back to see how long the match
// really is, and the longest matches vote on the tokens that come next.
//
// The store is a ring of nodes, one a token, each linked to the token before it and the newest one after it. The links,
// not the places in the ring, say what follows what, so chats that write at the same time don't cut each other's text
// into pieces, a chat whose history was edited branches off where it differs, and text a chat sends again is found and
// followed, not stored twice. The oldest tokens are overwritten when the ring is full.
//
#include <cstddef>
#include <cstdint>
#include <vector>

struct common_ngram_suffix {
    using tok_t = int32_t;

    static constexpr int KEY_LONG  = 8;   // tokens in the first look-up key
    static constexpr int KEY_SHORT = 3;   // and in the one tried when the long key finds nothing: the shortest match
    static constexpr int N_CAND    = 16;  // earlier places that vote
    static constexpr int N_WALK    = 64;  // earlier places looked at
    static constexpr int MAX_BACK  = 64;  // longest match counted
    static constexpr int JUMP      = 16;  // a text read again is followed after this many equal tokens before and after

    // one chat's place in the store
    struct cursor {
        std::vector<tok_t>    toks;  // the chat so far
        std::vector<uint32_t> nodes; // and the node of each token
    };

    struct guess {
        tok_t tok;
        int   len;   // how long the match is when this token is reached (the guesses before it counted as right)
        float share; // its share of the votes
    };

    explicit common_ngram_suffix(size_t n_tokens = 1u << 20); // rounded up to a power of two; about 28 bytes a token

    // the text the chat has now, when it starts to write: what it shares with the store is followed, the rest is added
    void read(cursor & c, const tok_t * toks, size_t n);
    // tokens the chat wrote
    void write(cursor & c, const tok_t * toks, size_t n);

    // the likeliest next tokens (up to n_max) after the chat's last token
    void draft(const cursor & c, int n_max, std::vector<guess> & out) const;

    size_t size()   const { return n_live(); }
    size_t bytes()  const;
    size_t n_added() const { return added; }

private:
    struct node {
        tok_t    tok;
        uint32_t back;       // the token before (0: none)
        uint32_t next;       // the newest token after (0: none)
        uint32_t same_long;  // the last earlier node that follows the same KEY_LONG tokens
        uint32_t same_short; // and the same KEY_SHORT tokens
    };

    // nodes are numbered from 1 as they are added; number i lies at i & mask until i + capacity is added
    std::vector<node>     ring;
    std::vector<uint32_t> head_long;
    std::vector<uint32_t> head_short;
    uint32_t mask  = 0;
    uint32_t top   = 0; // the newest node
    uint64_t added = 0;

    bool         live(uint32_t i) const { return i != 0 && i <= top && top - i <= mask; }
    const node & at(uint32_t i)   const { return ring[i & mask]; }
    size_t       n_live()         const { return top > mask ? (size_t) mask + 1 : top; }

    static uint32_t hash(const tok_t * t, int n);

    uint32_t back_of(uint32_t i) const; // 0 when gone
    uint32_t next_of(uint32_t i) const;

    int  match_back(uint32_t i, const tok_t * toks, size_t n) const; // tokens before node i that equal the last ones of toks
    void push(cursor & c, tok_t t);
    void clear();
};
