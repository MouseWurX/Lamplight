#pragma once
//
// Lamplight 0153: suffix guesses (idea from Snowflake's Arctic Inference "suffix decoding", Apache-2.0, as used by vLLM).
//
// One store of every token the server has read or written, shared by all chats while the server runs. To guess, the
// last few tokens are looked up, each earlier place they occur is stretched back to see how long the match really is,
// and the longest matches vote on the next tokens. Guessing stops when the vote gets unsure, when the longest match
// runs out, or at a chat boundary. Unlike ngram-mod (one fixed length of 24, drafts only 48+ tokens) it also guesses
// short runs after short matches: tool names, file paths, JSON keys, repeated replies.
//
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct common_ngram_suffix_params {
    int32_t min_match  = 3;     // fewest tokens that must match before guessing (3 = the key itself)
    int32_t n_max      = 32;    // most tokens guessed at once
    float   factor     = 1.0f;  // guess at most factor * (longest match) tokens
    float   min_prob   = 0.5f;  // stop when the vote for the next token falls under this share
    int32_t n_cand     = 16;    // earlier places looked at per guess (most recent first)
    int32_t max_back   = 64;    // longest match counted
    size_t  corpus_max = 4u << 20; // tokens kept; past this the oldest half is dropped
};

struct common_ngram_suffix {
    using tok_t = int32_t;
    static constexpr tok_t SEP = -1;
    static constexpr int   KEY = 3; // tokens in a look-up key

    explicit common_ngram_suffix(const common_ngram_suffix_params & p = {});

    // append tokens; a new source (another chat) starts after a boundary
    void append(int source, const tok_t * toks, size_t n);
    // end the current run (the next append starts after a boundary even from the same source)
    void boundary();

    // guess the tokens after ctx (the whole history, last token included); returns the longest match used (0 = no guess)
    int draft(const tok_t * ctx, size_t n_ctx, std::vector<tok_t> & out) const;

    size_t size() const { return corpus.size(); }
    void   reset();

    common_ngram_suffix_params params;

private:
    std::vector<tok_t> corpus;
    std::unordered_map<uint64_t, std::vector<uint32_t>> index; // key hash -> positions just after the key, oldest first
    int last_source = -2;

    static uint64_t hash_key(const tok_t * t);
    void index_from(size_t start);
    void compact();
};
