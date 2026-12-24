#pragma once

// Lamplight 0492 dfly21: Hy4.1 flash's own guesser (DFly 2.1). It has no chat memory: every draft reads rows of the main
// brain's key cache, picked by the main brain's indexer, and the main brain's last hidden state

#include "llama.h"

#include <cstdint>
#include <map>
#include <vector>

// one call of the guesser: the drafts of B chats in one graph, W words each
struct llama_dfly_step {
    // the first dimension of the attention: the cached rows plus the block, padded so a graph serves many steps
    static constexpr uint32_t pad = 256;

    uint32_t B = 0; // chats
    uint32_t W = 0; // words of a block, which is also the number of guesses
    uint32_t T = 0; // K + W, a multiple of pad

    std::vector<llama_token> tokens; // [W*B] the last word, then the mask word
    std::vector<int32_t>     pos;    // [W*B]
    std::vector<float>       h;      // [n_embd*B] the main brain's normed hidden state of the word before the last

    // for each layer of the guesser
    std::vector<std::vector<int32_t>> rows;   // [K*B] cells of the main brain's key cache
    std::vector<std::vector<int32_t>> n_rows; // [B]   how many of them count

    uint32_t K() const { return T - W; }

    static uint32_t total(uint32_t n_rows_max, uint32_t W) {
        return (n_rows_max + W + pad - 1)/pad*pad;
    }
};

// what the main brain leaves behind for one word it gave an output for
struct llama_dfly_row {
    std::vector<float>   h;     // [n_embd]
    std::vector<int32_t> cells; // [n_layer of the guesser][n_cells], empty: the whole chat was read
};

// rows of the newest words of each chat
using llama_dfly_rows = std::map<llama_seq_id, std::map<llama_pos, llama_dfly_row>>;
