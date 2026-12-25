#pragma once

// Lamplight 0527 moe-focus (LLAMA_MOE_FOCUS=1, off unless set; it changes the words, so Turbo only): for a brain far
// bigger than the card plus RAM. Three steps:
//   1. learn: run as usual (exact picks, cold experts streamed from the drive) and measure on the card, for every expert
//      picked, which part of its layer's answer it carried: |weight * output|^2 over the sum of the word's picks
//   2. place: the experts that carry the most stay on the card and in RAM (the RAM cache is cleared of the others and
//      filled with them)
//   3. stop streaming: of the rest, those that cost the most drive reads for the least of the answer are no longer
//      picked, until the part of the answer given up reaches LLAMA_MOE_FOCUS_LOSS. What matters more than that keeps
//      being streamed. While writing, a stopped expert still comes in for a word whose router scores it
//      LLAMA_MOE_FOCUS_MARGIN times over the one that would take its place; a big reading step never picks it.
// The router's own (unbiased) picks are counted all along, so when the chat moves to something else the choice is made
// again.

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
class llama_moe_cache;

// the choice, apart from any card, so a test can drive it
struct llama_moe_focus_in {
    struct expert {
        int32_t il;
        int32_t e;
        double  n;     // steps that need it: one a token while writing, one a reading step however many tokens want it
        double  d;     // its part of the layer's answers, summed over the tokens (a written one weighs write_weight)
        size_t  bytes;
    };
    std::vector<expert> experts;  // every expert of every layer that streams
    std::vector<int32_t> n_min;   // per layer: at least this many are never stopped (0: the layer doesn't stream)
    size_t resident = 0;          // bytes of experts the card and RAM can hold
    double loss     = 0.05;       // the part of the answers that may be given up, averaged over the layers
};
struct llama_moe_focus_out {
    std::vector<uint8_t> state;   // per entry of experts: 0 stays on the card or in RAM, 1 still streamed, 2 stopped
    size_t n_kept = 0, n_streamed = 0, n_stopped = 0;
    size_t kept_bytes = 0;
    double loss        = 0;       // expected part given up
    double picks       = 0;       // n, summed
    double picks_out   = 0;       // of experts not kept: drive reads if nothing is stopped (at most)
    double picks_drive = 0;       // of experts still streamed
};
llama_moe_focus_out llama_moe_focus_decide(const llama_moe_focus_in & in);

class llama_moe_focus {
public:
    // nullptr when it is not asked for, or something refuses it (logged)
    static std::unique_ptr<llama_moe_focus> make(const llama_model & model, llama_moe_cache * cache);

    // ---- while a graph is built ----
    static constexpr int64_t small_max = 32; // a batch above this is a reading step
    static constexpr double  write_weight = 4.0; // a written token's error goes straight into the answer

    bool has(int32_t il) const { return il >= 0 && il < (int32_t) layers.size() && layers[il].want != nullptr; }
    // the factor on a pick's score (or what is added to it when the brain picks by raw scores), nullptr: hard stop
    ggml_tensor * factor(int32_t il, bool add, int64_t n_tokens) const;
    // 0 or -inf, nullptr unless the stop is hard for such a batch
    ggml_tensor * stop(int32_t il, int64_t n_tokens) const;
    // F32 [2, n_expert]: tokens that wanted the expert, and the sum of its squared weight in them
    ggml_tensor * want(int32_t il) const { return layers[il].want; }
    // F32 [2, n_expert]: of the picks measured, the sum of the squared weight and of the part of the answer
    ggml_tensor * got(int32_t il) const { return layers[il].got; }

    // the cache was made again (another size)
    void set_cache(llama_moe_cache * c) { cache = c; }

    // ---- around a step ----
    // before the graph is built: true if start() must run (with the cards synchronized)
    bool before(int64_t n_tokens) const { return loaded || (pending > 0 && n_tokens > small_max); }
    // what an earlier run learned is put to use, and the writing's counts are read before a reading step adds its own
    void start();
    // what the next graph must do
    bool measure(int64_t n_tokens) const;
    bool stopping() const { return n_stopped > 0; }
    // after the graph was sent off: true if finish() must run (with the cards synchronized)
    bool after(int64_t n_tokens, bool measured);
    void finish();

    struct status {
        int64_t tokens = 0;    // learned from
        int32_t rounds = 0;    // choices made
        int64_t kept = 0, streamed = 0, stopped = 0;
        double  loss = 0;
        bool    learning = true;
    };
    status get_status() const;

private:
    llama_moe_focus() = default;

    struct layer {
        ggml_tensor * want = nullptr;
        ggml_tensor * got  = nullptr;
        ggml_tensor * mul  = nullptr; // F32 [n_expert]
        ggml_tensor * add  = nullptr;
        ggml_tensor * off  = nullptr;
        std::vector<double>  n, w2, gw2, gd; // the counts, aged
        std::vector<uint8_t> state;
        size_t  bytes = 0;
        int32_t n_min = 0;
    };

    void collect(double * lost); // reads the counters and clears them
    void decide(const char * why);
    double part(const layer & l, size_t e, double w2) const;
    void save() const;
    bool load();

    llama_moe_cache * cache = nullptr;
    std::vector<layer> layers;
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    int64_t n_expert    = 0;
    int64_t learn       = 1024;
    int64_t every       = 512;
    double  loss_max    = 0.05;
    double  margin      = 4.0;  // while writing; 0 = a hard stop
    double  read_margin = 0.0;  // in a reading step
    size_t  resident_set = 0;   // LLAMA_MOE_FOCUS_RESIDENT_MIB
    std::string trace; // Lamplight 0529: LLAMA_MOE_FOCUS_TRACE, a file each count is added to
    std::string path;           // LLAMA_MOE_FOCUS_SAVE

    size_t  n_stopped = 0;
    int64_t tokens    = 0;      // in the counts, not aged
    double  aged      = 0;      // in the counts, aged
    int64_t since     = 0;      // tokens since the last choice
    int64_t pending   = 0;      // measured since the last collect
    int64_t steps     = 0;      // the batches of pending
    int64_t small_run = 0;      // small batches so far, for the measuring windows
    bool    big_step  = false;
    bool    loaded    = false;
    status  st;
};
