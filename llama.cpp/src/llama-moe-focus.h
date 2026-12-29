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
// The router's own (unbiased) picks are counted all along. Lamplight 0531: two records are kept, what this topic uses (it
// fades in 1024 tokens and a new prompt nearly clears it) and what this brain used over all its chats; the choice, made
// again every 32 written tokens, leans on the second until the first has seen enough. The first step of a new prompt is
// read whole, the first LLAMA_MOE_FOCUS_RAMP written tokens stop little, and if more of the answer is lost than allowed
// less is stopped.

#include "ggml-cpp.h"
#include "llama-moe-standin.h"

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
        double  n;     // steps that need it
        double  d;     // its part of the layer's answers, summed over the tokens
        size_t  bytes;
        double  lead = 1; // of an expert kept so far, for the place only: two that are close don't take turns
    };
    std::vector<expert> experts;  // every expert of every layer that streams
    std::vector<int32_t> n_min;   // per layer: at least this many are never stopped (0: the layer doesn't stream)
    size_t resident = 0;          // bytes of experts the card and RAM can hold
    double loss     = 0.05;       // the part of the answers that may be given up, averaged over the layers
    std::vector<double> harm;     // per layer: what is lost there counts this much (0611); empty: all layers alike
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
    ~llama_moe_focus();
    // nullptr when it is not asked for, or something refuses it (logged)
    static std::unique_ptr<llama_moe_focus> make(const llama_model & model, llama_moe_cache * cache);

    // ---- while a graph is built ----
    static constexpr int64_t small_max = 32; // a batch above this is a reading step
    static constexpr double  prior_tokens = 128; // what all the chats used weighs as much as this many tokens of this topic
    static constexpr double  keep_lead    = 1.5;

    bool has(int32_t il) const { return il >= 0 && il < (int32_t) layers.size() && layers[il].want != nullptr; }
    // the factor on a pick's score (or what is added to it when the brain picks by raw scores), nullptr: hard stop
    ggml_tensor * factor(int32_t il, bool add, int64_t n_tokens) const;
    // 0 or -inf, nullptr unless the stop is hard for such a batch
    ggml_tensor * stop(int32_t il, int64_t n_tokens) const;
    // F32 [2, n_expert]: tokens that wanted the expert, and the sum of its squared weight in them
    ggml_tensor * want(int32_t il) const { return layers[il].want; }
    // F32 [2, n_expert]: of the picks measured, the sum of the squared weight and of the part of the answer
    ggml_tensor * got(int32_t il) const { return layers[il].got; }
    // Lamplight 0548: which kernels the card of this layer merges decides what the count may read
    bool on_vulkan(int32_t il) const { return layers[il].vulkan; }

    // the cache was made again (another size)
    void set_cache(llama_moe_cache * c);

    // Lamplight 0608 (LLAMA_MOE_STANDIN=score): while writing, once the first choice is made
    bool standing_in(int64_t n_tokens) const { return standin != nullptr && st.rounds > 0 && n_tokens <= llama_moe_standin::max_tokens; }
    bool has_standin() const { return standin != nullptr; }
    llama_moe_standin::layer * standin_layer(int32_t il) const { return standin ? standin->at(il) : nullptr; }

    // ---- around a step ----
    // before the graph is built: true if start() must run (with the cards synchronized)
    bool before(int64_t n_tokens) const { return loaded || (pending > 0 && n_tokens > small_max); }
    // what an earlier run learned is put to use, and the writing's counts are read before a reading step adds its own
    void start();
    // what the next graph must do
    bool measure(int64_t n_tokens) const;
    // a new prompt's first step is read whole: it says what the topic needs, and the question must not suffer
    bool stopping(int64_t n_tokens) const { return n_tokens > small_max ? n_stopped_read > 0 && small_run < fresh_after : n_stopped > 0; }
    // after the graph was sent off: true if finish() must run (with the cards synchronized)
    bool after(int64_t n_tokens, bool measured, bool standin = false);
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
    static constexpr int64_t fresh_after = 16; // a reading step after this many small batches is a new prompt

    struct layer {
        ggml_tensor * want = nullptr;
        ggml_tensor * got  = nullptr;
        ggml_tensor * mul  = nullptr; // F32 [n_expert]
        ggml_tensor * add  = nullptr;
        ggml_tensor * off  = nullptr; // reading steps
        ggml_tensor * offw = nullptr; // writing, when that stop is hard too
        std::vector<double>  n, d;    // this topic: steps that needed the expert, and its part of the answers
        std::vector<double>  ln, ld;  // all chats
        std::vector<double>  gw2, gd; // measured on the card
        std::vector<uint8_t> state;      // while writing
        std::vector<uint8_t> state_read; // in reading steps
        size_t  bytes = 0;
        int32_t n_min = 0;
        bool    vulkan = false;
    };

    void collect(double * lost); // reads the counters and clears them
    void decide(const char * why);
    static double mean_part(const layer & l);
    void save() const;
    bool load();
    bool load_scores();       // Lamplight 0609
    std::vector<double> harm; // per layer, from the scores file (0611); empty: not known
    void save_scores() const;
    void set_sizes();         // what the stand-ins know of the experts' outputs

    llama_moe_cache * cache = nullptr;
    std::vector<layer> layers;
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    int64_t n_expert    = 0;
    int64_t learn       = 1024;
    int64_t every       = 32;
    int64_t ramp        = 128;  // LLAMA_MOE_FOCUS_RAMP
    double  loss_max    = 0.05;
    double  margin      = 4.0;  // while writing; 0 = a hard stop
    double  read_margin = 0.0;  // in a reading step
    size_t  resident_set = 0;   // LLAMA_MOE_FOCUS_RESIDENT_MIB
    std::string trace; // Lamplight 0529: LLAMA_MOE_FOCUS_TRACE, a file each count is added to
    std::string path;           // LLAMA_MOE_FOCUS_SAVE
    std::string scores_path;    // Lamplight 0609: LLAMA_MOE_SCORES
    std::string scores_save;    // LLAMA_MOE_SCORES_SAVE
    std::unique_ptr<llama_moe_standin> standin; // Lamplight 0608

    size_t  n_stopped = 0, n_stopped_read = 0;
    int64_t tokens    = 0;      // learned from
    double  recent    = 0;      // tokens in n and d, aged
    double  total     = 0;      // tokens in ln and ld, aged
    double  lost_avg  = -1;     // the part of the answer given up of late (-1: not known)
    int64_t wrote     = 0;      // tokens since the last reading step
    int64_t since     = 0;      // tokens since the last choice
    int64_t pending   = 0;      // measured since the last collect
    int64_t steps     = 0;      // the batches of pending
    int64_t small_run = fresh_after; // small batches since the last reading step
    bool    new_prompt = false;
    bool    big_step  = false;
    bool    loaded    = false;
    status  st;
};
