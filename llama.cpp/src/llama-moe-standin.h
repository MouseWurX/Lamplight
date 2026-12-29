#pragma once

// Lamplight 0608 scored stand-ins (LLAMA_MOE_STANDIN=score, off unless set; it changes the words, so Turbo only), with
// expert focus (0527). While writing, for any number of chats in one batch, an expert that is picked but not on the card is
// either waited for or played by one that is on the card, whichever is worth more:
//   - what a miss would cost: its part of the answer, weight^2 * output^2 over the sum of the word's picks (the sizes of the
//     outputs are 0527's), times what the best stand-in can't replace, 1 - match
//   - the match of two experts, and the factor on the stand-in's output, are the least-squares ones over the words that
//     picked both (their outputs for the same input are in the graph already, so nothing extra is computed). For two that
//     were never seen together the best factor is 0: the pick is left out
//   - a read from the drive is worth a price, one from RAM a small part of it. A miss that would cost more is waited for. The
//     price goes up and down so that the part of the answers given up stays at LLAMA_MOE_STANDIN_LOSS (0.005)
//   - with a file of scores that says how much each layer's losses harm the final answer, they count by that (0611)
//   - what an expert's stand-ins cost adds up; once that is a drive read's price, it is read into RAM in the background
// The scores can come from a file made ahead (LLAMA_MOE_SCORES, 0609) and be written to one (LLAMA_MOE_SCORES_SAVE).
// Measure: REAP (arXiv 2510.13999); a loaded expert in place of a missing one: Strata-HotRod (MIT), as 0043.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// what a file of scores holds, for every expert of every layer
struct llama_moe_scores {
    int32_t n_layer = 0, n_expert = 0;
    double  tokens  = 0;             // it was worked out from
    std::vector<double> rate;        // [n_layer*n_expert]: the part of the words that pick it
    std::vector<double> importance;  // any scale, compared within a layer only
    std::vector<double> harm;        // [n_layer]: what losing a part of this layer's answer does to the final one, against the other
                                     // layers' (0611), any scale; 0: not known
    std::vector<double> size;        // the mean square of its output before the router's weight, any scale; 0: not known
    struct pair { int32_t il, miss, by; double factor, match, n; };
    std::vector<pair> pairs;

    // text, see lamplight/PATCHES.md 0609; false with the reason in err
    bool read (const std::string & path, std::string & err);
    bool write(const std::string & path) const;
    // harm made to average 1 over the layers in on, 1 where it isn't known; empty if none is known
    std::vector<double> layer_harm(const std::vector<uint8_t> & on) const;
};

class llama_moe_standin {
public:
    // nullptr unless LLAMA_MOE_STANDIN=score
    static std::unique_ptr<llama_moe_standin> make(int32_t n_layer, int32_t n_expert);
    static bool asked();

    static constexpr int64_t max_tokens = 32; // a batch above this is a reading step: no stand-ins, a sample is learned from

    struct layer {
        int32_t       n_used = 0;       // 0: the layer has no stand-ins
        double        harm   = 1.0;     // what is lost here counts this much (0611)
        ggml_tensor * w   = nullptr;    // F32 [n_used, max_tokens]: the weights of this batch's picks, written before the lookup
        ggml_tensor * f   = nullptr;    // F32 [2, n_expert]: a pick's factor, and 1, or 0 where a stand-in played it
        // F32 [n_used*n_used + 2*n_used, max_tokens]: of each token learned from, the products of its picks' outputs with
        // each other, |weight * output|^2, and the weights. I32 [n_used, max_tokens]: the picks
        ggml_tensor * obs = nullptr;
        ggml_tensor * obs_ids = nullptr;

        std::vector<float>   host_w, host_f, host_obs;
        std::vector<int32_t> host_ids;
        bool    dirty   = false;         // f holds something else than ones
        int64_t n_obs   = 0;             // rows the last measured graph may have written
        bool    obs_standin = false;     // that graph ran with stand-ins
        std::vector<uint8_t> played;     // per expert: a stand-in played it in the last batch
        std::vector<int32_t> map;        // the slot map with the stand-ins in it
        struct pair { int32_t miss, by; };
        std::vector<pair> pairs;         // of the last batch
        std::vector<float> size;         // per expert: |output|^2 as 0527 measured it
        struct stat { float a = 0, b = 0, c = 0, n = 0; }; // sums of <m,r>, <r,r>, <m,m>, and the words
        std::vector<stat> stats;         // [n_expert*n_expert], row: the missed one
        std::vector<double>  debt;       // what its stand-ins cost since it was last fetched
        std::vector<int64_t> debt_at;
    };
    layer * at(int32_t il) { return il >= 0 && il < (int32_t) layers.size() && layers[il].n_used > 0 ? &layers[il] : nullptr; }
    void add_layer(int32_t il, int32_t n_used);

    // ---- in the cache's lookup of a small batch ----
    // before the wait for the card: queues the reads of this batch's weights and of what the last graph measured
    void fetch(int32_t il, ggml_backend_t backend, int64_t n_tokens);
    // after it: learns from the last graph, then replaces the picks that are not worth the wait in ids
    struct view {
        const int32_t * slots;    // per expert, n_slots and above: not on the card
        int32_t         n_slots;
        std::function<bool(int32_t)> in_ram;
        bool            behind;   // experts can be read into RAM in the background
    };
    // the experts to read into RAM in the background are added to want
    int32_t choose(int32_t il, std::vector<int32_t> & ids, int64_t n_tokens, const view & v, std::vector<int32_t> & want);
    // after the plan: sends the factors; the slot map to use, nullptr for the cache's own
    const int32_t * apply(int32_t il, ggml_backend_t backend, const int32_t * slots, int64_t n_map);
    // a lookup without stand-ins of a graph that may still read the factors
    void none(int32_t il, ggml_backend_t backend);

    // ---- around a step ----
    void after(int64_t n_tokens, bool measured, bool standin);

    // the least-squares factor for by in place of miss, and how much of it that replaces (0..1)
    static void fit(const layer::stat & s, double * factor, double * match);

    void set_harm(const std::vector<double> & harm); // per layer, see llama_moe_scores::layer_harm
    void seed(const llama_moe_scores & s);
    void export_pairs(llama_moe_scores & s, int32_t n_best) const;

    void log(bool all) const;

    double loss_max = 0.005;  // LLAMA_MOE_STANDIN_LOSS
    double cap      = 0.25;   // LLAMA_MOE_STANDIN_CAP: of one word's answer in one layer
    double ram_cost = 1.0/16; // LLAMA_MOE_STANDIN_RAM: what a copy from RAM is worth against a read from the drive

private:
    void learn(layer & l);
    void end_step();

    std::vector<layer> layers;
    int32_t n_expert = 0;
    int32_t n_on     = 0;

    double  price    = 0.01;  // the part of one word's answer in one layer that a drive read is worth
    double  avg      = 0;     // given up of late
    int32_t last_il  = -1;
    int64_t step_tokens = 0;
    double  step_lost   = 0;
    int64_t clock    = 0;     // tokens written

    // totals, for the log
    size_t  n_stood = 0, n_left_out = 0, n_waited = 0, n_ram_copied = 0, n_ram_stood = 0, n_behind = 0;
    double  sum_lost = 0, sum_match = 0, sum_raw = 0;
    bool    by_harm  = false;
    int64_t logged_at = 0;

    // scratch of choose()
    std::vector<double>  part, most, tok_lost, tok_part;
    std::vector<int32_t> miss;
    std::vector<uint8_t> kind;
};
