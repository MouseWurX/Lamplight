#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>
#include <set>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    // c_out (may be NULL): set to the gate's lean c = x.r for every row at this place, or NULL when the place is off
    // Lamplight 0449: latch (may be NULL) = a per-token 0/1 mask [per, T] broadcast over the rows, see gate_latch
    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il, ggml_tensor ** c_out = nullptr,
                           ggml_tensor * latch = nullptr, int32_t per = 1, int32_t lstate = 1) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

    // Lamplight 0329 refusal-dial: a gated projection along one direction per place, set without a reload.
    // Place p = il + 1: p 0 is after the word lookup (il = -1), p 1 + il after layer il (il = n_layer is the MTP layer).
    // dirs = NULL turns it off. See llama_set_adapter_cvec_gate in llama.h.
    bool gate_set(
            const llama_model & model,
            const float * dirs,
            const float * scales,
            size_t n_place,
            int32_t n_embd,
            bool gated);

    // Lamplight 0440 refusal-gate-threshold: per place, only the lean above t is taken out:
    // if c > t, x -= s * (c - t) * r (whole: x -= s * c * r). thr = NULL (or every t 0) is the 0329 gate.
    // gate_set sets every t back to 0 and whole to false.
    bool gate_set_thresholds(const float * thr, size_t n_place, bool whole);

    // Lamplight 0449 refusal-gate-latch: in latch mode the gate changes nothing except in the rows of latched
    // sequences, which get the 0329 gate (x -= s * max(0, c) * r); the thresholds only count (see the gate stats).
    void gate_set_latch(bool on) { gate_latch = on; if (!on) { gate_latched.clear(); } }
    void gate_set_seq_latched(llama_seq_id seq, bool latched);
    bool gate_latch_on() const { return gate_on && gate_latch; }
    bool gate_seq_latched(llama_seq_id seq) const { return gate_latched.count(seq) > 0; }

    // Lamplight 0615 cvec-nano-dory: does anything (the control vector or the dial) act at il right now
    bool active(int il) const;

    // Lamplight 0616 cvec-refuse: the places (il + 1) the context's graphs pass through, noted while a graph is built.
    // A model type whose graph never calls build_cvec has none, and neither a control vector nor the dial can act on it
    void graph_place_note(int il) const { graph_places.insert(il + 1); }
    bool graph_place_has(int32_t place) const { return graph_places.count(place) > 0; }
    bool graph_place_any() const { return !graph_places.empty(); }

    bool  gate_is_on() const { return gate_on; }
    float gate_threshold(size_t p) const { return p < gate_thr.size() ? gate_thr[p] : 0.0f; }
    size_t gate_n_place() const { return gate_scale.size(); }

private:
    bool init(const llama_model & model);

    ggml_tensor * gate_apply(ggml_context * ctx, ggml_tensor * cur, int il, ggml_tensor ** c_out, ggml_tensor * latch, int32_t per,
                             int32_t lstate = 1) const;
    // Lamplight 0580: a latch threshold at the top (1e30) never decides there
    bool gate_never(size_t p) const { return gate_threshold(p) >= 1e30f; }
    bool gate_init(const llama_model & model, size_t n_place);

    mutable std::set<int32_t> graph_places; // Lamplight 0616

    bool gate_on    = false;
    bool gate_gated = true;
    std::vector<float>           gate_scale;   // per place, 0 = nothing there
    std::vector<float>           gate_thr;     // per place, Lamplight 0440: the lean the gate lets through
    bool                         gate_whole = false; // Lamplight 0440: once open, take out the whole lean
    bool                         gate_latch = false; // Lamplight 0449
    std::set<llama_seq_id>       gate_latched;       // Lamplight 0449: sequences that latched
    std::vector<ggml_tensor *>   gate_dir;     // per place: the unit direction r
    std::vector<ggml_tensor *>   gate_dir_s;   // per place: scale * r
    std::vector<ggml_context_ptr>        gate_ctxs;
    std::vector<ggml_backend_buffer_ptr> gate_bufs;

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_emask
//

// per-layer expert mask: 0 for experts that are on, -inf for experts that are off
struct llama_adapter_emask {
    ggml_tensor * tensor_for(int il) const;

    bool apply(const llama_model & model, const uint8_t * keep, size_t len);

private:
    bool init(const llama_model & model);

    bool active = false;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

using llama_adapter_emask_ptr = std::shared_ptr<llama_adapter_emask>;

//
// llama_adapter_dials
//

// Lamplight dials: per-layer multipliers for single experts, single attention heads, a layer's attention and a
// layer's feed-forward block. A tensor is only handed to the graph for the layers and kinds that have a dial set.
struct llama_adapter_dials {
    ggml_tensor * expert_for(int il) const { return get(expert, on_expert, il); } // [1, n_expert, 1]
    ggml_tensor * head_for  (int il) const { return get(head,   on_head,   il); } // [1, n_head, 1]
    ggml_tensor * attn_for  (int il) const { return get(attn,   on_attn,   il); } // [1]
    ggml_tensor * ffn_for   (int il) const { return get(ffn,    on_ffn,    il); } // [1]

    bool apply(const llama_model & model, const struct llama_dial * dials, size_t n);

private:
    bool init(const llama_model & model);

    static ggml_tensor * get(const std::vector<ggml_tensor *> & t, const std::vector<uint8_t> & on, int il) {
        return il >= 0 && (size_t) il < t.size() && (size_t) il < on.size() && on[il] ? t[il] : nullptr;
    }

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> expert, head, attn, ffn; // per layer
    std::vector<uint8_t> on_expert, on_head, on_attn, on_ffn;
};

using llama_adapter_dials_ptr = std::shared_ptr<llama_adapter_dials>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // Lamplight 0326: adapter.lora.moe_heal = true: a heal adapter, its expert part adds only where an expert stand-in
    // plays (LLAMA_MOE_STANDIN_HEAL, see llama_moe_lora_is_heal)
    bool moe_heal = false;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
