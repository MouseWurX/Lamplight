#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

// Lamplight 0625: see llama_input_sum
struct llama_input_sum_entry {
    std::string          weight;
    struct ggml_tensor * sums;
    int32_t              expert0;
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    bool     tree_gdn = false; // Lamplight 0260: tree rounds on delta-net layers (LLAMA_TREE_GDN=1)
    uint32_t draft_window = 0; // Lamplight 0266: a drafter's memory as a ring of this many positions (LLAMA_DRAFT_WINDOW)
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool qsa_rows;           // Lamplight 0444: Qwen 4 attends to the picked cells through row lists, not an n_kv-wide mask
    bool auto_fqr;
    bool no_perf;
    bool keep_expert_ids = false; // Lamplight: keep every layer's expert picks until the step ends
    // Lamplight: with keep_expert_ids, per layer a tensor that each step copies its picks into ([k, n_ubatch] i32,
    // nullptr for a layer without experts); the generation changes whenever they are made again
    struct ggml_tensor * const * expert_ids_keep = nullptr;
    // Lamplight 0551: what else is kept (llama_keep_trace; the picks' tensors then hold the busiest groups or heads), and
    // per layer the tensor for the values that go with them ([w, n_ubatch] f32, nullptr for none)
    int32_t keep_trace = 0;
    struct ggml_tensor * const * trace_vals_keep = nullptr;
    struct ggml_tensor * const * trace_scratch   = nullptr; // per layer, working memory of its device
    uint32_t expert_ids_keep_n   = 0;
    uint32_t expert_ids_keep_gen = 0;

    // Lamplight 0625 (llama_set_input_sums): the context's own list, nullptr for none; the generation changes with it
    const std::vector<struct llama_input_sum_entry> * input_sums = nullptr;
    uint32_t input_sums_gen = 0;

    // Lamplight: experts per word set live (llama_set_expert_used), one count per layer, 0 = the model's own.
    // Points into the context's own list; expert_used_gen changes with every change, so a graph is never reused across one.
    const uint32_t * expert_used     = nullptr;
    uint32_t         expert_used_n   = 0;
    uint32_t         expert_used_gen = 0;
    // Lamplight 0527 (LLAMA_MOE_FOCUS): what the graph does for it: count each expert's part of the answer, and leave the
    // stopped experts out of the picks
    bool moe_focus_measure = false;
    bool moe_focus_stop    = false;
    bool moe_standin       = false; // Lamplight 0608: the picks take the factors of the stand-ins
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    // Lamplight 0022 (LLAMA_MOE_CACHE_LEND): a decode of more tokens than this lends the MoE cache's card memory to
    // a bigger reading step (n_ubatch); 0 = off. The working memory is laid out for this many tokens while not lent.
    uint32_t moe_cache_lend_ub = 0;
    bool     moe_cache_lent    = false;
    // Lamplight 0023 (LLAMA_MOE_CACHE_LEND_BEHIND): the cache goes back behind the writing and is used again from
    // this many written tokens on (a fixed count, so the words don't depend on how fast the upload was); 0 = wait for it
    uint32_t moe_cache_lend_behind = 0;
    uint32_t moe_cache_fill_seen   = 0; // tokens decoded since the refill started
    // Lamplight 0024 (LLAMA_MOE_CACHE_READ_LAYERS): a decode of more tokens than this switches the cache to whole
    // layers for the read, and the first write of 32 tokens or fewer switches it back; 0 = off
    uint32_t moe_cache_read_ub = 0;
    // Lamplight 0048 (LLAMA_MOE_CACHE_BORROW): reading steps above the own step (-ub) borrow the coldest slots of the
    // MoE cache instead of owning working memory; n_ubatch becomes the biggest step that fits, up to the max step
    bool     moe_cache_borrow        = false;
    uint32_t moe_cache_borrow_own_ub = 0;
    uint32_t moe_cache_borrow_max_ub = 0;
    uint32_t window_ub = 0; // Lamplight 0643: the biggest step the sliding window has room for (0: any)
    ggml_backend_buffer_type_t moe_cache_borrow_real_buft = nullptr; // the card's own buffer type, if borrowing goes off

    // Lamplight 0025 (LLAMA_KQ_MASK_BUILD): make the attention mask in the graph from each cache cell's position and
    // each query word's position (a few MB) instead of filling the whole table on the processor and copying it over
    bool           kq_mask_build   = false;
    ggml_backend_t kq_mask_backend = nullptr; // the card that runs every attention layer, where the mask is made

    // Lamplight 0026 (LLAMA_KQ_MASK_POS): no mask table at all with flash attention: it reads each query word's
    // and each cache cell's position (ggml_flash_attn_ext_pos_mask_init) and works the mask out itself
    bool kq_mask_pos = false;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_attn; // Lamplight 0465: extract the input of the layer's attention instead of the layer input
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    uint32_t eval_tap = 0; // Lamplight 0549: see llama_set_eval_tap

    std::vector<int32_t> dfly_layers; // Lamplight 0492: layers whose picked cells a DFly guesser reads, empty = no guesser

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
