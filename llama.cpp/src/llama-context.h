#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-dfly.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-live-guard.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <set>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
class llama_moe_focus;
struct llama_expert_prefetch; // Lamplight 0019
struct llama_pinned_upload;   // Lamplight 0057
struct llama_stream_ahead;    // Lamplight 0059
struct llama_prompt_prefetch; // Lamplight 0344

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();
    void synchronize_sampling();

    const llama_model   & get_model()   const;
    void prefetch_prompt(const llama_token * tokens, int32_t n_tokens, int32_t i0); // Lamplight 0344
    llama_moe_cache * moe_cache_get() const; // Lamplight 0386
    const llama_moe_focus * moe_focus_get() const { return moe_focus.get(); } // Lamplight 0527
    void moe_focus_pause(bool pause) { moe_focus_paused = pause; } // Lamplight 0540
    void stream_ahead_drain();              // Lamplight 0386
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;

    // Lamplight 0175: the live guard, made at the first use (nullptr when LLAMA_LIVE_GUARD is not set)
    llama_live_guard *       guard();
    const llama_live_guard * guard_if_made() const { return live_guard.get(); }
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);
    void set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);
    bool set_eval_tap(uint32_t what);
    void set_input_sums(const llama_input_sum * list, size_t n); // Lamplight 0625
    int64_t get_eval_tap_hidden() const;
    void sched_set_eval(); // the callback and the tap of cparams, on the scheduler of now
    void set_keep_expert_ids(bool keep);
    bool set_keep_trace(int32_t what); // Lamplight 0551
    int32_t get_kept_trace_values(int32_t il, const float ** values, int32_t * k);
    void    get_kept_trace_shape(int32_t * n_width, int32_t * n_group) const;
    int32_t get_kept_expert_ids(int32_t il, const int32_t ** ids, int32_t * k);
    void clear_kept_expert_ids();
    void get_tensors(ggml_tensor * const * ts, void * const * dsts, const size_t * sizes, int32_t n);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    // Lamplight 0260: drop rows of the last decoded batch (a tree round's rejected rows) from every per-row output,
    // so the outputs read as if only the other rows had been decoded, in the same order
    bool tree_compact(const int32_t * drop, int32_t n_drop);

    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // Lamplight 0329 refusal-dial
    bool has_adapter_cvec_place(int32_t place); // Lamplight 0616

    bool set_adapter_cvec_gate(
            const float * dirs,
            const float * scales,
                 size_t   n_place,
                int32_t   n_embd,
                   bool   gated);

    // Lamplight 0440 refusal-gate-threshold
    bool set_adapter_cvec_gate_thresholds(const float * thr, size_t n_place, bool whole);
    int32_t get_adapter_cvec_gate_stats(llama_seq_id seq, int64_t * n_tok, int64_t * n_open,
                                        int64_t * open_place, float * c_max, size_t n_place) const;
    void reset_adapter_cvec_gate_stats(llama_seq_id seq);
    // Lamplight 0449 refusal-gate-latch
    void set_adapter_cvec_gate_latch(bool on);
    void set_adapter_cvec_gate_seq_latched(llama_seq_id seq, bool latched);
    llama_pos get_adapter_cvec_gate_first_open(llama_seq_id seq, llama_pos from, int32_t * place) const;

    bool set_expert_mask(const uint8_t * keep, size_t len);

    int32_t set_expert_used(const int32_t * used, size_t n);
    int32_t get_expert_used(int32_t il) const;

    bool set_dials(const struct llama_dial * d, size_t n);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    // Lamplight 0492 dfly21, see llama-ext.h
    bool    set_dfly_guesser(const llama_model * model_dft);
    int32_t dfly_draft(const llama_seq_id * seq_ids, const llama_token * id_last, int32_t n_seqs, int32_t n_draft, llama_token * out, float * conf);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // Lamplight 0398 grad-stats (llama-context-grad.cpp)
    int32_t grad_init();
    int32_t grad_stats(const llama_token * tokens, const llama_token * labels, const float * weights, int32_t n_tokens,
            uint64_t sample_seed, float * loss, llama_grad_stats_callback cb, void * user_data);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs, bool sampled_ids = false, bool sampled_probs = false);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // Lamplight 0440 refusal-gate-threshold: per sequence, what the refusal gate did since the last reset
    // Kept by position, so a position run again (a guessed word checked again, a word thrown away and replaced)
    // counts once, as its last run; positions past the sequence's end (thrown-away guesses) are left out when read.
    struct gate_seq_stats {
        std::vector<uint8_t>  seen;      // per position: went through the gate
        std::vector<uint64_t> open;      // per position: one bit per place where the gate opened (n_words each)
        std::vector<float>    c_max;     // per place: the highest lean seen (thrown-away guesses included)
        size_t n_words = 0;
    };
    std::map<llama_seq_id, gate_seq_stats> gate_stats;
    std::vector<float> gate_buf;
    void gate_count(const llm_graph_result * res, const llama_ubatch & ubatch);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;
    uint32_t graph_max_nodes_plain() const; // Lamplight 0551: without a trace

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);
    void set_sampler_keep_logits(llama_seq_id seq_id, bool keep); // Lamplight 0271

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_emask_ptr emask;

    // Lamplight: experts per word set live, one per layer (0 = the model's own), empty = none set;
    // and how many experts the expert mask keeps in each layer, empty = all
    std::vector<uint32_t> expert_used_live;
    std::vector<uint32_t> emask_n_keep;
    llama_adapter_dials_ptr dials;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;
    std::unique_ptr<llama_moe_focus> moe_focus; // Lamplight 0527, nullptr unless LLAMA_MOE_FOCUS=1
    bool moe_focus_paused = false;              // Lamplight 0540
    // Lamplight 0175: the live guard (LLAMA_LIVE_GUARD=1), made at the first use
    std::unique_ptr<llama_live_guard> live_guard;
public:
    // Lamplight 0287: GUPPI's step tuner reads prompts at this step (0 = the step the context was made with); never
    // bigger than that step, so the working memory set aside for it holds
    uint32_t step_use = 0;
private:
    // Lamplight 0072: set when LLAMA_MOE_CACHE_FILL grew the cache; the first reserve checks the working memory fits
    size_t moe_cache_fill_asked = 0;
    size_t moe_cache_fill_spare = 0;
    // Lamplight 0511: see moe_scratch_drop in llama-context.cpp
    size_t         moe_scratch_from    = 0; // small batches use less of the card's working memory than this
    uint64_t       moe_scratch_buffers = 0; // the working memory the slots lie in
    int            moe_scratch_tries   = 0; // how many more times a small batch may need more than was kept
    // Lamplight 0515: what batches of up to 32 tokens need, when less was kept (from) for smaller ones only, and how often
    // batches between the two emptied the slots
    size_t         moe_scratch_from_32 = 0;
    uint32_t       moe_scratch_tokens  = 32; // the biggest batch from was measured with
    uint32_t       moe_scratch_lent_tokens = 0; // the biggest batch that read the lent slots, also after they were given back
    int            moe_scratch_between = 0;
    void           moe_scratch_drop();
    ggml_backend_t moe_scratch_backend(size_t cache_size) const;
    size_t         moe_scratch_measure(uint32_t n_tokens, uint32_t n_seqs, const llama_memory_context_i * mctx);
    void           moe_scratch_begin(size_t from);
    bool           moe_scratch_before_graph(uint32_t n_tokens); // false: the graph must be made again without the lent slots
    bool   moe_cache_fill_check = false;

    // Lamplight 0634 chat-grow (LLAMA_KV_GROW=1): the chat memory starts with fewer cells than n_ctx and grows on the card
    // when the chat needs them. What it takes comes out of the expert cache, which is made again smaller and gets its most
    // used experts back. See grow_to in llama-context.cpp
    uint32_t grow_max     = 0; // cells it may reach (n_ctx), 0: the size is fixed
    uint32_t grow_first   = 0; // cells it was made with; it never gets smaller
    uint32_t grow_step    = 0; // it grows by multiples of this
    uint32_t grow_refused = 0; // the smallest size there was no room for
    size_t   grow_have    = 0; // card memory that the expert cache, the chat memories and the working memories share
    size_t   grow_family  = 0; // how many contexts were counted in it
    size_t   grow_cache_min = 0; // the cache doesn't get smaller than this
    size_t   grow_work    = 0; // while growing: the working memory this context may use before the cache gets smaller
    bool     grow_moving  = false;
    bool     grow_probe  = false; // 0637: sched_reserve only measures the working memory
    size_t   grow_probed = 0;     // and this is what it found
    std::map<uint32_t, size_t> grow_works; // the working memories as they were at each size
    void     grow_make_whole(const llama_context_params & params);
    llama_context * grow_root();
    size_t   card_work() const; // the card's part of this context's working memory
    void     moe_cache_make(bool ranked_fill);
    llama_moe_cache::ram_ptr grow_ram; // 0614: while it grows: the drive tier and the RAM cache, between two caches
    void     moe_cache_drop();         // the cache goes, those two stay in grow_ram
public:
    // room for n_cells tokens in all chats together; shrink: also get smaller if fewer are enough
    bool     grow_room(uint32_t n_cells, bool shrink);
    bool     grow_on() const { return grow_max > 0; }
    uint32_t grow_cells() const { return grow_max > 0 ? memory->grow_size() : cparams.n_ctx; }
private:
    bool     grow_to(uint32_t n_cells);

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        bool outputs_ready = false;
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;
        std::set<llama_seq_id> keep_logits; // Lamplight 0271: sequences whose raw logits are copied too

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers
    uint32_t tree_n_rows = 0;        // Lamplight 0260: rows of the last decoded batch

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    // Lamplight 0492 dfly21: on the main brain's context what its guesser reads, on the guesser's the step it runs
    llama_dfly_rows                  dfly_rows;
    std::unique_ptr<llama_dfly_step> dfly_step;

    void dfly_capture(const llm_graph_result * res, const llama_ubatch & ubatch);

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    // Lamplight 0466 share-work (LLAMA_SHARE_COMPUTE_BUFFERS=1): a guesser's context (its parent is the main brain's) runs its
    // graphs in the parent's compute buffers: the two never compute at the same time
    llama_context *              ctx_parent   = nullptr; // llama_context_params::ctx_other
    std::vector<llama_context *> ctx_children;           // the contexts with this one as their parent
    llama_context *              share_last   = nullptr; // on the parent: who used the buffers last
    bool                         sched_child  = false;   // `sched` lies in the parent's compute buffers
    bool                         ctx_listed   = false;   // in the parent's ctx_children (from the end of the constructor on)
    bool                         share_failed = false;   // a graph didn't fit in them: this context has its own from then on

    bool sched_new_child(const sched_params & params); // false: this context needs its own buffers
    void sched_unshare();                              // from the parent's buffers to its own
    void sched_children_drop();                        // the compute buffers go: the children make their graphs again
    void share_sync();                                 // before this context uses the buffers: the one that used them last is done

    bool sched_need_reserve = true;
    bool layer_inp_changed  = false; // Lamplight 0568: only the layer inputs kept for a guesser changed since the last reserve

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // Lamplight 0019: the next layer's experts copied to the card while this layer works (LLAMA_PREFETCH_EXPERTS=1)
    std::unique_ptr<llama_expert_prefetch> expert_prefetch;
    bool expert_prefetch_tried = false;

    // Lamplight 0057: long reads' uploads from RAM through a pinned ring, copied by threads (LLAMA_MOE_PINNED_UPLOAD=1)
    std::unique_ptr<llama_pinned_upload> pinned_upload;
    void free_upload_rings(); // Lamplight 0339: ~llama_context frees the rings before the backends
    bool pinned_upload_tried = false;
    bool ram_registered_open = false; // Lamplight 0109
    // Lamplight 0059: on a long read, the layer's other expert weights go up on a second stream while this one computes
    std::unique_ptr<llama_stream_ahead> stream_ahead;
    // Lamplight 0344: the word table's rows for the prompt being read, read in by background threads (LLAMA_PROMPT_PREFETCH=1)
    std::unique_ptr<llama_prompt_prefetch> prompt_prefetch;
    bool stream_ahead_tried = false;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // Lamplight: the kept expert picks (see llama_set_keep_expert_ids). Per device one tensor [k_max, n_slots, n_ubatch]
    // holds every layer's picks of a micro-batch token-major, so the first n tokens of all its layers are one block,
    // copied to pinned host memory with a single async copy per micro-batch and sorted into layers when read.
    struct ids_keep_state {
        struct device {
            ggml_backend_t            backend = nullptr;
            ggml_tensor             * big     = nullptr;
            ggml_tensor             * scratch = nullptr;  // Lamplight 0551: what one layer needs to work its numbers out
            int32_t                   k_max   = 0;
            int32_t                   n_slots = 0;
            ggml_backend_buffer_ptr   stage_buf;          // pinned when the device has a host buffer type
            std::vector<int32_t>      stage_vec;          // otherwise
            int32_t                 * stage   = nullptr;
            size_t                    stage_n = 0;        // ints
            size_t                    stage_at = 0;       // ints queued so far
        };
        struct pending {
            int32_t dev = -1;      // a block in that device's stage
            size_t  at  = 0;       // where in the stage
            std::vector<std::array<int32_t, 3>> layers; // a stage block's layers: {il, k, n}
        };
        std::vector<ggml_context_ptr>        ctxs;
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::vector<device>                  devs;
        std::vector<ggml_tensor *>           t;       // per layer, a [k_alloc, n_ubatch] view into its device's tensor
        std::vector<ggml_tensor *>           scratch; // per layer, its device's
        std::vector<int32_t>                 dev_of;  // per layer
        std::vector<int32_t>                 slot;    // per layer, its place among its device's layers
        std::vector<int32_t>                 k_alloc;
        uint32_t                             n_ubatch = 0;
        uint32_t                             n_batch  = 0;
        std::vector<pending>                 queued;  // in the order computed
        std::vector<std::vector<int32_t>>    host;    // per layer, the picks read since the last clear
        std::vector<int32_t>                 k;       // per layer, picks per token in host (0 = none yet)
        std::vector<uint8_t>                 bad;     // per layer
    };
    ids_keep_state ids_keep;
    // Lamplight 0551: the numbers that go with the picks, kept the same way; the 32 bits of each are a float
    ids_keep_state vals_keep;
    std::vector<float> vals_out;               // what get_kept_trace_values last gave
    std::vector<std::array<int32_t, 2>> trace_shape; // per layer, the values it has for a token and the groups they are cut into
    void keep_trace_use(int32_t what);
    std::vector<llama_input_sum_entry> input_sums; // Lamplight 0625: what cparams.input_sums points to
    bool keep_make(ids_keep_state & st, const std::vector<int32_t> & need, const std::vector<size_t> & scratch, enum ggml_type type, const char * name);
    bool ids_keep_ensure();                    // (re)make the kept tensors when missing or too small
    void ids_keep_room(uint32_t n_tokens);     // sort what is queued first if the stages can't take n_tokens more
    void ids_keep_read(const llm_graph_result * res);
    void keep_read(ids_keep_state & st, const std::vector<std::array<int32_t, 3>> & kept);
    static void keep_sort(ids_keep_state & st);
    void ids_keep_drain();                     // wait, then sort every queued block into the layers

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;
    uint64_t gf_res_prev_gen = 0; // Lamplight 0466: the compute buffers it was allocated in

    // Lamplight 0416 graph-slots (LLAMA_GRAPH_SLOTS=N): the last N small graphs stay ready, each with a scheduler of its
    // own in the compute buffers of `sched`, so guess-ahead rounds and chats of changing sizes don't rebuild them
    struct graph_slot {
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
        size_t   max_nodes = 0;
        bool     ready     = false;
        uint64_t gen       = 0; // the compute buffers it was allocated in
        uint64_t gen_kv    = 0; // llama_kv_cache_copies_gen when it was made
        uint32_t n_tokens  = 0;
        int32_t  n_outputs = 0;
        uint64_t used      = 0;
    };
    std::vector<graph_slot> graph_slots;
    graph_slot * graph_slot_active = nullptr; // the slot of the last graph, none: `sched`
    bool     graph_slots_blocked   = false;   // the doorbell (0042) rings for one live graph only
    uint32_t graph_slots_tokens    = 16;      // the biggest batch that takes one
    uint64_t graph_slots_clock     = 0;
    size_t   graph_nodes_reserved  = 0;
    int64_t  graph_times_every     = 0;       // LLAMA_GRAPH_TIMES=N
    struct graph_time { int64_t n = 0, n_built = 0, us_build = 0, us_run = 0; };
    std::map<uint32_t, graph_time> graph_times; // by tokens a batch

    bool graph_slots_usable(const llama_ubatch & ubatch) const;
    llm_graph_result * graph_slot_get(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx);
    void graph_slots_drop();
    // the scheduler of the last graph
    ggml_backend_sched_t sched_last() const { return graph_slot_active ? graph_slot_active->sched.get() : sched.get(); }

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
