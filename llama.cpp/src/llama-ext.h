#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Physical weight blocks, excluding MTP, for offload fitting. Repeated executions do not add weights.
LLAMA_API int32_t llama_model_n_layer_physical(const struct llama_model * model);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Lamplight 0260: tree rounds (guess trees verified in one pass, after FLYX's tree verification, enwove/flyx,
// Apache-2.0). Row idx of a tree round: up = -1 for its root (the round's anchor, attends like any row), up > 0 for a
// draft whose parent is the row `up` entries earlier; such a row sits one position below its parent and attends to
// the committed context, its ancestors and itself only (never a sibling). A round is the last entries of its
// sequence in the batch, of one sequence, parents before children. 0 (default): an ordinary row.
// Lamplight 0412: up <= -2 grows the round of an earlier batch: the row's parent is row -2 - up of the round, its rows
// counted in the order they were decoded (0: the root), one position up. Such rows are the only ones of their sequence in
// the batch, and nothing else of the sequence may be decoded in between; earlier rows are not run again. Only memories
// without recurrent or delta-net layers can (a drafter that grows its tree a depth at a time).
LLAMA_API bool llama_batch_ext_set_tree_up(struct llama_batch_ext * batch, int32_t idx, int32_t up);

// Lamplight 0260: after a decode with a tree round for seq_id, keep the rows `keep` (batch-relative indices into
// the round, 0 = its root, ascending, each the parent of the next: the accepted path) and drop the round's other
// rows from the memory. Returns false when the context can't (no round of seq_id in the last decode, or a memory
// kind that can't drop single rows, see llama_tree_supported).
LLAMA_API bool llama_tree_commit(struct llama_context * ctx, llama_seq_id seq_id, const int32_t * keep, int32_t n_keep);

// Lamplight 0260: 0 when this context can verify tree rounds, else a short reason (recurrent or delta-net layers,
// chat-memory tiers, ...); callers fall back to chains
LLAMA_API const char * llama_tree_unsupported(const struct llama_context * ctx);

// Lamplight 0412: whether later batches may grow an open tree round (up <= -2, see llama_batch_ext_set_tree_up)
LLAMA_API bool llama_tree_can_grow(const struct llama_context * ctx);

// Lamplight 0260: drop rows (batch indices of the last decode, e.g. a tree round's rejected rows) from the context's
// per-row outputs (logits, embeddings, layer inputs, the device copies drafters read); the remaining rows keep their
// order, so a reader that indexes the last batch by row sees the batch without them
LLAMA_API bool llama_tree_compact(struct llama_context * ctx, const int32_t * drop, int32_t n_drop);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// Lamplight 0492 dfly21: Hy4.1 flash's own guesser (DFly 2.1, GGUF architecture "dfly"). Its context needs the main brain's
// as llama_context_params::ctx_other and has no chat memory; decode and encode refuse it.

// on the main brain's context: from now on keep what this guesser reads (nullptr: stop). false if they don't fit together
LLAMA_API bool llama_set_dfly_guesser(struct llama_context * ctx_tgt, const struct llama_model * model_dft);

// the most guesses of one draft, 0 if the model is not a DFly guesser
LLAMA_API int32_t llama_model_dfly_n_draft_max(const struct llama_model * model);

// n_draft guesses for each of n_seqs chats, in one run. A chat goes on from the last word the main brain read, whose output
// it must have given; id_last[i] is the word after that one, not read yet
//   out  [n_draft*n_seqs]: the guesses chat by chat, LLAMA_TOKEN_NULL for a chat that can't be gone on from
//   conf [n_draft*n_seqs]: how likely the main brain takes each (1 if the guesser can't tell)
// returns 0 on success
LLAMA_API int32_t llama_dfly_draft(struct llama_context * ctx, const llama_seq_id * seq_ids, const llama_token * id_last,
        int32_t n_seqs, int32_t n_draft, llama_token * out, float * conf);

// Lamplight 0193: the reservation of the compute graphs that a setting asked for since the last one (a backend sampler,
// the nextn outputs), made now instead of at the next decode (a server: when it is loaded, not in its first request)
LLAMA_API void llama_reserve_pending(struct llama_context * ctx);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// Lamplight 0584: the window of a model whose layers all read the last n positions only (a standard sliding window), else 0
LLAMA_API int32_t llama_model_swa_window_all(const struct llama_model * model);

// Lamplight 0669 one-copy (LLAMA_ONE_COPY=1): the tensors of a brain's files that hold an earlier tensor's bytes again,
// repeated name -> first name; the loader gives both one memory where both would sit in the same place. Empty when off
LLAMA_API std::map<std::string, std::string> llama_model_file_repeats(const std::vector<std::string> & paths);
