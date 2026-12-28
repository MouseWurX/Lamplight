#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

// Lamplight 0416: goes up when a layer starts or stops using its second copy (split, tiers, strata): graphs made before
// then read or write the wrong one
uint64_t llama_kv_cache_copies_gen();

//
// llama_kv_cache
//

// Lamplight 0039: what a tier looks like to the mask code
struct llama_kv_cache_tier_view {
    uint32_t window;
    uint32_t ring;
    const std::vector<llama_pos> * tag;
    bool sink = false; // Lamplight 0122: the chat's first `window` positions, at slot = position
};

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false);

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // Lamplight 0260: tree rounds
    const char * tree_unsupported() const override;
    bool tree_commit(llama_seq_id seq_id, const int32_t * keep, int32_t n_keep) override;
    // Lamplight 0260 / 0412: a tree round that is not committed yet, its rows in the order they were decoded (0: the
    // root). Later batches may add rows to it (llama_batch_ext_set_tree_up, up <= -2).
    struct tree_round {
        uint32_t              strm = 0;
        std::vector<uint32_t> cells;
        std::vector<int32_t>  parent; // the row each row continues, -1 for the root

        // the row that sits in this cell, -1 if none
        int32_t find(uint32_t cell) const {
            const auto it = std::find(cells.begin(), cells.end(), cell);
            return it == cells.end() ? -1 : (int32_t) (it - cells.begin());
        }
    };
    const tree_round * tree_round_get(llama_seq_id seq_id) const;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;

    // Lamplight 0025
    uint32_t       get_n_swa()    const { return n_swa; }
    llama_swa_type get_swa_type() const { return swa_type; }
    // Lamplight 0028: some cell may hold an M-RoPE picture place (see llama_kv_cells::get_has_ext_2d)
    bool get_has_ext_2d() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // Lamplight 0260: hide from each row of a tree round the round's rows that aren't its ancestors (after the plain
    // mask is filled)
    void set_input_tree_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    // Lamplight 0260: per sequence, its open tree round
    std::map<llama_seq_id, tree_round> tree_rounds;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;

        // Lamplight 0036 (LLAMA_KV_SPLIT): k and v are in RAM, and these hold a copy of the first split_hot cells
        // on the layer's card, plus one cell that takes the writes of the cells after them
        ggml_tensor * k_hot = nullptr;
        ggml_tensor * v_hot = nullptr;
        mutable bool  hot_stale = false; // something other than the split-aware attention wrote this layer

        // Lamplight 0252 (LLAMA_KV_STRATA): StrataFlux's low-bit copy of every cell's K and V on the layer's card
        // (Hadamard-turned like the cache), scanned in full; the most attended cells are then read exactly from RAM
        ggml_tensor * k_strata = nullptr;
        ggml_tensor * v_strata = nullptr;
        mutable bool  strata_stale = false; // the copy no longer matches the cache (a shift); the layer reads as 0036 does

        // Lamplight 0039 (LLAMA_KV_TIERS): rings with a sharper copy of the newest words, one per tier
        std::vector<ggml_tensor *> k_tier;
        std::vector<ggml_tensor *> v_tier;

        // Lamplight 0123 (LLAMA_KV_BODY): the sealed blocks, one record per (group of 128 words, KV head)
        ggml_tensor * body = nullptr;
    };

    // Lamplight 0039 (LLAMA_KV_TIERS): Progressive Memory. The cache keeps every word at its own type (-ctk/-ctv);
    // each tier keeps the newest `window` words again at a sharper type, in a ring of `ring` cells (slot = pos % ring).
    // Each word is written to every tier straight from full precision, so nothing is rounded twice.
    struct kv_tier {
        ggml_type type;
        uint32_t  window;
        uint32_t  ring;
        std::vector<llama_pos> tag; // the position each slot holds, -1 for none
        // Lamplight 0122 (LLAMA_KV_SINK): the sharp start. It holds the chat's FIRST `window` positions at slot =
        // position, not the newest; later words go to two spare slots never read (the batch's newest word to the
        // second, so a batch's overlay always has one real pair). Kept first, as the sharpest tier.
        bool      sink = false;
    };
    std::vector<kv_tier> tiers;      // sharpest first (the smallest window)
    uint32_t tier_slack = 0;         // the biggest batch whose words all keep their windows (ring - window)
    mutable uint32_t tiers_told = 0;
    void tiers_forget(llama_pos p0, llama_pos p1); // positions in [p0, p1) leave the tiers (p1 < 0: to the end)
    void tiers_forget_moved(llama_pos p0, llama_pos shift); // Lamplight 0122: words from p0 on moved by shift

    // Lamplight 0123 (LLAMA_KV_BODY): sealed blocks (SJ-KVaRN by JakeATX, after Huawei's KVarN). Words older than the
    // rings are sealed, 128 at a time, into records of 3 to 4 bits from a ring's copy; attention reads them from there.
    // The main cache is still written, so every word can always be read back from it (shifts, loads, cuts)
    struct kv_body_cfg {
        int      bits_k = 0, bits_v = 0, kind = 0, iters = 16;
        uint32_t G = 128;        // words per group
        uint32_t start = 0;      // the first position sealed (the sharp start keeps the ones before it)
        uint32_t src = 0;        // the ring the seal reads
        uint32_t n_groups = 0;   // room, in groups
        uint32_t D = 0, n_head_kv = 0;
        size_t   rec = 0;        // bytes per record
        uint32_t sealed = 0;     // groups [0, sealed) hold their words
        double   seal_ms = 0.0;  // time spent sealing, for the log
        uint64_t n_sealed = 0;
    };
    kv_body_cfg body;
    mutable std::vector<std::shared_ptr<void>> body_args; // the read op's settings, one per layer and side
    void body_forget(llama_pos p0); // groups holding positions from p0 on are dropped

    mutable bool split_writing = false; // set while the split-aware attention stores K and V
    mutable uint32_t split_told = 0;

    uint32_t split_hot = 0; // Lamplight 0036: cells kept on the card, 0 = no split
    void split_refresh();   // copies the first split_hot cells from RAM to the card (after a state read)

    // Lamplight 0252 (LLAMA_KV_STRATA): StrataFlux on top of the split
    struct kv_strata_cfg {
        ggml_type type   = GGML_TYPE_COUNT; // the copy's type, GGML_TYPE_COUNT = off
        uint32_t  denom  = 16;  // refine n_cold / denom cells per row and KV head ...
        uint32_t  kmin   = 32;  // ... at least this many ...
        uint32_t  kmax   = 256; // ... and at most this many
        uint32_t  recent = 64;  // the newest words a row always refines
        uint32_t  rows   = 16;  // batches up to this many rows use it; bigger ones read the RAM copy on the card (0036)
    };
    kv_strata_cfg strata;
    void strata_refresh(); // the copy made again from the cache in RAM (after a state read)
public:
    bool strata_on() const { return strata.type != GGML_TYPE_COUNT; }
    mutable int strata_card_ok = 0; // the card runs StrataFlux's ops on the copy's type: 0 not asked yet, 1 yes, -1 no
    const kv_strata_cfg & get_strata() const { return strata; }
    bool has_strata(int32_t il) const;
    void strata_mark_stale() const; // every layer's copy is stale (a K shift)
    // [D, n, H] view from cell c0 (copy or the cache in RAM), for ggml_get_rows with per-head cell lists
    ggml_tensor * get_kv_heads(ggml_context * ctx, int32_t il, uint32_t c0, uint32_t n, bool is_v, bool copy) const;
    ggml_tensor * cpy_kv_strata(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il, bool is_v) const;
    // F32 [n_kv, n_tokens]: per row, +1e4 for the newest words, 0 for other visible cells, -1 for cells it can't see
    void set_input_strata_prio(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t n_kv) const;

    uint32_t get_split_hot() const { return split_hot; }
    bool     has_split(int32_t il) const;
    ggml_tensor * get_k_hot(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * get_v_hot(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs_hot, int32_t il) const;
    ggml_tensor * cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs_hot, int32_t il) const;
    void set_input_idxs_hot(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    bool split_hot_used(const slot_info & sinfo) const; // some cell before split_hot is in use
    // true the first time a way of reading the split is used by this cache (for its log line)
    bool split_first(int mode) const { const bool f = !(split_told & (1u << mode)); split_told |= 1u << mode; return f; }
    void split_write_begin() const { split_writing = true; }
    void split_write_end()   const { split_writing = false; }

    // Lamplight 0123 (LLAMA_KV_BODY)
    bool body_on() const { return body.bits_k > 0; }
    bool has_body(int32_t il) const;
    // main_f16 [d*h, n_kv]: the cells whose words are sealed are replaced by the sealed copy
    ggml_tensor * body_read(ggml_context * ctx, ggml_tensor * main_f16, ggml_tensor * cell_pos, int32_t il, bool is_v) const;
    void set_input_body_pos(ggml_tensor * dst, uint32_t n_kv) const;
    bool body_due(const llama_ubatch & ubatch) const;      // groups to seal before this batch
    void body_seal(const llama_ubatch & ubatch, int n_threads); // the back ends must be done (synchronized)

    // Lamplight 0039 (LLAMA_KV_TIERS)
    uint32_t n_tiers() const { return (uint32_t) tiers.size(); }
    uint32_t tier_window(uint32_t t) const { return tiers[t].window; }
    uint32_t tier_ring(uint32_t t) const { return tiers[t].ring; }
    bool     tiers_fit(uint32_t n_tokens) const { return !tiers.empty() && n_tokens <= tier_slack; }
    bool     tiers_first(int mode) const { const bool f = !(tiers_told & (1u << mode)); tiers_told |= 1u << mode; return f; }
    bool     has_tiers(int32_t il) const;
    ggml_tensor * get_k_tier(ggml_context * ctx, int32_t il, uint32_t t) const;
    ggml_tensor * get_v_tier(ggml_context * ctx, int32_t il, uint32_t t) const;
    ggml_tensor * cpy_k_tier(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs, int32_t il, uint32_t t) const;
    ggml_tensor * cpy_v_tier(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs, int32_t il, uint32_t t) const;
    void set_input_tier_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t t) const;
    // one word (writing): the tier's own mask, and the main mask without the cells a tier holds
    void set_input_tier_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t t) const;
    void tiers_cut_main_mask(ggml_tensor * mask, const llama_ubatch * ubatch, uint32_t n_kv) const;
    // a batch (reading): for the newest `window` words, the tier slot and the cell it goes over
    void set_input_tier_fill(ggml_tensor * slots, ggml_tensor * cells_dst, const llama_ubatch * ubatch, uint32_t t, uint32_t n_kv) const;

    // Lamplight 0634 (LLAMA_KV_GROW)
    const char * grow_refuse(uint32_t n_max) const override;
    uint32_t grow_size() const override { return get_size(); }
    uint32_t grow_used() const override;
    uint32_t grow_last() const override;
    size_t   grow_bytes(uint32_t n) const override;
    bool     grow_to(uint32_t n) override;
    void     grow_ask(std::function<void(uint32_t need)> cb) override { grow_cb = std::move(cb); }
    bool     grow_shares() const override { return other != nullptr; }

    // Lamplight 0049 (LLAMA_MOE_CACHE_TAIL): the cells from tail_lim to the end are lent to the MoE cache while the
    // chat is short. take(from, to) is called before cells [from, to) are used again (the lender empties them and
    // writes zeros there); lost() when the whole cache was cleared (the lender forgets what it kept there).
    struct tail_hooks {
        std::function<void(uint32_t from, uint32_t to)> take;
        std::function<void()>                           lost;
    };
    const char * tail_refuse() const;                // why the tail can't be lent here, nullptr if it can
    std::vector<ggml_tensor *> tail_tensors() const; // the tensors whose rows past tail_lim are lent (one row per cell)
    void     tail_lend(uint32_t keep, uint32_t step, tail_hooks hooks);
    uint32_t get_tail_lim() const { return tail_lim; }
private:
    uint32_t   tail_lim  = 0; // 0: nothing lent
    uint32_t   tail_keep = 0;
    uint32_t   tail_step = 0;
    tail_hooks tail_cb;
    bool       tail_share = false; // layers share or reuse tensors, or another cache's cells
    bool tail_grow(uint32_t need); // cells up to need (padded) are the chat's again; false if all of them already are

    std::function<void(uint32_t need)> grow_cb; // Lamplight 0634
    bool grow_own = false; // Lamplight 0634: ctxs_bufs holds one buffer per layer, in the order of layers

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    // Lamplight 0025
    uint32_t       get_n_swa()    const;
    llama_swa_type get_swa_type() const;
    bool           get_has_ext_2d() const; // Lamplight 0028

    // Lamplight 0036
    uint32_t      get_split_hot() const;
    bool          has_split(int32_t il) const;
    bool          split_hot_used() const;
    bool          split_first(int mode) const;
    void          split_write_begin() const;
    void          split_write_end() const;
    ggml_tensor * get_k_hot(ggml_context * ctx, int32_t il, uint32_t n) const;
    ggml_tensor * get_v_hot(ggml_context * ctx, int32_t il, uint32_t n) const;
    ggml_tensor * cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs_hot, int32_t il) const;
    ggml_tensor * cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs_hot, int32_t il) const;
    ggml_tensor * build_input_idxs_hot(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void          set_input_idxs_hot(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void          set_input_strata_prio(ggml_tensor * dst, const llama_ubatch * ubatch) const; // Lamplight 0252

    // Lamplight 0039
    const llama_kv_cache * get_kv() const { return kv; }

    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
