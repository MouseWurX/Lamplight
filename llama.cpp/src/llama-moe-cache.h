#pragma once

#include "ggml-backend.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct llama_model;
struct llama_adapter_lora;

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // Lamplight 0614: the drive tier and the RAM cache (0050, 0060), taken out of one cache and put into the next one of the
    // same brain (ram, emptied by the constructor). ram_take gives an empty one when there is no drive tier; the cache it is
    // taken from must not copy experts any more
    struct ram_tier;
    struct ram_free { void operator()(ram_tier * t) const; };
    using ram_ptr = std::unique_ptr<ram_tier, ram_free>;
    ram_ptr ram_take();

    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            bool ranked_fill = true, ram_ptr * ram = nullptr); // Lamplight 0634: false leaves out LLAMA_MOE_CACHE_RANKING's fill, use_put() comes next
    ~llama_moe_cache();

    // Lamplight 0634 chat-grow: how much each expert was used, taken out of one cache and put into the next one of the
    // same brain with another size. use_put also uploads the most used experts, as many as the new cache holds, so it
    // goes on where the old one was. Returns the experts and bytes uploaded
    struct use_counts {
        struct layer {
            std::vector<float>   crf;
            std::vector<int64_t> last_use;
            int64_t              clock = 0;
        };
        std::vector<layer> layers; // empty for a layer that isn't cached
    };
    use_counts use_take();
    std::pair<size_t, size_t> use_put(const use_counts & uses);
    // why this cache can't be made again at another size, nullptr if it can
    const char * remake_refuse() const;
    // the smallest size this cache can be made with and still hold the experts of one token in each of its groups
    size_t least_size() const;

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const;

    // Lamplight 0041 (LLAMA_MOE_LOOKAHEAD): where the graph of layer il writes its guess of layer il + 1's experts,
    // I32 [k, n_tokens] (top k of layer il + 1's router on layer il's expert input), nullptr if there is no look-ahead
    // Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_DEPTH): di picks the depth, layer il guesses layer il + get_guess_depth(di)
    ggml_tensor * get_guess(ggml_context * ctx, int32_t il, int64_t n_tokens, int32_t * k, int32_t di = 0) const;
    // Lamplight 0351 (LLAMA_MOE_ROUTE_AHEAD=1): host I32 [1, n_expert] for layer il, or nullptr; a get_rows of it with
    // the layer's early picks (made before the mixer) uploads their misses on a second stream while the mixer runs
    ggml_tensor * get_route_ahead_map(int32_t il, int64_t n_tokens) const;
    // the di-th depth of the look-ahead (ascending, 1 for 0041's), 0 past the last
    int32_t get_guess_depth(int32_t di) const;
    // the layer that layer il guesses at depth di: 0091's next layer in run order for depth 1, -1 if none
    int32_t guess_target(int32_t il, int32_t di) const;
    // Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_LEARN): the guess of depth di is the target's router on cur plus
    // mul_mat(b, mul_mat(a, cur)); for a one-word batch the graph copies cur to x and the plain router's scores to plain
    // (both nullptr otherwise). False if the guess has no learned part.
    struct guess_learn {
        ggml_tensor * a     = nullptr; // F32 [n_embd, rank]
        ggml_tensor * b     = nullptr; // F32 [rank, n_expert]
        ggml_tensor * plain = nullptr; // F32 [n_expert]
        ggml_tensor * x     = nullptr; // F32 [n_embd]
    };
    bool get_guess_learn(int32_t il, int32_t di, int64_t n_tokens, guess_learn * out) const;
    // Lamplight 0091: the layer that runs after layer il (a looped brain runs some layers more than once and not in
    // index order), -1 for the last
    int32_t next_layer(int32_t il) const;
    // Lamplight 0043 (LLAMA_MOE_STANDIN): for a one-word batch of layer il, where the graph copies the router scores
    // (F32 [n_expert, 1], what the gating reads; sigmoid: the gating is a sigmoid, else a softmax), nullptr if there are
    // no stand-ins. A graph that takes it must multiply the picks' weights by get_rows(get_standin_scale(il), slots).
    ggml_tensor * get_standin_scores(int32_t il, int64_t n_tokens, bool sigmoid) const;
    ggml_tensor * get_standin_scale(int32_t il) const;
    // Lamplight 0326 (LLAMA_MOE_STANDIN_HEAL): F32 [1, n_slots + n_zero] on the device, 1 for the slots a stand-in plays
    // in this word, 0 for the rest; nullptr without heal adapters or stand-ins. Read like get_standin_scale.
    ggml_tensor * get_standin_heal(int32_t il) const;
    // Lamplight 0326: F32 [1, n_slots + n_zero] on the device, 1 for the cached slots, 0 for the zero slots the processor's
    // misses read; nullptr if layer il has no zero slots. A LoRA of the card's part next to a CPU part is multiplied by
    // get_rows(get_own_mask(il), slots), so it leaves out the processor's picks.
    ggml_tensor * get_own_mask(int32_t il) const;
    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const;

    // Lamplight 0042 (LLAMA_MOE_DOORBELL): the doorbell between the card and the processor while writing.
    // doorbell_on: layer il rings it for a batch of n_tokens (the cache is full, misses go to the processor, small batch)
    bool doorbell_on(int32_t il, int64_t n_tokens, int64_t n_used, int64_t n_embd) const;
    // where the ring and the join run: the card if it rings itself (CUDA), else the processor backend cpu
    ggml_backend_t doorbell_backend(int32_t il, ggml_backend_t cpu) const;
    // ring: the slots of the picks (looked up in the mirror of the slot map) and the picks and cur handed to the processor
    ggml_tensor * doorbell_ring(ggml_context * ctx, int32_t il, ggml_tensor * cur, ggml_tensor * ids) const;
    // join: cached (the card's part) plus the processor's part, once the processor has answered
    ggml_tensor * doorbell_join(ggml_context * ctx, int32_t il, ggml_tensor * cached, ggml_tensor * slots) const;
    // the processor's part of layer il: if the cache has none for these sizes yet, build makes it in ctx from cur
    // (f32 [n_embd, 1, n_tokens]), ids (the picks) and cpu_ids (the picks the processor does, -1 for the others)
    using doorbell_build_t = std::function<ggml_tensor * (ggml_context * ctx, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * cpu_ids)>;
    void doorbell_side(int32_t il, int64_t n_tokens, int64_t n_used, const doorbell_build_t & build, bool round) const;
    // before each batch: waits for the card, brings in what the last word decided, makes the mirrors again and wakes
    // the processor's thread; true if the graphs made before must be made again (the doorbell went on or off)
    bool doorbell_between_words(int n_threads);

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // Lamplight 0366 (LLAMA_MOE_CACHE_IN_GRAPH=1, off unless set): the card plans the cache and copies its misses inside
    // the graph for small batches, with no stop at each cached layer.
    // in_graph_wanted: a graph of n_tokens tokens looks up this way (has_cb: the context has an eval callback)
    bool in_graph_wanted(int64_t n_tokens, bool has_cb) const;
    // the slots of the picks ids (I32 [n_used, n_tokens]) of layer il, nullptr if the layer is not cached; nodes gets
    // the nodes that must run on backend(il), in order. first: the first call of a new graph
    ggml_tensor * in_graph_lookup(ggml_context * ctx, bool first, int32_t il, ggml_tensor * ids, std::vector<ggml_tensor *> & nodes) const;
    // before each graph of a context with the cache: the side that looks up in it gets the cache's state
    void in_graph_sync(bool in_graph);
    // the host takes the state back (before the backends go)
    void in_graph_flush();
    // Lamplight 0423: the host experts move (onto the file's map and back): every read of them is finished first, and
    // the in-graph lookup (0366), which reads them at their pinned address, stands down until they are all home
    void host_experts_quiesce();
    void in_graph_pause(bool pause);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // Lamplight 0059: true if copy_experts would find expert e of w on the card now (in the cache or on the shelf)
    bool holds(const ggml_tensor * w, int64_t e) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // Lamplight 0022: lend() frees the device banks so prompt reading can use their memory (no graph may read the
    // cache until restore()); restore() allocates them again and uploads the experts each slot held, so the cache is
    // as it was. lend() returns false if the cache was already lent.
    bool lend();
    void restore();
    bool is_lent() const;

    // Lamplight 0023: like restore(), but the experts go up on a second stream in a thread while the caller goes on
    // without the cache (no slots, nothing copied from it) until finish_fill(), which waits for the upload and puts the
    // cache back in use, returning how long it waited (us). restore_behind() returns false if it had to restore() instead.
    bool    restore_behind();
    bool    is_filling() const;
    int64_t finish_fill();

    // Lamplight 0024: the read layout. begin_read_layout() fills the banks with as many whole layers as fit (expert e
    // in slot base + e) and gives big batches of those layers a fixed slot map, so they read on the card; the other
    // layers read the stock way. end_read_layout() puts the hot experts back as they were (uploaded again).
    int32_t begin_read_layout();
    void    end_read_layout();
    bool    is_reading() const;

    // Lamplight 0048 (LLAMA_MOE_CACHE_BORROW=1): borrowed reading. The card's working memory and the cache share one
    // region; graphs at a bigger reading step borrow the coldest slots of the cache's first bank (see the impl).
    bool borrow_on() const;
    // Lamplight 0299 grow-load: the expert weights only this cache reads, one expert at a time, waiting for each to
    // arrive (empty, with the reason in why, where something else could read them whole)
    std::set<const struct ggml_tensor *> grow_served(std::string & why) const;
    // Lamplight 0060: the RAM cache's copy of expert e of the expert tensor w, or nullptr when it has none (or is
    // off). A hit counts as a use. The bytes stay valid until the next MoE cache copy call. Main thread only.
    const void * ram_lookup(const struct ggml_tensor * w, int32_t e);
    // Lamplight 0382: with the drive tier on, bytes [offset, offset + size) of the expert tensor w (whole experts) go to
    // the same place in dst (the scheduler's layer copy): runs whose pages are in RAM from the map at once, the rest are
    // queued to be read from the drive, past the map, by drive_copy_flush. False (nothing done): the caller uploads.
    bool drive_copy(ggml_backend_t backend, const struct ggml_tensor * w, struct ggml_tensor * dst, size_t offset, size_t size);
    void drive_copy_flush(ggml_backend_t backend);
    // Lamplight 0386: the RAM cache (0060) resized while running. mib < 0 gives back up to -mib MiB (the least used
    // pieces first; waits for the cards first), mib > 0 takes up to mib MiB again (never past the size it was made
    // with), 0 only reads. False when there is no RAM cache. Main thread, between decodes.
    // Lamplight 0393: called (main thread) before the RAM cache gives RAM back mid-step, to wait for whatever else may
    // still copy from it (the context's second stream, 0067)
    void set_ram_drain(void (*fn)(void * user_data), void * user_data);
    bool ram_cache_resize(int64_t mib, int64_t * changed_mib, int64_t * now_mib, int64_t * max_mib);
    // Lamplight 0527 (LLAMA_MOE_FOCUS): bytes of one expert of layer il (0: the cache has none of the layer), and the bytes
    // of experts that can stay on the card and in the RAM cache together now (0 without the drive tier)
    size_t   focus_expert_bytes(int32_t il) const;
    size_t   focus_resident() const;
    uint64_t focus_fingerprint() const;
    bool     looped() const; // 0091: a layer runs an earlier layer's experts again
    // a new placement: of keep, the ones picked most stay in the card's slots and the others in the RAM cache, for as long
    // as anything else can go; a thread reads those that are nowhere yet. Between steps, with every card synchronized
    struct focus_expert { int32_t il; int32_t e; double picks; };
    void     focus_place(const std::vector<focus_expert> & keep);
    // Lamplight 0608 (LLAMA_MOE_STANDIN=score): who decides which misses of a small batch a loaded expert plays (nullptr:
    // nobody). It must outlive the cache or be taken back
    void     set_standin(class llama_moe_standin * s);
    // before each graph: whether it applies the factors of the stand-ins
    void     standin_run(bool on);
    // Lamplight 0067: true if copy() acts on this weight (a slot map's; it may then replace RAM cache entries)
    bool copies(const struct ggml_tensor * src) const;
    // the card whose working memory borrows (nullptr if off)
    ggml_backend_t borrow_backend() const;
    // the buffer type the scheduler must use for that card (buft itself if it is not that card's, or borrowing is off)
    ggml_backend_buffer_type_t borrow_buft(ggml_backend_buffer_type_t buft) const;
    // the most bytes the working memory may borrow past its own part
    size_t borrow_lendable() const;
    // makes the region with own bytes in front of the cache (again, only if it grew); false if borrowing went off
    bool borrow_setup(size_t own);
    size_t borrow_own() const;
    // the working memory the reading step needs at most (measured): a read lends that much at its first borrowed graph
    void borrow_set_step(size_t bytes);
    void borrow_off(); // Lamplight 0066
    // Lamplight 0065: with borrowed writing, a graph needing at most bytes (the own step) lends only what it needs
    void borrow_set_small(size_t bytes);
    // before a graph that uses peak bytes of the working memory (from its start): empties the slots it runs over
    void borrow_before_graph(size_t peak);

    // Lamplight 0511 (LLAMA_MOE_CACHE_SCRATCH=1, off unless set): the part of the card's working memory that only big
    // reading steps use holds more experts while writing. The last layers of the biggest group move into it, with slots of
    // their own; a graph that runs over it empties them, and they fill again as words are written. While reading, those
    // layers read as if they had no slots. From llama.cpp #33473 (ggml-org/llama.cpp, MIT)
    struct scratch_part {
        ggml_backend_buffer_t buf;
        size_t                off;
        size_t                size;
    };
    // the card that could lend its working memory to a cache of cache_size bytes, nullptr if off or something refuses it
    ggml_backend_t scratch_backend(size_t cache_size) const;
    // the working memory's free parts are the cache's until scratch_end(). Between them no graph may use those parts
    // unless scratch_lose() was called first
    // max_tokens: the biggest batch the parts were kept free of
    void scratch_begin(const std::vector<scratch_part> & parts, uint32_t max_tokens);
    // Lamplight 0515: the biggest batch, up to 32 tokens, that reads every cached layer from its slots. A bigger one copies
    // whole layers of the groups with too few slots into the working memory
    uint32_t scratch_fit_tokens() const;
    void scratch_end();
    bool scratch_on() const;
    // the biggest batch whose graph reads the lent slots
    uint32_t scratch_tokens() const;
    // while a graph is built: sets whether it reads the lent slots (a batch of n_tokens), and returns it
    bool scratch_build(int64_t n_tokens) const;
    // before a graph runs: whether it was built to read them
    void scratch_run(bool reads);
    // changes when graphs built before can't run any more
    uint64_t scratch_gen() const;
    // before something else uses the lent parts: the experts in them are gone
    void scratch_lose();

    // Lamplight 0049 (LLAMA_MOE_CACHE_TAIL=1): the shelf. The chat memory's cells past `keep` (rows of tensors, each
    // with size rows) hold evicted experts until the chat takes them back with tail_take(from, to); tail_lost() after
    // the chat memory was wiped. tail_wanted: asked for, and nothing here refuses it.
    bool tail_wanted() const;
    bool tail_attach(const std::vector<ggml_tensor *> & tensors, uint32_t size, uint32_t keep);
    void tail_take(uint32_t from, uint32_t to);
    void tail_lost();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// Lamplight 0326: LoRAs on expert weights and the MoE cache.
// The processor share with a LoRA loaded: on unless LLAMA_MOE_CACHE_LORA_SHARE=0 (then a LoRA turns the share off, as before).
bool llama_moe_lora_share_on();
// Heal adapters (Turbo only): LLAMA_MOE_STANDIN_HEAL=1 lets adapters whose GGUF says adapter.lora.moe_heal = true add their
// expert part only where a stand-in (LLAMA_MOE_STANDIN) plays a missed expert, at the missed expert's row; =all treats every
// adapter so. Without the key a flagged adapter's expert part adds nothing. 0 off, 1 flagged adapters, 2 all.
int  llama_moe_standin_heal_mode();
bool llama_moe_lora_is_heal(const struct llama_adapter_lora * adapter);

// Lamplight 0109 (LLAMA_MOE_REGISTER_RAM=1, off unless set): the brain map's expert tensors that stay in RAM are
// registered with the card (pinned in place), up to a RAM budget, so every upload from them is a real asynchronous copy
// at the link's speed instead of one staged through the driver's small buffer. Lossless: the same bytes go up.
// open() at context start, close() when it goes (after the cards finished); registered() says whether [p, p + n) lies
// wholly in registered memory (any thread). The registry is shared by every context of the same brain.
void llama_ram_register_open(const llama_model & model, const std::vector<ggml_backend_t> & backends);
void llama_ram_register_close(const llama_model & model, const std::vector<ggml_backend_t> & backends);
bool llama_ram_registered(const void * p, size_t n);
// bytes of RAM this program has registered with a card (0109). Windows counts them as the card's shared memory, so the
// spill watch (0175) takes them off (desktop 5070 Ti, Dec 13: 8576 MiB of registered experts read as a spill). Lamplight 0325.
size_t llama_ram_registered_bytes();
// Lamplight 0423: registered runs of a brain let go under the free line (the last first; the caller synchronized every
// backend and nothing reads them), so the trim can drop their pages, and registered again one run a call
size_t llama_ram_register_release(const llama_model & model, size_t bytes);
size_t llama_ram_register_take(const llama_model & model, size_t bytes);
void   llama_ram_register_state(const llama_model & model, size_t * reg_bytes, size_t * released_bytes, int32_t * n_runs, int32_t * n_released);
