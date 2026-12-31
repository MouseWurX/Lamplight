#include "llama-moe-cache.h"
#include "llama-moe-standin.h"
#include "llama-load-stream.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-mmap.h"
#include "llama-adapter.h"
#include "llama-grow.h"

#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <tuple>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2 // QueryWorkingSetEx from kernel32, no psapi.lib
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/mman.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include <unistd.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    // Lamplight 0091: a layer that runs the same experts as an earlier layer (a looped brain such as Inkling 2 Mini
    // runs its middle layers several times with one set of weights) is keyed by that earlier layer, its physical
    // layer: one slot, one slot map and one clock per physical expert, shared by every pass. Empty: each layer is its own
    std::vector<int32_t> phys;
    int32_t P(int32_t il) const { return il >= 0 && il < (int32_t) phys.size() ? phys[il] : il; }

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<int32_t> learned; // Lamplight 0031
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token
    // Lamplight 0106: slots a deeper look-ahead is still filling on the second stream, for a layer not reached yet;
    // no plan may take them until that layer waits for them
    std::vector<uint8_t> busy; // [n_slots]
    int32_t n_busy = 0;

    // Lamplight 0107 (LLAMA_MOE_CACHE_ORDER=lfru): LFRU, after colibri and Strata-HotRod (both MIT). Two segments in
    // recency order: a slot comes in on probation; a second use while there moves it to the protected segment, which
    // holds at most lf_cap slots (the least recent one there goes back to probation). The victim is the least used
    // (decayed CRF) of the lf_window least recent probation slots, or of the protected ones if probation has none free.
    bool lf_on = false;
    int32_t lf_window = 16;
    int32_t lf_cap = 0;
    std::vector<int32_t> lf_prev, lf_next, lf_key; // [n_slots]; lf_key: the key the slot held when last seen, -1 empty
    std::vector<int8_t>  lf_seg;                   // 0 probation, 1 protected
    int32_t lf_head[2] = { -1, -1 }, lf_tail[2] = { -1, -1 }, lf_n[2] = { 0, 0 };
    size_t  lf_promoted = 0, lf_demoted = 0;

    void lf_init(float protect, int32_t window) {
        lf_on     = true;
        lf_window = window;
        lf_cap    = std::max<int32_t>(0, (int32_t) (protect*n_slots));
        lf_prev.assign(n_slots, -1);
        lf_next.assign(n_slots, -1);
        lf_key.assign(n_slots, -1);
        lf_seg.assign(n_slots, 0);
        lf_head[0] = lf_tail[0] = lf_head[1] = lf_tail[1] = -1;
        lf_n[0] = lf_n[1] = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            lf_push(s, 0, true);
        }
    }
    void lf_unlink(int32_t s) {
        const int g = lf_seg[s];
        if (lf_prev[s] >= 0) { lf_next[lf_prev[s]] = lf_next[s]; } else { lf_head[g] = lf_next[s]; }
        if (lf_next[s] >= 0) { lf_prev[lf_next[s]] = lf_prev[s]; } else { lf_tail[g] = lf_prev[s]; }
        lf_prev[s] = lf_next[s] = -1;
        lf_n[g]--;
    }
    // to the most recent end of segment g (at_tail), or its least recent end
    void lf_push(int32_t s, int g, bool at_tail) {
        lf_seg[s] = (int8_t) g;
        if (at_tail) {
            lf_prev[s] = lf_tail[g];
            lf_next[s] = -1;
            if (lf_tail[g] >= 0) { lf_next[lf_tail[g]] = s; } else { lf_head[g] = s; }
            lf_tail[g] = s;
        } else {
            lf_prev[s] = -1;
            lf_next[s] = lf_head[g];
            if (lf_head[g] >= 0) { lf_prev[lf_head[g]] = s; } else { lf_tail[g] = s; }
            lf_head[g] = s;
        }
        lf_n[g]++;
    }
    // slot s was just used (move): a new expert comes in on probation, a second use moves it to the protected segment
    void lf_touch(int32_t s) {
        if (lf_key[s] != key_of[s]) {
            lf_key[s] = key_of[s];
            lf_unlink(s);
            lf_push(s, 0, true);
            return;
        }
        lf_unlink(s);
        if (lf_seg[s] == 0 && lf_cap > 0) {
            lf_promoted++;
        }
        lf_push(s, lf_cap > 0 ? 1 : 0, true);
        while (lf_n[1] > lf_cap) {
            const int32_t x = lf_head[1];
            lf_unlink(x);
            lf_push(x, 0, true);
            lf_demoted++;
        }
    }
    // slot s is empty now (move_head): first in line
    void lf_empty(int32_t s) {
        lf_key[s] = -1;
        lf_unlink(s);
        lf_push(s, 0, false);
    }
    int32_t lf_victim(int32_t il) const {
        for (int g = 0; g < 2; ++g) {
            int32_t best = -1;
            float best_crf = 0.0f;
            int32_t n = 0;
            for (int32_t s = lf_head[g]; s >= 0 && n < lf_window; s = lf_next[s]) {
                if (s < lent_below || busy[s] || is_selected(il, key_of[s])) {
                    continue;
                }
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s; // an empty slot
                }
                n++;
                const float c = decayed_crf(key_layer(key), key);
                if (best < 0 || c < best_crf) {
                    best = s;
                    best_crf = c;
                }
            }
            if (best >= 0) {
                return best;
            }
        }
        return -1;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        busy.assign(n_slots, 0);
        n_busy = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        if (lf_on) {
            lf_touch(s); // Lamplight 0107
        }
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // Lamplight 0063: slots below this are lent to the working memory of the graph running now (borrowed reading):
    // nothing may be filled into them until it is done
    int32_t lent_below = 0;

    // Lamplight 0048: slot s, now empty, to the least recently used end of list c, so victim() takes it first
    void move_head(int32_t s, int c) {
        if (lf_on) {
            lf_empty(s); // Lamplight 0107
        }
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return P(il)*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    // Lamplight 0106: an expert the look-ahead (0041) put in a slot but no word used yet has a CRF of 0; log2(0) made
    // the class negative, and putting it back after an in-place long read (0069) wrote outside the lists (a crash)
    // Lamplight 0366: the exact floor (ilogb), as the device's plan reads it from the float's exponent; log2 rounded
    // some CRFs just below 2^c up to class c
    int class_of(int32_t key) const {
        return crf[key] >= 1.0f ? std::min(n_class - 1, (int) std::ilogb(crf[key])) : 0;
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[P(il)] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[P(il)];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != P(il)) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // Lamplight 0527: per key, 1 for the experts that matter and are picked most: they stay in their slots while any
    // other slot can go. Empty: no such experts
    std::vector<uint8_t> home;

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il, bool keep_home) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (s < lent_below) {
                continue; // 0063: the graph running now keeps its working memory there
            }
            if (busy[s]) {
                continue; // 0106: still going up for a later layer
            }
            if (keep_home && key_of[s] >= 0 && home[key_of[s]]) {
                continue;
            }
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        if (!home.empty()) {
            if (const int32_t s = victim(il, true); s >= 0) {
                return s;
            }
        } else if (lf_on) {
            if (const int32_t s = lf_victim(il); s >= 0) {
                return s; // Lamplight 0107
            }
        }
        const int32_t res = victim(il, false);
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    int32_t victim(int32_t il, bool keep_home) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il, keep_home);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
        int32_t old = -1; // Lamplight 0049: the key the slot held before, -1 if it was empty
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, size_t n_learn = 0, float learn_margin = 2.0f,
            size_t * n_learned = nullptr) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // Lamplight 0031 (LLAMA_MOE_CACHE_LEARN): up to n_learn misses that are used clearly more than the expert they
        // would replace (CRF at least learn_margin times the victim's, decayed) enter the cache even when the misses go to
        // the CPU, so a cache filled from a ranking follows the chat. Taken out before the CPU share is applied.
        learned.clear();
        if (n_learn > 0 && n_filled == n_slots && !misses.empty()) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a > crf_b : a < b;
            });
            for (size_t i = 0; i < misses.size() && learned.size() < n_learn; ) {
                const int32_t s = victim(il);
                const int32_t vk = key_of[s];
                const float   vc = vk < 0 ? 0.0f : decayed_crf(key_layer(vk), vk);
                if (crf[make_key(il, misses[i])] < learn_margin*vc) {
                    break; // sorted: the others are used even less
                }
                learned.push_back(misses[i]);
                misses.erase(misses.begin() + i);
                // take the victim's place right away, so the next candidate is compared with the next victim
                if (vk >= 0) {
                    slot_map[key_layer(vk)][key_expert(vk)] = empty;
                }
                const int32_t key = make_key(il, learned.back());
                key_of[s] = key;
                slots[learned.back()] = s;
                move(s, class_of(key));
                fills.push_back({ learned.back(), s, vk });
            }
            if (n_learned) {
                *n_learned += learned.size();
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            const int32_t old = key_of[s];
            if (old >= 0) {
                slot_map[key_layer(old)][key_expert(old)] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s, old });
        }
        // Lamplight 0210 (ik_llama.cpp #3015): with LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1 only the physical layer's own visit
        // moves its clock, so a looped layer ages its experts once a word, like any other layer, not once per pass
        if (!loop_tick_once() || P(il) == il) {
            clock[P(il)] += n_tokens;
        }
        return true;
    }

    static bool loop_tick_once() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_MOE_CACHE_LOOP_TICK_ONCE");
            return e != nullptr && atoi(e) != 0;
        }();
        return on;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t ig_read = -1;               // Lamplight 0511: a layer lent to the working memory: the group big reading steps use
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        // Lamplight 0185 (upstream #33133): experts selected per token, set when a graph asks for the slot map; the lookup's
        // ids can be the scheduler's copy (experts selected on another backend), which has no source to read the shape from
        mutable int32_t n_used = 0;
        int64_t  learn_tokens = 0;          // Lamplight 0031: tokens since this layer last let a miss into the cache
        // Lamplight 0041: I32 [la_k, max_batch] on the device, the guessed experts of this layer; Lamplight 0106:
        // guess[di] is the guess made la_depth[di] layers before (0041's is guess[0], one layer before)
        ggml_tensor * guess[3] = { nullptr, nullptr, nullptr };
        mutable bool guessed[3] = { false, false, false }; // Lamplight 0539: a graph was built that writes guess[di]
        // Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_LEARN): this layer as a source: per depth, the learned correction's
        // A (F32 [n_embd, rank]) and B (F32 [rank, n_expert]), and where a one-word batch copies the plain guess's scores
        // (F32 [n_expert]); and its expert input (F32 [n_embd])
        ggml_tensor * ll_a[3] = { nullptr, nullptr, nullptr };
        ggml_tensor * ll_b[3] = { nullptr, nullptr, nullptr };
        ggml_tensor * ll_plain[3] = { nullptr, nullptr, nullptr };
        ggml_tensor * ll_x = nullptr;
        ggml_tensor * db_map = nullptr;     // Lamplight 0042: I32 [n_expert] on the device, the slot map as of the last word
        ggml_tensor * db_map_host = nullptr; // the same in host memory: what the processor's part and its own ring read
        // Lamplight 0043: stand-ins (see sp_choose)
        ggml_tensor * sp_scores = nullptr;  // F32 [n_expert, 1] on the device, the router scores of a one-word batch
        ggml_tensor * sp_scale  = nullptr;  // F32 [1, n_slots + n_zero] on the device, the factor of the pick read from each slot
        ggml_tensor * sp_heal   = nullptr;  // Lamplight 0326: F32 [1, n_slots + n_zero] on the device, 1 for a slot a stand-in plays now
        std::vector<int32_t>  sp_heal_dirty; // slots whose sp_heal is 1
        ggml_tensor * own_mask  = nullptr;  // Lamplight 0326: F32 [1, n_slots + n_zero] on the device, 1 for cached slots, 0 for zero slots
        mutable bool  sp_hooked = false;    // a graph copies the scores and applies the factors for this layer
        mutable bool  sp_sigmoid = false;   // the router's gating is a sigmoid (else a softmax)
        std::vector<float>    sp_scale_host; // what sp_scale holds, 1 but for the slots in sp_dirty
        std::vector<int32_t>  sp_dirty;      // slots whose factor is not 1
        std::vector<int32_t>  sp_map;        // the slot map sent to the device when a stand-in plays a miss
        std::vector<float>    sp_score;      // host copy of the router scores
        std::vector<uint16_t> sp_near;       // LLAMA_MOE_STANDIN=near: per expert, the others by router likeness, sp_nn each
        int32_t               sp_nn = 0;
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        ggml_tensor * ra_map = nullptr;     // Lamplight 0351: I32 [1, n_expert] in host memory, looked up by the route-ahead node
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        ggml_tensor * lent = nullptr; // Lamplight 0511: the same in the working memory, while the layer is lent to it
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::vector<int32_t> phys_of; // Lamplight 0091: the first layer with the same expert tensors
    std::vector<int32_t> next_of; // the layer that runs after each layer, -1 for the last
    int32_t next_layer(int32_t il) const { return il >= 0 && il < (int32_t) next_of.size() ? next_of[il] : -1; }
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    // Lamplight 0351 (LLAMA_MOE_ROUTE_AHEAD=1): a brain whose router reads the layer's input before the mixer (Mistral
    // Nano 5's shortcut MoE) picks its experts early; their misses go up on the second stream while the mixer runs
    bool ra_on = false;
    std::unordered_map<const ggml_tensor *, int32_t> ra_of; // route-ahead map -> layer
    size_t ra_n_calls = 0, ra_n_up = 0, ra_bytes = 0;

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // Lamplight 0022: while lent, the device banks are freed so a bigger prompt-reading step can use their memory;
    // the LRU keeps what each slot held, and restore() uploads those experts again
    bool lent = false;

    // Lamplight 0023: the experts go back on a second stream per device, in a thread, while the first words are
    // written without the cache; finish_fill() waits for it and puts the cache back in use
    bool filling = false;
    std::thread filler;
    std::atomic<bool> fill_done{false};
    std::vector<ggml_backend_t> fill_backends; // per device, made on first use

    // Lamplight 0024: in the read layout the banks hold whole layers (expert e of a resident layer in slot base + e),
    // so big batches of those layers read their experts on the card and upload nothing; the hot-expert placement
    // (key_of and the slot maps) is kept aside and goes back, uploaded again, when writing starts
    bool reading = false;
    std::vector<std::vector<int32_t>> saved_key_of;    // per group
    std::vector<std::vector<int32_t>> saved_slot_map;  // per layer, empty if not cached
    std::vector<bool> resident;                        // per layer, in the read layout

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool ranked_fill,
            ram_ptr * ram) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // Lamplight 0091: the physical layer of each layer (the first layer with the same expert tensors), and the
        // layer that runs after each one (a looped brain doesn't run its layers in index order)
        phys_of.resize(model.layers.size());
        for (size_t il = 0; il < model.layers.size(); ++il) {
            phys_of[il] = (int32_t) il;
            const ggml_tensor * d = model.layers[il].ffn_down_exps;
            for (size_t ip = 0; d != nullptr && ip < il; ++ip) {
                if (model.layers[ip].ffn_down_exps == d) {
                    phys_of[il] = (int32_t) ip;
                    break;
                }
            }
        }
        next_of.assign(model.layers.size(), -1);
        {
            std::vector<int32_t> order = model.layer_run_order();
            if (order.size() != model.layers.size()) {
                order.resize(model.layers.size());
                for (size_t il = 0; il < order.size(); ++il) {
                    order[il] = (int32_t) il;
                }
            }
            for (size_t i = 0; i + 1 < order.size(); ++i) {
                next_of[order[i]] = order[i + 1];
            }
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            if (phys_of[il] != (int32_t) il) {
                continue; // 0091: the same experts as an earlier layer, counted there
            }
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // Lamplight 0351: route ahead (off unless LLAMA_MOE_ROUTE_AHEAD=1); not beside 0041's guesses (one user of the side stream)
        if (const char * ra = getenv("LLAMA_MOE_ROUTE_AHEAD"); !no_alloc && ra != nullptr && atoi(ra) > 0) {
            if (cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_ROUTE_AHEAD NOT USED: with --moe-cache-cpu-share above 0 the misses go to the CPU, not up\n", __func__);
            } else if (const char * la = getenv("LLAMA_MOE_LOOKAHEAD"); la != nullptr && atoi(la) > 0) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_ROUTE_AHEAD NOT USED: not together with LLAMA_MOE_LOOKAHEAD\n", __func__);
            } else {
                ra_on = true;
                const char * ri = getenv("LLAMA_MOE_ROUTE_AHEAD_INLINE"); // tests: uploads on the compute stream
                la_inline = ri != nullptr && atoi(ri) > 0;
                LLAMA_LOG_INFO("%s: the MoE cache routes ahead: a brain that picks its experts before the mixer uploads them on a second stream while the mixer runs\n", __func__);
            }
        }

        // Lamplight 0041: LLAMA_MOE_LOOKAHEAD=M, while writing, the layer before guesses this layer's experts with this
        // layer's router and up to M guessed misses are uploaded ahead on a second stream, behind the compute
        if (const char * la = getenv("LLAMA_MOE_LOOKAHEAD"); !no_alloc && la != nullptr && atoi(la) > 0) {
            if (cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_LOOKAHEAD NOT USED: with --moe-cache-cpu-share above 0 the misses go to the CPU, not up\n", __func__);
            } else {
                la_max = std::min(atoi(la), 64);
                la_tgt.resize(model.layers.size()); // Lamplight 0106
                la_k   = std::min<int32_t>(n_expert_used + la_max, (int32_t) model.hparams.n_expert);
                const char * ls = getenv("LLAMA_MOE_LOOKAHEAD_INLINE");
                la_inline = ls != nullptr && atoi(ls) > 0;
                const char * lw = getenv("LLAMA_MOE_LOOKAHEAD_SCRAMBLE");
                la_scramble = lw != nullptr && atoi(lw) > 0;
                LLAMA_LOG_INFO("%s: the MoE cache looks ahead while writing: up to %d guessed experts a layer go up %s\n", __func__,
                    la_max, la_inline ? "inline (LLAMA_MOE_LOOKAHEAD_INLINE, for tests)" : "on a second stream, behind the compute");
                // Lamplight 0106: LLAMA_MOE_LOOKAHEAD_DEPTH=1,2,4 (up to three of 1 to 8, unset = 1 as 0041)
                if (const char * dp = getenv("LLAMA_MOE_LOOKAHEAD_DEPTH"); dp != nullptr && *dp != '\0') {
                    std::vector<int32_t> ds;
                    bool bad = false;
                    for (const char * c = dp; *c != '\0';) {
                        char * end = nullptr;
                        const long v = strtol(c, &end, 10);
                        if (end == c || v < 1 || v > 8) {
                            bad = true;
                            break;
                        }
                        if (std::find(ds.begin(), ds.end(), (int32_t) v) == ds.end()) {
                            ds.push_back((int32_t) v);
                        }
                        c = *end == ',' ? end + 1 : end;
                        if (*end != ',' && *end != '\0') {
                            bad = true;
                            break;
                        }
                    }
                    std::sort(ds.begin(), ds.end());
                    if (bad || ds.empty() || ds.size() > 3) {
                        LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_LOOKAHEAD_DEPTH=%s NOT USED: give up to three of 1 to 8, like 1,2,4 (one layer ahead, as before)\n", __func__, dp);
                    } else {
                        la_nd = (int32_t) ds.size();
                        for (int32_t i = 0; i < la_nd; ++i) {
                            la_depth[i] = ds[i];
                        }
                        std::string list;
                        for (int32_t i = 0; i < la_nd; ++i) {
                            list += (i ? ", " : "") + std::to_string(la_depth[i]);
                        }
                        LLAMA_LOG_INFO("%s: the look-ahead guesses %s layer(s) ahead; slots still going up are kept until their layer waits\n", __func__, list.c_str());
                        // Lamplight 0108: LLAMA_MOE_LOOKAHEAD_DEEP_MAX=N (0 to M, default 1), uploads a layer for the deeper guesses
                        if (const char * dm = getenv("LLAMA_MOE_LOOKAHEAD_DEEP_MAX"); dm != nullptr && *dm != '\0') {
                            char * end = nullptr;
                            const long v = strtol(dm, &end, 10);
                            if (end == dm || *end != '\0' || v < 0 || v > la_max) {
                                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_LOOKAHEAD_DEEP_MAX=%s NOT USED: give 0 to %d (1 as default)\n", __func__, dm, la_max);
                            } else {
                                la_deep_max = (int32_t) v;
                            }
                        }
                        la_deep_max = std::min(la_deep_max, la_max);
                        if (la_depth[la_nd - 1] > 1) {
                            LLAMA_LOG_INFO("%s: guesses 2 or more layers ahead upload at most %d expert(s) a layer, from their surest %d\n", __func__, la_deep_max, (int) std::min(la_k, n_expert_used));
                        }
                    }
                }
                // Lamplight 0106: LLAMA_MOE_LOOKAHEAD_LEARN=1, HotRod's learned correction (rank LLAMA_MOE_LOOKAHEAD_RANK, default 8)
                if (const char * lr = getenv("LLAMA_MOE_LOOKAHEAD_LEARN"); lr != nullptr && atoi(lr) > 0) {
                    const char * rk = getenv("LLAMA_MOE_LOOKAHEAD_RANK");
                    ll_rank = rk != nullptr && atoi(rk) > 0 ? std::min(atoi(rk), 32) : 8;
                }
                // Lamplight 0106 with 0091: the deeper and learned guesses count layers in index order, and a looped brain
                // runs its layers in its own order, so it keeps 0041's one layer ahead (in run order)
                bool looped = false;
                for (size_t il = 0; il < next_of.size(); ++il) {
                    looped |= next_of[il] != (il + 1 < next_of.size() ? (int32_t) il + 1 : -1);
                }
                if (looped && (la_nd > 1 || la_depth[0] != 1 || ll_rank > 0)) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_LOOKAHEAD_DEPTH / _LEARN NOT USED: this brain runs its layers in a loop; the look-ahead guesses one layer ahead\n", __func__);
                    la_nd = 1;
                    la_depth[0] = 1; la_depth[1] = 0; la_depth[2] = 0;
                    ll_rank = 0;
                }
            }
        }

        // Lamplight 0042: LLAMA_MOE_DOORBELL=1, while writing with misses on the CPU, the card computes its experts and
        // the processor its misses at the same time, joined once a layer, with no stop of the card to plan (see db_*)
        if (const char * db = getenv("LLAMA_MOE_DOORBELL"); !no_alloc && db != nullptr && atoi(db) > 0) {
            int n_dev = 0;
            for (const device & d : devices) {
                n_dev += d.host_bytes > 0;
            }
            if (cpu_share <= 0.0f) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_DOORBELL NOT USED: it needs --moe-cache-cpu-share above 0 (with 0 there is no processor part)\n", __func__);
            } else if (n_dev != 1) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_DOORBELL NOT USED: it works with one card only\n", __func__);
            } else if (n_expert_used > GGML_MOE_DOORBELL_MAX_USED) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_DOORBELL NOT USED: more than %d experts per word\n", __func__, GGML_MOE_DOORBELL_MAX_USED);
            } else {
                db_on      = true;
                db_n_embd  = model.hparams.n_embd;
                if (const char * t = getenv("LLAMA_MOE_DOORBELL_TIMEOUT_MS"); t != nullptr && atoi(t) > 0) {
                    db_timeout = atoi(t);
                }
                const char * st = getenv("LLAMA_MOE_DOORBELL_STALL");
                db_stall = st != nullptr && atoi(st) > 0;
                const char * pc = getenv("LLAMA_MOE_DOORBELL_CPU_RING");
                db_force_cpu_ring = pc != nullptr && atoi(pc) > 0;
            }
        }
        sp_init(no_alloc);

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        // Lamplight 0032: LLAMA_MOE_CACHE_CPU_READ=N, prompts of 33 to N tokens read the cached experts in place and
        // the processor computes every miss, so nothing crosses to the card for them. More misses meet in a token-heavy
        // batch, so the zero slots go up to 64 (a miss that finds no free zero slot is copied in as usual).
        if (const char * cr = getenv("LLAMA_MOE_CACHE_CPU_READ"); !no_alloc && cr != nullptr && *cr != '\0') {
            const long long v = atoll(cr);
            if (v > max_batch && v <= 16384 && n_expert_used <= 64) {
                cpu_read = v;
                n_zero   = 64;
                LLAMA_LOG_INFO("%s: MoE cache: prompts of %lld to %lld tokens read the cached experts on the card and every miss on the processor\n",
                    __func__, (long long) max_batch + 1, (long long) cpu_read);
            } else {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_CPU_READ=%s NOT USED: it must be %lld to 16384 tokens\n", __func__, cr, (long long) max_batch + 1);
            }
        }
        // Lamplight 0107: LLAMA_MOE_CACHE_ORDER=lfru, the card and RAM caches choose what goes in LFRU order
        if (const char * co = getenv("LLAMA_MOE_CACHE_ORDER"); !no_alloc && co != nullptr && *co != '\0') {
            if (strcmp(co, "lfru") == 0) {
                lf_mode = true;
                if (const char * p = getenv("LLAMA_MOE_CACHE_LFRU_PROTECT"); p != nullptr && *p != '\0') {
                    lf_protect = std::clamp((float) atof(p), 0.0f, 0.95f);
                }
                if (const char * w = getenv("LLAMA_MOE_CACHE_LFRU_WINDOW"); w != nullptr && atoi(w) > 0) {
                    lf_window = std::min(atoi(w), 1024);
                }
                LLAMA_LOG_INFO("%s: MoE cache order: LFRU (%.0f%% of the slots protected after a second use, the least used of the %d oldest on probation goes first)\n",
                    __func__, 100.0*lf_protect, lf_window);
            } else if (strcmp(co, "crf") != 0) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_ORDER=%s NOT USED: it is lfru or crf (the default)\n", __func__, co);
            }
        }
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // Lamplight 0339: LLAMA_MOE_CACHE_GROUP_MAX_MIB=N splits a group whose share of the cache passes N MiB into runs
        // of whole layers, each under N. Borrowed reading lays a group's banks out slot by slot (0051), so every bank spans
        // the whole group, and a Vulkan shader reads one tensor through at most 4 GiB (maxStorageBufferRange, 32-bit
        // indexes): on the desktop an 8.2 GB group faulted the card at the first borrowed step. On a Vulkan card that
        // borrows (LLAMA_MOE_CACHE_BORROW=1) the default is 4032; unset elsewhere, 0 turns it off. Each run caches the same
        // fraction of its experts as before; words do not change (the cache only moves experts).
        {
            const char * gm = getenv("LLAMA_MOE_CACHE_GROUP_MAX_MIB");
            const char * bo = getenv("LLAMA_MOE_CACHE_BORROW");
            const bool borrow = bo != nullptr && atoi(bo) > 0;
            std::vector<group> split_groups;
            for (group & g : groups) {
                const device & d = devices[g.id];
                size_t max_mib = 0;
                if (gm != nullptr) {
                    max_mib = (size_t) std::max(0LL, atoll(gm));
                } else if (borrow && d.buft != nullptr) {
                    ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    if (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0) {
                        max_mib = 4032;
                    }
                }
                const double budget = d.host_bytes > 0 && split_sum > 0.0 ? (double) size*d.split/split_sum*(double) g.host_bytes/(double) d.host_bytes : 0.0;
                const bool looped = std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) { return phys_of[il] != il; });
                const size_t n_parts = max_mib > 0 ? (size_t) std::ceil(budget*1.02/((double) max_mib*1048576.0)) : 1;
                if (n_parts <= 1 || g.layers.size() < 2) {
                    split_groups.push_back(std::move(g));
                    continue;
                }
                if (looped) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_GROUP_MAX_MIB NOT USED for a group of %.2f MiB: it has looped layers\n", __func__, budget/1048576.0);
                    split_groups.push_back(std::move(g));
                    continue;
                }
                // each run pays its own zero and spare slots and needs a token's experts: too small a run is not made
                size_t slot_bytes = 0;
                for (const ggml_tensor * t : g.ref) {
                    slot_bytes += t->nb[2];
                }
                size_t n = std::min(n_parts, g.layers.size());
                while (n > 1 && budget/(double) n < (double) slot_bytes*2.0*(n_expert_used + n_zero + 1)) {
                    n--;
                }
                if (n < n_parts) {
                    LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_GROUP_MAX_MIB: a group of %.2f MiB is split into %zu runs, not %zu: smaller runs would hold too few experts\n",
                        budget/1048576.0, n, n_parts);
                }
                if (n <= 1) {
                    split_groups.push_back(std::move(g));
                    continue;
                }
                for (size_t ip = 0; ip < n; ++ip) {
                    group p;
                    p.id  = g.id;
                    p.ref = g.ref;
                    for (size_t i = ip*g.layers.size()/n; i < (ip + 1)*g.layers.size()/n; ++i) {
                        const int32_t il = g.layers[i];
                        p.layers.push_back(il);
                        for (const ggml_tensor * t : llama_moe_cache_layer_experts(model.layers[il])) {
                            p.host_bytes += ggml_nbytes(t);
                        }
                    }
                    split_groups.push_back(std::move(p));
                }
                LLAMA_LOG_INFO("llama_moe_cache: a group of %zu layers (%.2f MiB of the cache) is split into %zu runs of whole layers, aiming under %zu MiB each (LLAMA_MOE_CACHE_GROUP_MAX_MIB, Lamplight 0339)\n",
                    g.layers.size(), budget/1048576.0, n, max_mib);
                group_split_ran = true; // Lamplight 0346
            }
            groups = std::move(split_groups);
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            int32_t n_phys_layers = 0;
            for (int32_t il : g.layers) {
                n_phys_layers += phys_of[il] == il;
            }
            const int32_t max_slots = n_phys_layers*n_expert;
            // Lamplight 0106: the learned look-ahead's own tensors come out of the same budget, so the plan holds
            const size_t ll_need = ll_rank > 0 ? ll_bytes(model, g, devices[g.id].buft) : 0;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) + ll_need <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            if (budget > 0) {
                // the size's share this group gets, turned around
                size_least = std::max(size_least, (size_t) std::ceil((double) size/budget*(alloc_size(g, n_expert_used) + ll_need)) + 1);
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            // 0091: a layer shares its physical layer's keys only when both are in this group (same device and layout)
            g.lru.phys.resize(model.layers.size());
            for (size_t il = 0; il < model.layers.size(); ++il) {
                const int32_t p = phys_of[il];
                g.lru.phys[il] = p != (int32_t) il && std::find(g.layers.begin(), g.layers.end(), p) != g.layers.end() ? p : (int32_t) il;
            }
            if (moe_cache_lru::loop_tick_once()) {
                const bool looped = std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) { return g.lru.phys[il] != il; });
                if (looped) {
                    LLAMA_LOG_INFO("%s: looped layers age their experts once a word (LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1, Lamplight 0210)\n", __func__);
                }
            }
            if (lf_mode) {
                g.lru.lf_init(lf_protect, lf_window); // Lamplight 0107
            }
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + (la_max > 0 ? la_nd*g.layers.size() : 0) + (db_on ? g.layers.size() : 0) + (sp_mode != SP_OFF ? (sp_heal_on ? 3 : 2)*g.layers.size() : 0)
                + (n_zero > 0 ? g.layers.size() : 0) // Lamplight 0326: own_mask
                + (ll_rank > 0 ? (3*la_nd + 1)*g.layers.size() : 0); // Lamplight 0106
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1) + (db_on ? g.layers.size() : 0) + (ra_on ? g.layers.size() : 0); // slot maps and CPU map, 0351 route-ahead maps
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                if (la_max > 0) {
                    for (int32_t di = 0; di < la_nd; ++di) {
                        l.guess[di] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, la_k, max_batch);
                        if (di == 0) {
                            ggml_format_name(l.guess[di], "moe_cache.guess-%d", il);
                        } else {
                            ggml_format_name(l.guess[di], "moe_cache.guess%d-%d", la_depth[di], il);
                        }
                    }
                }
                if (ll_rank > 0) { // Lamplight 0106
                    const int64_t n_embd = model.hparams.n_embd;
                    const int64_t n_exp  = g.ref[0]->ne[2];
                    for (int32_t di = 0; di < la_nd; ++di) {
                        l.ll_a[di] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, ll_rank);
                        ggml_format_name(l.ll_a[di], "moe_cache.la_a%d-%d", la_depth[di], il);
                        l.ll_b[di] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ll_rank, n_exp);
                        ggml_format_name(l.ll_b[di], "moe_cache.la_b%d-%d", la_depth[di], il);
                        l.ll_plain[di] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
                        ggml_format_name(l.ll_plain[di], "moe_cache.la_plain%d-%d", la_depth[di], il);
                    }
                    l.ll_x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
                    ggml_format_name(l.ll_x, "moe_cache.la_x-%d", il);
                }
                if (db_on) {
                    l.db_map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, g.ref[0]->ne[2]);
                    ggml_format_name(l.db_map, "moe_cache.db_map-%d", il);
                    l.db_map_host = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, g.ref[0]->ne[2]);
                    ggml_format_name(l.db_map_host, "moe_cache.db_map_host-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.db_map_host), alignment_host);
                }
                if (sp_mode != SP_OFF) {
                    l.sp_scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.ref[0]->ne[2], 1);
                    ggml_format_name(l.sp_scores, "moe_cache.standin_scores-%d", il);
                    l.sp_scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, g.n_slots + n_zero);
                    ggml_format_name(l.sp_scale, "moe_cache.standin_scale-%d", il);
                    if (sp_heal_on) {
                        l.sp_heal = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, g.n_slots + n_zero);
                        ggml_format_name(l.sp_heal, "moe_cache.standin_heal-%d", il);
                    }
                }
                if (n_zero > 0) {
                    l.own_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, g.n_slots + n_zero);
                    ggml_format_name(l.own_mask, "moe_cache.own_mask-%d", il);
                }
                if (g.lru.P(il) != il && layers[g.lru.P(il)].slot_map != nullptr) {
                    // 0091: its own tensor (the scheduler copies it at this layer's lookup), on its physical layer's entries
                    l.slot_map = ggml_view_2d(ctx_host.get(), layers[g.lru.P(il)].slot_map, 1, g.ref[0]->ne[2],
                        layers[g.lru.P(il)].slot_map->nb[1], 0);
                } else {
                    l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                }
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                // Lamplight 0038: its lookup starts a split, so the selected experts are always computed in an earlier one
                l.slot_map->flags |= GGML_TENSOR_FLAG_SPLIT;
                layer_of[l.slot_map] = { il, false };
                if (ra_on) { // Lamplight 0351
                    if (la_tgt.empty()) {
                        la_tgt.resize(model.layers.size());
                    }
                    l.ra_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.ra_map, "moe_cache.route_ahead-%d", il);
                    l.ra_map->flags |= GGML_TENSOR_FLAG_SPLIT;
                    ra_of[l.ra_map] = il;
                    buf_host_size += GGML_PAD(ggml_nbytes(l.ra_map), alignment_host);
                }
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
            sp_load(model);
            own_load();
            if (ll_rank > 0) {
                ll_init(model); // Lamplight 0106
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // Lamplight 0016: fill the cache at load from a ranking of the experts (LLAMA_MOE_CACHE_RANKING, the path of a
        // ranking file), so the busiest experts sit on the card from the first word. With --moe-cache-cpu-share 1 nothing
        // is uploaded during one-word writing once the cache is full, so a ranked fill is a fixed placement, not a swap
        // cache. Only the small-batch path (ubatches up to 32 tokens) reads the cache: prompt reading in big batches
        // bypasses it, so a ranking never speeds up prompt reading or the first word of a long prompt.
        // The brain's fingerprint is always printed, so a ranking can be stamped with it and checked against it.
        if (!no_alloc) {
            fingerprint  = model_fingerprint(model);
            n_expert_all = model.hparams.n_expert;
            if (const char * every = getenv("LLAMA_MOE_CACHE_LOG_EVERY"); every != nullptr) {
                log_every = strtoull(every, nullptr, 10);
            }
            // Lamplight 0031: the cache learns while writing (with --moe-cache-cpu-share above 0)
            if (const char * le = getenv("LLAMA_MOE_CACHE_LEARN"); le != nullptr && atoll(le) > 0) {
                learn_every = atoll(le);
                if (const char * lm = getenv("LLAMA_MOE_CACHE_LEARN_MARGIN"); lm != nullptr && atof(lm) >= 1.0) {
                    learn_margin = (float) atof(lm);
                }
                if (cpu_share <= 0.0f) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_LEARN NOT USED: with --moe-cache-cpu-share 0 every miss is copied in already\n", __func__);
                    learn_every = 0;
                } else {
                    LLAMA_LOG_INFO("%s: the MoE cache learns while writing: a miss used %.1fx more than the expert it replaces "
                                   "may come in, at most one a layer every %lld tokens\n", __func__, learn_margin, (long long) learn_every);
                }
            }
            LLAMA_LOG_INFO("%s: MoE cache brain fingerprint = %016llx\n", __func__, (unsigned long long) fingerprint);
            ip_init(); // Lamplight 0069
            if (const char * path = getenv("LLAMA_MOE_CACHE_RANKING"); ranked_fill && path != nullptr && *path != '\0') {
                if (llama_grow_active()) {
                    // Lamplight 0299: the fill would wait for every ranked expert to download before the first answer;
                    // the downloader fetches them in this order anyway, and each comes in at its first use
                    LLAMA_LOG_INFO("%s: MoE cache ranking not filled at load: the brain is still downloading (grow-load)\n", __func__);
                } else {
                    fill_from_ranking(path);
                }
            }
            hs_init(); // Lamplight 0050
        }

        bw_init(no_alloc); // Lamplight 0048
        touch_init(model, no_alloc); // Lamplight 0343
        tl_init(no_alloc); // Lamplight 0049
        if (ram != nullptr && *ram && !no_alloc) {
            ram_put(model, std::move(*ram)); // Lamplight 0614: the one the last cache had
        } else {
            dr_init(model, no_alloc); // Lamplight 0050
            rc_init(no_alloc);        // Lamplight 0060
        }
        rp_init();                // Lamplight 0393
        rf_init(no_alloc);        // Lamplight 0054
        ia_init(no_alloc);        // Lamplight 0071 (after the drive tier, which it steps aside for)

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (db_on) {
            db_init();
        }
        ig_init(no_alloc); // Lamplight 0366
    }

    uint64_t fingerprint  = 0;
    bool     lf_mode      = false; // Lamplight 0107: LLAMA_MOE_CACHE_ORDER=lfru
    float    lf_protect   = 0.8f;
    int32_t  lf_window    = 16;
    size_t   rc_lf_promoted = 0, rc_lf_demoted = 0;
    uint64_t log_every    = 0; // LLAMA_MOE_CACHE_LOG_EVERY
    int64_t  learn_every  = 0; // Lamplight 0031: LLAMA_MOE_CACHE_LEARN, 0 = off
    int64_t  cpu_read     = 0; // Lamplight 0032: LLAMA_MOE_CACHE_CPU_READ, 0 = off
    stats    stats_read;       // Lamplight 0032: batches of max_batch+1 to cpu_read tokens
    float    learn_margin = 2.0f;
    size_t   n_learned    = 0;

    // Lamplight 0041: the look-ahead
    int32_t la_max    = 0;     // most uploads ahead per layer, 0 = off
    int32_t la_k      = 0;     // guesses per token
    int32_t la_deep_max = 1;   // Lamplight 0108: most uploads ahead per layer for a guess 2 or more layers deep
    mutable bool la_told = false; // Lamplight 0539: said once that a brain makes no guess
    bool    la_inline = false;
    bool    la_scramble = false; // tests: guess wrong on purpose // upload on the compute stream (tests: the words and the bookkeeping, not the speed)
    // Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_DEPTH): each layer guesses the layers la_depth[0..la_nd) ahead (0041: 1)
    int32_t la_nd = 1;
    int32_t la_depth[3] = { 1, 0, 0 };
    // the layers with experts going up ahead, and for each: the event after its last uploads, its experts (and the
    // depth that guessed each) and the slots they fill (busy until it waits)
    struct la_target {
        bool pending = false;
        bool waited  = false;
        int32_t dev  = -1;
        ggml_backend_event_t ev = nullptr;
        std::vector<std::pair<int32_t, int32_t>> ahead;
        std::vector<int32_t> slots;
    };
    std::vector<la_target> la_tgt;       // [n_layer]
    std::vector<int32_t>   la_pend;      // the pending targets
    std::vector<int32_t> la_guess[3];    // host copy of each depth's guess, [la_k, n_tokens]
    std::vector<ggml_backend_t> la_backends;      // per device, the second stream
    std::vector<ggml_backend_event_t> la_events;  // per device, a ring of la_n_ev events recorded after the uploads ahead
    static constexpr int la_n_ev = 16;
    std::vector<uint32_t> la_ev_next;             // per device, the next event of its ring
    bool la_no_stream = false;
    size_t la_n_up = 0, la_n_used = 0, la_bytes = 0;
    size_t la_n_up_d[3] = { 0, 0, 0 }, la_n_used_d[3] = { 0, 0, 0 };
    size_t la_n_skipped_busy = 0; // 0106: guesses not sent because a quarter of a group's slots were going up already

    // Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_LEARN=1): HotRod's learned look-ahead. Each depth's guess is the target
    // layer's router on the source layer's expert input plus a low-rank correction B (A x), learned on the processor from
    // the real picks while writing, and used only where it guesses better than the plain router (the contest)
    struct la_learner;
    la_learner * ll = nullptr; // owned, freed in ll_shutdown
    size_t ll_bytes(const llama_model & model, const group & g, ggml_backend_buffer_type_t buft) const;
    int32_t ll_rank = 0;
    int64_t ll_word = 0;   // a written word's pass over the layers
    int32_t ll_last_il = -1;
    struct ll_src {
        int64_t word = -1;
        bool    valid[3] = { false, false, false };
        std::vector<float> x;
        std::vector<float> plain[3];
    };
    std::vector<ll_src> ll_srcs; // [n_layer]
    // the uploads ahead run in a thread: from pageable host memory a copy call returns only once its data is staged,
    // which would hold up the launch of the layer's own compute
    struct la_job { ggml_backend_t backend; ggml_tensor * bank; const void * src; size_t offset; size_t size; };
    std::vector<la_job> la_jobs;
    std::thread la_thread;
    std::mutex la_mutex;
    std::condition_variable la_cv;
    bool la_has_work = false, la_stop = false;
    ggml_backend_event_t la_job_event = nullptr;
    ggml_backend_t la_job_backend = nullptr;

    void ll_shutdown();
    void ll_stop();
    void ll_init(const llama_model & model);
    void ll_read(ggml_backend_t backend, int32_t il, int64_t n_tok);
    void ll_after_sync(ggml_backend_t backend, int32_t il, int64_t n_tok, const int32_t * picks, int32_t n_used);
    void ll_log() const;

    void la_worker() {
        std::unique_lock<std::mutex> lock(la_mutex);
        for (;;) {
            la_cv.wait(lock, [&] { return la_has_work || la_stop; });
            if (la_stop) {
                return;
            }
            for (const la_job & j : la_jobs) {
                ggml_backend_tensor_set_async(j.backend, j.bank, j.src, j.offset, j.size);
            }
            if (la_job_event != nullptr) {
                ggml_backend_event_record(la_job_event, la_job_backend);
            }
            la_has_work = false;
            la_cv.notify_all();
        }
    }

    // waits until the thread has queued every upload ahead
    void la_join_jobs() {
        std::unique_lock<std::mutex> lock(la_mutex);
        la_cv.wait(lock, [&] { return !la_has_work; });
    }

    ggml_backend_t la_backend(int32_t id) {
        if (la_inline) {
            return devices[id].backend;
        }
        if (la_no_stream) {
            return nullptr;
        }
        if (la_backends.empty()) {
            for (device & d : devices) {
                ggml_backend_t b = ggml_backend_dev_init(ggml_backend_get_device(d.backend), nullptr);
                if (b == nullptr) {
                    for (ggml_backend_t f : la_backends) {
                        ggml_backend_free(f);
                    }
                    la_backends.clear();
                    la_no_stream = true;
                    LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_LOOKAHEAD NOT USED: no second stream on this card\n");
                    return nullptr;
                }
                la_backends.push_back(b);
                for (int i = 0; i < la_n_ev; ++i) { // Lamplight 0106: a ring, one event per batch of uploads ahead
                    la_events.push_back(ggml_backend_event_new(ggml_backend_get_device(d.backend)));
                }
                la_ev_next.push_back(0);
            }
            la_thread = std::thread([this] { la_worker(); });
        }
        return la_backends[id];
    }

    // the busy slots of target t are free again (its layer waited for them, or the side stream was drained)
    void la_free(int32_t t) {
        la_target & tg = la_tgt[t];
        if (!tg.slots.empty()) {
            moe_cache_lru & lru = groups[layers[t].ig].lru;
            for (int32_t s : tg.slots) {
                if (lru.busy[s]) {
                    lru.busy[s] = 0;
                    lru.n_busy--;
                }
            }
            tg.slots.clear();
        }
    }

    void la_forget(int32_t t) {
        la_free(t);
        la_target & tg = la_tgt[t];
        tg.pending = false;
        tg.waited  = false;
        tg.ev      = nullptr;
        tg.ahead.clear();
        la_pend.erase(std::remove(la_pend.begin(), la_pend.end(), t), la_pend.end());
    }

    // before layer il's own uploads: its experts uploaded ahead must be in. Lamplight 0106: uploads ahead for later
    // layers may still run (their slots are busy, so nothing takes them); a target this pass went past without reaching
    // is waited for on the side stream and forgotten (0041: every other upload ahead finished here)
    void la_wait(int32_t il, ggml_backend_t backend) {
        if (la_pend.empty()) {
            return;
        }
        if (!la_inline) {
            la_join_jobs();
        }
        bool stale = false;
        for (int32_t t : la_pend) {
            stale |= t != il && (la_nd == 1 || t < il);
        }
        if (stale) {
            if (!la_inline) {
                for (ggml_backend_t f : la_backends) {
                    ggml_backend_synchronize(f);
                }
            }
            const std::vector<int32_t> pend = la_pend;
            for (int32_t t : pend) {
                if (t != il && (la_nd == 1 || t < il)) {
                    la_forget(t); // 0041: not counted
                }
            }
        }
        if (il < 0 || il >= (int32_t) la_tgt.size() || !la_tgt[il].pending || la_tgt[il].waited) {
            return;
        }
        la_target & tg = la_tgt[il];
        if (!la_inline) {
            if (tg.ev != nullptr && devices[tg.dev].backend == backend) {
                ggml_backend_event_wait(backend, tg.ev);
            } else {
                ggml_backend_synchronize(la_backends[tg.dev]);
            }
        }
        // ordered on the compute stream from here: its own plan may read and fill these slots
        la_free(il);
        tg.waited = true;
    }

    void la_drain() {
        if (la_pend.empty()) {
            return;
        }
        if (!la_inline) {
            la_join_jobs();
            for (ggml_backend_t f : la_backends) {
                ggml_backend_synchronize(f);
            }
        }
        const std::vector<int32_t> pend = la_pend;
        for (int32_t t : pend) {
            la_forget(t);
        }
    }

    // after layer il's plan: how many of the experts uploaded ahead for it it used
    void la_count(int32_t il, const moe_cache_lru & lru) {
        if (il < 0 || il >= (int32_t) la_tgt.size() || !la_tgt[il].pending) {
            return;
        }
        for (const auto & [e, di] : la_tgt[il].ahead) {
            const bool used = lru.seen[e] == lru.seen_gen;
            la_n_used += used;
            la_n_used_d[di] += used;
        }
        la_forget(il);
    }

    // the layer that layer il guesses at depth di, -1 if none
    int32_t la_next(int32_t il, ggml_backend_t backend, int32_t di = 0) const {
        if (la_max <= 0 || di >= la_nd) {
            return -1;
        }
        const int32_t t = la_layer_at(il, di);
        if (t < 0 || layers[t].ig < 0 || layers[t].guess[di] == nullptr) {
            return -1;
        }
        if (!layers[t].guessed[di]) { // Lamplight 0539: no graph writes this guess, so there is nothing to read
            if (!la_told) {
                la_told = true;
                LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_LOOKAHEAD NOT USED for layer %d: this brain's graph makes no guess of its experts\n", t);
            }
            return -1;
        }
        if (layers[t].ig == sl_group && !sl_run) {
            return -1; // Lamplight 0539: this graph's working memory lies over the lent slots (0511)
        }
        return devices[groups[layers[t].ig].id].backend == backend ? t : -1;
    }

    // the layer that layer il guesses at depth di, -1 if none: depth 1 is 0091's next layer in run order (a looped brain
    // runs its layers in its own order); deeper ones count in index order, which only brains that aren't looped use
    int32_t la_layer_at(int32_t il, int32_t di) const {
        if (la_max <= 0 || di < 0 || di >= la_nd || il < 0 || il >= (int32_t) layers.size()) {
            return -1;
        }
        if (di == 0 && la_depth[0] == 1) {
            return next_layer(il);
        }
        const int32_t t = il + la_depth[di];
        return t < (int32_t) layers.size() ? t : -1;
    }

    int32_t get_guess_depth(int32_t di) const {
        return la_max > 0 && di >= 0 && di < la_nd ? la_depth[di] : 0;
    }

    // layer il may guess at depth di for a batch of n_tokens
    bool la_ok(int32_t il, int32_t di, int64_t n_tokens) const {
        if (la_max <= 0 || di < 0 || di >= la_nd || lent || filling || reading || il < 0 || la_layer_at(il, di) < 0 || layers[il].ig < 0) {
            return false;
        }
        const layer & ln = layers[la_layer_at(il, di)];
        if (ln.ig >= 0 && ln.ig == sl_group && !sl_build) {
            return false; // Lamplight 0539: see la_next
        }
        return ln.ig >= 0 && ln.guess[di] != nullptr && n_tokens > 0 && n_tokens <= max_batch && groups[ln.ig].id == groups[layers[il].ig].id;
    }

    ggml_tensor * get_guess(ggml_context * ctx, int32_t il, int64_t n_tokens, int32_t * k, int32_t di = 0) const {
        if (!la_ok(il, di, n_tokens)) {
            return nullptr;
        }
        const layer & ln = layers[la_layer_at(il, di)];
        *k = la_k;
        ln.guessed[di] = true;
        return ggml_view_2d(ctx, ln.guess[di], la_k, n_tokens, ln.guess[di]->nb[1], 0);
    }

    // Lamplight 0106: the learned correction of source il at depth di (with get_guess's conditions); x and plain only
    // for a one-word batch, where the processor learns from it
    bool get_guess_learn(int32_t il, int32_t di, int64_t n_tokens, llama_moe_cache::guess_learn * out) const {
        if (!ll || !la_ok(il, di, n_tokens) || layers[il].ll_a[di] == nullptr) {
            return false;
        }
        out->a     = layers[il].ll_a[di];
        out->b     = layers[il].ll_b[di];
        out->plain = n_tokens == 1 ? layers[il].ll_plain[di] : nullptr;
        out->x     = n_tokens == 1 ? layers[il].ll_x : nullptr;
        return true;
    }

    // up to la_max of layer il_next's guessed misses (guessed at depth di) go into free or cold slots; layer il computes
    // meanwhile, so its own picks are kept, and so are the slots still going up for other layers (busy)
    void la_prefetch(int32_t il, int32_t il_next, int32_t di, int64_t n_tokens, std::vector<la_job> & jobs) {
        layer & ln = layers[il_next];
        group & gn = groups[ln.ig];
        ggml_backend_t fb = la_backend(gn.id);
        if (fb == nullptr || gn.lru.n_slots < n_expert_used) {
            return;
        }
        const int32_t protect = ln.ig == layers[il].ig ? il : -1;
        int32_t * slots = gn.lru.slot_map[il_next];
        const std::vector<int32_t> & guess = la_guess[di];
        // 0106: a quarter of the group's slots at most going up at once, so a plan always finds a victim
        const int32_t busy_cap = la_nd > 1 ? std::max<int32_t>(1, gn.lru.n_slots/4) : INT32_MAX;
        // Lamplight 0108: a deeper guess is right less often (the test PC: 15-25% used) and its copies queue in front of the
        // ones the next layer needs, so it uploads at most la_deep_max of its surest guesses (the first n_expert_used)
        const bool deep = la_depth[di] > 1;
        const int32_t cap = deep ? std::min(la_max, la_deep_max) : la_max;
        const int32_t r_end = deep ? std::min(la_k, n_expert_used) : la_k;
        std::vector<moe_cache_lru::fill> pf;
        for (int32_t r = 0; r < r_end && (int32_t) pf.size() < cap; ++r) {
            for (int64_t t = 0; t < n_tokens && (int32_t) pf.size() < cap; ++t) {
                int32_t e = guess[t*la_k + r];
                if (la_scramble && e >= 0) {
                    e = (int32_t) ((7*(int64_t) e + 3) % gn.lru.n_expert); // tests: a wrong guess must give the same words
                }
                if (e < 0 || e >= gn.lru.n_expert || slots[e] < gn.n_slots) {
                    continue;
                }
                // Lamplight 0389: with the drive tier on, a guess whose pages are not in RAM is left to the drive tier
                // (a miss then reads it past the map); uploading it from here paged it in through the map, and those
                // pages stayed (npc run 1l, Mistral 5 Nano with route-ahead: free RAM 8 GB -> under 700 MB in 33 s)
                if (dr_on && la_on_drive(ln, e)) {
                    la_n_drive_skipped++;
                    continue;
                }
                if (gn.lru.n_busy >= busy_cap) {
                    la_n_skipped_busy++;
                    r = r_end;
                    break;
                }
                const int32_t s = gn.lru.victim(protect);
                if (gn.lru.key_of[s] >= 0) {
                    gn.lru.slot_map[gn.lru.key_layer(gn.lru.key_of[s])][gn.lru.key_expert(gn.lru.key_of[s])] = gn.lru.empty;
                } else {
                    gn.lru.n_filled++;
                }
                const int32_t key = gn.lru.make_key(il_next, e);
                gn.lru.key_of[s] = key;
                gn.lru.last_use[key] = gn.lru.clock[gn.lru.P(il_next)];
                slots[e] = s;
                gn.lru.move(s, 0);
                if (la_nd > 1) {
                    gn.lru.busy[s] = 1;
                    gn.lru.n_busy++;
                }
                pf.push_back({ e, s });
            }
        }
        if (pf.empty()) {
            return;
        }
        std::sort(pf.begin(), pf.end(), [](const moe_cache_lru::fill & a, const moe_cache_lru::fill & b) { return a.expert < b.expert; });
        for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
            const ggml_tensor * w = ln.experts[ip];
            const size_t es = w->nb[2];
            for (size_t i = 0; i < pf.size();) {
                size_t n = 1;
                while (i + n < pf.size() && pf[i + n].expert == pf[i].expert + (int32_t) n && pf[i + n].slot == pf[i].slot + (int32_t) n) {
                    n++;
                }
                llama_grow_wait_ptr((const uint8_t *) w->data + pf[i].expert*es, n*es); // Lamplight 0299
                jobs.push_back({ fb, gn.banks[ip], (const uint8_t *) w->data + pf[i].expert*es, pf[i].slot*es, n*es });
                la_bytes += n*es;
                i += n;
            }
        }
        la_n_up += pf.size();
        la_n_up_d[di] += pf.size();
        la_target & tg = la_tgt[il_next];
        if (!tg.pending) {
            tg.pending = true;
            tg.waited  = false;
            la_pend.push_back(il_next);
        }
        tg.dev = gn.id;
        for (const auto & f : pf) {
            tg.ahead.emplace_back(f.expert, di);
            if (la_nd > 1) {
                tg.slots.push_back(f.slot);
            }
        }
    }

    // Lamplight 0389: is any matrix of expert e of layer ln read through the drive tier and not in RAM?
    int la_drive_skip = -1;
    size_t la_n_drive_skipped = 0;
    bool la_on_drive(const layer & ln, int32_t e) {
        if (la_drive_skip < 0) {
            const char * v = getenv("LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP");
            la_drive_skip = (v == nullptr || atoi(v) != 0) ? 1 : 0;
        }
        if (la_drive_skip == 0) {
            return false;
        }
        for (const ggml_tensor * w : ln.experts) {
            const size_t es = w->nb[2];
            if (dr_of.count(w) && (dr_all || !dr_resident((const uint8_t *) w->data + (size_t) e*es, es))) {
                return true;
            }
        }
        return false;
    }

    // every depth's guessed misses of layer il, as one batch on the second stream with one event
    void la_prefetch_all(int32_t il, const int32_t * il_next, int64_t n_tokens) {
        std::vector<la_job> jobs;
        int32_t dev = -1;
        for (int32_t di = 0; di < la_nd; ++di) {
            if (il_next[di] >= 0) {
                la_prefetch(il, il_next[di], di, n_tokens, jobs);
                dev = groups[layers[il_next[di]].ig].id;
            }
        }
        if (jobs.empty()) {
            return;
        }
        if (la_inline) {
            for (const la_job & j : jobs) {
                ggml_backend_tensor_set_async(j.backend, j.bank, j.src, j.offset, j.size);
            }
            return;
        }
        ggml_backend_event_t ev = la_events[(size_t) dev*la_n_ev + la_ev_next[dev]++ % la_n_ev];
        for (int32_t di = 0; di < la_nd; ++di) {
            if (il_next[di] >= 0 && la_tgt[il_next[di]].pending) {
                la_tgt[il_next[di]].ev = ev;
            }
        }
        {
            std::lock_guard<std::mutex> lock(la_mutex);
            la_jobs        = std::move(jobs);
            la_job_event   = ev;
            la_job_backend = la_backends[dev];
            la_has_work    = true;
        }
        la_cv.notify_all();
    }

    // Lamplight 0042: the doorbell (LLAMA_MOE_DOORBELL=1, with --moe-cache-cpu-share above 0)
    // Today each cached layer stops the card in copy(): the picks come back to the host, the host plans hits and misses,
    // and only then is the card's part queued; the processor's part runs in its own split that the card waits on. With
    // the doorbell, a written word's graph has no stop: the card looks up the slots itself in a mirror of the slot map
    // (db_map, changed only between words), writes the picks and the expert input into shared memory and rings (seq + 1).
    // A thread here (db_worker) sees the ring, computes the misses from the host experts with the same processor code as
    // the old CPU part (a small graph per layer made from the same build_experts, db_side), writes them back, and sets
    // done; the card waits for done after its own experts and adds the two once. The cache's bookkeeping (LRU, learning
    // 0031, the trace) runs in that thread too, and what it decides to bring in goes up between words (db_pending).
    // The mirror only changes between words, and with the CPU share at 1, a full cache and learning off nothing is
    // brought in while writing, so the words are the same as share 1 without the doorbell.
    bool    db_on       = false; // asked for and set up
    bool    db_card     = false; // the card rings it (CUDA), else the processor's own steps (ggml-cpu) ring it
    bool    db_stall    = false; // tests (LLAMA_MOE_DOORBELL_STALL): the thread never answers, so the wait times out
    bool    db_force_cpu_ring = false; // LLAMA_MOE_DOORBELL_CPU_RING: the processor's own steps ring it, on any card (tests, the stand-in card)
    bool    db_dirty    = true;  // the mirrors must be made again from the live slot maps before the next word
    mutable bool db_built = false; // the last graph was made with the doorbell
    int32_t db_timeout  = 10000; // ms the card waits for the processor's part, then it stops with a message
    int64_t db_n_embd   = 0;
    size_t  db_size     = 0;
    ggml_moe_doorbell * db_bell = nullptr;
    void *  db_bell_dev = nullptr;
    void (*db_free_fn)(void *) = nullptr;
    std::vector<uint8_t> db_bell_mem;   // the processor's version: plain memory
    ggml_backend_buffer_ptr db_bell_buf; // the doorbell's memory as a CPU buffer, for the inputs and the result of db_side
    struct db_fill { int32_t il, expert, slot, key, old = -1; }; // 0058: old, the key the slot held (for the shelf)
    std::vector<db_fill> db_pending;    // decided while writing, uploaded between words
    std::vector<moe_cache_lru::fill> db_fills, db_cpu;
    size_t  db_rings = 0, db_rings_cpu = 0, db_deferred = 0, db_up = 0, db_up_bytes = 0;

    // the processor's part of one layer for one batch size, made once and kept
    struct db_side_graph {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr cpu_buf; // over cpu_ids
        ggml_cgraph * gf = nullptr;
        ggml_gallocr_t galloc = nullptr;
        std::vector<uint8_t> cpu_mem;
        int32_t * cpu_ids = nullptr; // the picks the processor does, -1 for the card's (64-byte aligned in cpu_mem)
        ~db_side_graph() {
            if (galloc != nullptr) {
                ggml_gallocr_free(galloc);
            }
        }
    };
    std::map<std::tuple<int32_t, int64_t, int64_t>, std::unique_ptr<db_side_graph>> db_sides;
    std::mutex db_sides_mutex;

    // the thread and its own processor backend (its own threads, so it never waits on the graph's)
    ggml_backend_t db_cpu_backend = nullptr;
    ggml_threadpool_t db_tp = nullptr;
    void (*db_tp_free)(ggml_threadpool_t) = nullptr;
    std::thread db_thread, db_watch;
    std::mutex db_mutex;
    std::condition_variable db_cv;
    uint64_t db_arm = 0;
    bool db_stop = false;

    void db_init() {
        const device & d = *std::find_if(devices.begin(), devices.end(), [](const device & x) { return x.host_bytes > 0; });
        db_size = ggml_moe_doorbell_size(db_n_embd, n_expert_used);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
        using alloc_t = void * (*)(size_t, void **);
        auto alloc_fn = reg ? (alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_doorbell_alloc") : nullptr;
        auto free_fn  = reg ? (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_doorbell_free") : nullptr;
        if (alloc_fn != nullptr && free_fn != nullptr && !db_force_cpu_ring) {
            void * dev = nullptr;
            void * host = alloc_fn(db_size, &dev);
            if (host != nullptr) {
                // can the card ring it? (Volta or newer, mapped memory)
                ggml_tensor probe = {};
                probe.op = GGML_OP_MOE_DOORBELL;
                const int64_t dp = (int64_t) (intptr_t) dev;
                memcpy(probe.op_params + 6, &dp, sizeof(dp));
                if (ggml_backend_supports_op(d.backend, &probe)) {
                    db_bell     = (ggml_moe_doorbell *) host;
                    db_bell_dev = dev;
                    db_free_fn  = free_fn;
                    db_card     = true;
                } else {
                    free_fn(host);
                }
            }
        }
        if (!db_card && !db_force_cpu_ring) {
            // Vulkan, Metal, the stand-in card: the old path, unchanged
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_DOORBELL NOT USED: this card can't ring it (it needs an NVIDIA card, Volta or newer)\n");
            db_on = false;
            return;
        }
        if (!db_card) {
            db_bell_mem.assign(db_size + 64, 0);
            db_bell = (ggml_moe_doorbell *) (((uintptr_t) db_bell_mem.data() + 63) & ~(uintptr_t) 63);
        }
        db_bell_buf.reset(ggml_backend_cpu_buffer_from_ptr(db_bell, db_size));
        LLAMA_LOG_INFO("llama_moe_cache: the MoE cache rings a doorbell while writing (LLAMA_MOE_DOORBELL): the card's experts and "
                       "the processor's misses run at the same time, joined once a layer; %s (%.0f KiB shared, wait at most %d ms)\n",
                       db_card ? "the card rings it itself (mapped memory)" : "the processor's own steps ring it (LLAMA_MOE_DOORBELL_CPU_RING, it overlaps less)",
                       db_size/1024.0, db_timeout);
    }

    bool db_ready() const {
        if (!db_on || lent || filling || reading) {
            return false;
        }
        for (const group & g : groups) {
            if (g.n_slots > 0 && g.lru.n_filled < g.lru.n_slots) {
                return false; // until the cache is full, misses are uploaded as they come (the old path)
            }
        }
        return true;
    }

    bool doorbell_on(int32_t il, int64_t n_tokens, int64_t n_used, int64_t n_embd) const {
        const bool res = db_ready() && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 && layers[il].db_map != nullptr &&
            n_tokens >= 1 && n_tokens <= GGML_MOE_DOORBELL_MAX_TOKENS && n_used >= 1 && n_used <= n_expert_used && n_used <= n_zero &&
            n_embd == db_n_embd && n_tokens*n_used <= groups[layers[il].ig].n_slots;
        if (res) {
            db_built = true;
        }
        return res;
    }

    ggml_backend_t doorbell_backend(int32_t il, ggml_backend_t cpu) const {
        return db_card ? backend(il) : cpu;
    }

    ggml_tensor * doorbell_ring(ggml_context * ctx, int32_t il, ggml_tensor * cur, ggml_tensor * ids) const {
        const layer & l = layers[il];
        return ggml_moe_doorbell_ring(ctx, cur, ids, db_card ? l.db_map : l.db_map_host, groups[l.ig].n_slots, il,
            db_bell, db_card ? db_bell_dev : nullptr);
    }

    ggml_tensor * doorbell_join(ggml_context * ctx, int32_t il, ggml_tensor * cached, ggml_tensor * slots) const {
        return ggml_moe_doorbell_join(ctx, cached, slots, groups[layers[il].ig].n_slots, il, db_timeout,
            db_bell, db_card ? db_bell_dev : nullptr);
    }

    // the processor's part of layer il for n_tokens tokens, made by build() from inputs that sit in the doorbell's memory
    void doorbell_side(int32_t il, int64_t n_tokens, int64_t n_used, const llama_moe_cache::doorbell_build_t & build, bool round) {
        std::lock_guard<std::mutex> lock(db_sides_mutex);
        auto & slot = db_sides[{ il, n_tokens, n_used }];
        if (slot) {
            return; // the same layer and sizes make the same steps
        }
        auto side = std::make_unique<db_side_graph>();
        ggml_init_params params = {
            /*.mem_size   =*/ 512*ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        side->ctx.reset(ggml_init(params));
        ggml_context * ctx = side->ctx.get();
        ggml_backend_buffer_t bb = db_bell_buf.get();
        auto place = [&](ggml_tensor * t, void * data, ggml_backend_buffer_t buf) {
            t->data   = data;
            t->buffer = buf;
        };
        const size_t cpu_bytes = (size_t) n_used*n_tokens*sizeof(int32_t);
        side->cpu_mem.assign(cpu_bytes + 64, 0xff);
        side->cpu_ids = (int32_t *) (((uintptr_t) side->cpu_mem.data() + 63) & ~(uintptr_t) 63);
        ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, db_n_embd, 1, n_tokens);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * cpu  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        place(cur, (uint8_t *) db_bell + GGML_MOE_DOORBELL_OFF_CUR, bb);
        place(ids, (uint8_t *) db_bell + GGML_MOE_DOORBELL_OFF_IDS, bb);
        side->cpu_buf.reset(ggml_backend_cpu_buffer_from_ptr(side->cpu_ids, cpu_bytes));
        place(cpu, side->cpu_ids, side->cpu_buf.get());
        ggml_tensor * res = build(ctx, cur, ids, cpu);
        GGML_ASSERT(res->type == GGML_TYPE_F32 && res->ne[0] == db_n_embd && res->ne[1] == n_used && res->ne[2] == n_tokens);
        // the result goes straight into the doorbell's memory, where the card's join reads it
        void * out = (uint8_t *) db_bell + ggml_moe_doorbell_off_out(db_n_embd);
        if (!ggml_is_view(res) && ggml_is_contiguous(res) && res->data == nullptr) {
            place(res, out, bb);
        } else {
            ggml_tensor * dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, db_n_embd, n_used, n_tokens);
            place(dst, out, bb);
            res = ggml_cpy(ctx, res, dst);
        }
        side->gf = ggml_new_graph_custom(ctx, 512, false);
        ggml_build_forward_expand(side->gf, res);
        for (int i = 0; i < ggml_graph_n_nodes(side->gf); ++i) {
            ggml_tensor * node = ggml_graph_node(side->gf, i);
            // Lamplight 0040: round like the card, as the old CPU part did
            if (round && node->op == GGML_OP_MUL_MAT_ID) {
                const int32_t one = 1;
                memcpy(node->op_params, &one, sizeof(one));
            }
            for (ggml_tensor * src : node->src) {
                if (src != nullptr && src->op == GGML_OP_NONE && src->data != nullptr) {
                    GGML_ASSERT(src->buffer != nullptr && ggml_backend_buffer_is_host(src->buffer) && "the doorbell's processor part reads a weight off the host");
                }
            }
        }
        side->galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(side->galloc, side->gf)) {
            throw std::runtime_error("failed to allocate the MoE doorbell's processor part");
        }
        slot = std::move(side);
    }

    db_side_graph * db_find_side(int32_t il, int64_t n_tokens, int64_t n_used) {
        std::lock_guard<std::mutex> lock(db_sides_mutex);
        auto it = db_sides.find({ il, n_tokens, n_used });
        return it == db_sides.end() ? nullptr : it->second.get();
    }

    void db_start(int n_threads) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr || (db_cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr)) == nullptr) {
            throw std::runtime_error("the MoE doorbell needs the processor backend");
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto tp_new = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        db_tp_free  = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        auto set_tp = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        auto set_nt = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        n_threads = std::max(1, n_threads);
        if (set_nt) {
            set_nt(db_cpu_backend, n_threads);
        }
        // a kept pool of threads: without one the processor backend starts new threads for each graph
        if (tp_new && set_tp && db_tp_free) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
            db_tp = tp_new(&tpp);
            if (db_tp) {
                set_tp(db_cpu_backend, db_tp);
            }
        }
        // read here, before the first ring can come: a thread that starts late must still answer it
        const uint32_t served = ((volatile ggml_moe_doorbell *) db_bell)->seq;
        db_thread = std::thread([this, served] { db_worker(served); });
        if (db_card) {
            db_watch = std::thread([this] { db_watchdog(); });
        }
    }

    // the card gave up waiting: stop with the reason (the card stops itself a few seconds later if this doesn't run)
    void db_check_err() const {
        const volatile ggml_moe_doorbell * vb = db_bell;
        if (vb != nullptr && vb->err != 0) {
            GGML_ABORT("MoE doorbell (LLAMA_MOE_DOORBELL): layer %d waited %d ms for the processor's part of its experts and "
                       "gave up: the processor's thread did not answer. Unset LLAMA_MOE_DOORBELL to use the old path, or raise "
                       "LLAMA_MOE_DOORBELL_TIMEOUT_MS", (int) vb->err_layer, (int) vb->err_ms);
        }
    }

    void db_watchdog() {
        std::unique_lock<std::mutex> lock(db_mutex);
        while (!db_stop) {
            db_cv.wait_for(lock, std::chrono::milliseconds(5));
            db_check_err();
        }
    }

    // spins while a word is being written (woken by doorbell_between_words); after 20 ms without a ring it looks every
    // 1 to 10 ms instead (a graph can take long to lay out between the wake and its first ring), so a ring is never missed
    void db_worker(uint32_t served) {
        volatile ggml_moe_doorbell * vb = db_bell;
        uint64_t seen   = 0;
        for (;;) {
            auto last = std::chrono::steady_clock::now();
            for (uint32_t spin = 0;; ++spin) {
                const uint32_t seq = vb->seq;
                if (seq != served) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    served = seq;
                    if (db_answer(seq)) {
                        std::atomic_thread_fence(std::memory_order_release);
                        vb->done = seq;
                    }
                    last = std::chrono::steady_clock::now();
                    spin = 0;
                    continue;
                }
                if ((spin & 1023) == 1023) {
                    std::lock_guard<std::mutex> lock(db_mutex);
                    if (db_stop) {
                        return;
                    }
                    if (db_arm != seen) {
                        seen = db_arm;
                        last = std::chrono::steady_clock::now();
                    } else if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(20)) {
                        break;
                    }
                }
                if (spin > 65536) {
                    std::this_thread::yield();
                }
            }
            // resting: woken at once by the next word, and looking for a ring now and then
            std::unique_lock<std::mutex> lock(db_mutex);
            for (int ms = 1;; ms = std::min(ms + 1, 10)) {
                db_cv.wait_for(lock, std::chrono::milliseconds(ms), [&] { return db_stop || db_arm != seen; });
                if (db_stop) {
                    return;
                }
                if (db_arm != seen || vb->seq != served) {
                    seen = db_arm;
                    break;
                }
            }
        }
    }

    // one ring: the misses of the layer on the processor, then the bookkeeping; false if it must not answer (tests)
    bool db_answer(uint32_t seq) {
        GGML_UNUSED(seq);
        const volatile ggml_moe_doorbell * vb = db_bell;
        const int32_t il     = vb->layer;
        const int32_t n_tok  = vb->n_tokens;
        const int32_t n_used = vb->n_used;
        db_side_graph * side = il >= 0 && il < (int32_t) layers.size() ? db_find_side(il, n_tok, n_used) : nullptr;
        if (side == nullptr) {
            GGML_ABORT("MoE doorbell: layer %d rang for %d tokens and %d experts, but has no processor part for that", il, n_tok, n_used);
        }
        const layer & l = layers[il];
        group & g = groups[l.ig];
        const int32_t * ids = (const int32_t *) ((const uint8_t *) db_bell + GGML_MOE_DOORBELL_OFF_IDS);
        const int32_t * map = (const int32_t *) l.db_map_host->data;
        const size_t n_ids = (size_t) n_tok*n_used;
        bool any = false;
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t e = ids[i];
            GGML_ASSERT(e >= 0 && e < g.lru.n_expert);
            // the card read a zero slot for exactly these: they are the processor's
            side->cpu_ids[i] = map[e] >= g.n_slots ? e : -1;
            any = any || side->cpu_ids[i] >= 0;
        }
        db_rings++;
        if (any) {
            db_rings_cpu++;
            if (ggml_backend_graph_compute(db_cpu_backend, side->gf) != GGML_STATUS_SUCCESS) {
                GGML_ABORT("MoE doorbell: the processor's part of layer %d failed", il);
            }
        }
        if (db_stall) {
            return false;
        }
        db_plan(il, ids, n_ids, n_tok, n_used);
        return true;
    }

    // what copy() does after its sync, for the next word: the LRU, learning (0031) and the trace
    void db_plan(int32_t il, const int32_t * ids_in, size_t n_ids, int64_t n_tok, int32_t n_used) {
        layer & l = layers[il];
        group & g = groups[l.ig];
        if (trace != nullptr) {
            const int32_t rec[3] = { il, n_used, (int32_t) n_ids };
            fwrite(rec, sizeof(int32_t), 3, trace);
            fwrite(ids_in, sizeof(int32_t), n_ids, trace);
        }
        const uint32_t share_q = g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_learn = 0;
        if (learn_every > 0 && share_q > 0) {
            l.learn_tokens += n_tok;
            if (l.learn_tokens >= learn_every) {
                n_learn = 1;
            }
        }
        const size_t learned_before = n_learned;
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids_in, n_ids, n_tok, n_used, n_zero, n_cpu, db_fills, db_cpu, n_hit, n_learn, learn_margin, &n_learned)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (n_learned > learned_before) {
            l.learn_tokens = 0;
        }
        // decide now, bring in next word: this word computed them on the processor
        for (const auto & f : db_fills) {
            db_pending.push_back({ il, f.expert, f.slot, g.lru.make_key(il, f.expert), f.old });
        }
        db_deferred += db_fills.size();
        stats & st = n_ids <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += db_fills.size() + db_cpu.size();
        st.cpu    += db_fills.size() + db_cpu.size();
        if (log_every > 0 && ++n_updates % log_every == 0) {
            log_stats();
        }
    }

    // between two words: the card has finished (so every ring was answered), the experts decided on go up, the mirrors
    // are made again, and the thread is woken for the next word. Returns true if the graphs must be made again.
    bool doorbell_between_words(int n_threads) {
        if (!db_on) {
            return false;
        }
        for (const device & d : devices) {
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
            }
        }
        db_check_err();
        const bool banks = !lent && !filling && !reading;
        if (!db_pending.empty()) {
            if (banks) {
                // Lamplight 0058: with the shelf (0049), the expert a slot really holds goes onto the shelf before the
                // slot is filled (the first fill of a slot in this word names it), and a fill the shelf holds comes from it
                std::unordered_map<int64_t, int32_t> was;
                if (tl_on) {
                    for (const db_fill & f : db_pending) {
                        was.emplace(((int64_t) layers[f.il].ig << 32) | (uint32_t) f.slot, f.old);
                    }
                }
                for (const db_fill & f : db_pending) {
                    group & g = groups[layers[f.il].ig];
                    if (g.lru.key_of[f.slot] != f.key) {
                        continue; // taken again later in the same word
                    }
                    if (tl_on) {
                        const ggml_backend_t be = devices[g.id].backend;
                        const auto it = tl_of.find(f.key);
                        const int32_t from = it != tl_of.end() ? it->second : -1;
                        if (from >= 0) {
                            tl_entries[from].pin = true; // not given to the old expert below
                        }
                        const int32_t old = was[((int64_t) layers[f.il].ig << 32) | (uint32_t) f.slot];
                        if (old >= 0) {
                            tl_put(g, old, f.slot, be);
                        }
                        if (from >= 0) {
                            const tl_entry & en = tl_entries[from];
                            size_t at = 0;
                            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                                const ggml_tensor * bank = g.banks[ip];
                                const size_t n = g.ref[ip]->nb[2];
                                tl_copy(be, en.t->buffer, (char *) en.t->data + en.off + at, bank->buffer, (char *) bank->data + (size_t) f.slot*bank->nb[2], n);
                                at += n;
                            }
                            tl_hits++;
                            tl_hit_bytes += at;
                            tl_release(from);
                            db_up++;
                            continue;
                        }
                    }
                    for (size_t ip = 0; ip < layers[f.il].experts.size(); ++ip) {
                        const ggml_tensor * w = layers[f.il].experts[ip];
                        const size_t es = w->nb[2];
                        llama_grow_wait_ptr((const uint8_t *) w->data + (size_t) f.expert*es, es); // Lamplight 0299
                        ggml_backend_tensor_set_async(devices[g.id].backend, g.banks[ip], (const uint8_t *) w->data + (size_t) f.expert*es, (size_t) f.slot*es, es);
                        db_up_bytes += es;
                        stats_small.bytes += es;
                    }
                    db_up++;
                }
            }
            db_pending.clear();
            db_dirty = true;
        }
        if (db_dirty && banks) {
            for (const group & g : groups) {
                for (int32_t il : g.layers) {
                    const layer & l = layers[il];
                    if (l.db_map == nullptr || l.slot_map == nullptr) {
                        continue;
                    }
                    memcpy(l.db_map_host->data, l.slot_map->data, ggml_nbytes(l.db_map_host));
                    ggml_backend_tensor_set_async(devices[g.id].backend, l.db_map, l.db_map_host->data, 0, ggml_nbytes(l.db_map));
                }
            }
            db_dirty = false;
        }
        const bool ready = db_ready();
        const bool drop  = ready != db_built;
        if (ready) {
            if (db_cpu_backend == nullptr) {
                db_start(n_threads);
            }
            {
                std::lock_guard<std::mutex> lock(db_mutex);
                db_arm++;
            }
            db_cv.notify_all();
        }
        if (drop) {
            db_built = false; // set again by the next graph that rings
        }
        return drop;
    }

    // the banks are freed or laid out again from the slot maps (which hold what was decided), so nothing waits to go up
    void db_lost() {
        db_pending.clear();
        db_dirty = true;
    }

    void db_shutdown() {
        if (db_thread.joinable() || db_watch.joinable()) {
            {
                std::lock_guard<std::mutex> lock(db_mutex);
                db_stop = true;
            }
            db_cv.notify_all();
            if (db_thread.joinable()) {
                db_thread.join();
            }
            if (db_watch.joinable()) {
                db_watch.join();
            }
        }
        db_sides.clear();
        if (db_cpu_backend != nullptr) {
            ggml_backend_free(db_cpu_backend);
            db_cpu_backend = nullptr;
        }
        if (db_tp != nullptr && db_tp_free != nullptr) {
            db_tp_free(db_tp);
            db_tp = nullptr;
        }
        db_bell_buf.reset();
        if (db_card && db_bell != nullptr && db_free_fn != nullptr) {
            db_free_fn(db_bell);
        }
        db_bell = nullptr;
    }

    // Lamplight 0043 (LLAMA_MOE_STANDIN): while writing (one-word batches), a picked expert that is not on the card
    // can be played by one that is, instead of being copied in (or computed on the processor). It changes the words, so
    // it is off unless the key is set, and Bob only sets it in Turbo mode. The ways (after Strata-HotRod, MIT):
    //   rank  the cached expert the router scored best for this word, that the word didn't pick (what HotRod does)
    //   near  the cached expert whose router column is most like the missed one's (cosine, worked out once at load)
    //   drop  no stand-in: the missed expert counts for nothing
    // The stand-in counts with its own router score, then the kept weights are scaled back to the word's total (for
    // drop: the hits share the missed one's part). At most LLAMA_MOE_STANDIN_MAX (default 2) misses a layer a word get
    // one, the lightest first, never the word's top pick; the others are copied in as before. Long reads never use it.
    // Lamplight 0053 (LLAMA_MOE_STANDIN=drive): a miss is stood in for only when it is on the drive alone (its pages
    // are not in RAM), so the card never waits on the drive while writing. The stand-in is the best-scored unpicked
    // expert on the card or in RAM (one in RAM is copied up as usual, fast), and the missed expert is read into RAM in
    // the background (sd_warm), so a later word that picks it finds it there. Misses in RAM are copied as before.
    enum sp_way { SP_OFF, SP_DROP, SP_NEAR, SP_RANK, SP_DRIVE };
    int     sp_mode = SP_OFF;
    bool    sp_heal_on = false; // Lamplight 0326: LLAMA_MOE_STANDIN_HEAL with stand-ins on
    int32_t sp_max  = 2;
    int64_t sp_word = 0;       // one-word batches seen, for the log
    int32_t sp_last = -1;      // the layer of the last one-word lookup
    size_t  sp_n = 0, sp_words = 0, sp_copied = 0;
    struct sp_pair { int32_t pick; int32_t miss; int32_t standin; };
    std::vector<sp_pair> sp_pairs;
    std::vector<int32_t> sp_orig;  // the word's picks as the router made them

    static const char * sp_name(int m) {
        return m == SP_DROP ? "drop" : m == SP_NEAR ? "near" : m == SP_RANK ? "rank" : m == SP_DRIVE ? "drive" : "off";
    }

    void sp_init(bool no_alloc) {
        const char * v = getenv("LLAMA_MOE_STANDIN");
        if (no_alloc || v == nullptr || *v == '\0' || strcmp(v, "0") == 0 || strcmp(v, "off") == 0) {
            if (!no_alloc && llama_moe_standin_heal_mode() > 0) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_STANDIN_HEAL NOT USED: heal adapters add only where a stand-in plays, and LLAMA_MOE_STANDIN is off\n", __func__);
            }
            return;
        }
        if (llama_moe_standin::asked()) {
            return; // Lamplight 0608: its own code, handed in by the context (set_standin)
        }
        sp_mode = strcmp(v, "drop") == 0 ? SP_DROP : strcmp(v, "near") == 0 ? SP_NEAR : strcmp(v, "rank") == 0 ? SP_RANK : strcmp(v, "drive") == 0 ? SP_DRIVE : SP_OFF;
        if (sp_mode == SP_OFF) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_STANDIN=%s NOT USED: it must be score, rank, near, drop or drive\n", __func__, v);
            return;
        }
        if (sp_mode == SP_DRIVE) {
            sp_max = n_expert_used - 1; // every pick but the top one, when it is on the drive alone
        }
        if (const char * k = getenv("LLAMA_MOE_STANDIN_MAX"); k != nullptr && *k != '\0') {
            sp_max = atoi(k);
        }
        sp_max = std::clamp<int32_t>(sp_max, 1, std::max<int32_t>(1, n_expert_used - 1));
        if (sp_mode == SP_DRIVE) {
            sd_test_none = getenv("LLAMA_MOE_STANDIN_TEST_NO_RAM") != nullptr && atoi(getenv("LLAMA_MOE_STANDIN_TEST_NO_RAM")) > 0;
            sd_start();
            LLAMA_LOG_WARN("%s: !!! MoE drive stand-ins ON (LLAMA_MOE_STANDIN=drive): while writing, up to %d picked experts a layer a word "
                           "that are on the drive alone (not in RAM) are played by the best-scored expert on the card or in RAM, and read into "
                           "RAM in the background. Misses in RAM are copied as before. The words change when it stands in.\n", __func__, sp_max);
        } else
        LLAMA_LOG_WARN("%s: !!! MoE stand-ins ON (LLAMA_MOE_STANDIN=%s): while writing, up to %d missed experts a layer a word "
                       "are played by experts already on the card. The words change: this is an experiment.\n", __func__, sp_name(sp_mode), sp_max);
        // Lamplight 0326: heal adapters add their expert part where a stand-in plays, at the missed expert's row
        sp_heal_on = llama_moe_standin_heal_mode() > 0;
        if (sp_heal_on) {
            LLAMA_LOG_WARN("%s: !!! MoE stand-in heal ON (LLAMA_MOE_STANDIN_HEAL=%s): %s add their expert part only to the picks a "
                           "stand-in plays, at the missed expert's row\n", __func__, getenv("LLAMA_MOE_STANDIN_HEAL"),
                           llama_moe_standin_heal_mode() == 2 ? "all adapters" : "adapters marked adapter.lora.moe_heal");
        }
        if (db_on) {
            // Lamplight 0042: a word written through the doorbell plans on the card, with no copy callback to stand in
            LLAMA_LOG_WARN("%s: !!! MoE stand-ins are off while the doorbell (LLAMA_MOE_DOORBELL) runs: only the words written "
                           "the usual way (before the cache is full, or where the doorbell can't ring) get stand-ins\n", __func__);
        }
    }

    // after the buffers are made: every factor 1, and for near the likeness of the router columns
    void sp_load(const llama_model & model) {
        if (sp_mode == SP_OFF) {
            return;
        }
        for (layer & l : layers) {
            if (l.sp_scale == nullptr) {
                continue;
            }
            l.sp_scale_host.assign(l.sp_scale->ne[1], 1.0f);
            ggml_backend_tensor_set(l.sp_scale, l.sp_scale_host.data(), 0, ggml_nbytes(l.sp_scale));
            if (l.sp_heal != nullptr) {
                const std::vector<float> zero(l.sp_heal->ne[1], 0.0f);
                ggml_backend_tensor_set(l.sp_heal, zero.data(), 0, ggml_nbytes(l.sp_heal));
            }
            l.sp_score.assign(l.sp_scores->ne[0], 0.0f);
        }
        if (sp_mode != SP_NEAR) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::atomic<size_t> n_done{0};
        std::atomic<size_t> next{0};
        std::mutex read_mutex;
        // the layers are spread over a few threads: a big brain has tens of layers of hundreds of experts
        auto work = [&]() {
        for (size_t il = next++; il < layers.size(); il = next++) {
            layer & l = layers[il];
            const ggml_tensor * gi = model.layers[il].ffn_gate_inp;
            if (l.sp_scale == nullptr || gi == nullptr || gi->ne[1] != l.sp_scores->ne[0] || gi->ne[1] > 65535) {
                continue;
            }
            const int64_t n_embd = gi->ne[0];
            const int64_t n_exp  = gi->ne[1];
            const auto * tt = ggml_get_type_traits(gi->type);
            if (gi->type != GGML_TYPE_F32 && tt->to_float == nullptr) {
                continue;
            }
            std::vector<uint8_t> raw(ggml_nbytes(gi));
            {
                std::lock_guard<std::mutex> lock(read_mutex); // one read at a time: a backend (RPC) may not take two at once
                ggml_backend_tensor_get(gi, raw.data(), 0, raw.size());
            }
            std::vector<float> col((size_t) n_embd*n_exp);
            for (int64_t e = 0; e < n_exp; ++e) {
                const uint8_t * row = raw.data() + e*gi->nb[1];
                float * out = col.data() + e*n_embd;
                if (gi->type == GGML_TYPE_F32) {
                    memcpy(out, row, n_embd*sizeof(float));
                } else {
                    tt->to_float(row, out, n_embd);
                }
                double norm = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) {
                    norm += (double) out[i]*out[i];
                }
                const float inv = norm > 0.0 ? (float) (1.0/std::sqrt(norm)) : 0.0f;
                for (int64_t i = 0; i < n_embd; ++i) {
                    out[i] *= inv;
                }
            }
            const int32_t nn = (int32_t) std::min<int64_t>(64, n_exp - 1);
            l.sp_near.assign((size_t) n_exp*nn, 0);
            std::vector<std::pair<float, int32_t>> sim(n_exp);
            for (int64_t a = 0; a < n_exp; ++a) {
                for (int64_t b = 0; b < n_exp; ++b) {
                    float d = 0.0f;
                    const float * x = col.data() + a*n_embd;
                    const float * y = col.data() + b*n_embd;
                    for (int64_t i = 0; i < n_embd; ++i) {
                        d += x[i]*y[i];
                    }
                    sim[b] = { b == a ? -2.0f : d, (int32_t) b };
                }
                std::partial_sort(sim.begin(), sim.begin() + nn, sim.end(), [](const auto & x, const auto & y) {
                    return x.first != y.first ? x.first > y.first : x.second < y.second;
                });
                for (int32_t k = 0; k < nn; ++k) {
                    l.sp_near[a*nn + k] = (uint16_t) sim[k].second;
                }
            }
            l.sp_nn = nn;
            n_done++;
        }
        };
        const unsigned n_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < n_threads; ++i) {
            pool.emplace_back(work);
        }
        work();
        for (std::thread & t : pool) {
            t.join();
        }
        LLAMA_LOG_INFO("%s: MoE stand-ins: router likeness of %zu layers worked out in %.1f s\n", __func__, n_done.load(), (ggml_time_us() - t0)/1e6);
    }

    // the graph of a one-word batch copies the router scores here and applies sp_scale; sigmoid: the router's gating
    ggml_tensor * get_standin_scores(int32_t il, int64_t n_tokens, bool sigmoid) const {
        if (sp_mode == SP_OFF || n_tokens != 1 || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 ||
                layers[il].sp_scores == nullptr || reading || lent || filling) {
            return nullptr;
        }
        if (sp_mode == SP_NEAR && layers[il].sp_near.empty()) {
            return nullptr;
        }
        layers[il].sp_hooked  = true;
        layers[il].sp_sigmoid = sigmoid;
        return layers[il].sp_scores;
    }

    ggml_tensor * get_standin_scale(int32_t il) const {
        return sp_mode == SP_OFF || il < 0 || il >= (int32_t) layers.size() ? nullptr : layers[il].sp_scale;
    }

    ggml_tensor * get_standin_heal(int32_t il) const {
        return sp_mode == SP_OFF || il < 0 || il >= (int32_t) layers.size() ? nullptr : layers[il].sp_heal;
    }

    ggml_tensor * get_own_mask(int32_t il) const {
        return il < 0 || il >= (int32_t) layers.size() ? nullptr : layers[il].own_mask;
    }

    // Lamplight 0326: the own-slot masks never change: 1 for the cached slots, 0 for the zero slots
    void own_load() {
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                ggml_tensor * m = layers[il].own_mask;
                if (m == nullptr) {
                    continue;
                }
                std::vector<float> v(m->ne[1], 0.0f);
                std::fill(v.begin(), v.begin() + std::min<int64_t>(g.n_slots, m->ne[1]), 1.0f);
                ggml_backend_tensor_set(m, v.data(), 0, ggml_nbytes(m));
            }
        }
    }

    // the router weight of an expert, up to a factor shared by the word (enough for ratios)
    // 0053: is every matrix of expert e of this layer in RAM (first and last page)? An expert not in a host buffer (on
    // the card, or read in whole) counts as in RAM.
    bool sd_in_ram(const layer & l, int32_t e) const {
        if (sd_test_none) {
            return false; // LLAMA_MOE_STANDIN_TEST_NO_RAM=1 (tests): as if no expert were in RAM
        }
        for (const ggml_tensor * w : l.experts) {
            if (w->data == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                return true;
            }
            if (!dr_resident((const uint8_t *) w->data + (size_t) e*w->nb[2], w->nb[2])) {
                return false;
            }
        }
        return true;
    }
    // the background reads: one thread touches each page of a missed expert, so the system reads it into RAM
    struct sd_item { const layer * l; int32_t e; };
    std::thread sd_thread;
    mutable std::mutex sd_mutex;
    std::condition_variable sd_cv;
    std::deque<sd_item> sd_q;
    std::set<std::pair<const layer *, int32_t>> sd_queued;
    bool sd_stop = false;
    size_t sd_drive_only = 0, sd_from_ram = 0, sd_warm_done = 0, sd_warm_dropped = 0;
    std::atomic<size_t> sd_warm_bytes{0};
    static constexpr size_t sd_q_max = 512;
    bool sd_test_none = false;

    void sd_start() {
        sd_thread = std::thread([this] {
            static const size_t page = dr_page();
            for (;;) {
                sd_item it;
                {
                    std::unique_lock<std::mutex> lock(sd_mutex);
                    sd_cv.wait(lock, [&] { return sd_stop || !sd_q.empty(); });
                    if (sd_stop) {
                        return;
                    }
                    it = sd_q.front();
                    sd_q.pop_front();
                    if (rf_low.load()) {
                        sd_queued.erase({ it.l, it.e }); // 0054: under the RAM floor, the read is dropped
                        sd_warm_dropped++;
                        continue;
                    }
                }
                size_t got = 0;
                for (const ggml_tensor * w : it.l->experts) {
                    if (w->data == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                        continue;
                    }
                    const volatile uint8_t * p = (const volatile uint8_t *) w->data + (size_t) it.e*w->nb[2];
                    const size_t n = w->nb[2];
#if defined(__linux__) || defined(__APPLE__)
                    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
                    madvise((void *) a, (uintptr_t) p + n - a, MADV_WILLNEED);
#endif
                    uint8_t sink = 0;
                    for (size_t o = 0; o < n; o += page) {
                        sink ^= p[o];
                    }
                    sink ^= p[n - 1];
                    (void) sink;
                    got += n;
                }
                sd_warm_bytes += got;
                std::lock_guard<std::mutex> lock(sd_mutex);
                sd_queued.erase({ it.l, it.e });
                sd_warm_done++;
            }
        });
    }
    void sd_queue(const layer & l, int32_t e) {
        const std::pair<const layer *, int32_t> key = { &l, e };
        std::lock_guard<std::mutex> lock(sd_mutex);
        if (sd_queued.count(key)) {
            return;
        }
        if (sd_q.size() >= sd_q_max || rf_low.load()) {
            sd_warm_dropped++; // 0054: no background reads while free RAM is under the floor
            return;
        }
        sd_queued.insert(key);
        sd_q.push_back({ &l, e });
        sd_cv.notify_one();
    }
    void sd_shutdown() {
        if (!sd_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(sd_mutex);
            sd_stop = true;
            sd_q.clear();
        }
        sd_cv.notify_all();
        sd_thread.join();
    }

    float sp_weight(const layer & l, int32_t e, float top) const {
        const float x = l.sp_score[e];
        return l.sp_sigmoid ? 1.0f/(1.0f + std::exp(-x)) : std::exp(x - top);
    }

    // before the plan: pick the stand-ins of one word's misses and put them in the ids in place of the misses
    int32_t sp_choose(int32_t il, layer & l, const group & g, int32_t n_used) {
        sp_pairs.clear();
        sp_orig.assign(ids.begin(), ids.end());
        const int32_t * slots = g.lru.slot_map[il];
        const int32_t n_exp = (int32_t) l.sp_score.size();
        auto picked = [&](int32_t e) {
            for (int32_t k = 0; k < n_used; ++k) {
                if (ids[k] == e) {
                    return true;
                }
            }
            return false;
        };
        // the picks, lightest first; the top pick is never stood in for
        std::vector<int32_t> order(n_used);
        for (int32_t k = 0; k < n_used; ++k) {
            order[k] = k;
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const float sa = l.sp_score[ids[a]], sb = l.sp_score[ids[b]];
            return sa != sb ? sa < sb : a > b;
        });
        size_t n_miss = 0;
        for (int32_t k = 0; k < n_used; ++k) {
            n_miss += slots[ids[k]] >= g.n_slots;
        }
        // 0053: drive: by score, best first, for the stand-ins in RAM or on the card
        std::vector<int32_t> by_score;
        if (sp_mode == SP_DRIVE) {
            by_score.resize(n_exp);
            for (int32_t e = 0; e < n_exp; ++e) {
                by_score[e] = e;
            }
            std::sort(by_score.begin(), by_score.end(), [&](int32_t a, int32_t b) { return l.sp_score[a] > l.sp_score[b]; });
        }
        std::vector<int32_t> taken; // drive: stand-ins chosen for this word, never two for one
        for (int32_t oi = 0; oi + 1 < n_used && (int32_t) sp_pairs.size() < sp_max; ++oi) {
            const int32_t k = order[oi];
            const int32_t m = ids[k];
            if (slots[m] < g.n_slots) {
                continue; // a hit
            }
            int32_t r = -1;
            if (sp_mode == SP_DRIVE) {
                if (sd_in_ram(l, m)) {
                    continue; // in RAM: copied up as before
                }
                sd_drive_only++;
                sd_queue(l, m);
                for (int32_t e : by_score) {
                    if (!(l.sp_score[e] > -INFINITY)) {
                        break; // the rest are off
                    }
                    if (picked(e) || std::find(taken.begin(), taken.end(), e) != taken.end()) {
                        continue;
                    }
                    if (slots[e] < g.n_slots || sd_in_ram(l, e)) {
                        r = e;
                        break;
                    }
                }
                if (r >= 0) {
                    taken.push_back(r);
                    sd_from_ram += slots[r] >= g.n_slots;
                }
            } else if (sp_mode == SP_NEAR) {
                for (int32_t j = 0; j < l.sp_nn && r < 0; ++j) {
                    const int32_t e = l.sp_near[(size_t) m*l.sp_nn + j];
                    if (slots[e] < g.n_slots && !picked(e)) {
                        r = e;
                    }
                }
            } else {
                float best = -INFINITY;
                for (int32_t e = 0; e < n_exp; ++e) {
                    if (slots[e] < g.n_slots && l.sp_score[e] > best && !picked(e)) {
                        best = l.sp_score[e];
                        r    = e;
                    }
                }
                if (r >= 0 && !(best > -INFINITY)) {
                    r = -1; // an expert that is off
                }
            }
            if (r < 0) {
                continue; // nothing on the card to play it: copied in as before
            }
            sp_pairs.push_back({ k, m, r });
            ids[k] = r; // the plan sees the stand-in as this word's pick (a hit): the miss isn't copied in
        }
        sp_copied += n_miss - sp_pairs.size();
        return (int32_t) sp_pairs.size();
    }

    // after the plan: the factors of the word's picks and the slot map the device reads, with the stand-ins in place of
    // the misses (the cache's own slot map is unchanged: a missed expert is still not on the card)
    const int32_t * sp_apply(int32_t il, layer & l, const group & g, ggml_backend_t backend, int32_t n_used) {
        // the factors left from the last stand-in of this layer go back to 1
        for (int32_t s : l.sp_dirty) {
            l.sp_scale_host[s] = 1.0f;
            ggml_backend_tensor_set_async(backend, l.sp_scale, &l.sp_scale_host[s], (size_t) s*sizeof(float), sizeof(float));
        }
        l.sp_dirty.clear();
        // Lamplight 0326: and so do last word's heal marks
        if (l.sp_heal != nullptr) {
            static const float zero = 0.0f; // a copy may still be under way when this returns
            for (int32_t s : l.sp_heal_dirty) {
                ggml_backend_tensor_set_async(backend, l.sp_heal, &zero, (size_t) s*sizeof(float), sizeof(float));
            }
            l.sp_heal_dirty.clear();
        }
        if (sp_pairs.empty()) {
            return nullptr;
        }
        const int32_t * slots = g.lru.slot_map[il];
        float top = -INFINITY;
        for (int32_t k = 0; k < n_used; ++k) {
            top = std::max(top, l.sp_score[sp_orig[k]]);
        }
        std::vector<float> w_orig(n_used), w_used(n_used);
        double sum_orig = 0.0, sum_used = 0.0;
        for (int32_t k = 0; k < n_used; ++k) {
            w_orig[k] = sp_weight(l, sp_orig[k], top);
            w_used[k] = w_orig[k];
        }
        for (const sp_pair & p : sp_pairs) {
            w_used[p.pick] = sp_mode == SP_DROP ? 0.0f : sp_weight(l, p.standin, top);
        }
        for (int32_t k = 0; k < n_used; ++k) {
            sum_orig += w_orig[k];
            sum_used += w_used[k];
        }
        const double back = sum_used > 0.0 ? sum_orig/sum_used : 1.0;
        l.sp_map.assign(slots, slots + l.slot_map->ne[1]);
        for (const sp_pair & p : sp_pairs) {
            l.sp_map[p.miss] = slots[p.standin];
        }
        // Lamplight 0326: the slots that play a missed expert (a stand-in is never one of the word's own picks, so its slot
        // is read by that pick alone)
        if (l.sp_heal != nullptr) {
            static const float one = 1.0f;
            for (const sp_pair & p : sp_pairs) {
                const int32_t s = slots[p.standin];
                GGML_ASSERT(s >= 0 && s < (int32_t) l.sp_heal->ne[1]);
                ggml_backend_tensor_set_async(backend, l.sp_heal, &one, (size_t) s*sizeof(float), sizeof(float));
                l.sp_heal_dirty.push_back(s);
            }
        }
        for (int32_t k = 0; k < n_used; ++k) {
            const int32_t s = l.sp_map[sp_orig[k]];
            GGML_ASSERT(s >= 0 && s < (int32_t) l.sp_scale_host.size());
            l.sp_scale_host[s] = w_orig[k] > 0.0f ? (float) (w_used[k]/w_orig[k]*back) : 0.0f;
            l.sp_dirty.push_back(s);
            ggml_backend_tensor_set_async(backend, l.sp_scale, &l.sp_scale_host[s], (size_t) s*sizeof(float), sizeof(float));
        }
        sp_n += sp_pairs.size();
        sp_cur_n += (int32_t) sp_pairs.size();
        sp_cur_layer = std::max(sp_cur_layer, (int32_t) sp_pairs.size());
        std::string list;
        for (const sp_pair & p : sp_pairs) {
            char buf[48];
            snprintf(buf, sizeof(buf), "%s%d->%d", list.empty() ? "" : " ", p.miss, sp_mode == SP_DROP ? -1 : p.standin);
            list += buf;
        }
        LLAMA_LOG_DEBUG("llama_moe_cache: stand-ins: word %lld layer %d: %zu (%s)\n", (long long) sp_word, il, sp_pairs.size(), list.c_str());
        return l.sp_map.data();
    }
    // the stand-ins of the word being written, and of the last words (one -lv 4 line every 64 words)
    int32_t sp_cur_n = 0, sp_cur_layer = 0;
    int64_t sp_win_words = 0, sp_win_n = 0;
    int32_t sp_win_word = 0, sp_win_layer = 0, sp_most_layer = 0;

    void sp_end_word() {
        sp_words      += sp_cur_n > 0;
        sp_win_words++;
        sp_win_n      += sp_cur_n;
        sp_win_word    = std::max(sp_win_word, sp_cur_n);
        sp_win_layer   = std::max(sp_win_layer, sp_cur_layer);
        sp_most_layer  = std::max(sp_most_layer, sp_cur_layer);
        sp_cur_n = sp_cur_layer = 0;
        sp_word++;
        if (sp_win_words >= 64) {
            LLAMA_LOG_INFO("llama_moe_cache: stand-ins, words %lld-%lld: %lld, %.2f a word, most %d in a word, most %d in a layer for a word (at most %d)\n",
                (long long) (sp_word - sp_win_words), (long long) sp_word - 1, (long long) sp_win_n, (double) sp_win_n/sp_win_words,
                sp_win_word, sp_win_layer, sp_max);
            sp_win_words = sp_win_n = 0;
            sp_win_word = sp_win_layer = 0;
        }
    }

    uint64_t n_updates    = 0;
    uint32_t n_expert_all = 0; // experts per layer in the brain

    // FNV-1a over every expert tensor of the brain (all layers, wherever they sit): its type and shape, and the first and
    // last 64 bytes of its first and last expert. The same brain file gives the same number on any card, at any cache
    // size and placement; another brain, another quant or a retrained one gives another.
    static uint64_t model_fingerprint(const llama_model & model) {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](const void * p, size_t n) { const uint8_t * b = (const uint8_t *) p; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; } };
        for (size_t il = 0; il < model.layers.size(); ++il) {
            for (const ggml_tensor * t : llama_moe_cache_layer_experts(model.layers[il])) {
                const int32_t type = (int32_t) t->type;
                mix(&il, sizeof(il));
                mix(&type, sizeof(type));
                mix(t->ne, sizeof(t->ne));
                const size_t n = std::min<size_t>(64, t->nb[2]);
                for (const size_t off : { (size_t) 0, (size_t) (t->ne[2] - 1)*t->nb[2] + t->nb[2] - n }) {
                    uint8_t buf[64];
                    if (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
                        llama_grow_wait_ptr((const uint8_t *) t->data + off, n); // Lamplight 0299
                    }
                    ggml_backend_tensor_get(t, buf, off, n);
                    mix(buf, n);
                }
            }
        }
        return h;
    }

    // The ranking file is text: a first line "bob-moe-ranking 2 <fingerprint> <stamp>", then one line per expert
    // "<layer> <expert> <count>". Everything is checked before a slot is touched. A file that is missing, not a ranking,
    // made on another brain (fingerprint), or naming a layer or expert this brain doesn't have, is refused with a
    // warning, and the cache fills the stock way (first come) instead: a ranking from the wrong weights would quietly
    // install a bad placement, which is worse than none.
    // Lamplight 0050 (LLAMA_MOE_CACHE_SAVE=<path>): the saved hot set. The cache writes how busy each expert has been
    // (its CRF, decayed to now) as a ranking file stamped with this brain's fingerprint, every LLAMA_MOE_CACHE_SAVE_EVERY
    // cache updates (default 4096) and when the cache closes. Given as LLAMA_MOE_CACHE_RANKING at the next start, the
    // busiest experts are on the card from the first word. Written to <path>.tmp, then moved over <path>.
    std::string hs_path;
    size_t hs_every = 4096, hs_updates = 0, hs_saves = 0;

    void hs_init() {
        const char * p = getenv("LLAMA_MOE_CACHE_SAVE");
        if (p == nullptr || *p == '\0' || fingerprint == 0) {
            return;
        }
        hs_path = p;
        if (const char * e = getenv("LLAMA_MOE_CACHE_SAVE_EVERY"); e != nullptr && atoll(e) > 0) {
            hs_every = (size_t) atoll(e);
        }
        LLAMA_LOG_INFO("llama_moe_cache: the hot set is saved to %s every %zu cache updates and at the end\n", hs_path.c_str(), hs_every);
    }

    void save_hot_set() {
        if (hs_path.empty()) {
            return;
        }
        const std::string tmp = hs_path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "w");
        if (f == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! the hot set can't be saved: %s can't be written\n", tmp.c_str());
            hs_path.clear();
            return;
        }
        fprintf(f, "bob-moe-ranking 2 %016llx saved-hot-set\n", (unsigned long long) fingerprint);
        size_t n = 0;
        for (const group & g : groups) {
            const moe_cache_lru & lru = g.lru;
            for (int32_t il : g.layers) {
                if (&groups[layers[il].ig] != &g) {
                    continue; // 0511: lent, the other group counts it
                }
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t key = lru.make_key(il, e);
                    if ((size_t) key >= lru.crf.size() || lru.last_use[key] < 0) {
                        continue;
                    }
                    const double c = lru.decayed_crf(il, key);
                    if (c > 1e-3) {
                        fprintf(f, "%d %d %.4f\n", il, e, c);
                        n++;
                    }
                }
            }
        }
        const bool ok = fflush(f) == 0 && fclose(f) == 0;
        std::error_code ec;
        if (ok && n > 0) {
            std::filesystem::rename(tmp, hs_path, ec);
        }
        if (!ok || ec) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! the hot set was not saved to %s\n", hs_path.c_str());
            return;
        }
        hs_saves += n > 0;
    }

    // Lamplight 0634 chat-grow: see use_take in the header
    const char * remake_refuse() const {
        int n_dev = 0;
        for (const device & d : devices) {
            n_dev += d.ctx != nullptr;
        }
        return n_dev > 1 ? "the expert cache is on more than one card" :
            bw_on ? "not together with borrowed reading (LLAMA_MOE_CACHE_BORROW)" :
            tl_on ? "not together with the shelf (LLAMA_MOE_CACHE_TAIL)" : nullptr;
    }

    llama_moe_cache::use_counts use_take() {
        ig_host();
        la_drain();
        finish_fill();
        ip_end();
        llama_moe_cache::use_counts res;
        res.layers.resize(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig < 0 || phys_of[il] != (int32_t) il) {
                continue;
            }
            const moe_cache_lru & lru = groups[layers[il].ig].lru;
            const size_t a = il*lru.n_expert;
            auto & l = res.layers[il];
            l.crf.assign(lru.crf.begin() + a, lru.crf.begin() + a + lru.n_expert);
            l.last_use.assign(lru.last_use.begin() + a, lru.last_use.begin() + a + lru.n_expert);
            l.clock = lru.clock[il];
        }
        return res;
    }

    std::pair<size_t, size_t> use_put(const llama_moe_cache::use_counts & uses) {
        ig_host();
        db_dirty = true;
        struct seat {
            float   heat;
            int64_t ago;
            int32_t key;
        };
        std::vector<std::vector<seat>> seats(groups.size());
        for (size_t il = 0; il < layers.size() && il < uses.layers.size(); ++il) {
            const auto & l = uses.layers[il];
            if (layers[il].ig < 0 || l.crf.empty()) {
                continue;
            }
            // 0511: a layer whose slots lie in the working memory counts there, and in the group it came from it has none
            moe_cache_lru & lru = groups[layers[il].ig].lru;
            GGML_ASSERT((int32_t) l.crf.size() == lru.n_expert);
            const size_t a = il*lru.n_expert;
            std::copy(l.crf.begin(), l.crf.end(), lru.crf.begin() + a);
            std::copy(l.last_use.begin(), l.last_use.end(), lru.last_use.begin() + a);
            lru.clock[il] = l.clock;
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                if (l.last_use[e] >= 0) {
                    const int32_t key = lru.make_key((int32_t) il, e);
                    seats[layers[il].ig].push_back({ lru.decayed_crf((int32_t) il, key), l.clock - l.last_use[e], key });
                }
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            moe_cache_lru & lru = groups[ig].lru;
            auto & c = seats[ig];
            if (lru.n_slots == 0 || c.empty()) {
                continue;
            }
            GGML_ASSERT(lru.n_filled == 0 && "use_put needs an empty cache");
            const size_t n = std::min<size_t>(c.size(), lru.n_slots);
            std::sort(c.begin(), c.end(), [](const seat & x, const seat & y) { return x.heat != y.heat ? x.heat > y.heat : x.key < y.key; });
            c.resize(n);
            // neighbours sit next to each other, so they go up in one copy
            std::sort(c.begin(), c.end(), [](const seat & x, const seat & y) { return x.key < y.key; });
            std::vector<std::pair<int64_t, int32_t>> order; // (tokens since the last use, slot)
            for (size_t s = 0; s < n; ++s) {
                const int32_t key = c[s].key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = (int32_t) s;
                lru.key_of[s] = key;
                order.emplace_back(c[s].ago, (int32_t) s);
            }
            lru.n_filled = (int32_t) n;
            // the lists as they were: in each class the one not used for longest leaves first
            std::sort(order.begin(), order.end(), [](const auto & x, const auto & y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
            for (const auto & [ago, s] : order) {
                lru.move(s, lru.class_of(lru.key_of[s]));
            }
        }
        if (sl_group >= 0) {
            // 0511: the first graph that reads the lent slots clears their banks; that must come before the uploads
            const bool run = sl_run;
            sl_set_run(true);
            sl_run = run;
        }
        const auto [up, n_up] = dr_on ? upload_slots_drive() : upload_slots([&](int32_t id) { return devices[id].backend; });
        return { n_up, up };
    }

    // Lamplight 0614: upload_slots for a brain bigger than RAM: from the RAM cache where it has the expert (it keeps its
    // entries and takes no new ones, as these go to the card), else read from the drive, many at once. Never a page fault at
    // a time through the file map. Returns the bytes and the experts, as upload_slots does
    std::pair<size_t, size_t> upload_slots_drive() {
        size_t bytes = 0, n = 0;
        rc_gen++; // what the last call uploaded is on the card
        for (group & g : groups) {
            ggml_backend_t backend = devices[g.id].backend;
            dr_jobs.clear();
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const layer & l = layers[g.lru.key_layer(key)];
                const int32_t e = g.lru.key_expert(key);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t size = w->nb[2], off = (size_t) e*size, dst = (size_t) s*g.banks[ip]->nb[2];
                    const uint8_t * src = (const uint8_t *) w->data + off;
                    if (const void * held = rc_lookup(w, e)) {
                        ggml_backend_tensor_set_async(backend, g.banks[ip], held, dst, size);
                    } else if (dr_want(w, src, size)) {
                        dr_jobs.push_back({ w, g.banks[ip], off, dst, size, nullptr });
                    } else {
                        ggml_backend_tensor_set_async(backend, g.banks[ip], src, dst, size);
                    }
                    bytes += size;
                }
                n++;
            }
            if (!dr_jobs.empty()) {
                dr_upload(backend);
                dr_jobs.clear();
            }
            ggml_backend_synchronize(backend);
        }
        return { bytes, n };
    }

    // Lamplight 0634: the smallest size that still holds one token's experts in every group cached now
    size_t size_least = 0;

    void fill_from_ranking(const char * path) {
        auto refuse = [&](const std::string & why) {
            LLAMA_LOG_WARN("%s: !!! MoE cache ranking NOT USED: %s (%s). The cache fills the stock way instead.\n", __func__, why.c_str(), path);
        };
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            refuse("the file can't be opened");
            return;
        }
        char magic[32] = {0};
        int version = 0;
        unsigned long long fp = 0;
        char stamp[256] = {0};
        if (fscanf(f, "%31s %d %llx %255s", magic, &version, &fp, stamp) != 4 || strcmp(magic, "bob-moe-ranking") != 0 || version != 2) {
            fclose(f);
            refuse("not a bob-moe-ranking 2 file");
            return;
        }
        if ((uint64_t) fp != fingerprint) {
            fclose(f);
            char why[128];
            snprintf(why, sizeof(why), "made on another brain (fingerprint %016llx, this brain %016llx)", fp, (unsigned long long) fingerprint);
            refuse(why);
            return;
        }
        std::vector<std::vector<std::pair<double, int32_t>>> cand(groups.size()); // per group: (count, key)
        int il = 0, e = 0;
        double count = 0.0;
        size_t n_read = 0;
        size_t n_bad  = 0;
        int    got    = 0;
        while ((got = fscanf(f, "%d %d %lf", &il, &e, &count)) == 3) {
            n_read++;
            if (il < 0 || (size_t) il >= layers.size() || e < 0 || e >= (int) n_expert_all || !(count > 0.0)) {
                n_bad++;
                continue;
            }
            if (layers[il].ig < 0) {
                continue; // a layer on the card or not cached at this size: fine
            }
            group & g = groups[layers[il].ig];
            if (g.n_slots == 0) {
                continue;
            }
            cand[layers[il].ig].emplace_back(count, g.lru.make_key(il, e));
        }
        const bool tail_ok = got == EOF;
        fclose(f);
        if (!tail_ok || n_bad > 0 || n_read == 0) {
            char why[128];
            snprintf(why, sizeof(why), "%s (%zu lines read, %zu naming a layer or expert this brain doesn't have)", !tail_ok ? "a line that can't be read" : n_read == 0 ? "no experts in it" : "it doesn't fit this brain", n_read, n_bad);
            refuse(why);
            return;
        }
        size_t n_seeded = 0;
        size_t bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            auto & c = cand[ig];
            if (g.n_slots == 0 || c.empty()) {
                continue;
            }
            // the busiest first; ties by key, so the same file always gives the same placement
            std::sort(c.begin(), c.end(), [](const auto & a, const auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            c.erase(std::unique(c.begin(), c.end(), [](const auto & a, const auto & b) { return a.second == b.second; }), c.end());
            for (int32_t s = 0; s < g.n_slots && s < (int32_t) c.size(); ++s) {
                const int32_t key = c[s].second;
                const int32_t kl  = g.lru.key_layer(key);
                const int32_t ke  = g.lru.key_expert(key);
                GGML_ASSERT(layers[kl].ig == (int32_t) ig && g.lru.slot_map[kl] != nullptr && "MoE cache ranking: a layer without a slot map");
                GGML_ASSERT(g.lru.key_of[s] < 0 && "MoE cache ranking: the slot is taken");
                g.lru.slot_map[kl][ke] = s;
                g.lru.key_of[s]        = key;
                g.lru.crf[key]         = std::exp2((float) (moe_cache_lru::n_class - 1)); // the top class: the last to be chosen as a victim
                g.lru.last_use[key]    = 0;
                g.lru.move(s, g.lru.class_of(key));
                g.lru.n_filled++;
                for (size_t ip = 0; ip < layers[kl].experts.size(); ++ip) {
                    const ggml_tensor * w = layers[kl].experts[ip];
                    const size_t expert_size = w->nb[2];
                    llama_grow_wait_ptr((const uint8_t *) w->data + (size_t) ke*expert_size, expert_size); // Lamplight 0299
                    ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) w->data + (size_t) ke*expert_size, (size_t) s*g.banks[ip]->nb[2], expert_size);
                    bytes += expert_size;
                }
                n_seeded++;
            }
        }
        LLAMA_LOG_INFO("%s: ranked fill: %zu experts (%.2f MiB) from %s (%zu lines, %s)\n", __func__, n_seeded, bytes/1024.0/1024.0, path, n_read, stamp);
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        touch_stop = true; // Lamplight 0343
        if (touch_thread.joinable()) {
            touch_thread.join();
        }
        if (bw_buft) {
            ggml_backend_buft_free_alloc_from(bw_buft); // the context's scheduler, which used it, is gone by now
        }
        ia_shutdown(); // Lamplight 0071
        db_shutdown();
        rc_shutdown(); // Lamplight 0060
        dr_shutdown(); // Lamplight 0050
        sd_shutdown(); // Lamplight 0053
        save_hot_set();
        if (filler.joinable()) {
            filler.join();
        }
        ll_stop(); // Lamplight 0106: no more learning; its numbers are logged below
        if (la_thread.joinable()) {
            la_drain();
            {
                std::lock_guard<std::mutex> lock(la_mutex);
                la_stop = true;
            }
            la_cv.notify_all();
            la_thread.join();
        }
        for (ggml_backend_event_t ev : la_events) {
            if (ev != nullptr) {
                ggml_backend_event_free(ev);
            }
        }
        for (ggml_backend_t f : la_backends) {
            ggml_backend_free(f);
        }
        for (ggml_backend_t f : fill_backends) {
            ggml_backend_free(f);
        }
        log_stats(true);
        ll_shutdown();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
    // Lamplight 0050: runs that are not in RAM are read from the drive first (dr_upload), all of a layer's at once
    // Lamplight 0069: a member, so the in-place reads upload their misses the same way
    size_t upload_fills(ggml_backend_t backend, const layer & l, group & g, const std::vector<moe_cache_lru::fill> & up) {
        size_t bytes = 0;
        if (dr_on) {
            dr_jobs.clear();
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < up.size();) {
                // Lamplight 0060: through the RAM cache, one expert at a time
                if (rc_on && rc_take(backend, w, bank, up[i].expert, (size_t) up[i].slot*bank->nb[2])) {
                    bytes += expert_size;
                    i += 1;
                    continue;
                }
                size_t n = 1;
                while (!striped(bank, w) && !rc_on && i + n < up.size() && up[i + n].expert == up[i].expert + (int32_t) n && up[i + n].slot == up[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + up[i].expert*expert_size;
                const size_t    dst = (size_t) up[i].slot*bank->nb[2];
                llama_grow_wait_ptr(src, n*expert_size); // Lamplight 0299: a brain still downloading
                if (!dr_on || !dr_want(w, src, n*expert_size)) {
                    ggml_backend_tensor_set_async(backend, bank, src, dst, n*expert_size);
                    if (rf_on) {
                        rf_note(w, src, n*expert_size);
                    }
                } else {
                    dr_jobs.push_back({ w, bank, (size_t) up[i].expert*expert_size, dst, n*expert_size, nullptr });
                }
                bytes += n*expert_size;
                i += n;
            }
        }
        if (dr_on && !dr_jobs.empty()) {
            dr_upload(backend);
        }
        return bytes;
    }

    // Lamplight 0069 (on unless LLAMA_MOE_CACHE_READ_IN_PLACE=0): long reads use the cached experts where they sit.
    // A batch of more than max_batch tokens used to bypass the cache: the scheduler copied every used expert of a layer
    // into a working copy of the whole layer (from the cache card to card, the rest from RAM) before each step. Now such a
    // batch reads through the slot map like writing does. The hits are read in their slots; the misses go up into a
    // zone of the group's coldest slots, taken out of the cache for the read (their experts are put back, hottest first,
    // before the first written word). The zone is as big as the most misses any layer of the group can have, so every
    // layer always fits and the step's working memory no longer holds a copy of a layer's experts. The LRU is not
    // touched by a read, so the experts used in writing stay. Off next to borrowed reading (0048), lending (0022), the
    // read layout (0024) and stream ahead (0059/0067), which all work on the layer copies; layers whose group has fewer
    // slots than a layer has experts read the stock way.
    bool ip_on = false;
    bool ip_active = false;
    std::vector<std::vector<int32_t>> ip_zone;    // per group: the zone's slots, ascending
    std::vector<std::vector<int32_t>> ip_dropped; // per group: keys the zone took out of the cache
    std::vector<int32_t> ip_map;                  // the slot map sent for a layer
    std::vector<uint8_t> ip_seen;
    std::vector<moe_cache_lru::fill> ip_fills;
    size_t ip_hits = 0, ip_misses = 0, ip_bytes = 0, ip_reads = 0, ip_zone_slots = 0, ip_back = 0;
    int64_t ip_back_us = 0;
    // Lamplight 0110: how long a long read stops the card at each layer. The copy call waits for the card (to read the
    // picks), then the card has nothing queued until the call returns and the scheduler queues the layer: that host time
    // (the plan, the shelf, queueing the uploads) is the stop. Uploads are timed apart (from plain memory the driver
    // stages them while the host waits, so they hold the card up too; registered memory, 0109, makes them asynchronous).
    // The span is the time from a read's first layer to its last, so stops can be read as a share of it.
    int64_t ip_stop_us = 0, ip_upload_us = 0, ip_span_us = 0, ip_first_us = -1, ip_last_us = 0;
    size_t  ip_stops = 0;

    // Lamplight 0071 (LLAMA_MOE_CACHE_READ_AHEAD=1, off unless set, with 0069): read ahead. A long read's layer picks
    // nearly every expert, so the next layer's misses are known before its router runs: every expert the cache doesn't
    // hold. The zone becomes two halves, taken in turn by a group's layers; while a layer computes from one half, the next
    // layer's misses go up into the other on a second stream of the card (from the RAM cache, 0060, when it holds them).
    // That layer's lookup then waits for them and uploads nothing. Same bytes in the slots it reads, so the same words.
    // Idea from Avalon (freriadoc/Avalon, MIT); the streaming of 0059/0067, done inside the in-place read.
    struct ia_copy { ggml_tensor * bank; const void * src; size_t off, size; };
    struct ia_job {
        int32_t il = -1;
        ggml_backend_t copier = nullptr;
        std::vector<int32_t> slot_of; // per expert: its slot in the half, -1 if it isn't sent
        size_t n_sent = 0;            // the first n_sent slots of the half
        std::vector<ia_copy> copies;
    };
    bool ia_on = false;
    bool ia_threaded = false;
    std::vector<ggml_backend_t> ia_copier;                  // per device: a second stream
    std::vector<std::array<std::vector<int32_t>, 2>> ip_half; // per group: the two halves (empty: one zone, no read ahead)
    std::vector<int32_t> ia_pos;                            // per layer: its place among its group's layers
    ia_job ia_cur, ia_ready;                                // in flight, and the last one done
    bool ia_busy = false, ia_stop = false, ia_has_ready = false;
    std::thread ia_th;
    std::mutex ia_mu;
    std::condition_variable ia_cv;
    size_t ia_layers = 0, ia_sent = 0, ia_bytes = 0, ia_used = 0, ia_from_ram = 0, ia_single = 0;
    int64_t ia_wait_us = 0;

    void ia_run(ia_job & jb) {
        for (const ia_copy & c : jb.copies) {
            ggml_backend_tensor_set_async(jb.copier, c.bank, c.src, c.off, c.size);
        }
        ggml_backend_synchronize(jb.copier);
    }

    void ia_loop() {
        for (;;) {
            ia_job jb;
            {
                std::unique_lock<std::mutex> lk(ia_mu);
                ia_cv.wait(lk, [&] { return ia_stop || ia_busy; });
                if (ia_stop) {
                    return;
                }
                jb = std::move(ia_cur);
            }
            ia_run(jb);
            {
                std::lock_guard<std::mutex> lk(ia_mu);
                ia_ready = std::move(jb);
                ia_has_ready = true;
                ia_busy = false;
            }
            ia_cv.notify_all();
        }
    }

    // the job in flight is done (its copies are on the card)
    void ia_wait() {
        if (!ia_on) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::unique_lock<std::mutex> lk(ia_mu);
        ia_cv.wait(lk, [&] { return !ia_busy; });
        ia_wait_us += ggml_time_us() - t0;
    }

    void ia_submit(ia_job && jb) {
        if (!ia_threaded) {
            ia_run(jb);
            ia_ready = std::move(jb);
            ia_has_ready = true;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(ia_mu);
            ia_cur  = std::move(jb);
            ia_busy = true;
        }
        ia_cv.notify_all();
    }

    void ia_shutdown() {
        if (ia_th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(ia_mu);
                ia_stop = true;
            }
            ia_cv.notify_all();
            ia_th.join();
        }
        for (ggml_backend_t b : ia_copier) {
            if (b) {
                ggml_backend_synchronize(b);
                ggml_backend_free(b);
            }
        }
        ia_copier.clear();
    }

    void ia_init(bool no_alloc) {
        // Lamplight 0075: on unless LLAMA_MOE_CACHE_READ_AHEAD=0 (the test PC, BE38: the same words, long reads +24%
        // at 32K and +35% at 64K). Unset, it steps aside quietly where it can't run; asked for, it says why.
        const char * v = getenv("LLAMA_MOE_CACHE_READ_AHEAD");
        const bool asked = v != nullptr && *v != '\0';
        if (no_alloc || (asked && atoi(v) <= 0)) {
            return;
        }
        if (!ip_on) {
            if (asked) {
                LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_READ_AHEAD NOT USED: it needs in-place long reads (0069)\n");
            }
            return;
        }
        if (dr_on) {
            // the drive tier decides which experts are read how (and the RAM floor counts them); a second reader of
            // the map would go around it. Not yet.
            if (asked) {
                LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_READ_AHEAD NOT USED: not together with the drive tier (LLAMA_MOE_DRIVE) yet\n");
            }
            return;
        }
        ia_copier.assign(devices.size(), nullptr);
        bool cuda = true;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].ctx) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
            ia_copier[id] = ggml_backend_dev_init(dev, nullptr);
            if (!ia_copier[id]) {
                LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_READ_AHEAD NOT USED: no second stream on %s\n", ggml_backend_dev_name(dev));
                ia_shutdown();
                return;
            }
            cuda = cuda && strstr(ggml_backend_dev_name(dev), "CUDA") != nullptr;
        }
        ia_pos.assign(layers.size(), 0);
        for (const group & g : groups) {
            int32_t k = 0;
            for (int32_t il : g.layers) {
                ia_pos[il] = k++;
            }
        }
        ip_half.assign(groups.size(), {});
        // a thread queues the copies, so the processor's copying overlaps the card's work (CUDA; the stand-in card of the
        // tests shares one connection per buffer, so there it runs in line: same steps, no overlap)
        ia_threaded = cuda || (getenv("LLAMA_MOE_CACHE_READ_AHEAD_THREAD") && atoi(getenv("LLAMA_MOE_CACHE_READ_AHEAD_THREAD")) > 0);
        if (ia_threaded) {
            ia_th = std::thread([this] { ia_loop(); });
        }
        ia_on = true;
        LLAMA_LOG_INFO("llama_moe_cache: read ahead on: a long read's next layer's misses go up on a second stream while a layer computes (%s)\n",
            ia_threaded ? "queued by a thread" : "in line");
    }

    // the layer after il that reads in place, or -1
    int32_t ia_next(int32_t il) const {
        for (int32_t k = next_layer(il); k >= 0; k = next_layer(k)) {
            if (layers[k].ig >= 0) {
                return ip_group_ok(groups[read_group(k)]) && !ip_half[read_group(k)][0].empty() ? k : -1;
            }
        }
        return -1;
    }

    // send il_next's misses (every expert its group doesn't hold) into its half, on the second stream
    void ia_ahead(int32_t il_next) {
        const layer & l = layers[il_next];
        const int32_t rg = read_group(il_next);
        group & g = groups[rg];
        const std::vector<int32_t> & half = ip_half[rg][ia_pos[il_next] & 1];
        const int32_t * slots = g.lru.slot_map[il_next];
        if (slots == nullptr) {
            return;
        }
        ia_job jb;
        jb.il = il_next;
        jb.copier = ia_copier[g.id];
        const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
        jb.slot_of.assign(n_exp, -1);
        size_t k = 0;
        for (int32_t e = 0; e < n_exp && k < half.size(); ++e) {
            if (slots[e] < g.n_slots || (tl_on && tl_of.count(g.lru.make_key(il_next, e)) > 0)) {
                continue; // cached, or on the shelf (0076: its lookup takes it from there, on the card)
            }
            const int32_t s = half[k++];
            jb.slot_of[e] = s;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t es = w->nb[2];
                const void * src = rc_on ? rc_lookup(w, e) : nullptr; // 0060: kept until the next lookup, which waits for this
                if (src) {
                    ia_from_ram++;
                } else {
                    src = (const uint8_t *) w->data + (size_t) e*es;
                    llama_grow_wait_ptr(src, es); // Lamplight 0299
                }
                jb.copies.push_back({ g.banks[ip], src, (size_t) s*g.banks[ip]->nb[2], es });
                ia_bytes += es;
            }
            ia_sent++;
        }
        if (jb.copies.empty()) {
            return;
        }
        jb.n_sent = k;
        ia_layers++;
        ia_submit(std::move(jb));
    }

    void ip_init() {
        const char * v = getenv("LLAMA_MOE_CACHE_READ_IN_PLACE");
        if (v != nullptr && *v != '\0' && atoi(v) == 0) {
            LLAMA_LOG_INFO("llama_moe_cache: long reads copy each layer's experts as before (LLAMA_MOE_CACHE_READ_IN_PLACE=0)\n");
            return;
        }
        auto set = [](const char * k) { const char * e = getenv(k); return e != nullptr && *e != '\0' && atoi(e) != 0; };
        const char * next_to = set("LLAMA_MOE_CACHE_LEND") ? "LLAMA_MOE_CACHE_LEND" :
                               set("LLAMA_MOE_CACHE_READ_LAYERS") ? "LLAMA_MOE_CACHE_READ_LAYERS" :
                               set("LLAMA_MOE_STREAM_AHEAD") ? "LLAMA_MOE_STREAM_AHEAD" :
                               set("LLAMA_MOE_STREAM_NEXT") ? "LLAMA_MOE_STREAM_NEXT" : nullptr;
        if (next_to != nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! in-place long reads NOT USED next to %s (it works on the layer copies)\n", next_to);
            return;
        }
        ip_on = true;
        ip_zone.assign(groups.size(), {});
        ip_dropped.assign(groups.size(), {});
        LLAMA_LOG_INFO("llama_moe_cache: long reads use the cached experts in place, only the misses go up (LLAMA_MOE_CACHE_READ_IN_PLACE=0 turns it off)\n");
    }

    bool ip_group_ok(const group & g) const {
        return g.n_slots >= (int32_t) g.ref[0]->ne[2];
    }

    // Lamplight 0299 grow-load: the expert weights this cache alone reads, one expert at a time through upload_fills
    // and the other copies that wait for their bytes (llama_grow_wait_ptr), so they need not have arrived before the
    // first answer. Only where nothing else can read them: every miss goes to the card (share 0, no CPU reads, no
    // doorbell), every batch size goes through the cache (in-place long reads, a whole layer fits in a group), and
    // none of the readers in other threads that a wait would stall is on. Otherwise empty, with the reason in why.
    std::set<const ggml_tensor *> grow_served(std::string & why) const {
        auto set = [](const char * k) { const char * v = getenv(k); return v != nullptr && *v != '\0' && strcmp(v, "0") != 0; };
        const char * no =
            cpu_share > 0.0f ? "--moe-cache-cpu-share above 0 (the processor would read missed experts itself)" :
            cpu_read > 0     ? "LLAMA_MOE_CACHE_CPU_READ (the processor would read missed experts itself)" :
            db_on            ? "LLAMA_MOE_DOORBELL (the processor would read missed experts itself)" :
            !ip_on           ? "in-place long reads are off (long reads would copy whole expert weights)" :
            bw_on            ? "LLAMA_MOE_CACHE_BORROW (long reads would copy whole expert weights)" :
            la_max > 0       ? "LLAMA_MOE_LOOKAHEAD (not next to a download yet)" :
            dr_on            ? "LLAMA_MOE_DRIVE (not next to a download yet)" :
            set("LLAMA_MOE_CACHE_LEND") || set("LLAMA_MOE_CACHE_READ_LAYERS") ? "LLAMA_MOE_CACHE_LEND or _READ_LAYERS" :
            set("LLAMA_PREFETCH_EXPERTS") ? "LLAMA_PREFETCH_EXPERTS (it copies whole expert weights)" : nullptr;
        std::set<const ggml_tensor *> res;
        if (no != nullptr) {
            why = no;
            return res;
        }
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            if (!ip_group_ok(groups[l.ig])) {
                why = "the MoE cache can't hold one whole layer's experts (a big batch would read them the stock way)";
                return {};
            }
            res.insert(l.experts.begin(), l.experts.end());
        }
        if (res.empty()) {
            why = "no layer's experts are in the MoE cache";
        }
        return res;
    }

    // the zones, taken from the coldest slots of each group, before the first layer of a long read
    void ip_begin() {
        la_drain();
        db_lost();
        const int64_t t0 = ggml_time_us();
        size_t total = 0, dropped = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            ip_zone[ig].clear();
            ip_dropped[ig].clear();
            if (!ip_group_ok(g) || (int32_t) ig == sl_group) { // 0511: a reading step runs over the lent slots
                continue;
            }
            moe_cache_lru & lru = g.lru;
            const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
            // misses per layer of the group: the experts it has no slot for
            std::vector<int32_t> miss(layers.size(), 0);
            int32_t z = 0;
            for (int32_t il : g.layers) {
                const int32_t * map = lru.slot_map[il];
                if (map == nullptr) {
                    continue;
                }
                for (int32_t e = 0; e < n_exp; ++e) {
                    miss[il] += map[e] >= g.n_slots;
                }
                z = std::max(z, miss[il]);
            }
            // coldest first, as victim() scores them: empty slots, then age/2^class, highest first
            std::vector<std::pair<double, int32_t>> order;
            order.reserve(g.n_slots);
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = lru.key_of[s];
                const double score = key < 0 ? HUGE_VAL : std::ldexp((double) (lru.clock[lru.key_layer(key)] - lru.last_use[key]), -(int) lru.list_of[s]);
                order.push_back({ score, s });
            }
            std::stable_sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            std::vector<int32_t> & zone = ip_zone[ig];
            // Lamplight 0071: two halves of z each, when the group has the slots (else one zone, no read ahead)
            // (taking slots raises z, so the second half stops at half the group: past that, one zone as before)
            const bool two = ia_on && 2*(size_t) z + (size_t) n_exp/4 <= (size_t) g.n_slots;
            const size_t two_cap = (size_t) g.n_slots/2;
            if (ia_on) {
                ip_half[ig][0].clear();
                ip_half[ig][1].clear();
            }
            const auto want = [&]() { return two && zone.size() < two_cap ? 2*z : z; };
            for (size_t k = 0; (int32_t) zone.size() < want() && k < order.size(); ++k) {
                const int32_t s   = order[k].second;
                const int32_t key = lru.key_of[s];
                if (key >= 0) {
                    const int32_t kl = lru.key_layer(key);
                    lru.slot_map[kl][lru.key_expert(key)] = lru.empty;
                    lru.n_filled--;
                    lru.key_of[s] = -1;
                    lru.move_head(s, 0);
                    ip_dropped[ig].push_back(key);
                    dropped++;
                    z = std::max(z, ++miss[kl]); // that layer now misses this expert too
                }
                zone.push_back(s);
            }
            GGML_ASSERT((int32_t) zone.size() >= z && "the in-place zone is smaller than a layer's misses");
            std::sort(zone.begin(), zone.end());
            total += zone.size();
            if (two && (int32_t) zone.size() >= 2*z) {
                ip_half[ig][0].assign(zone.begin(), zone.begin() + zone.size()/2);
                ip_half[ig][1].assign(zone.begin() + zone.size()/2, zone.end());
            } else if (ia_on) {
                ia_single++;
            }
        }
        db_dirty = true; // 0042: the doorbell's mirrors follow the slot maps
        ip_active = true;
        ip_reads++;
        ip_zone_slots = std::max(ip_zone_slots, total);
        LLAMA_LOG_DEBUG("llama_moe_cache: in-place long read: zone of %zu slots (%zu experts taken out of the cache) in %.1f ms\n",
            total, dropped, (ggml_time_us() - t0)/1000.0);
    }

    // after a long read: the experts the zones took out go back, hottest first, before the first written word
    void ip_end() {
        if (!ip_active) {
            return;
        }
        if (ip_first_us >= 0) {
            ip_span_us += ip_last_us - ip_first_us; // Lamplight 0110
            ip_first_us = -1;
        }
        ia_wait(); // 0071: nothing still going up into the zone
        ia_has_ready = false;
        ip_active = false;
        const int64_t t0 = ggml_time_us();
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            std::vector<int32_t> keys;
            keys.swap(ip_dropped[ig]);
            std::vector<int32_t> zone;
            zone.swap(ip_zone[ig]);
            if (keys.empty()) {
                continue;
            }
            auto heat = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
            std::stable_sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) { return heat(a) > heat(b); });
            ggml_backend_t backend = devices[g.id].backend;
            // per layer, so upload_fills can take runs and the RAM cache
            std::vector<std::vector<moe_cache_lru::fill>> per(layers.size());
            size_t zi = 0;
            for (int32_t key : keys) {
                if (zi >= zone.size()) {
                    break;
                }
                const int32_t kl = lru.key_layer(key);
                const int32_t ke = lru.key_expert(key);
                if (lru.slot_map[kl] == nullptr || lru.slot_map[kl][ke] < g.n_slots) {
                    continue;
                }
                const int32_t s = zone[zi++];
                GGML_ASSERT(lru.key_of[s] < 0);
                per[kl].push_back({ ke, s });
                lru.slot_map[kl][ke] = s;
                lru.key_of[s] = key;
                lru.move(s, lru.class_of(key));
                lru.n_filled++;
                ip_back++;
            }
            for (size_t il = 0; il < per.size(); ++il) {
                if (!per[il].empty()) {
                    std::sort(per[il].begin(), per[il].end(), [](const auto & a, const auto & b) { return a.expert < b.expert; });
                    upload_fills(backend, layers[il], g, per[il]);
                }
            }
        }
        db_dirty = true;
        ip_back_us += ggml_time_us() - t0;
    }

    // the copy callback of a long read's slot lookup: hits keep their slots, misses go up into the zone
    bool ip_copy(ggml_backend_t backend, int32_t il, layer & l, group & g, const ggml_tensor * sel, ggml_tensor * dst) {
        if (!ip_active) {
            ip_begin();
        }
        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend); // also: the layer before is done with the zone
        ia_wait(); // 0071: what went up ahead is on the card, and its RAM cache entries may go
        const int64_t t_stop = ggml_time_us(); // Lamplight 0110: the card has nothing queued from here
        if (ip_first_us < 0) {
            ip_first_us = t_stop;
        }
        if (rf_on) {
            rf_tick();
        }
        rp_tick(); // Lamplight 0393
        rc_gen++;
        const int32_t n_exp = (int32_t) l.slot_map->ne[1];
        const int32_t * slots = g.lru.slot_map[il];
        // 0071: with read ahead the layer reads from its half, and what went up ahead for it is already there
        const int32_t rg = read_group(il); // 0511
        const bool halves = ia_on && !ip_half[rg][0].empty();
        const std::vector<int32_t> & zone = halves ? ip_half[rg][ia_pos[il] & 1] : ip_zone[rg];
        const bool ahead = halves && ia_has_ready && ia_ready.il == il;
        ip_seen.assign(n_exp, 0);
        ip_map.assign(n_exp, 0);
        ip_fills.clear();
        size_t hits = 0;
        for (int32_t e : ids) {
            if (e < 0 || e >= n_exp || ip_seen[e]) {
                continue;
            }
            ip_seen[e] = 1;
        }
        size_t zi = ahead ? ia_ready.n_sent : 0; // 0071: past the slots read ahead took
        for (int32_t e = 0; e < n_exp; ++e) { // ascending, so consecutive misses land in consecutive zone slots
            if (!ip_seen[e]) {
                continue;
            }
            if (slots[e] < g.n_slots) {
                ip_map[e] = slots[e];
                hits++;
            } else if (ahead && ia_ready.slot_of[e] >= 0) {
                ip_map[e] = ia_ready.slot_of[e]; // 0071: sent ahead
                ia_used++;
            } else {
                GGML_ASSERT(zi < zone.size() && "a long read missed more experts than its zone holds");
                ip_map[e] = zone[zi];
                ip_fills.push_back({ e, zone[zi] });
                zi++;
            }
        }
        if (ahead) {
            ia_has_ready = false;
        }
        // Lamplight 0076: a miss the shelf (0049) holds comes from it on the card, as a long read's copy did before
        // 0069; the entry stays (the zone gives its slots back after the read)
        if (tl_on && !ip_fills.empty()) {
            size_t k = 0;
            for (const auto & f : ip_fills) {
                if (!tl_to_slot(backend, il, g, f.expert, f.slot)) {
                    ip_fills[k++] = f;
                }
            }
            ip_fills.resize(k);
        }
        const int64_t t_up = ggml_time_us();
        const size_t bytes = upload_fills(backend, l, g, ip_fills);
        const int64_t t_up_end = ggml_time_us();
        ip_hits   += hits;
        ip_misses += ip_fills.size();
        ip_bytes  += bytes;
        // the next call synchronizes the backend before ip_map changes again
        ggml_backend_tensor_set_async(backend, dst, ip_map.data(), 0, ggml_nbytes(l.slot_map));
        // 0071: while this layer computes, the next one's misses go up into its half
        if (halves) {
            const int32_t il_next = ia_next(il);
            if (il_next >= 0 && !(read_group(il_next) == rg && (ia_pos[il_next] & 1) == (ia_pos[il] & 1))) {
                ia_ahead(il_next);
            }
        }
        // Lamplight 0110
        ip_last_us    = ggml_time_us();
        ip_upload_us += t_up_end - t_up;
        ip_stop_us   += (ip_last_us - t_stop) - (t_up_end - t_up);
        ip_stops++;
        return true;
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (lent || filling || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];
        l.n_used = (int32_t) n_expert_used; // Lamplight 0185
        if (l.ig_read >= 0 && !sl_build) {
            // Lamplight 0511: a graph that may run over the lent slots reads this layer in place through the other group,
            // whatever its rows (a read's last step works out one row in the last layer), or from RAM as without a cache
            return sl_in_place && !cpu_part && n_tokens > 0 ? l.slot_map : nullptr;
        }
        if (reading) {
            // only the resident layers, and never with a CPU part (the read layout has no zero slots for it)
            return n_tokens > 0 && !cpu_part && resident[il] ? l.slot_map : nullptr;
        }
        // Lamplight 0069: a long read without a CPU part reads the cached experts in place
        if (ip_on && !bw_on && !cpu_part && n_tokens > max_batch) {
            return ip_group_ok(groups[l.ig]) ? l.slot_map : nullptr;
        }

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // Lamplight 0032: up to cpu_read tokens with the processor doing every miss
        const int64_t max_tokens = cpu_part && cpu_read > 0 ? cpu_read : max_batch;
        if (n_tokens == 0 || n_tokens > max_tokens || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // Lamplight 0032: the graph pins the CPU part of these batches to the processor (see build_moe_ffn)
        if (cpu_read > 0 && n_tokens > max_batch) {
            return n_tokens <= cpu_read && !lent && !filling && !reading ? layers[il].cpu_map : nullptr;
        }
        if (cpu_share <= 0.0f) {
            return nullptr; // the zero slots are only there for 0032's prompt batches
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        if (it != bindings.end() && it->second.lent != nullptr && sl_build) {
            return it->second.lent; // Lamplight 0511
        }
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    bool holds(const ggml_tensor * w, int64_t e) const {
        const auto it = lent || filling || reading ? bindings.end() : bindings.find(w);
        if (it == bindings.end()) {
            return false;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || e < 0 || e >= w->ne[2]) {
            return false;
        }
        if (slots[e] < g.n_slots) {
            return true;
        }
        return tl_on && tl_of.count(g.lru.make_key(b.il, (int32_t) e)) > 0;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        la_drain(); // a slot filled ahead may still be going up
        const auto it = lent || filling || reading ? bindings.end() : bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots != nullptr && slots[e] >= g.n_slots && tl_on) {
            return tl_copy_out(backend, g, b, dst, e); // Lamplight 0049: from the shelf
        }
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (!striped(g.banks[b.ip], w) && e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        // one slot of a striped bank (0051) takes the copy's stride, so the two views have the same layout
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], n == 1 ? dst->nb[2] : bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // Lamplight 0351: the route-ahead map of layer il, for a writing batch while the cache is in its plain state
    ggml_tensor * get_route_ahead_map(int32_t il, int64_t n_tokens) const {
        if (!ra_on || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layers[il].ra_map == nullptr ||
                n_tokens <= 0 || n_tokens > max_batch || lent || filling || reading || ip_active || la_no_stream) { // ip_active: 0365
            return nullptr;
        }
        return layers[il].ra_map;
    }

    // Lamplight 0351: the route-ahead lookup of layer il. Its picks were made before the mixer; the misses get slots now
    // (as 0041's guesses do, la_prefetch) and go up on the second stream, and layer il's own lookup waits for them
    // (la_wait) after the mixer. Everything queued before this split is done (the picks are read back), so no slot
    // taken here is still read. Only where experts sit changes, never which are used: the words are the same.
    bool ra_copy(ggml_backend_t backend, int32_t il, ggml_tensor * dst, ggml_cgraph * graph) {
        layer & l = layers[il];
        ggml_backend_tensor_set_async(backend, dst, l.ra_map->data, 0, ggml_nbytes(l.ra_map)); // all 0: nothing reads it
        // Lamplight 0365: not while a long read's in-place zone holds slots (ip_active): a slot given here could be one
        // of the zone's, which ip_end hands back empty (rented L40S, Dec 20: GGML_ASSERT(lru.key_of[s] < 0) on a 1,260-word prompt)
        if (lent || filling || reading || ip_active || l.ig < 0 || devices[groups[l.ig].id].backend != backend) {
            return true;
        }
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        if (lookup == nullptr || !ggml_is_contiguous(lookup->src[1]) || lookup->src[1]->ne[1] != 1) {
            return true;
        }
        const ggml_tensor * sel = lookup->src[1];
        const int64_t n_ids = ggml_nelements(sel);
        if (n_ids <= 0 || n_ids > (int64_t) max_batch*n_expert_used) {
            return true;
        }
        la_wait(-1, backend); // targets left from an earlier word are done or forgotten
        std::vector<int32_t> & guess = la_guess[0];
        guess.resize((size_t) n_ids);
        ggml_backend_tensor_get_async(backend, sel, guess.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        if (la_tgt[il].pending) {
            return true;
        }
        // la_prefetch reads la_k guesses a token and uploads up to la_max: here every pick of the batch, one row
        const int32_t k_was = la_k, max_was = la_max;
        la_k   = (int32_t) n_ids;
        la_max = (int32_t) n_ids;
        const size_t up_was = la_n_up, bytes_was = la_bytes;
        const int32_t next[3] = { il, -1, -1 };
        la_prefetch_all(il, next, 1);
        la_k   = k_was;
        la_max = max_was;
        ra_n_calls++;
        ra_n_up  += la_n_up - up_was;
        ra_bytes += la_bytes - bytes_was;
        la_n_up  = up_was;
        la_bytes = bytes_was;
        return true;
    }

    // Lamplight 0366 (LLAMA_MOE_CACHE_IN_GRAPH=1, off unless set): the lookup inside the graph, after upstream llama.cpp's
    // in-graph cache lookup (MIT). A small batch (up to ig_max_tokens tokens) no longer stops the card at each cached layer
    // while the host reads the picks, plans and uploads: the card runs the same plan on a copy of the cache's state in its
    // memory (lamplight_moe_plan) and copies the misses from the host experts itself (lamplight_moe_fill, which reads them
    // at their host address: pinned memory, so -lm none or registered RAM). The state goes back and forth only when the
    // batch size switches between the two ways. The plan is the host's, so the words and the cache totals stay the same.
    // Only for the plain cache: no processor share, look-ahead, route-ahead, stand-ins, LFRU, shelf, borrowing, RAM cache,
    // drive tier, loops or trace. Layout of the state: ggml/src/ggml-moe-plan.h (kept in step with ig_layout below).
    static constexpr int32_t ig_n_decay    = 4096;
    static constexpr int64_t ig_max_tokens = 8;
    static constexpr int     ig_n_class    = 8;
    struct ig_layout {
        int64_t map, crf, last, clock, key, prev, next, list, head, tail, filled, hits, misses, decay, size;
    };
    ig_layout ig_make_layout(const group & g) const {
        const int64_t n = (int64_t) layers.size()*g.lru.n_expert;
        ig_layout l;
        l.map    = 0;
        l.crf    = l.map    + n;
        l.last   = l.crf    + n;
        l.clock  = l.last   + n;
        l.key    = l.clock  + (int64_t) layers.size();
        l.prev   = l.key    + g.n_slots;
        l.next   = l.prev   + g.n_slots;
        l.list   = l.next   + g.n_slots;
        l.head   = l.list   + g.n_slots;
        l.tail   = l.head   + ig_n_class;
        l.filled = l.tail   + ig_n_class;
        l.hits   = l.filled + 1;
        l.misses = l.hits   + 1;
        l.decay  = l.misses + 1;
        l.size   = l.decay  + ig_n_decay;
        return l;
    }
    struct ig_group {
        ggml_tensor * st = nullptr; // I32 state on the card
        bool    dev_newer  = false; // the card may have planned since the last download
        bool    host_newer = true;  // the host may have planned since the last upload
        int64_t hits = 0, misses = 0; // the card's counters as of the last download
    };
    bool ig_on = false;
    bool ig_paused = false; // Lamplight 0423: stood down while host experts sit on the map
    int64_t ig_tokens = ig_max_tokens; // the biggest batch that plans on the card
    std::vector<ig_group> ig;
    std::vector<ggml_context_ptr> ig_ctx;        // per device
    std::vector<ggml_backend_buffer_ptr> ig_buf; // per device
    mutable std::vector<ggml_tensor *> ig_prev;    // the last plan of each group in the graph being built (plans run in order)
    size_t ig_syncs_up = 0, ig_syncs_down = 0;
    size_t ig_dev_hits = 0, ig_dev_misses = 0;

    void ig_init(bool no_alloc) {
        const char * e = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        if (no_alloc || e == nullptr || atoi(e) <= 0) {
            return;
        }
        const char * why = nullptr;
        if (cpu_share > 0.0f || n_zero > 0 || cpu_read > 0) {
            why = "the processor computes part of the misses (--moe-cache-cpu-share above 0)";
        } else if (la_max > 0 || ll_rank > 0) {
            why = "not together with LLAMA_MOE_LOOKAHEAD";
        } else if (ra_on) {
            why = "not together with LLAMA_MOE_ROUTE_AHEAD";
        } else if (sp_mode != SP_OFF) {
            why = "not together with LLAMA_MOE_STANDIN";
        } else if (db_on) {
            why = "not together with LLAMA_MOE_DOORBELL";
        } else if (lf_mode) {
            why = "not together with LLAMA_MOE_CACHE_ORDER=lfru";
        } else if (tl_on) {
            why = "not together with the shelf (LLAMA_MOE_CACHE_TAIL)";
        } else if (rc_on || dr_on || rf_on) {
            why = "not together with the RAM cache, the drive tier or page freeing (the card reads the experts from pinned RAM)";
        } else if (trace != nullptr) {
            why = "not together with LLAMA_MOE_CACHE_TRACE";
        }
        for (size_t i = 0; why == nullptr && i < groups.size(); ++i) {
            const group & g = groups[i];
            if (g.n_slots == 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (g.lru.P(il) != il) {
                    why = "a looped brain (layers that share their experts)";
                }
            }
            if (g.lru.n_expert > 8192 || g.n_slots < n_expert_used) {
                why = g.lru.n_expert > 8192 ? "more than 8192 experts a layer" : "the cache holds fewer slots than a word picks";
            }
            ig_tokens = std::min<int64_t>(ig_tokens, g.n_slots/n_expert_used); // each pick of a batch needs a slot
        }
        if (why != nullptr) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_IN_GRAPH NOT USED: %s\n", __func__, why);
            return;
        }

        // one state tensor per group, on its card
        ig.assign(groups.size(), {});
        ig_ctx.resize(devices.size());
        ig_buf.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            ggml_init_params params = { groups.size()*ggml_tensor_overhead(), nullptr, true };
            ig_ctx[id].reset(ggml_init(params));
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            const group & g = groups[i];
            if (g.n_slots == 0) {
                continue;
            }
            ig[i].st = ggml_new_tensor_1d(ig_ctx[g.id].get(), GGML_TYPE_I32, ig_make_layout(g).size);
            ggml_format_name(ig[i].st, "moe_cache.%zu.plan_state", i);
        }
        size_t bytes = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (ggml_get_first_tensor(ig_ctx[id].get()) == nullptr) {
                continue;
            }
            ig_buf[id].reset(ggml_backend_alloc_ctx_tensors_from_buft(ig_ctx[id].get(), devices[id].buft));
            if (!ig_buf[id]) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_IN_GRAPH NOT USED: no room for the cache's state on the card\n", __func__);
                ig.clear();
                return;
            }
            ggml_backend_buffer_set_usage(ig_buf[id].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bytes += ggml_backend_buffer_get_size(ig_buf[id].get());
        }

        // the card must run both ops on every cached layer (the fill reads the host experts at their host address)
        for (size_t i = 0; i < groups.size(); ++i) {
            const group & g = groups[i];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_init_params params = { 64*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
            for (int32_t il : g.layers) {
                ggml_tensor * plan = ig_build_plan(ctx.get(), i, il, ids, nullptr);
                const char * bad = ggml_backend_supports_op(devices[g.id].backend, plan) ? nullptr : "plan";
                for (const ggml_tensor * w : layers[il].experts) {
                    if (bad == nullptr && !ggml_backend_supports_op(devices[g.id].backend, ig_build_fill(ctx.get(), w, bindings.at(w).cached, plan))) {
                        bad = w->name;
                    }
                }
                if (bad != nullptr) {
                    LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_IN_GRAPH NOT USED: %s cannot plan or fill layer %d on the card (%s) "
                                   "(the experts must be in pinned RAM: -lm none, or registered RAM on CUDA)\n",
                        __func__, ggml_backend_name(devices[g.id].backend), il, bad);
                    ig.clear();
                    return;
                }
                break; // all layers of a group share the buffers of their experts' kind; one is enough for the ops
            }
            for (int32_t il : g.layers) {
                ctx.reset(ggml_init(params)); // a few tensors a layer: a context for each (28 layers overflowed one, run 4)
                for (const ggml_tensor * w : layers[il].experts) {
                    if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                            !ggml_backend_supports_op(devices[g.id].backend, ig_build_fill(ctx.get(), w, bindings.at(w).cached, nullptr))) {
                        LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_CACHE_IN_GRAPH NOT USED: %s cannot read %s at its host address "
                                       "(the experts must be in pinned RAM: -lm none, or registered RAM on CUDA)\n",
                            __func__, ggml_backend_name(devices[g.id].backend), w->name);
                        ig.clear();
                        return;
                    }
                }
            }
        }
        ig_on = true;
        LLAMA_LOG_INFO("%s: batches of up to %d tokens plan the MoE cache and copy its misses inside the graph (%.2f MiB of state on the card)\n",
            __func__, (int) ig_tokens, bytes/1024.0/1024.0);
    }

    ggml_tensor * ig_build_plan(ggml_context * ctx, size_t i, int32_t il, ggml_tensor * ids, ggml_tensor * prev) const {
        const group & g = groups[i];
        ggml_tensor * ids1 = ggml_is_contiguous(ids) ? ggml_reshape_1d(ctx, ids, ggml_nelements(ids)) : ggml_cont_1d(ctx, ids, ggml_nelements(ids));
        ggml_tensor * args[3] = { ids1, ig[i].st, prev };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 2, 1, 1, args, prev ? 3 : 2, nullptr, 1,
            const_cast<char *>("lamplight_moe_plan"));
        int32_t * pp = res->op_params + GGML_INTERNAL_OP_PARAMS;
        pp[0] = il;
        pp[1] = g.n_slots;
        pp[2] = g.lru.n_expert;
        pp[3] = (int32_t) layers.size();
        pp[4] = ig_n_decay;
        pp[5] = (int32_t) ids->ne[1];
        return res;
    }

    // plan: nullptr only to ask whether the card reads w (a dummy plan stands in)
    ggml_tensor * ig_build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * plan) const {
        if (plan == nullptr) {
            plan = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 2);
        }
        ggml_tensor * res = ggml_custom_inplace(ctx, plan, &cached, 1, nullptr, 1, const_cast<char *>("lamplight_moe_fill"));
        // Lamplight 0375: the size of one host expert too; a striped bank's stride (0051) is bigger than an expert
        const int64_t addr[3] = { (int64_t) (intptr_t) w->data, (int64_t) ggml_nbytes(w), (int64_t) w->nb[2] };
        memcpy(res->op_params + GGML_INTERNAL_OP_PARAMS, addr, sizeof(addr));
        return res;
    }

    bool in_graph_wanted(int64_t n_tokens, bool has_cb) const {
        return ig_on && !has_cb && !reading && !lent && !filling && n_tokens >= 1 && n_tokens <= ig_tokens;
    }

    // the slots of the picks ids (I32 [n_used, n_tokens]) of layer il, planned and filled on the card; nodes: what must
    // run on the card, in order. nullptr if layer il is not cached.
    ggml_tensor * in_graph_lookup(ggml_context * ctx, bool first, int32_t il, ggml_tensor * ids, std::vector<ggml_tensor *> & nodes) const {
        if (first) {
            ig_prev.assign(groups.size(), nullptr); // a new graph (the same ggml_cgraph can come back for another one)
        }
        if (!ig_on || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || ids->ne[1] < 1) {
            return nullptr;
        }
        const layer & l = layers[il];
        ggml_tensor * plan = ig_build_plan(ctx, l.ig, il, ids, ig_prev[l.ig]);
        ig_prev[l.ig] = plan;
        nodes.push_back(plan);
        ggml_tensor * filled = plan;
        for (const ggml_tensor * w : l.experts) {
            filled = ig_build_fill(ctx, w, get_experts(w), filled);
            nodes.push_back(filled);
        }
        l.n_used = (int32_t) ids->ne[0];
        return ggml_view_2d(ctx, filled, ids->ne[0], ids->ne[1], ids->ne[0]*sizeof(int32_t), 0);
    }

    // host -> card, if the host changed the state
    void ig_upload(size_t i) {
        group & g = groups[i];
        ig_group & s = ig[i];
        if (g.n_slots == 0) {
            return;
        }
        if (s.host_newer) {
            const moe_cache_lru & lru = g.lru;
            const ig_layout L = ig_make_layout(g);
            const int32_t E = lru.n_expert;
            std::vector<int32_t> v(L.size, 0);
            std::fill(v.begin() + L.map, v.begin() + L.map + (int64_t) layers.size()*E, -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < E; ++e) {
                    const int32_t sl = lru.slot_map[il][e];
                    v[L.map + (int64_t) il*E + e] = sl < g.n_slots ? sl : -1;
                }
            }
            for (int64_t k = 0; k < (int64_t) layers.size()*E; ++k) {
                memcpy(&v[L.crf + k], &lru.crf[k], sizeof(float));
                v[L.last + k] = (int32_t) std::max<int64_t>(lru.last_use[k], -1);
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                v[L.clock + il] = (int32_t) lru.clock[il];
            }
            for (int32_t sl = 0; sl < g.n_slots; ++sl) {
                v[L.key  + sl] = lru.key_of[sl];
                v[L.prev + sl] = lru.prev[sl];
                v[L.next + sl] = lru.next[sl];
                v[L.list + sl] = lru.list_of[sl];
            }
            for (int c = 0; c < ig_n_class; ++c) {
                v[L.head + c] = lru.head[c];
                v[L.tail + c] = lru.tail[c];
            }
            v[L.filled] = lru.n_filled;
            // the host's decay, so the card's CRF is the host's to the bit
            for (int32_t d = 0; d < ig_n_decay; ++d) {
                const float f = std::exp2(-((int64_t) d)/moe_cache_lru::crf_half_life);
                memcpy(&v[L.decay + d], &f, sizeof(float));
            }
            ggml_backend_synchronize(devices[g.id].backend);
            ggml_backend_tensor_set(s.st, v.data(), 0, v.size()*sizeof(int32_t));
            s.hits = s.misses = 0;
            s.host_newer = false;
            ig_syncs_up++;
        }
        s.dev_newer = true;
    }

    // card -> host, if the card may have changed the state
    void ig_download(size_t i) {
        group & g = groups[i];
        ig_group & s = ig[i];
        if (g.n_slots == 0 || !s.dev_newer) {
            return;
        }
        moe_cache_lru & lru = g.lru;
        const ig_layout L = ig_make_layout(g);
        const int32_t E = lru.n_expert;
        std::vector<int32_t> v(L.size);
        ggml_backend_synchronize(devices[g.id].backend);
        ggml_backend_tensor_get(s.st, v.data(), 0, v.size()*sizeof(int32_t));
        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < E; ++e) {
                const int32_t sl = v[L.map + (int64_t) il*E + e];
                lru.slot_map[il][e] = sl >= 0 ? sl : lru.empty;
            }
        }
        for (int64_t k = 0; k < (int64_t) layers.size()*E; ++k) {
            memcpy(&lru.crf[k], &v[L.crf + k], sizeof(float));
            lru.last_use[k] = v[L.last + k];
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            lru.clock[il] = v[L.clock + il];
        }
        for (int32_t sl = 0; sl < g.n_slots; ++sl) {
            lru.key_of[sl]  = v[L.key  + sl];
            lru.prev[sl]    = v[L.prev + sl];
            lru.next[sl]    = v[L.next + sl];
            lru.list_of[sl] = (int8_t) v[L.list + sl];
        }
        for (int c = 0; c < ig_n_class; ++c) {
            lru.head[c] = v[L.head + c];
            lru.tail[c] = v[L.tail + c];
        }
        lru.n_filled = v[L.filled];
        // the card's lookups are of small batches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += v[L.hits]   - s.hits;
        stats_small.misses += v[L.misses] - s.misses;
        ig_dev_hits        += v[L.hits]   - s.hits;
        ig_dev_misses      += v[L.misses] - s.misses;
        stats_small.bytes  += (size_t) (v[L.misses] - s.misses)*expert_bytes;
        s.hits   = v[L.hits];
        s.misses = v[L.misses];
        s.dev_newer = false;
        ig_syncs_down++;
    }

    // the host is about to read or change the state
    void ig_host() {
        for (size_t i = 0; i < ig.size(); ++i) {
            ig_download(i);
            ig[i].host_newer = true;
        }
    }

    // before a graph: the side that plans in it gets the state
    void in_graph_sync(bool in_graph) {
        if (!ig_on) {
            return;
        }
        if (!in_graph) {
            ig_host();
            return;
        }
        if (filling) {
            finish_fill(); // 0023: the banks go back in use first
        }
        GGML_ASSERT(!lent && "a graph planned the MoE cache while it was lent");
        for (const group & g : groups) {
            // 0048: a small graph's working memory stays in what the region owns (the card's plan doesn't skip lent slots)
            GGML_ASSERT(g.lru.lent_below == 0 && "a graph planned the MoE cache on the card while borrowed reading lent slots");
        }
        if (ip_active) {
            for (const device & d : devices) {
                ggml_backend_synchronize(d.backend);
            }
            ip_end(); // Lamplight 0069: the long read's zone goes back first, as the host's next small lookup would do
            for (ig_group & s : ig) {
                s.host_newer = true;
            }
        }
        // 0056: the first small batch after a long read puts back what it lent (the host path does it in its first
        // lookup; here before the graph, so the card's plan sees them)
        if (bw_on && !bw_rewarm_keys.empty() && bw_cur_peak <= bw_own && !devices.empty()) {
            bw_rewarm(devices[bw_dev >= 0 ? bw_dev : 0].backend);
        }
        for (size_t i = 0; i < ig.size(); ++i) {
            ig_upload(i);
        }
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        if (ra_on) {
            if (const auto rt = ra_of.find(src); rt != ra_of.end()) {
                return ra_copy(backend, rt->second, dst, graph);
            }
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        const bool sl_read = l.ig_read >= 0 && !sl_run; // Lamplight 0511: lent, and this graph doesn't read the lent slots
        group & g = groups[sl_read ? l.ig_read : l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!lent && !filling && "a graph read the MoE cache while it was lent");
        if (ig_on) {
            ig_host(); // Lamplight 0366: a graph that looks up on the host (set_input brought the state back already)
        }
        la_wait(il, backend); // Lamplight 0041
        db_dirty = true;      // Lamplight 0042: the old path changes the slot maps and the banks, the mirrors follow next word

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // Lamplight 0185 (upstream #33133): if they are selected on another backend (the loop passes of a looped brain with a
        // layer split), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from: [n_expert_used, n_tokens], see build_moe_cache_slots
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_sel_tok = ggml_nelements(sel)/n_used;

        // Lamplight 0608: the factors of the last batch's stand-ins must not reach picks that are read otherwise
        llama_moe_standin * sc = sc_run && standin != nullptr && standin->at(il) != nullptr ? standin : nullptr;
        if (sc != nullptr && (reading || sl_read || n_sel_tok > max_batch)) {
            sc->none(il, backend);
            sc = nullptr;
        }

        if (reading) {
            // the read layout's slot map is fixed: nothing to plan or upload, only the map itself
            ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            return true;
        }

        // Lamplight 0069: a long read's lookup, and the first other lookup after one gives the zone back
        GGML_ASSERT(!sl_read || (sl_in_place && !has_cpu));
        if (sl_read || (ip_on && !bw_on && !has_cpu && n_sel_tok > max_batch)) {
            return ip_copy(backend, il, l, g, sel, dst);
        }
        if (ip_active) {
            ggml_backend_synchronize(backend);
            ip_end();
        }

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        // Lamplight 0041: the next layer's guess was made in the same split as this layer's picks
        // Lamplight 0106: and so were the deeper guesses, and what the learner reads
        const int64_t n_tok   = n_sel_tok;
        int32_t il_next[3] = { -1, -1, -1 };
        for (int32_t di = 0; di < la_nd; ++di) {
            il_next[di] = n_tok <= max_batch && !has_cpu ? la_next(il, backend, di) : -1;
            if (il_next[di] >= 0) {
                la_guess[di].resize((size_t) la_k*n_tok);
                ggml_backend_tensor_get_async(backend, layers[il_next[di]].guess[di], la_guess[di].data(), 0, la_guess[di].size()*sizeof(int32_t));
            }
        }
        if (ll && !has_cpu) {
            ll_read(backend, il, n_tok);
        }
        if (sc != nullptr) {
            sc->fetch(il, backend, n_tok); // Lamplight 0608
        }
        // Lamplight 0043: the router scores of a one-word batch, copied by its graph before the picks were made
        const bool sp_on = sp_mode != SP_OFF && n_tok == 1 && l.sp_hooked && (int64_t) l.sp_score.size() == l.slot_map->ne[1];
        if (sp_on) {
            ggml_backend_tensor_get_async(backend, l.sp_scores, l.sp_score.data(), 0, l.sp_score.size()*sizeof(float));
            if (il <= sp_last) {
                sp_end_word();
            }
            sp_last = il;
        }
        ggml_backend_synchronize(backend);
        if (rf_on) {
            rf_tick(); // Lamplight 0054: the uploads of the last call are done, so their pages may go
        }
        rp_tick(); // Lamplight 0393: and the RAM cache gives RAM back when free RAM runs short
        rc_gen++; // Lamplight 0060: the RAM cache's entries uploaded by the last call are free to be replaced
        // Lamplight 0063: not inside a graph whose working memory runs over the lent slots. A read's last step works
        // out only its last token in the last layer (1 row, a "small batch" here), and rewarm then wrote experts into the
        // lent slots while that graph's working memory still lived there: wrong words (found with a small own part)
        if (!bw_rewarm_keys.empty() && n_tok <= max_batch && bw_cur_peak <= bw_own) {
            bw_rewarm(backend); // Lamplight 0056: the first small batch after a long read
        }

        if (ll && !has_cpu) {
            ll_after_sync(backend, il, n_tok, ids.data(), n_used); // Lamplight 0106
        }
        if (trace != nullptr) {
            write_trace(il, n_used);
        }
        const int32_t n_sp = sp_on ? sp_choose(il, l, g, n_used) : 0;
        // Lamplight 0608: the picks not worth their wait are played by experts on the card
        if (sc != nullptr) {
            bg_want.clear();
            const llama_moe_standin::view v = { g.lru.slot_map[il], g.n_slots, [&](int32_t e) { return rc_holds(l, e); }, rc_on };
            sc->choose(il, ids, n_tok, v, bg_want);
            for (int32_t e : bg_want) {
                bg_queue(il, e);
            }
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        // Lamplight 0032: a prompt batch of more than max_batch tokens sends every miss to the CPU, full cache or not
        const bool     read_cpu = has_cpu && n_sel_tok > max_batch;
        const uint32_t share_q  = read_cpu ? 65536u : has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        // Lamplight 0031: one miss a layer may enter the cache every learn_every tokens, only when misses go to the CPU
        size_t n_learn = 0;
        if (learn_every > 0 && share_q > 0 && !read_cpu) {
            l.learn_tokens += n_sel_tok;
            if (l.learn_tokens >= learn_every) {
                n_learn = 1;
            }
        }
        const size_t learned_before = n_learned;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_sel_tok, n_used, n_zero, n_cpu, fills, cpu, n_hit, n_learn, learn_margin, &n_learned)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (n_learned > learned_before) {
            l.learn_tokens = 0;
        }
        la_count(il, g.lru);
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // Lamplight 0049: the evicted experts go to the shelf in the lent chat-memory tail, and the misses the shelf
        // holds come back from it on the card; only the rest go up from RAM
        const std::vector<moe_cache_lru::fill> & up = tl_on ? tl_exchange(il, g, backend, fills) : fills;

        // upload the missing experts (see upload_fills)
        const size_t bytes = upload_fills(backend, l, g, up);

        stats & st = read_cpu ? stats_read : ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit - n_sp; // a stand-in is not a hit
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // Lamplight 0016: LLAMA_MOE_CACHE_LOG_EVERY=N prints the running totals every N cache updates (one per cached
        // layer per small batch), so a test can read them while the server runs, and Windows, where a stopped server
        // never gets to print them, still shows them. Off unless set.
        if (log_every > 0 && ++n_updates % log_every == 0) {
            log_stats();
        }
        // Lamplight 0050: the hot set is saved every hs_every cache updates (a stopped server on Windows never gets
        // to its destructor)
        if (!hs_path.empty() && ++hs_updates % hs_every == 0) {
            save_hot_set();
        }

        // the next copy synchronizes the backend before it changes the slot map again
        const int32_t * sp_map = sp_on ? sp_apply(il, l, g, backend, n_used) : nullptr;
        if (sc != nullptr) {
            sp_map = sc->apply(il, backend, g.lru.slot_map[il], l.slot_map->ne[1]); // Lamplight 0608
        }
        ggml_backend_tensor_set_async(backend, dst, sp_map != nullptr ? (const void *) sp_map : l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        // Lamplight 0041: the next layer's guessed misses go up while this layer computes (0106: and the deeper ones')
        if (il_next[0] >= 0 || il_next[1] >= 0 || il_next[2] >= 0) {
            la_prefetch_all(il, il_next, n_tok);
        }

        return true;
    }

    // Lamplight 0511 (LLAMA_MOE_CACHE_SCRATCH=1, off unless set): the last layers of the biggest group get slots of their
    // own in the part of the working memory that only big reading steps use (from llama.cpp #33473, MIT). Unlike there:
    //  - big steps still read those layers in place (0069), through the group they came from, which holds none of their
    //    experts, so the working memory needs no copy of a layer and stays as small as before;
    //  - the banks sit at fixed places past what a small batch uses, not in the graph, so graphs, the in-graph lookup
    //    (0366) and the graph slots (0416) need nothing new; the context calls sl_lose() before a graph that runs over them;
    //  - a working memory of several buffers (Vulkan: 1 GiB each) is lent too, each bank whole in one of them.
    // Only where experts sit changes, so the words can't.
    int32_t  sl_group    = -1;    // the lent group (always the last), -1 if none
    int32_t  sl_from     = -1;    // the group its layers came from
    uint32_t sl_tokens   = 0;     // the biggest batch whose graph reads the lent slots
    bool     sl_in_place = false; // big steps read the lent layers in place
    mutable bool sl_build = false; // the graph being built reads the lent slots
    bool     sl_run      = false; // the graph that runs does
    uint64_t sl_gen      = 0;
    size_t   sl_losses = 0, sl_lost = 0;
    mutable size_t sl_logged = 0; // 0513: log_stats said this many
    std::vector<int32_t> sl_empty_map; // the lent layers' slot map in the group they came from: nothing cached
    bool     sl_pad_dirty = false; // a big step may have written over the banks since they were cleared
    std::vector<ggml_backend_buffer_ptr> sl_bufs; // the parts of the working memory as weights: to the backends the banks are what the cache's are
    ggml_context_ptr sl_ctx;

    int32_t read_group(int32_t il) const { return layers[il].ig_read >= 0 ? layers[il].ig_read : layers[il].ig; }

    static bool sl_asked() {
        const char * v = getenv("LLAMA_MOE_CACHE_SCRATCH");
        return v != nullptr && atoi(v) > 0;
    }

    static size_t sl_slot_bytes(const group & g) {
        size_t res = 0;
        for (const ggml_tensor * t : g.ref) {
            res += t->nb[2];
        }
        return res;
    }

    // the group to take layers from, -1 with the reason in why
    int32_t sl_source(const char ** why) const {
        int n_dev = 0;
        for (const device & d : devices) {
            n_dev += d.ctx != nullptr;
        }
        if (n_dev != 1) {
            *why = "it works with one card only";
        } else if (bw_on) {
            *why = "not together with borrowed reading (LLAMA_MOE_CACHE_BORROW), which lends the other way";
        } else if (cpu_share > 0.0f || n_zero > 0 || cpu_read > 0) {
            *why = "the processor computes part of the misses";
        } else if (ra_on || sp_mode != SP_OFF || db_on || tl_on || trace != nullptr) { // 0539: the look-ahead may
            *why = "not together with route ahead, stand-ins, the doorbell, the shelf or a trace";
        } else if (getenv("LLAMA_MOE_CACHE_LEND") != nullptr || getenv("LLAMA_MOE_CACHE_READ_LAYERS") != nullptr) {
            *why = "not together with LLAMA_MOE_CACHE_LEND or LLAMA_MOE_CACHE_READ_LAYERS";
        } else {
            int32_t res = -1;
            for (size_t i = 0; i < groups.size(); ++i) {
                const group & g = groups[i];
                const bool looped = std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) { return phys_of[il] != il; });
                if (g.n_slots > 0 && g.layers.size() > 1 && !looped && (res < 0 || g.host_bytes > groups[res].host_bytes)) {
                    res = (int32_t) i;
                }
            }
            if (res < 0) {
                *why = "no group of layers can be split";
            }
            return res;
        }
        return -1;
    }

    ggml_backend_t sl_backend(size_t cache_size) const {
        if (!sl_asked()) {
            return nullptr;
        }
        const char * why = nullptr;
        const int32_t is = sl_source(&why);
        if (is < 0) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_SCRATCH NOT USED: %s\n", why);
            return nullptr;
        }
        const device & d = devices[groups[is].id];
        // 0513: the slots lie in a second handle on the working memory (0512); a borrowed card (RPC) only knows its own
        // buffers and drops such a tensor's link
        const ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        const std::string reg = dev != nullptr ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
        if (reg != "CUDA" && reg != "ROCm" && reg != "Vulkan") {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_SCRATCH NOT USED: it works with CUDA, ROCm and Vulkan cards, not %s\n", reg.c_str());
            return nullptr;
        }
        // a cache made smaller next must still hold a word's experts in every layer's share
        const double share = d.buf_size > 0 ? std::min(1.0, (double) cache_size/d.buf_size) : 1.0;
        return share*groups[is].n_slots >= n_expert_used ? d.backend : nullptr;
    }

    // where the banks of n slots go in the parts, empty if they don't fit
    std::vector<std::pair<size_t, size_t>> sl_place(const group & g, const std::vector<llama_moe_cache::scratch_part> & parts, int32_t n, size_t align) const {
        std::vector<size_t> order(g.ref.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return g.ref[a]->nb[2] > g.ref[b]->nb[2]; });
        std::vector<size_t> at(parts.size());
        for (size_t k = 0; k < parts.size(); ++k) {
            at[k] = GGML_PAD(parts[k].off, align);
        }
        std::vector<std::pair<size_t, size_t>> res(g.ref.size());
        for (size_t ip : order) {
            // one more slot: CUDA can read past the last expert; and what the backend adds to a tensor
            const ggml_tensor * t = g.ref[ip];
            const size_t extra = ggml_backend_buft_get_alloc_size(devices[g.id].buft, t) - ggml_nbytes(t);
            const size_t need = GGML_PAD(t->nb[2]*(size_t) (n + 1) + extra, align);
            size_t k = 0;
            while (k < parts.size() && at[k] + need > parts[k].off + parts[k].size) {
                k++;
            }
            if (k == parts.size()) {
                return {};
            }
            res[ip] = { k, at[k] };
            at[k] += need;
        }
        return res;
    }

    // Lamplight 0515: see scratch_fit_tokens
    uint32_t sl_fit_tokens() const {
        int64_t res = max_batch;
        for (const group & g : groups) {
            if (g.n_slots > 0 && g.n_slots < g.ref[0]->ne[2]) {
                res = std::min<int64_t>(res, g.n_slots/n_expert_used);
            }
        }
        return (uint32_t) res;
    }

    void sl_begin(const std::vector<llama_moe_cache::scratch_part> & parts, uint32_t max_tokens) {
        GGML_ASSERT(sl_group < 0);
        const char * why = nullptr;
        const int32_t is = sl_source(&why);
        if (!sl_asked() || is < 0 || lent || filling || reading) {
            return;
        }
        device & d = devices[groups[is].id];
        const int32_t E = (int32_t) groups[is].ref[0]->ne[2];
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(d.buft), 256);
        const size_t slot_bytes = sl_slot_bytes(groups[is]);

        const bool in_place = ip_on && ip_group_ok(groups[is]);
        std::vector<int32_t> can = groups[is].layers;
        if (!in_place) {
            // a read's last step works out one row in the last layer, which the cache takes as a small batch
            can.erase(std::remove_if(can.begin(), can.end(), [&](int32_t il) { return next_layer(il) < 0; }), can.end());
        }
        const int32_t L = (int32_t) groups[is].layers.size();

        size_t total = 0;
        for (const auto & p : parts) {
            total += p.size;
        }
        int32_t n = (int32_t) std::min<size_t>(total/slot_bytes, (size_t) L*E);
        std::vector<std::pair<size_t, size_t>> place;
        while (n > 0 && (place = sl_place(groups[is], parts, n, align)).empty()) {
            n -= std::max(1, n/256);
        }
        // as many layers move as leave both groups about the same share of their experts cached
        // (and no fewer for the moved ones than before)
        const int64_t S = groups[is].n_slots;
        n = std::max(n, 0);
        const int32_t m = (int32_t) std::min<int64_t>({ (int64_t) can.size(), std::lround((double) L*n/(S + n)), (int64_t) L*n/S });
        n = std::min(n, m*E);
        // batches up to this many tokens find a slot for every pick
        uint32_t nt = 0;
        while (n > 0 && nt < max_tokens && std::min<int64_t>((int64_t) (nt + 1)*n_expert_used, E) <= n) {
            nt++;
        }
        const uint32_t nt_min = std::min(max_tokens, !in_place ? (uint32_t) max_batch : ig_on ? (uint32_t) ig_tokens : 1);
        if (m < 1 || m >= L || nt < std::max<uint32_t>(nt_min, 1)) {
            LLAMA_LOG_INFO("llama_moe_cache: the working memory lends nothing: %.2f MiB of it are free while writing, too few slots for one layer or a batch of %u\n",
                total/1048576.0, nt_min);
            return;
        }
        place = sl_place(groups[is], parts, n, align);
        GGML_ASSERT(!place.empty());

        la_drain(); // Lamplight 0539: uploads ahead name their slots by the layer's group, which changes here
        ggml_backend_synchronize(d.backend);
        if (ig_on) {
            ig_host();
        }
        ip_end();

        group b;
        b.id      = groups[is].id;
        b.ref     = groups[is].ref;
        b.layers.assign(can.end() - m, can.end());
        b.n_slots = n;
        b.lru.init((int32_t) layers.size(), E, n);
        b.lru.phys = groups[is].lru.phys;
        if (lf_mode) {
            b.lru.lf_init(lf_protect, lf_window);
        }
        ggml_init_params params = { b.ref.size()*(size_t) (1 + m)*ggml_tensor_overhead(), nullptr, true };
        sl_ctx.reset(ggml_init(params));
        sl_bufs.clear();
        for (const auto & p : parts) {
            sl_bufs.emplace_back(ggml_backend_buffer_new_alias(p.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        }
        const int32_t ib = (int32_t) groups.size();
        for (size_t ip = 0; ip < b.ref.size(); ++ip) {
            const ggml_tensor * t = b.ref[ip];
            ggml_tensor * bank = ggml_new_tensor_3d(sl_ctx.get(), t->type, t->ne[0], t->ne[1], n + 1);
            GGML_ASSERT(bank->nb[2] == t->nb[2]);
            ggml_format_name(bank, "moe_cache.%d.%s", ib, t->name);
            ggml_backend_buffer_t buf = sl_bufs[place[ip].first].get();
            ggml_backend_tensor_alloc(buf, bank, (char *) ggml_backend_buffer_get_base(buf) + place[ip].second);
            b.banks.push_back(bank);
        }

        group & s = groups[is];
        sl_empty_map.assign(E, s.lru.empty);
        std::vector<uint8_t> moved(layers.size(), 0);
        for (int32_t il : b.layers) {
            moved[il] = 1;
        }
        for (int32_t sl = 0; sl < s.n_slots; ++sl) {
            const int32_t key = s.lru.key_of[sl];
            if (key >= 0 && moved[s.lru.key_layer(key)]) {
                s.lru.key_of[sl] = -1;
                s.lru.n_filled--;
                s.lru.move_head(sl, 0);
            }
        }
        for (int32_t il : b.layers) {
            layer & l = layers[il];
            sl_stats(s.lru, b.lru, il);
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + E, b.lru.empty);
            b.lru.slot_map[il] = slots;
            s.lru.slot_map[il] = sl_empty_map.data();
            l.ig      = ib;
            l.ig_read = is;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * bank = b.banks[ip];
                ggml_tensor * v = ggml_view_3d(sl_ctx.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], 0);
                ggml_format_name(v, "moe_cache.%s", l.experts[ip]->name);
                ggml_backend_view_init(v);
                bindings.at(l.experts[ip]).lent = v;
            }
        }
        groups.push_back(std::move(b));
        ip_zone.resize(groups.size());
        ip_dropped.resize(groups.size());
        ip_half.resize(groups.size());
        if (!ig.empty()) {
            ig.emplace_back();
            ig_ctx.resize(devices.size() + 1);
            ig_buf.resize(devices.size() + 1);
            ggml_init_params pi = { ggml_tensor_overhead(), nullptr, true };
            ig_ctx.back().reset(ggml_init(pi));
            ig.back().st = ggml_new_tensor_1d(ig_ctx.back().get(), GGML_TYPE_I32, ig_make_layout(groups.back()).size);
            ggml_format_name(ig.back().st, "moe_cache.%d.plan_state", ib);
            ig_buf.back().reset(ggml_backend_alloc_ctx_tensors_from_buft(ig_ctx.back().get(), d.buft));
        }
        sl_group    = ib;
        sl_from     = is;
        sl_tokens   = nt;
        sl_in_place = in_place;
        sl_pad_dirty = true;
        sl_gen++;
        if (!ig.empty() && !ig_buf.back()) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_SCRATCH NOT USED: no room for the cache's state on the card\n");
            sl_end();
            return;
        }
        if (!ig.empty()) {
            ggml_backend_buffer_set_usage(ig_buf.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        LLAMA_LOG_INFO("llama_moe_cache: the working memory lends %.2f MiB to the cache while writing: %d slots for the last %d of %d layers, for batches of up to %u tokens "
                "(the cache is %d slots for the others); big reading steps %s\n", n*(double) slot_bytes/1048576.0, n, m, L, nt, groups[is].n_slots,
                in_place ? "read them in place" : "copy them as before");
    }

    // the use counts of layer il, from one group's order to another's
    void sl_stats(const moe_cache_lru & from, moe_cache_lru & to, int32_t il) const {
        const size_t a = (size_t) il*from.n_expert;
        std::copy(from.crf.begin() + a, from.crf.begin() + a + from.n_expert, to.crf.begin() + a);
        std::copy(from.last_use.begin() + a, from.last_use.begin() + a + from.n_expert, to.last_use.begin() + a);
        to.clock[il] = from.clock[il];
    }

    // also when the working memory is gone already: only the host's side is touched
    void sl_end() {
        if (sl_group < 0) {
            return;
        }
        device & d = devices[groups[sl_from].id];
        la_drain(); // Lamplight 0539
        ggml_backend_synchronize(d.backend);
        if (ig_on) {
            ig_host();
        }
        ip_end();
        moe_cache_lru & lru = groups[sl_from].lru;
        for (int32_t il : groups[sl_group].layers) {
            layer & l = layers[il];
            sl_stats(groups[sl_group].lru, lru, il);
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + lru.n_expert, lru.empty);
            lru.slot_map[il] = slots;
            l.ig      = sl_from;
            l.ig_read = -1;
            for (const ggml_tensor * w : l.experts) {
                bindings.at(w).lent = nullptr;
            }
        }
        groups.pop_back();
        ip_zone.resize(groups.size());
        ip_dropped.resize(groups.size());
        ip_half.resize(groups.size());
        if (!ig.empty()) {
            ig.pop_back();
            ig_buf.resize(devices.size());
            ig_ctx.resize(devices.size());
        }
        sl_ctx.reset();
        sl_bufs.clear();
        sl_group = sl_from = -1;
        sl_tokens = 0;
        sl_build  = sl_run = false;
        sl_gen++;
    }

    // before a graph runs
    void sl_set_run(bool reads) {
        sl_run = reads;
        if (!reads || !sl_pad_dirty || sl_group < 0) {
            return;
        }
        // CUDA's kernels read rows rounded up to 256 columns, so from an expert's last row into the next slot: what a big
        // step left there times the input's zeros could be NaN. The regular banks start as zeros too. The slots are empty now
        group & g = groups[sl_group];
        bool synced = false;
        for (ggml_tensor * bank : g.banks) {
            if (ggml_backend_buffer_get_alloc_size(bank->buffer, bank) == ggml_nbytes(bank)) {
                continue; // this backend (Vulkan) or this width reads no further than the row
            }
            if (!synced) {
                ggml_backend_synchronize(devices[g.id].backend); // a big step may still write there
                synced = true;
            }
            ggml_backend_tensor_memset(bank, 0, 0, ggml_nbytes(bank));
        }
        sl_pad_dirty = false;
    }

    void sl_lose() {
        if (sl_group < 0) {
            return;
        }
        sl_pad_dirty = true;
        la_drain(); // Lamplight 0539: nothing may still be on its way into the slots on the second stream
        group & g = groups[sl_group];
        if (g.lru.n_filled == 0 && (ig.empty() || !ig[sl_group].dev_newer)) {
            return; // nothing in them
        }
        // copies into the slots still on their way, and graphs that read them, must be done before that memory is written
        // (inputs are set at once, see 0370)
        ggml_backend_synchronize(devices[g.id].backend);
        if (ig_on) {
            ig_host();
        }
        size_t n = 0;
        for (int32_t s = 0; s < g.n_slots; ++s) {
            const int32_t key = g.lru.key_of[s];
            if (key < 0) {
                continue;
            }
            g.lru.slot_map[g.lru.key_layer(key)][g.lru.key_expert(key)] = g.lru.empty;
            g.lru.key_of[s] = -1;
            g.lru.n_filled--;
            g.lru.move_head(s, 0);
            n++;
        }
        sl_losses += n > 0;
        sl_lost   += n;
    }

    // Lamplight 0050 (LLAMA_MOE_DRIVE=1): the drive tier. A brain bigger than RAM is read through the memory map, so a
    // miss whose pages are not in RAM is read a page fault at a time while the card waits. With the drive tier, such a
    // miss is read with unbuffered reads from the brain's file (LLAMA_MOE_DRIVE_THREADS reads at once, default 4) into a
    // pinned staging ring (LLAMA_MOE_DRIVE_MIB, default 512) and uploaded from there. Misses whose pages are in RAM go up
    // from the map as before. The reads skip the system's file cache, so they don't push warm experts out of RAM.
    // LLAMA_MOE_DRIVE_ALL=1 (tests) reads every miss from the drive.
    struct dr_src { int32_t file; size_t offs; };
    struct dr_job {
        const ggml_tensor * w;
        ggml_tensor * bank;
        size_t src;   // bytes into w
        size_t dst;   // bytes into bank
        size_t size;
        uint8_t * stage;
    };
    bool dr_on = false, dr_all = false;
    std::vector<std::string> dr_paths;
    std::unordered_map<const ggml_tensor *, dr_src> dr_of;
    std::vector<dr_job> dr_jobs;
    ggml_backend_buffer_ptr dr_stage_buf;   // pinned, when the card has a host buffer type
    std::vector<uint8_t>    dr_stage_mem;   // else plain memory (the uploads are then waited for)
    uint8_t * dr_base = nullptr;
    size_t    dr_size = 0, dr_pos = 0;
    bool      dr_pinned = false;
    int       dr_n_threads = 4;
    std::vector<std::thread> dr_pool;
    std::mutex dr_mutex;
    std::condition_variable dr_cv, dr_cv_done;
    size_t dr_next = 0, dr_done = 0, dr_gen = 0;
    bool   dr_stop = false;
    std::string dr_err;
    size_t dr_n = 0, dr_bytes = 0, dr_ram = 0, dr_waits = 0;
    int64_t dr_us = 0;

    static size_t dr_page() {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }

    // Lamplight 0574 (LLAMA_MOE_DRIVE_TRIM=1): experts bigger than RAM leave no second copy in RAM through the memory map.
    // An expert shares its first and last page with its neighbours, so one read through the map made the next one look
    // like it was in RAM, and that one was paged in whole too. Those pages stayed, and the RAM cache (0393) paid for
    // them: Lightsmith's DeepSeek V4.1 Flash run on release 58 (handoffs #145) went from 14573 to 1276 MiB in two
    // answers. With the key: (1) an expert is in RAM only when pages inside it are too; (2) one copied from the map into
    // the RAM cache gives its map pages back at once; (3) under the free line the other map pages (experts sent up
    // from the map, the word table's rows) go back before the RAM cache does.
    static bool dt_on() {
        static const bool on = [] { const char * v = getenv("LLAMA_MOE_DRIVE_TRIM"); return v != nullptr && atoi(v) > 0; }();
        return on;
    }
    ggml_tensor * dt_table = nullptr;  // the word table, when it is read through the map
    size_t  dt_copied = 0, dt_bytes = 0, dt_times = 0, dt_saved = 0;
    int64_t dt_table_us = 0;

    static bool dt_mapped(const ggml_tensor * w) {
        return w->data != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer) &&
               strstr(ggml_backend_buffer_name(w->buffer), "Mapped") != nullptr;
    }

    // Every upload from the map must be done (the caller synchronizes). Gives the map pages back and returns free RAM after it.
    double dt_release(double avail, double line) {
        if (!dt_on() || !dr_on) {
            return avail;
        }
        size_t bytes = 0;
        for (const rf_range & r : rf_ring) {
            rf_release(r.p, r.n);
            bytes += r.n;
        }
        rf_ring.clear();
        rf_ring_bytes = 0;
        dt_bytes += bytes;
        double now = bytes > 0 ? rf_avail_mib() : avail;
        const int64_t t = ggml_time_us();
        if (dt_table != nullptr && now < line && (dt_table_us == 0 || t - dt_table_us > 10000000)) {
            dt_table_us = t;
            llama_trim_pages(dt_table->data, ggml_nbytes(dt_table));
            now = rf_avail_mib();
        }
        if (now >= line) {
            dt_saved++;
        }
        dt_times++;
        return now;
    }

    // is the first and last page of [p, p + n) in RAM? 0574: and up to 14 pages between them
    static bool dr_resident(const void * p, size_t n) {
        static const size_t page = dr_page();
        const uintptr_t first = (uintptr_t) p & ~(uintptr_t) (page - 1);
        const uintptr_t last  = ((uintptr_t) p + n - 1) & ~(uintptr_t) (page - 1);
#ifdef _WIN32
        PSAPI_WORKING_SET_EX_INFORMATION info[2] = {};
        info[0].VirtualAddress = (PVOID) first;
        info[1].VirtualAddress = (PVOID) last;
        if (!QueryWorkingSetEx(GetCurrentProcess(), info, sizeof(info))) {
            return true; // can't tell: the map, as before
        }
        if (!info[0].VirtualAttributes.Valid || !info[1].VirtualAttributes.Valid) {
            return false;
        }
        const size_t n_in = dt_on() && last > first + page ? std::min<size_t>(14, (last - first)/page - 1) : 0;
        if (n_in > 0) {
            PSAPI_WORKING_SET_EX_INFORMATION in[14] = {};
            const size_t span = (last - first)/page - 1;
            for (size_t i = 0; i < n_in; ++i) {
                in[i].VirtualAddress = (PVOID) (first + (1 + (2*i + 1)*span/(2*n_in))*page);
            }
            if (!QueryWorkingSetEx(GetCurrentProcess(), in, (DWORD) (n_in*sizeof(in[0])))) {
                return true;
            }
            for (size_t i = 0; i < n_in; ++i) {
                if (!in[i].VirtualAttributes.Valid) {
                    return false;
                }
            }
        }
        return true;
#elif defined(__linux__) || defined(__APPLE__)
#if defined(__APPLE__)
        char v[2] = {};
#else
        unsigned char v[2] = {};
#endif
        if (mincore((void *) first, page, &v[0]) != 0 || mincore((void *) last, page, &v[1]) != 0) {
            return true;
        }
        if (!(v[0] & 1) || !(v[1] & 1)) {
            return false;
        }
        if (dt_on() && last > first + page) {
            const size_t span = (last - first)/page - 1;
            const size_t n_in = std::min<size_t>(14, span);
            for (size_t i = 0; i < n_in; ++i) {
                if (mincore((void *) (first + (1 + (2*i + 1)*span/(2*n_in))*page), page, &v[0]) != 0) {
                    return true;
                }
                if (!(v[0] & 1)) {
                    return false;
                }
            }
        }
        return true;
#else
        GGML_UNUSED(p); GGML_UNUSED(n);
        return true;
#endif
    }

    // Lamplight 0054: the RAM floor. A brain bigger than RAM is read through the memory map, and the pages of the
    // experts read through it stay in RAM until the system takes them back. On the test PC (Windows, 32 GB, a 111 GB brain) free
    // RAM sat near 281 MB and the computer locked up after dips to 76 MB. With the drive tier (0050) or drive stand-ins
    // (0053) on, the cache checks free RAM (at most every 100 ms, while writing and reading) and when it is under
    // LLAMA_MOE_RAM_FLOOR_MIB (default 512; 0 turns the floor off) it gives back the pages of the experts it copied up
    // from the map (oldest first: Windows VirtualUnlock takes them out of the working set, elsewhere MADV_DONTNEED), on
    // Windows trims the whole working set if that wasn't enough, and stops the background reads of 0053 until RAM is
    // back over the floor. Misses that are not in RAM then go through the drive tier's own reads, which skip the file
    // cache. LLAMA_MOE_RAM_FLOOR_TEST_AVAIL_MIB (tests) pretends free RAM is that much.
    bool   rf_on = false;
    std::atomic<bool> rf_low{false};
    size_t rf_floor = 512ull*1048576;
    double rf_test_mib = -1.0;
    int64_t rf_last_us = 0, rf_last_log_us = 0;
    uint64_t rf_gen = 0;
    struct rf_range { const uint8_t * p; size_t n; uint64_t gen; };
    std::deque<rf_range> rf_ring;
    size_t rf_ring_bytes = 0;
    size_t rf_engaged = 0, rf_trimmed = 0, rf_ws_trims = 0, rf_min_mib = SIZE_MAX;

    static double rf_avail_mib() {
#ifdef _WIN32
        MEMORYSTATUSEX ms = {};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            return ms.ullAvailPhys/1048576.0;
        }
        return -1.0;
#elif defined(__linux__)
        FILE * f = fopen("/proc/meminfo", "r");
        if (f == nullptr) {
            return -1.0;
        }
        char line[256];
        double kb = -1.0;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "MemAvailable:", 13) == 0) {
                kb = atof(line + 13);
                break;
            }
        }
        fclose(f);
        return kb >= 0 ? kb/1024.0 : -1.0;
#elif defined(__APPLE__)
        vm_statistics64_data_t vs;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &cnt) != KERN_SUCCESS) {
            return -1.0;
        }
        return ((double) vs.free_count + vs.inactive_count + vs.purgeable_count)*(double) vm_page_size/1048576.0;
#else
        return -1.0;
#endif
    }

    static void rf_release(const uint8_t * p, size_t n) {
        static const size_t page = dr_page();
        const uintptr_t a = ((uintptr_t) p + page - 1) & ~(uintptr_t) (page - 1); // whole pages inside the range only
        const uintptr_t b = ((uintptr_t) p + n) & ~(uintptr_t) (page - 1);
        if (b <= a) {
            return;
        }
#ifdef _WIN32
        VirtualUnlock((LPVOID) a, (SIZE_T) (b - a)); // on pages that aren't locked: out of the working set
#elif defined(__linux__) || defined(__APPLE__)
        madvise((void *) a, (size_t) (b - a), MADV_DONTNEED);
#endif
    }

    void rf_init(bool no_alloc) {
        // Lamplight 0062: also on its own, when LLAMA_MOE_RAM_FLOOR_MIB is set above 0 (a brain bigger than RAM read
        // through the map without the drive tier)
        const char * asked = getenv("LLAMA_MOE_RAM_FLOOR_MIB");
        const bool on_its_own = asked != nullptr && atof(asked) > 0;
        if (no_alloc || !(dr_on || sp_mode == SP_DRIVE || on_its_own)) {
            return;
        }
        if (const char * f = getenv("LLAMA_MOE_RAM_FLOOR_MIB"); f != nullptr && *f != '\0') {
            if (atof(f) <= 0) {
                LLAMA_LOG_WARN("llama_moe_cache: !!! RAM floor OFF (LLAMA_MOE_RAM_FLOOR_MIB=%s): free RAM is not watched; a brain bigger than RAM can starve the system\n", f);
                return;
            }
            rf_floor = (size_t) (atof(f)*1048576.0);
        }
        if (const char * t = getenv("LLAMA_MOE_RAM_FLOOR_TEST_AVAIL_MIB"); t != nullptr && *t != '\0') {
            rf_test_mib = atof(t);
        }
        if (rf_test_mib < 0 && rf_avail_mib() < 0) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! RAM floor NOT USED: free RAM can't be read on this system\n");
            return;
        }
        rf_on = true;
        LLAMA_LOG_INFO("llama_moe_cache: RAM floor on: when free RAM drops under %.0f MiB, the pages of experts copied up from the map are given back and background reads wait%s\n",
            rf_floor/1048576.0, rf_test_mib >= 0 ? " (test: free RAM pretended)" : "");
    }

    void rf_note(const ggml_tensor * w, const uint8_t * p, size_t n) {
        if (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer) || strstr(ggml_backend_buffer_name(w->buffer), "Mapped") == nullptr) {
            return; // read in whole: nothing the system could take back
        }
        rf_ring.push_back({ p, n, rf_gen });
        rf_ring_bytes += n;
        while (rf_ring.size() > 65536) {
            if (dt_on()) { // Lamplight 0574: tens of thousands of uploads ago; forgotten here, its pages would stay for good
                rf_release(rf_ring.front().p, rf_ring.front().n);
            }
            rf_ring_bytes -= rf_ring.front().n;
            rf_ring.pop_front();
        }
    }

    void rf_tick() {
        const uint64_t done = rf_gen++; // ranges noted up to this call's start have gone up: the card was waited for
        const int64_t now = ggml_time_us();
        if (now - rf_last_us < 100000) {
            return;
        }
        rf_last_us = now;
        const double avail = rf_test_mib >= 0 ? rf_test_mib : rf_avail_mib();
        if (avail < 0) {
            return;
        }
        rf_min_mib = std::min(rf_min_mib, (size_t) avail);
        if (avail*1048576.0 >= (double) rf_floor) {
            if (rf_low.exchange(false)) {
                LLAMA_LOG_INFO("llama_moe_cache: RAM floor: %.0f MiB free again, over %.0f MiB; background reads go on\n", avail, rf_floor/1048576.0);
            }
            return;
        }
        const bool was_low = rf_low.exchange(true);
        rf_engaged++;
        // give back what is needed to reach the floor, and a quarter of it more, oldest first
        const size_t want = (size_t) (rf_floor - avail*1048576.0)*5/4;
        size_t freed = 0;
        while (!rf_ring.empty() && rf_ring.front().gen < done && freed < want) {
            const rf_range r = rf_ring.front();
            rf_ring.pop_front();
            rf_ring_bytes -= r.n;
            rf_release(r.p, r.n);
            freed += r.n;
        }
        rf_trimmed += freed;
        bool ws = false;
#ifdef _WIN32
        if (freed < want) {
            ws = SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1, 0) != 0; // the rest of the map's pages too
            rf_ws_trims += ws;
        }
#endif
        if (!was_low || now - rf_last_log_us > 10000000) {
            rf_last_log_us = now;
            LLAMA_LOG_WARN("llama_moe_cache: RAM floor engaged: %.0f MiB free, under %.0f MiB: %.1f MiB of expert pages given back%s, background reads wait (%zu times so far)\n",
                avail, rf_floor/1048576.0, freed/1048576.0, ws ? ", working set trimmed" : "", rf_engaged);
        }
    }

    void dr_init(const llama_model & model, bool no_alloc) {
        const char * on = getenv("LLAMA_MOE_DRIVE");
        if (no_alloc || on == nullptr || atoi(on) <= 0) {
            return;
        }
        auto refuse = [](const char * why) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_DRIVE NOT USED: %s\n", why);
        };
        if (model.expert_file_of.empty()) {
            refuse("the brain is not read through the memory map (--load-mode none), or has no expert tensors");
            return;
        }
        std::unordered_map<std::string, int32_t> file_id;
        size_t biggest = 0;
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                const auto it = model.expert_file_of.find(ggml_get_name(w));
                if (it == model.expert_file_of.end() || w->data == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer) ||
                        strstr(ggml_backend_buffer_name(w->buffer), "Mapped") == nullptr) {
                    continue; // read through the map as before
                }
                auto [fit, added] = file_id.emplace(it->second.first, (int32_t) dr_paths.size());
                if (added) {
                    dr_paths.push_back(it->second.first);
                }
                dr_of[w] = { fit->second, it->second.second };
                biggest = std::max(biggest, (size_t) w->nb[2]);
            }
        }
        if (dr_of.empty()) {
            refuse("no cached expert tensor was found in the brain's files");
            return;
        }
        if (const char * t = getenv("LLAMA_MOE_DRIVE_THREADS"); t != nullptr && atoi(t) > 0) {
            dr_n_threads = std::min(32, atoi(t));
        }
        double mib = 512.0;
        if (const char * m = getenv("LLAMA_MOE_DRIVE_MIB"); m != nullptr && atof(m) > 0) {
            mib = atof(m);
        }
        dr_all = getenv("LLAMA_MOE_DRIVE_ALL") != nullptr && atoi(getenv("LLAMA_MOE_DRIVE_ALL")) > 0;
        dr_size = std::max((size_t) (mib*1048576.0), 4*biggest);
        // pinned memory of the first card that has a host buffer type
        for (const device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
            ggml_backend_buffer_type_t host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (host != nullptr) {
                dr_stage_buf.reset(ggml_backend_buft_alloc_buffer(host, dr_size));
                if (dr_stage_buf && ggml_backend_buffer_get_type(dr_stage_buf.get()) != host) {
                    dr_stage_buf.reset(); // Lamplight 0500: the driver refused and gave plain RAM under the pinned name
                }
                if (dr_stage_buf) {
                    dr_base = (uint8_t *) ggml_backend_buffer_get_base(dr_stage_buf.get());
                    dr_pinned = true;
                }
            }
            break;
        }
        if (dr_base == nullptr) {
            dr_stage_mem.resize(dr_size);
            dr_base = dr_stage_mem.data();
        }
        for (int i = 0; i < dr_n_threads; ++i) {
            dr_pool.emplace_back([this, i] { dr_worker(i); });
        }
        dr_on = true;
        if (dt_on()) {
            ggml_tensor * t = model.per_layer_tok_embd;
            dt_table = t != nullptr && dt_mapped(t) ? t : nullptr;
            LLAMA_LOG_INFO("llama_moe_cache: experts read through the memory map leave no second copy in RAM (LLAMA_MOE_DRIVE_TRIM)%s\n",
                dt_table != nullptr ? "; the word table's pages go back too when RAM runs short" : "");
        }
        LLAMA_LOG_INFO("llama_moe_cache: drive tier on: misses not in RAM are read unbuffered from %zu file(s), %d at once, through a %s staging ring of %.0f MiB%s\n",
            dr_paths.size(), dr_n_threads, dr_pinned ? "pinned" : "plain", dr_size/1048576.0, dr_all ? " (every miss: LLAMA_MOE_DRIVE_ALL)" : "");
    }

    bool dr_want(const ggml_tensor * w, const void * src, size_t n) {
        if (dr_of.find(w) == dr_of.end() || n > dr_size) {
            return false;
        }
        if (!dr_all && dr_resident(src, n)) {
            dr_ram++;
            return false;
        }
        return true;
    }

    void dr_worker(int id) {
        GGML_UNUSED(id);
        std::vector<std::unique_ptr<llama_file>> files(dr_paths.size());
        size_t gen_seen = 0;
        for (;;) {
            size_t j;
            {
                std::unique_lock<std::mutex> lock(dr_mutex);
                dr_cv.wait(lock, [&] { return dr_stop || (dr_gen != gen_seen && dr_next < dr_work.size()); });
                if (dr_stop) {
                    return;
                }
                j = dr_next++;
                if (dr_next >= dr_work.size()) {
                    gen_seen = dr_gen;
                }
            }
            const dr_job & job = dr_work[j]; // dr_work changes only after every job of the batch is done
            const dr_src & src = dr_of.at(job.w);
            std::string err;
            try {
                if (!files[src.file]) {
                    files[src.file] = std::make_unique<llama_file>(dr_paths[src.file].c_str(), "rb", /*use_direct_io =*/ true);
                }
                files[src.file]->seek(src.offs + job.src, SEEK_SET);
                files[src.file]->read_raw(job.stage, job.size);
            } catch (const std::exception & e) {
                err = e.what();
            }
            {
                std::lock_guard<std::mutex> lock(dr_mutex);
                if (!err.empty() && dr_err.empty()) {
                    dr_err = err;
                }
                dr_done++;
            }
            dr_cv_done.notify_all();
        }
    }

    // read the queued jobs from the drive into the ring, all at once, then upload them in order
    void dr_upload(ggml_backend_t backend) {
        const int64_t t0 = ggml_time_us();
        size_t total = 0;
        for (const dr_job & j : dr_jobs) {
            total += j.size;
        }
        // Lamplight 0060: jobs whose place is already a RAM cache entry are read first, all at once, and go up from there
        {
            std::vector<dr_job> preset, ring;
            for (const dr_job & j : dr_jobs) {
                (j.stage != nullptr ? preset : ring).push_back(j);
            }
            if (!preset.empty()) {
                dr_read(preset);
                for (const dr_job & j : preset) {
                    ggml_backend_tensor_set_async(backend, j.bank, j.stage, j.dst, j.size);
                }
                if (!rc_pinned) {
                    ggml_backend_synchronize(backend);
                }
                dr_jobs.swap(ring);
            }
        }
        // the ring's next stretch must not hold uploads still going up: wrap, after waiting for the card
        auto place = [&](size_t n) {
            if (dr_pos + n > dr_size) {
                ggml_backend_synchronize(backend);
                dr_pos = 0;
                dr_waits++;
            }
            uint8_t * p = dr_base + dr_pos;
            dr_pos += GGML_PAD(n, 4096);
            return p;
        };
        size_t first = 0;
        while (first < dr_jobs.size()) {
            // as many jobs as fit in the ring from here; a wrap waits for the uploads before it
            size_t last = first, room = dr_size - dr_pos;
            if (GGML_PAD(dr_jobs[first].size, 4096) > room) {
                ggml_backend_synchronize(backend);
                dr_pos = 0;
                dr_waits++;
                room = dr_size;
            }
            size_t used = 0;
            while (last < dr_jobs.size() && used + GGML_PAD(dr_jobs[last].size, 4096) <= room) {
                used += GGML_PAD(dr_jobs[last].size, 4096);
                last++;
            }
            for (size_t i = first; i < last; ++i) {
                dr_jobs[i].stage = place(dr_jobs[i].size);
            }
            dr_read(std::vector<dr_job>(dr_jobs.begin() + first, dr_jobs.begin() + last));
            for (size_t i = first; i < last; ++i) {
                const dr_job & j = dr_jobs[i];
                ggml_backend_tensor_set_async(backend, j.bank, j.stage, j.dst, j.size);
            }
            if (!dr_pinned) {
                ggml_backend_synchronize(backend); // plain memory: the copy may still read it
            }
            first = last;
        }
        dr_n     += dr_jobs.size();
        dr_bytes += total;
        dr_us    += ggml_time_us() - t0;
    }
    std::vector<dr_job> dr_work; // the batch the workers read, set under dr_mutex

    // Lamplight 0382: the scheduler's layer copies (long reads the cache doesn't serve: the warm-up, borrowed reading's
    // big steps) read their experts from the drive too. Through the map, every expert of every layer a big step uses is
    // paged in and stays in the working set: npc run 1j (Mistral 5 Nano 95B, 32 GB RAM) grew it 250 MB/s in the first
    // long read until the RAM guard stopped the server. LLAMA_MOE_DRIVE_LAYER_COPY=0 gives the map, the old way.
    int dr_lc = -1;
    size_t dr_lc_n = 0, dr_lc_bytes = 0, dr_lc_map = 0;
    std::vector<dr_job> dr_lc_jobs;
    bool dr_copy(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
        if (dr_lc < 0) {
            const char * v = getenv("LLAMA_MOE_DRIVE_LAYER_COPY");
            dr_lc = (v == nullptr || atoi(v) != 0) ? 1 : 0;
        }
        const size_t es = w->nb[2];
        if (!dr_on || dr_lc == 0 || es == 0 || es > dr_size || offset % es != 0 || size % es != 0 || dr_of.find(w) == dr_of.end()) {
            return false;
        }
        for (size_t at = offset; at < offset + size;) {
            const bool drive = dr_want(w, (const uint8_t *) w->data + at, es);
            size_t n = es;
            while (at + n < offset + size && n + es <= dr_size &&
                   dr_want(w, (const uint8_t *) w->data + at + n, es) == drive) {
                n += es;
            }
            if (drive) {
                dr_lc_jobs.push_back({ w, dst, at, at, n, nullptr });
                dr_lc_bytes += n;
            } else {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) w->data + at, at, n); // in RAM already
                if (rf_on) {
                    rf_note(w, (const uint8_t *) w->data + at, n);
                }
                dr_lc_map += n;
            }
            at += n;
        }
        return true;
    }
    // reads the queued layer-copy runs from the drive, all at once, and sends them up
    void dr_copy_flush(ggml_backend_t backend) {
        rp_tick(); // Lamplight 0393: a long step's layer copies run for minutes without a copy call
        if (dr_lc_jobs.empty()) {
            return;
        }
        dr_lc_n += dr_lc_jobs.size();
        dr_jobs.swap(dr_lc_jobs);
        dr_upload(backend);
        dr_jobs.clear();
        dr_lc_jobs.clear();
    }

    // the workers read a batch of jobs into their places; returns when every read is done
    void dr_read(const std::vector<dr_job> & batch) {
        if (batch.empty()) {
            return;
        }
        struct waited { std::atomic<int> & n; waited(std::atomic<int> & n) : n(n) { n++; } ~waited() { n--; } } w(dr_waited); // Lamplight 0608
        {
            std::lock_guard<std::mutex> lock(dr_mutex);
            dr_work.assign(batch.begin(), batch.end());
            dr_done = 0;
            dr_next = 0;
            dr_gen++;
        }
        dr_cv.notify_all();
        {
            std::unique_lock<std::mutex> lock(dr_mutex);
            dr_cv_done.wait(lock, [&] { return dr_done >= dr_work.size(); });
        }
        if (!dr_err.empty()) {
            GGML_ABORT("MoE cache drive tier: a read failed: %s", dr_err.c_str());
        }
    }

    // Lamplight 0060 (LLAMA_MOE_RAM_CACHE_MIB=N, with the drive tier on): the RAM cache, Bob's own block of RAM for
    // experts. Without it, a brain bigger than RAM leans on the system's file cache: the drive tier's reads skip it and are
    // forgotten once uploaded, and the map's pages come and go as the system likes. With it, a fixed block (pinned where
    // the card allows, in pieces of LLAMA_MOE_RAM_CACHE_CHUNK_MIB, default 256, so a partial refusal still leaves some)
    // holds whole experts, one entry per expert matrix, least recently used out. A miss the RAM cache holds goes up from
    // it; a miss it doesn't is read from the drive straight into an entry (or copied in from the map when its pages are in
    // RAM) and goes up from there, so the next time it's a RAM hit. At start a thread fills it from the ranking
    // (LLAMA_MOE_CACHE_RANKING or the saved hot set), busiest first, skipping what the card already holds.
    // Entries are grouped by size (gate, up and down can be different types); each size gets its share of the block by
    // how much of the brain's experts it makes up. An entry uploaded by this copy call is never replaced in the same call
    // (the card may still be reading it); the next call starts after the card is done. The same bytes go up, so no word
    // changes.
    struct rc_class {
        size_t size = 0, stride = 0;
        std::vector<uint8_t *> at;
        std::vector<int64_t>   key_of;  // -1 empty
        std::vector<uint64_t>  gen_of;  // the copy call that last uploaded it; UINT64_MAX while the start fill reads it
        std::list<int32_t>     lru;     // front = most recent
        std::vector<std::list<int32_t>::iterator> pos;
        std::unordered_map<int64_t, int32_t> slot_of;
        std::unordered_set<int64_t> stay; // Lamplight 0527: the keys that go last (experts that matter and live in RAM)
        // Lamplight 0107 (lfru): uses since the entry came in, and the protected ones (after a second use)
        std::vector<uint32_t> uses;
        std::vector<uint8_t>  prot;
        size_t n_prot = 0;
    };
    bool rc_on = false, rc_pinned = false;
    std::vector<rc_class> rc_classes;
    // Lamplight 0386: the block's pieces, so it can give pieces back and take them again while running
    struct rc_chunk {
        int32_t cls = 0, first = 0, n = 0;
        size_t  bytes = 0;
        ggml_backend_buffer_ptr buf;           // pinned
        std::unique_ptr<uint8_t[]> mem;        // or plain
        bool    live = true;
    };
    std::vector<rc_chunk> rc_chunks;
    std::vector<size_t> rc_class_target;       // each size's share of the block as made
    ggml_backend_buffer_type_t rc_host = nullptr;
    bool   rc_pin_ok = false;
    size_t rc_chunk_bytes = 256*1048576ull, rc_max_bytes = 0, rc_gave = 0, rc_took = 0;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> rc_tensor; // -> (class, tensor id)
    std::vector<const ggml_tensor *> rc_tensors;
    mutable std::mutex rc_mutex;
    std::atomic<uint64_t> rc_gen{0}; // written by the main thread only
    std::thread rc_filler;
    std::atomic<bool> rc_stop{false};
    size_t rc_hits = 0, rc_from_map = 0, rc_from_drive = 0, rc_full = 0, rc_prefilled = 0, rc_hit_bytes = 0;
    size_t rc_bytes = 0;
    // Lamplight 0393: the RAM cache gives RAM back on its own, mid-step, when free RAM falls under a line
    // (LLAMA_MOE_RAM_CACHE_FREE_MIB; GUPPI sets it to its free line). 0386 does it from GUPPI's tick, which only runs
    // between decode steps; one long prompt step can take 100 s on a 16 GB card with the experts on the drive.
    int64_t rp_line_mib = 0;
    double  rp_test_mib = -1.0;
    int64_t rp_last_us = 0;
    size_t  rp_times = 0, rp_freed = 0;
    mutable size_t rp_logged = 0; // 0394: rp_times at the last report line
    void (*rp_drain)(void *) = nullptr; // the context's second stream (0067), which may still copy from the block
    void *  rp_drain_ud = nullptr;

    void rc_init(bool no_alloc) {
        const char * m = getenv("LLAMA_MOE_RAM_CACHE_MIB");
        if (no_alloc || m == nullptr || atof(m) <= 0) {
            return;
        }
        if (!dr_on) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_RAM_CACHE_MIB NOT USED: it needs the drive tier (LLAMA_MOE_DRIVE=1)\n");
            return;
        }
        size_t want = (size_t) (atof(m)*1048576.0);
        // Lamplight 0376: the size was planned before the load (GUPPI, 0350/0363); what the load and the card left free
        // decides now. The block is pinned and resident at once, so it keeps LLAMA_MOE_RAM_CACHE_KEEP_MIB (default 4096; 0384 tried 8192, 0390 went back:
        // GUPPI's 3072 kept free and room for the working memory) free. npc run 1g (Mistral 5 Nano, 21.5 GB free before
        // the load, a 16.4 GB block): free RAM fell under 700 MB in the first answer.
        // Lamplight 0384: default 8192. After the load the process still grows by 4-5 GB of file pages and working
        // memory over the first answers (npc run 1k, Mistral 5 Nano: 6.2 GB free after the block, 2.0 GB left in the
        // plain row, under the 700 MB guard with route-ahead or with MTP's sidecar).
        // Lamplight 0390: back to 4096. The 8 GB kept cost a quarter of the block (16.5 -> 12.2 GB on npc) and the plain
        // row wrote 5.3 tok/s instead of 9.9 (run 1l); GUPPI now gives RAM back live when free RAM runs short (0386), and
        // route-ahead's RAM use was the map (0389).
        {
            const char * kv = getenv("LLAMA_MOE_RAM_CACHE_KEEP_MIB");
            const double keep  = kv != nullptr ? atof(kv) : 4096.0;
            const char * tv = getenv("LLAMA_MOE_RAM_CACHE_TEST_AVAIL_MIB"); // test only: the free RAM to plan with
            const double avail = tv != nullptr ? atof(tv) : rf_avail_mib();
            if (keep >= 0.0 && avail >= 0.0 && (double) want/1048576.0 > avail - keep) {
                const size_t fit = avail > keep ? (size_t) ((avail - keep)*1048576.0) : 0;
                LLAMA_LOG_WARN("llama_moe_cache: RAM cache %.0f -> %.0f MiB: %.0f MiB of RAM is free after the load, %.0f MiB stays free (LLAMA_MOE_RAM_CACHE_KEEP_MIB)\n",
                    want/1048576.0, fit/1048576.0, avail, keep);
                want = fit;
                if (want == 0) {
                    LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_RAM_CACHE_MIB NOT USED: no RAM to spare after the load\n");
                    return;
                }
            }
        }
        size_t chunk = 256*1048576ull;
        if (const char * c = getenv("LLAMA_MOE_RAM_CACHE_CHUNK_MIB"); c != nullptr && atof(c) > 0) {
            chunk = (size_t) (atof(c)*1048576.0);
        }
        rc_chunk_bytes = chunk;
        // the classes: one per expert size, with the brain's bytes of that size
        std::map<size_t, size_t> class_bytes;
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                if (dr_of.count(w)) {
                    class_bytes[(size_t) w->nb[2]] += (size_t) w->nb[2]*w->ne[2];
                }
            }
        }
        size_t all = 0;
        for (auto & [sz, b] : class_bytes) {
            all += b;
        }
        if (all == 0) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_RAM_CACHE_MIB NOT USED: no expert is read through the drive tier\n");
            return;
        }
        ggml_backend_buffer_type_t host = nullptr;
        for (const device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
            host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            break;
        }
        rc_host   = host;
        rc_pin_ok = host != nullptr && !(getenv("LLAMA_MOE_RAM_CACHE_PLAIN") && atoi(getenv("LLAMA_MOE_RAM_CACHE_PLAIN")) > 0);
        size_t n_pinned = 0, n_plain = 0;
        std::map<size_t, int32_t> class_id;
        // Lamplight 0502: room for every class first. Each class keeps iterators into its own list (pos), and MSVC's
        // std::list move isn't noexcept, so a growing vector copied the classes made before and left their iterators
        // pointing into freed lists (npc iq2-3: a read of address 8 in rc_take at the first warm-up upload)
        rc_classes.reserve(rc_classes.size() + class_bytes.size());
        for (auto & [sz, b] : class_bytes) {
            rc_class c;
            c.size   = sz;
            c.stride = GGML_PAD(sz, 4096);
            const int32_t ci = (int32_t) rc_classes.size();
            class_id[sz] = ci;
            rc_classes.push_back(std::move(c));
            const size_t stride = rc_classes[ci].stride;
            const size_t share = std::min(b + stride, (size_t) ((double) want*b/all));
            rc_class_target.push_back((share/stride)*stride);
            const size_t per_chunk = std::max<size_t>(1, chunk/stride);
            size_t n_slots = share/stride;
            while (n_slots > 0) {
                const size_t k = std::min(n_slots, per_chunk);
                bool pinned = false;
                if (!rc_add_chunk(ci, k, &pinned)) {
                    break;
                }
                (pinned ? n_pinned : n_plain) += k*stride;
                n_slots -= k;
            }
        }
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                if (dr_of.count(w)) {
                    rc_tensor[w] = { class_id.at((size_t) w->nb[2]), (int32_t) rc_tensors.size() };
                    rc_tensors.push_back(w);
                }
            }
        }
        rc_bytes     = n_pinned + n_plain;
        rc_max_bytes = rc_bytes;
        rc_pinned    = n_plain == 0;
        if (rc_bytes == 0) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_RAM_CACHE_MIB NOT USED: no memory could be had for it\n");
            return;
        }
        rc_on = true;
        llama_load_mem_report("RAM cache made"); // 0376
        size_t n_entries = 0;
        for (const rc_class & c : rc_classes) {
            n_entries += c.at.size();
        }
        LLAMA_LOG_INFO("llama_moe_cache: RAM cache on: %.0f MiB (%.0f MiB pinned, %.0f MiB plain), %zu expert entries in %zu size(s), %.1f%% of the brain's experts\n",
            rc_bytes/1048576.0, n_pinned/1048576.0, n_plain/1048576.0, n_entries, rc_classes.size(), 100.0*rc_bytes/all);
        const char * rank = getenv("LLAMA_MOE_CACHE_RANKING");
        if (rank != nullptr && *rank != '\0' && !(getenv("LLAMA_MOE_RAM_CACHE_PREFILL") && atoi(getenv("LLAMA_MOE_RAM_CACHE_PREFILL")) == 0)) {
            std::string path = rank;
            rc_filler = std::thread([this, path] { rc_prefill(path); });
        }
    }

    // one more piece of k entries for size class ci (pinned while the system allows, else plain); false: no memory
    bool rc_add_chunk(int32_t ci, size_t k, bool * pinned) {
        rc_class & c = rc_classes[ci];
        rc_chunk ch;
        ch.cls   = ci;
        ch.first = (int32_t) c.at.size();
        ch.n     = (int32_t) k;
        ch.bytes = k*c.stride;
        uint8_t * base = nullptr;
        *pinned = false;
        if (rc_pin_ok) {
            ch.buf.reset(ggml_backend_buft_alloc_buffer(rc_host, ch.bytes));
            if (ch.buf && ggml_backend_buffer_get_type(ch.buf.get()) != rc_host) {
                ch.buf.reset(); // Lamplight 0500: refused (Windows pins at most half of the RAM); plain RAM, counted as such
            }
            if (ch.buf) {
                base = (uint8_t *) ggml_backend_buffer_get_base(ch.buf.get());
                *pinned = true;
            } else {
                rc_pin_ok = false; // the system said no: the rest in plain memory
            }
        }
        if (base == nullptr) {
            ch.mem.reset(new (std::nothrow) uint8_t[ch.bytes]);
            if (!ch.mem) {
                return false;
            }
            base = ch.mem.get();
        }
        const bool counted = !c.uses.empty() && c.uses.size() == c.key_of.size(); // 0107's counts are sized already
        for (size_t i = 0; i < k; ++i) {
            const int32_t s = (int32_t) c.at.size();
            c.at.push_back(base + i*c.stride);
            c.key_of.push_back(-1);
            c.gen_of.push_back(0);
            c.pos.push_back(c.lru.insert(c.lru.end(), s));
            if (counted) {
                c.uses.push_back(0);
                c.prot.push_back(0);
            }
        }
        rc_chunks.push_back(std::move(ch));
        return true;
    }

    // Lamplight 0614: the drive tier and the RAM cache go from one cache to the next when the chat memory grows (0634): the
    // block stays where it is with what it holds, so nothing in it is read again and RAM is not given back and asked for.
    // Every card must be synchronized; the threads end here and start again in the next cache
    ram_ptr ram_take();
    void ram_put(const llama_model & model, ram_ptr t);

    void rp_init() {
        if (!rc_on) {
            return;
        }
        const char * m = getenv("LLAMA_MOE_RAM_CACHE_FREE_MIB");
        if (m == nullptr || atof(m) <= 0) {
            return;
        }
        rp_line_mib = (int64_t) atof(m);
        if (const char * t = getenv("LLAMA_MOE_RAM_CACHE_FREE_TEST_AVAIL_MIB"); t != nullptr && *t != '\0') {
            rp_test_mib = atof(t); // test only: free RAM pretended
        }
        if (rp_test_mib < 0 && rf_avail_mib() < 0) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_RAM_CACHE_FREE_MIB NOT USED: free RAM can't be read on this system\n");
            rp_line_mib = 0;
            return;
        }
        LLAMA_LOG_WARN("llama_moe_cache: RAM cache gives RAM back mid-step when free RAM falls under %lld MiB%s\n",
            (long long) rp_line_mib - 256, rp_test_mib >= 0 ? " (test: free RAM pretended)" : "");
    }

    // Lamplight 0393: at most every 250 ms, at a point where the main card has nothing queued from the cache (the
    // copy calls, the layer copies). Under the line (less 256 MiB, as GUPPI's tick) it waits for every card, the second
    // stream and the read-ahead, then gives back what reaches the line and 512 MiB more, the least used pieces first.
    void rp_tick() {
        if (rp_line_mib <= 0 || rc_bytes == 0) {
            return;
        }
        const int64_t now = ggml_time_us();
        if (now - rp_last_us < 250000) {
            return;
        }
        rp_last_us = now;
        double avail = rp_test_mib >= 0 ? rp_test_mib : rf_avail_mib();
        if (avail < 0 || avail >= (double) (rp_line_mib - 256)) {
            return;
        }
        for (const auto & d : devices) {
            if (d.backend) {
                ggml_backend_synchronize(d.backend);
            }
        }
        if (rp_drain != nullptr) {
            rp_drain(rp_drain_ud);
        }
        ia_wait();
        avail = dt_release(avail, (double) (rp_line_mib - 256)); // Lamplight 0574: the map's pages first
        if (rp_test_mib < 0 && avail >= (double) (rp_line_mib - 256)) {
            return;
        }
        const size_t was   = rc_bytes;
        const size_t freed = rc_shrink((size_t) ((double) rp_line_mib - avail + 512.0)*1048576ull);
        if (freed > 0) {
            rp_times++;
            rp_freed += freed;
            LLAMA_LOG_WARN("llama_moe_cache: RAM cache %.0f -> %.0f MiB: gave RAM back to the system mid-step (%.0f MiB free, under %lld MiB)\n",
                was/1048576.0, rc_bytes/1048576.0, avail, (long long) rp_line_mib - 256);
        }
    }

    // Lamplight 0386: give back pieces of the block, the least used first, until `bytes` are freed (or none is left);
    // returns the bytes freed. Every upload from it must be done (the caller synchronizes), and the start fill stops.
    size_t rc_shrink(size_t bytes) {
        rc_stop = true;
        if (rc_filler.joinable()) {
            rc_filler.join();
        }
        bg_wait(); // Lamplight 0608: nor does the background read
        struct go { impl * p; ~go() { p->bg_go(); } } go_on{ this };
        std::lock_guard<std::mutex> lock(rc_mutex);
        // each entry's place from the most recent (0) back, per class; a piece's mean place says how cold it is
        std::vector<std::vector<int32_t>> rank(rc_classes.size());
        for (size_t ci = 0; ci < rc_classes.size(); ++ci) {
            rc_class & c = rc_classes[ci];
            rank[ci].assign(c.at.size(), 0);
            int32_t r = 0;
            for (const int32_t s : c.lru) {
                rank[ci][s] = c.key_of[s] < 0 ? (int32_t) c.at.size() + r : r; // empty entries count as coldest
                r++;
            }
        }
        std::vector<std::pair<double, size_t>> order;
        for (size_t i = 0; i < rc_chunks.size(); ++i) {
            const rc_chunk & ch = rc_chunks[i];
            if (!ch.live) {
                continue;
            }
            double sum = 0;
            for (int32_t s = ch.first; s < ch.first + ch.n; ++s) {
                sum += rank[ch.cls][s];
            }
            order.emplace_back(sum/ch.n/std::max<size_t>(1, rc_classes[ch.cls].at.size()), i);
        }
        std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        size_t freed = 0;
        for (const auto & [score, i] : order) {
            if (freed >= bytes) {
                break;
            }
            rc_chunk & ch = rc_chunks[i];
            rc_class & c = rc_classes[ch.cls];
            for (int32_t s = ch.first; s < ch.first + ch.n; ++s) {
                if (c.key_of[s] >= 0) {
                    c.slot_of.erase(c.key_of[s]);
                }
                c.key_of[s] = -1;
                c.gen_of[s] = UINT64_MAX - 1; // gone: out of the LRU, never chosen again
                c.lru.erase(c.pos[s]);
                if (s < (int32_t) c.prot.size() && c.prot[s]) {
                    c.prot[s] = 0;
                    c.n_prot--;
                }
                c.at[s] = nullptr;
            }
            ch.buf.reset();
            ch.mem.reset();
            ch.live = false;
            freed    += ch.bytes;
            rc_bytes -= ch.bytes;
        }
        rc_gave += freed;
        return freed;
    }

    // Lamplight 0386: take pieces again, up to `bytes` more and never past the size it was made with; returns the bytes
    size_t rc_grow(size_t bytes) {
        std::lock_guard<std::mutex> lock(rc_mutex);
        size_t took = 0;
        while (took < bytes && rc_bytes < rc_max_bytes) {
            // the size class furthest under its share
            std::vector<size_t> live(rc_classes.size(), 0);
            for (const rc_chunk & ch : rc_chunks) {
                if (ch.live) {
                    live[ch.cls] += ch.bytes;
                }
            }
            int32_t ci = -1;
            size_t  gap = 0;
            for (size_t i = 0; i < rc_classes.size(); ++i) {
                const size_t g = rc_class_target[i] > live[i] ? rc_class_target[i] - live[i] : 0;
                if (g > gap) {
                    gap = g;
                    ci  = (int32_t) i;
                }
            }
            if (ci < 0) {
                break;
            }
            const size_t stride = rc_classes[ci].stride;
            const size_t k = std::min(std::max<size_t>(1, rc_chunk_bytes/stride), std::max<size_t>(1, gap/stride));
            bool pinned = false;
            if (gap < stride || !rc_add_chunk(ci, k, &pinned)) {
                break;
            }
            if (!pinned) {
                rc_pinned = false; // plain memory: uploads from it are waited for
            }
            took     += k*stride;
            rc_bytes += k*stride;
        }
        rc_took += took;
        return took;
    }

    static int64_t rc_key(int32_t tid, int32_t e) {
        return ((int64_t) tid << 32) | (uint32_t) e;
    }

    // Lamplight 0107 (lfru): entry s was used again
    void rc_lf_hit(rc_class & c, int32_t s) {
        if (!lf_mode) {
            return;
        }
        if (c.uses.size() != c.key_of.size()) {
            c.uses.assign(c.key_of.size(), 0);
            c.prot.assign(c.key_of.size(), 0);
            c.n_prot = 0;
        }
        c.uses[s]++;
        if (!c.prot[s] && c.uses[s] >= 2) {
            c.prot[s] = 1;
            c.n_prot++;
            rc_lf_promoted++;
        }
    }

    // the least recently used entry not uploaded by this call and not being filled, or -1; under rc_mutex
    int32_t rc_victim(rc_class & c) {
        if (!c.stay.empty()) {
            for (auto it = c.lru.rbegin(); it != c.lru.rend(); ++it) {
                const int32_t s = *it;
                if (c.gen_of[s] != rc_gen && c.gen_of[s] != UINT64_MAX && (c.key_of[s] < 0 || c.stay.count(c.key_of[s]) == 0)) {
                    return s;
                }
            }
        }
        if (lf_mode && c.uses.size() == c.key_of.size()) {
            // Lamplight 0107: of the oldest lf_window entries on probation, the least used; protected entries passed
            // over go back to probation while more than lf_protect of the entries are protected
            const size_t cap = (size_t) (lf_protect*c.key_of.size());
            int32_t best = -1;
            int32_t n = 0;
            for (auto it = c.lru.rbegin(); it != c.lru.rend() && n < lf_window; ++it) {
                const int32_t s = *it;
                if (c.gen_of[s] == rc_gen || c.gen_of[s] == UINT64_MAX) {
                    continue;
                }
                if (c.key_of[s] < 0) {
                    return s;
                }
                if (c.prot[s]) {
                    if (c.n_prot > cap) {
                        c.prot[s] = 0;
                        c.uses[s] = 0;
                        c.n_prot--;
                        rc_lf_demoted++;
                    }
                    continue;
                }
                n++;
                if (best < 0 || c.uses[s] < c.uses[best]) {
                    best = s;
                }
            }
            if (best >= 0) {
                return best;
            }
        }
        for (auto it = c.lru.rbegin(); it != c.lru.rend(); ++it) {
            const int32_t s = *it;
            if (c.gen_of[s] != rc_gen && c.gen_of[s] != UINT64_MAX) {
                return s;
            }
        }
        return -1;
    }

    void rc_place(rc_class & c, int32_t s, int64_t key) {
        if (c.key_of[s] >= 0) {
            c.slot_of.erase(c.key_of[s]);
        }
        if (lf_mode && c.uses.size() == c.key_of.size()) { // Lamplight 0107: a new entry starts on probation
            if (c.prot[s]) {
                c.prot[s] = 0;
                c.n_prot--;
            }
            c.uses[s] = key >= 0 ? 1 : 0;
        } else if (lf_mode) {
            rc_lf_hit(c, s); // sizes the counts once
            c.uses[s] = key >= 0 ? 1 : 0;
        }
        c.key_of[s] = key;
        if (key >= 0) {
            c.slot_of[key] = s;
        }
        c.lru.splice(c.lru.begin(), c.lru, c.pos[s]);
    }

    // one miss through the RAM cache: true when it was uploaded (now, or by the drive tier's next dr_upload)
    bool rc_take(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * bank, int32_t e, size_t dst) {
        const auto it = rc_tensor.find(w);
        if (it == rc_tensor.end()) {
            return false;
        }
        rc_class & c = rc_classes[it->second.first];
        const int64_t key = rc_key(it->second.second, e);
        const size_t  off = (size_t) e*w->nb[2];
        const uint8_t * src = (const uint8_t *) w->data + off;
        llama_grow_wait_ptr(src, w->nb[2]); // Lamplight 0299
        int32_t s = -1;
        bool hit = false;
        {
            std::lock_guard<std::mutex> lock(rc_mutex);
            const auto f = c.slot_of.find(key);
            if (f != c.slot_of.end()) {
                s   = f->second;
                hit = true;
                c.lru.splice(c.lru.begin(), c.lru, c.pos[s]);
                rc_lf_hit(c, s); // Lamplight 0107
            } else {
                s = rc_victim(c);
                if (s < 0) {
                    rc_full++;
                    return false; // every entry is in use by this call: the drive tier's ring as before
                }
                rc_place(c, s, key);
            }
            c.gen_of[s] = rc_gen;
        }
        if (hit) {
            ggml_backend_tensor_set_async(backend, bank, c.at[s], dst, c.size);
            rc_hits++;
            rc_hit_bytes += c.size;
            return true;
        }
        if (!dr_all && dr_resident(src, c.size)) {
            memcpy(c.at[s], src, c.size);
            if (dt_on() && dt_mapped(w)) {
                rf_release(src, c.size); // Lamplight 0574: the RAM cache holds it now
                dt_copied++;
                dt_bytes += c.size;
            } else if (rf_on) {
                rf_note(w, src, c.size);
            }
            ggml_backend_tensor_set_async(backend, bank, c.at[s], dst, c.size);
            if (!rc_pinned) {
                ggml_backend_synchronize(backend);
            }
            rc_from_map++;
            return true;
        }
        dr_jobs.push_back({ w, bank, off, dst, c.size, c.at[s] });
        rc_from_drive++;
        return true;
    }

    // for other uploaders (0059's staging): the entry holding expert e of w, marked as used by this call, or nullptr
    const void * rc_lookup(const ggml_tensor * w, int32_t e) {
        if (!rc_on) {
            return nullptr;
        }
        const auto it = rc_tensor.find(w);
        if (it == rc_tensor.end()) {
            return nullptr;
        }
        rc_class & c = rc_classes[it->second.first];
        std::lock_guard<std::mutex> lock(rc_mutex);
        const auto f = c.slot_of.find(rc_key(it->second.second, e));
        if (f == c.slot_of.end()) {
            return nullptr;
        }
        c.lru.splice(c.lru.begin(), c.lru, c.pos[f->second]);
        rc_lf_hit(c, f->second); // Lamplight 0107
        c.gen_of[f->second] = rc_gen;
        rc_hits++;
        rc_hit_bytes += c.size;
        return c.at[f->second];
    }

    // the start fill: the ranking's busiest experts the card doesn't hold, read from the drive, until the block is full
    void rc_prefill(const std::string & path) {
        FILE * f = fopen(path.c_str(), "r");
        if (f == nullptr) {
            return;
        }
        char magic[32] = {0}, stamp[256] = {0};
        int version = 0;
        unsigned long long fp = 0;
        if (fscanf(f, "%31s %d %llx %255s", magic, &version, &fp, stamp) != 4 || strcmp(magic, "bob-moe-ranking") != 0 || version != 2 || (uint64_t) fp != fingerprint) {
            fclose(f);
            LLAMA_LOG_WARN("llama_moe_cache: !!! RAM cache start fill NOT USED: the ranking doesn't fit this brain (%s)\n", path.c_str());
            return;
        }
        std::vector<std::tuple<double, int32_t, int32_t>> cand;
        int il = 0, e = 0;
        double count = 0;
        while (fscanf(f, "%d %d %lf", &il, &e, &count) == 3) {
            if (il >= 0 && (size_t) il < layers.size() && layers[il].ig >= 0 && e >= 0 && e < (int) n_expert_all && count > 0) {
                cand.emplace_back(count, il, e);
            }
        }
        fclose(f);
        std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return std::get<0>(a) > std::get<0>(b); });
        rc_fill(cand);
    }

    // reads the experts of cand (score, layer, expert), in order, into empty entries, skipping what the card or the RAM
    // cache holds (the start fill; 0527: a new placement)
    void rc_fill(const std::vector<std::tuple<double, int32_t, int32_t>> & cand) {
        const int64_t t0 = ggml_time_us();
        const size_t n_before = rc_prefilled;
        std::vector<std::unique_ptr<llama_file>> files(dr_paths.size());
        size_t n_full = 0, bytes = 0;
        for (const auto & [cnt, cl, ce] : cand) {
            if (rc_stop.load() || n_full == rc_classes.size()*4) {
                break;
            }
            const layer & l = layers[cl];
            {
                // on the card already (the ranked fill put it there): skip
                const group & g = groups[l.ig];
                if (g.lru.slot_map[cl] != nullptr && g.lru.slot_map[cl][ce] != g.lru.empty) { // read without a lock: at worst one expert is read twice or skipped
                    continue;
                }
            }
            for (const ggml_tensor * w : l.experts) {
                const auto it = rc_tensor.find(w);
                if (it == rc_tensor.end()) {
                    continue;
                }
                rc_class & c = rc_classes[it->second.first];
                const int64_t key = rc_key(it->second.second, ce);
                int32_t s = -1;
                {
                    std::lock_guard<std::mutex> lock(rc_mutex);
                    if (c.slot_of.count(key)) {
                        continue;
                    }
                    // only empty entries: the start fill never pushes out what the chat brought in
                    for (auto r = c.lru.rbegin(); r != c.lru.rend(); ++r) {
                        if (c.key_of[*r] < 0 && c.gen_of[*r] != UINT64_MAX) {
                            s = *r;
                            break;
                        }
                    }
                    if (s < 0) {
                        n_full++;
                        continue;
                    }
                    c.gen_of[s] = UINT64_MAX;
                }
                const dr_src & src = dr_of.at(w);
                bool ok = true;
                try {
                    if (!files[src.file]) {
                        files[src.file] = std::make_unique<llama_file>(dr_paths[src.file].c_str(), "rb", /*use_direct_io =*/ true);
                    }
                    files[src.file]->seek(src.offs + (size_t) ce*w->nb[2], SEEK_SET);
                    files[src.file]->read_raw(c.at[s], c.size);
                } catch (const std::exception & ex) {
                    LLAMA_LOG_WARN("llama_moe_cache: RAM cache start fill stopped: %s\n", ex.what());
                    ok = false;
                }
                std::lock_guard<std::mutex> lock(rc_mutex);
                c.gen_of[s] = 0;
                if (ok && !c.slot_of.count(key)) {
                    // behind what the chat used: a start-fill entry is the first to go when the chat needs room
                    if (c.key_of[s] >= 0) {
                        c.slot_of.erase(c.key_of[s]);
                    }
                    c.key_of[s] = key;
                    c.slot_of[key] = s;
                    rc_prefilled++;
                    bytes += c.size;
                }
                if (!ok) {
                    return;
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: RAM cache start fill: %zu expert matrices (%.0f MiB) in %.1f s\n",
            rc_prefilled - n_before, bytes/1048576.0, (ggml_time_us() - t0)/1e6);
    }

    // Lamplight 0527: see llama-moe-cache.h
    // the slots left for experts that come and go: a fifth, and enough for a few words of one layer
    int32_t focus_swap(const group & g) const {
        return std::min(g.n_slots, std::max(g.n_slots/5, 4*n_expert_used));
    }

    size_t focus_resident() const {
        if (!dr_on) {
            return 0;
        }
        size_t res = 0;
        for (const group & g : groups) {
            for (const ggml_tensor * t : g.ref) {
                res += (size_t) (g.n_slots - focus_swap(g))*t->nb[2];
            }
        }
        return res + rc_bytes/100*97; // some of it is always the reads going through
    }

    void focus_place(const std::vector<llama_moe_cache::focus_expert> & keep) {
        // on the card: the ones picked most, whatever their layer
        for (group & g : groups) {
            g.lru.home.assign(g.lru.crf.size(), 0);
        }
        std::vector<int32_t> room(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            room[ig] = groups[ig].n_slots - focus_swap(groups[ig]);
        }
        std::vector<const llama_moe_cache::focus_expert *> by_picks;
        for (const auto & x : keep) {
            by_picks.push_back(&x);
        }
        std::stable_sort(by_picks.begin(), by_picks.end(), [](const auto * a, const auto * b) { return a->picks > b->picks; });
        std::vector<std::tuple<double, int32_t, int32_t>> cand;
        size_t n_home = 0;
        for (const auto * x : by_picks) {
            group & g = groups[layers[x->il].ig];
            if (room[layers[x->il].ig] > 0) {
                room[layers[x->il].ig]--;
                g.lru.home[g.lru.make_key(x->il, x->e)] = 1;
                n_home++;
            } else {
                cand.emplace_back(x->picks, x->il, x->e);
            }
        }
        if (!rc_on) {
            return;
        }
        rc_stop = true;
        if (rc_filler.joinable()) {
            rc_filler.join();
        }
        // in RAM: the others that matter. Everything else there goes first from now on, and right away where a read can
        // use the room
        size_t n_drop = 0;
        {
            std::lock_guard<std::mutex> lock(rc_mutex);
            for (rc_class & c : rc_classes) {
                c.stay.clear();
            }
            for (const auto & [picks, il, e] : cand) {
                for (const ggml_tensor * w : layers[il].experts) {
                    if (const auto it = rc_tensor.find(w); it != rc_tensor.end()) {
                        rc_classes[it->second.first].stay.insert(rc_key(it->second.second, e));
                    }
                }
            }
            for (rc_class & c : rc_classes) {
                for (int32_t s = 0; s < (int32_t) c.key_of.size(); ++s) {
                    const int64_t key = c.key_of[s];
                    if (key < 0 || c.stay.count(key) > 0) {
                        continue; // empty, given back (0386), or it stays
                    }
                    c.slot_of.erase(key);
                    c.key_of[s] = -1;
                    if (s < (int32_t) c.prot.size()) { // 0107
                        c.n_prot -= c.prot[s];
                        c.prot[s] = 0;
                        c.uses[s] = 0;
                    }
                    c.lru.splice(c.lru.end(), c.lru, c.pos[s]);
                    n_drop++;
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: placed: %zu experts stay on the card, %zu in RAM; %zu expert matrices let go from RAM\n", n_home, cand.size(), n_drop);
        rc_stop = false;
        rc_filler = std::thread([this, cand = std::move(cand)] { rc_fill(cand); });
    }

    // Lamplight 0608: scored stand-ins
    llama_moe_standin * standin = nullptr;
    bool sc_run = false; // the graph that runs applies the factors
    std::vector<int32_t> bg_want;

    // every matrix of expert e is in the RAM cache, or in RAM otherwise: no read from the drive
    bool rc_holds(const layer & l, int32_t e) {
        for (const ggml_tensor * w : l.experts) {
            if (dr_of.find(w) == dr_of.end()) {
                continue; // not read from the drive by the cache
            }
            if (rc_on) {
                const auto it = rc_tensor.find(w);
                if (it != rc_tensor.end()) {
                    std::lock_guard<std::mutex> lock(rc_mutex);
                    if (rc_classes[it->second.first].slot_of.count(rc_key(it->second.second, e)) > 0) {
                        continue;
                    }
                }
            }
            if (dr_all || !dr_resident((const uint8_t *) w->data + (size_t) e*w->nb[2], w->nb[2])) {
                return false;
            }
        }
        return true;
    }

    // Lamplight 0608: experts that stand-ins have played for long enough are read into the RAM cache by a thread of its
    // own, the latest asked for first, while the drive isn't busy with a read that a word waits for
    std::thread bg_thread;
    std::mutex  bg_mutex;
    std::condition_variable bg_cv, bg_cv_idle;
    std::deque<std::pair<int32_t, int32_t>> bg_q;
    bool bg_stop = false, bg_busy = false, bg_hold = false;
    size_t bg_done = 0, bg_bytes = 0, bg_dropped = 0;
    std::atomic<int> dr_waited{0}; // a word waits for the drive now
    static constexpr size_t bg_q_max = 32;

    void standin_log() const {
        if (standin == nullptr) {
            return;
        }
        standin->log(true);
        std::lock_guard<std::mutex> lock(rc_mutex);
        LLAMA_LOG_INFO("llama_moe_cache: read into RAM in the background for stand-ins: %zu expert matrices (%.2f MiB), %zu wishes dropped\n",
            bg_done, bg_bytes/1048576.0, bg_dropped);
    }

    void bg_queue(int32_t il, int32_t e) {
        std::lock_guard<std::mutex> lock(bg_mutex);
        if (std::find(bg_q.begin(), bg_q.end(), std::make_pair(il, e)) != bg_q.end()) {
            return;
        }
        if (bg_q.size() >= bg_q_max) {
            bg_q.pop_front(); // the oldest wish
            bg_dropped++;
        }
        bg_q.emplace_back(il, e);
        if (!bg_thread.joinable()) {
            bg_thread = std::thread([this] { bg_worker(); });
        }
        bg_cv.notify_one();
    }

    void bg_worker() {
        std::vector<std::unique_ptr<llama_file>> files(dr_paths.size());
        for (;;) {
            std::pair<int32_t, int32_t> x;
            {
                std::unique_lock<std::mutex> lock(bg_mutex);
                bg_busy = false;
                bg_cv_idle.notify_all();
                bg_cv.wait(lock, [&] { return bg_stop || (!bg_q.empty() && !bg_hold); });
                if (bg_stop) {
                    return;
                }
                x = bg_q.back();
                bg_q.pop_back();
                bg_busy = true;
            }
            if (rf_low.load()) {
                continue; // 0054: no background reads while free RAM is under the floor
            }
            for (const ggml_tensor * w : layers[x.first].experts) {
                for (int i = 0; i < 200 && dr_waited.load() > 0; ++i) {
                    std::this_thread::sleep_for(std::chrono::microseconds(250));
                }
                if (!bg_read(files, w, x.second)) {
                    break;
                }
            }
        }
    }

    // one matrix into an entry nobody holds on to; false: no room, or the drive failed
    bool bg_read(std::vector<std::unique_ptr<llama_file>> & files, const ggml_tensor * w, int32_t e) {
        const auto it = rc_tensor.find(w);
        if (it == rc_tensor.end()) {
            return true;
        }
        rc_class & c = rc_classes[it->second.first];
        const int64_t key = rc_key(it->second.second, e);
        int32_t s = -1;
        uint8_t * to = nullptr;
        {
            std::lock_guard<std::mutex> lock(rc_mutex);
            if (c.slot_of.count(key) > 0) {
                return true;
            }
            s = rc_victim(c);
            // rc_gen: what this call of the cache uploaded may still be on its way to the card, and so may the last one's
            if (s < 0 || (c.key_of[s] >= 0 && (c.stay.count(c.key_of[s]) > 0 || c.gen_of[s] + 1 >= rc_gen))) {
                return false;
            }
            rc_place(c, s, -1);
            c.gen_of[s] = UINT64_MAX;
            to = c.at[s];
        }
        const dr_src & src = dr_of.at(w);
        bool ok = true;
        try {
            if (!files[src.file]) {
                files[src.file] = std::make_unique<llama_file>(dr_paths[src.file].c_str(), "rb", /*use_direct_io =*/ true);
            }
            files[src.file]->seek(src.offs + (size_t) e*w->nb[2], SEEK_SET);
            files[src.file]->read_raw(to, c.size);
        } catch (const std::exception & ex) {
            LLAMA_LOG_WARN("llama_moe_cache: a background read failed: %s\n", ex.what());
            ok = false;
        }
        std::lock_guard<std::mutex> lock(rc_mutex);
        c.gen_of[s] = 0;
        if (ok && c.slot_of.count(key) == 0) {
            rc_place(c, s, key);
            bg_done++;
            bg_bytes += c.size;
        }
        return ok;
    }

    // no read of the thread is under way until bg_go()
    void bg_wait() {
        std::unique_lock<std::mutex> lock(bg_mutex);
        bg_hold = true;
        bg_cv_idle.wait(lock, [&] { return !bg_busy; });
    }
    void bg_go() {
        {
            std::lock_guard<std::mutex> lock(bg_mutex);
            bg_hold = false;
        }
        bg_cv.notify_one();
    }
    void bg_shutdown() {
        {
            std::lock_guard<std::mutex> lock(bg_mutex);
            bg_stop = true;
        }
        bg_cv.notify_all();
        if (bg_thread.joinable()) {
            bg_thread.join();
        }
    }

    void rc_shutdown() {
        bg_shutdown();
        rc_stop = true;
        if (rc_filler.joinable()) {
            rc_filler.join();
        }
    }

    void dr_shutdown() {
        if (dr_pool.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(dr_mutex);
            dr_stop = true;
        }
        dr_cv.notify_all();
        for (auto & t : dr_pool) {
            t.join();
        }
        dr_pool.clear();
    }

    // Lamplight 0049 (LLAMA_MOE_CACHE_TAIL=1): the shelf. While the chat is short, the chat-memory cells it has
    // not reached (the tail of each layer's K and V) hold experts the cache evicted. A miss the shelf holds comes back
    // card to card instead of over the bus from RAM. The chat memory takes its tail back a step at a time before it
    // writes there (tl_take): the entries there are forgotten (RAM still has the experts) and the cells zeroed, so the
    // attention never reads anything but chat memory or zeros.
    struct tl_entry {
        ggml_tensor * t;       // the K or V tensor it lies in
        size_t   off;          // bytes into t
        size_t   row;          // bytes of one cell of t
        int32_t  key   = -1;   // the expert it holds (key of the group's LRU), -1 if free
        uint64_t stamp = 0;
        bool     dead  = false; // in cells the chat took back
        bool     pin   = false; // read by the exchange going on
    };
    bool tl_want = false, tl_on = false;
    int32_t tl_dev = -1;
    size_t  tl_bytes = 0; // of an entry: one expert, all of its matrices
    uint32_t tl_keep = 0;
    std::vector<ggml_tensor *> tl_tensors;
    std::vector<tl_entry> tl_entries;
    std::vector<int32_t>  tl_free;                    // free entries, the farthest into the tail last (taken first)
    std::deque<std::pair<int32_t, uint64_t>> tl_fifo; // filled entries, oldest first; stale pairs are skipped
    std::unordered_map<int32_t, int32_t> tl_of;       // key -> entry
    uint64_t tl_clock = 0;
    ggml_context_ptr ctx_tl;
    std::vector<moe_cache_lru::fill> tl_rest;
    std::vector<int32_t> tl_from;
    size_t tl_moved = 0;
    size_t tl_saved = 0, tl_hits = 0, tl_hit_bytes = 0, tl_read_hits = 0, tl_forgot = 0, tl_takes = 0, tl_ip_hits = 0;

    void tl_init(bool no_alloc) {
        const char * on = getenv("LLAMA_MOE_CACHE_TAIL");
        if (no_alloc || on == nullptr || atoi(on) <= 0) {
            return;
        }
        auto refuse = [](const char * why) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_TAIL NOT USED: %s\n", why);
        };
        int n_dev = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (devices[id].ctx) {
                n_dev++;
                tl_dev = (int32_t) id;
            }
        }
        if (n_dev != 1) {
            refuse("it works with one card only");
            return;
        }
        // Lamplight 0058: next to a processor share and the doorbell too. The misses left to the processor never come
        // in, so they never touch the shelf; the ones that come in go through it, and the doorbell's between words
        if (la_max > 0 || sp_mode != SP_OFF) {
            refuse("not together with LLAMA_MOE_LOOKAHEAD or LLAMA_MOE_STANDIN yet");
            return;
        }
        if (getenv("LLAMA_MOE_CACHE_LEND") != nullptr || getenv("LLAMA_MOE_CACHE_READ_LAYERS") != nullptr) {
            refuse("not together with LLAMA_MOE_CACHE_LEND or LLAMA_MOE_CACHE_READ_LAYERS");
            return;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_tl.reset(ggml_init(params));
        tl_want = true;
    }

    // n bytes on the card from src (in buffer bs) to dst (in buffer bd), queued on the card's stream
    void tl_copy(ggml_backend_t backend, ggml_backend_buffer_t bs, void * src, ggml_backend_buffer_t bd, void * dst, size_t n) {
        ggml_reset(ctx_tl.get());
        ggml_tensor * a = ggml_new_tensor_1d(ctx_tl.get(), GGML_TYPE_I8, (int64_t) n);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_tl.get(), GGML_TYPE_I8, (int64_t) n);
        a->buffer = bs;
        a->data   = src;
        b->buffer = bd;
        b->data   = dst;
        ggml_backend_tensor_copy_async(backend, backend, a, b);
    }

    bool tl_attach(const std::vector<ggml_tensor *> & ts, uint32_t size, uint32_t keep) {
        if (!tl_want) {
            return false;
        }
        device & d = devices[tl_dev];
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
        size_t bytes = 0;
        for (const group & g : groups) {
            if (g.id != tl_dev || g.n_slots == 0) {
                continue;
            }
            size_t b = 0;
            for (const ggml_tensor * w : g.ref) {
                b += w->nb[2]; // a matrix of one expert (the banks may be striped, 0051)
            }
            bytes = std::max(bytes, b);
        }
        for (ggml_tensor * t : ts) {
            if (t == nullptr || t->buffer == nullptr || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) != dev ||
                    t->ne[1] != (int64_t) size || t->ne[2] != 1) {
                LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_TAIL NOT USED: the chat memory is not on the cache's card\n");
                tl_want = false;
                return false;
            }
        }
        if (bytes == 0 || keep >= size) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_TAIL NOT USED: %s\n", bytes == 0 ? "no cached experts" : "the context is not bigger than the kept cells");
            tl_want = false;
            return false;
        }
        tl_bytes = GGML_PAD(bytes, 256);
        tl_keep  = keep;
        tl_tensors = ts;
        // depth j counts entries from the end of each tensor; the deepest are taken back last, so they are used first
        std::vector<std::vector<int32_t>> by_depth;
        for (ggml_tensor * t : ts) {
            const size_t row = t->nb[1], start = (size_t) keep*row, end = (size_t) size*row;
            for (size_t j = 0; end >= start + (j + 1)*tl_bytes; ++j) {
                if (by_depth.size() <= j) {
                    by_depth.emplace_back();
                }
                by_depth[j].push_back((int32_t) tl_entries.size());
                tl_entry e;
                e.t = t;
                e.off = end - (j + 1)*tl_bytes;
                e.row = row;
                tl_entries.push_back(e);
            }
        }
        for (size_t j = by_depth.size(); j-- > 0; ) {
            for (int32_t e : by_depth[j]) {
                tl_free.push_back(e);
            }
        }
        if (tl_entries.empty()) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_TAIL NOT USED: the tail holds no whole expert (%.2f MiB each)\n", tl_bytes/1024.0/1024.0);
            tl_want = false;
            return false;
        }
        tl_on = true;
        // Lamplight 0328: the shelf starts full. Experts the cache doesn't hold go up from RAM now, a few of every
        // layer in turn, so the first words find them on the card instead of waiting for evictions to fill it (the
        // desktop, Dec 14: an empty shelf wrote ~21 tok/s against 49 without it). LLAMA_MOE_CACHE_TAIL_WARM=0 leaves it empty.
        size_t warmed = 0;
        if (getenv("LLAMA_MOE_CACHE_TAIL_WARM") == nullptr || atoi(getenv("LLAMA_MOE_CACHE_TAIL_WARM")) != 0) {
            for (int32_t ex = 0; !tl_free.empty(); ++ex) {
                bool any = false;
                for (group & g : groups) {
                    if (g.id != tl_dev || g.n_slots == 0) {
                        continue;
                    }
                    for (const int32_t il : g.layers) {
                        const layer & ly = layers[il];
                        if (ex >= (int32_t) n_expert_all || ly.experts.empty() || tl_free.empty()) {
                            continue;
                        }
                        any = true;
                        const int32_t key = g.lru.make_key(il, ex);
                        const int32_t kl = g.lru.key_layer(key);
                        if (tl_of.count(key) || (g.lru.slot_map[kl] != nullptr && g.lru.slot_map[kl][ex] < g.n_slots)) {
                            continue;
                        }
                        bool host = true;
                        for (const ggml_tensor * w : ly.experts) {
                            host = host && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer) && w->data != nullptr;
                        }
                        if (!host) {
                            continue;
                        }
                        const int32_t e = tl_get_entry();
                        if (e < 0) {
                            break;
                        }
                        tl_entry & en = tl_entries[e];
                        size_t at = 0;
                        for (const ggml_tensor * w : ly.experts) {
                            const size_t n = w->nb[2];
                            ggml_backend_tensor_set(en.t, (const uint8_t *) w->data + (size_t) ex*n, en.off + at, n);
                            at += n;
                        }
                        en.key   = key;
                        en.stamp = ++tl_clock;
                        tl_of[key] = e;
                        tl_fifo.emplace_back(e, en.stamp);
                        warmed++;
                    }
                }
                if (!any) {
                    break;
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: the shelf: %zu experts put on it from RAM at the start\n", warmed);
        LLAMA_LOG_INFO("llama_moe_cache: the shelf: %zu experts of %.2f MiB fit in the chat memory past cell %u of %u (%.2f MiB in %zu tensors); "
            "the chat takes it back as it grows\n", tl_entries.size(), tl_bytes/1024.0/1024.0, keep, size,
            tl_entries.size()*tl_bytes/1024.0/1024.0, ts.size());
        return true;
    }

    int32_t tl_get_entry() {
        while (!tl_free.empty()) {
            const int32_t e = tl_free.back();
            tl_free.pop_back();
            if (!tl_entries[e].dead && tl_entries[e].key < 0) {
                return e;
            }
        }
        for (size_t n = tl_fifo.size(); n > 0 && !tl_fifo.empty(); --n) {
            const auto [e, st] = tl_fifo.front();
            tl_fifo.pop_front();
            tl_entry & en = tl_entries[e];
            if (en.dead || en.key < 0 || en.stamp != st) {
                continue; // stale
            }
            if (en.pin) {
                tl_fifo.emplace_back(e, st);
                continue;
            }
            tl_of.erase(en.key);
            en.key = -1;
            return e;
        }
        return -1;
    }

    // the experts of slot s of group g (key) onto the shelf, before the slot is filled again
    void tl_put(const group & g, int32_t key, int32_t s, ggml_backend_t backend) {
        if (tl_of.count(key)) {
            return;
        }
        const int32_t e = tl_get_entry();
        if (e < 0) {
            return;
        }
        tl_entry & en = tl_entries[e];
        size_t at = 0;
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            const ggml_tensor * bank = g.banks[ip];
            const size_t n = g.ref[ip]->nb[2];
            tl_copy(backend, bank->buffer, (char *) bank->data + (size_t) s*bank->nb[2], en.t->buffer, (char *) en.t->data + en.off + at, n);
            at += n;
        }
        en.key   = key;
        en.stamp = ++tl_clock;
        tl_of[key] = e;
        tl_fifo.emplace_back(e, en.stamp);
        tl_saved++;
    }

    void tl_release(int32_t e) {
        tl_entry & en = tl_entries[e];
        tl_of.erase(en.key);
        en.key = -1;
        en.pin = false;
        if (!en.dead) {
            tl_free.push_back(e);
        }
    }

    // the plan's fills: evicted experts go onto the shelf, misses the shelf holds come back from it; returns the rest
    const std::vector<moe_cache_lru::fill> & tl_exchange(int32_t il, const group & g, ggml_backend_t backend, const std::vector<moe_cache_lru::fill> & fills) {
        tl_rest.clear();
        tl_from.assign(fills.size(), -1);
        for (size_t i = 0; i < fills.size(); ++i) {
            const auto it = tl_of.find(g.lru.make_key(il, fills[i].expert));
            if (it != tl_of.end()) {
                tl_from[i] = it->second;
                tl_entries[it->second].pin = true;
            }
        }
        for (const auto & f : fills) {
            if (f.old >= 0) {
                tl_put(g, f.old, f.slot, backend);
            }
        }
        for (size_t i = 0; i < fills.size(); ++i) {
            const int32_t e = tl_from[i];
            if (e < 0) {
                tl_rest.push_back(fills[i]);
                continue;
            }
            const tl_entry & en = tl_entries[e];
            size_t at = 0;
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const ggml_tensor * bank = g.banks[ip];
                const size_t n = g.ref[ip]->nb[2];
                tl_copy(backend, en.t->buffer, (char *) en.t->data + en.off + at, bank->buffer, (char *) bank->data + (size_t) fills[i].slot*bank->nb[2], n);
                at += n;
            }
            tl_hits++;
            tl_hit_bytes += at;
            tl_release(e);
        }
        return tl_rest;
    }

    // Lamplight 0076: expert e of layer il from the shelf into slot s of its group's banks, if the shelf holds it
    bool tl_to_slot(ggml_backend_t backend, int32_t il, const group & g, int32_t e, int32_t s) {
        const auto it = tl_of.find(g.lru.make_key(il, e));
        if (it == tl_of.end()) {
            return false;
        }
        const tl_entry & en = tl_entries[it->second];
        size_t at = 0;
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            const ggml_tensor * bank = g.banks[ip];
            const size_t n = g.ref[ip]->nb[2];
            tl_copy(backend, en.t->buffer, (char *) en.t->data + en.off + at, bank->buffer, (char *) bank->data + (size_t) s*bank->nb[2], n);
            at += n;
        }
        tl_read_hits++;
        tl_ip_hits++;
        return true;
    }

    // a large batch's copy of expert e of w: from the shelf if it is there
    int64_t tl_copy_out(ggml_backend_t backend, const group & g, const binding & b, ggml_tensor * dst, int64_t e) {
        const auto it = tl_of.find(g.lru.make_key(b.il, (int32_t) e));
        if (it == tl_of.end()) {
            return 0;
        }
        const tl_entry & en = tl_entries[it->second];
        size_t at = 0;
        for (int32_t ip = 0; ip < b.ip; ++ip) {
            at += g.ref[ip]->nb[2];
        }
        const size_t n = g.ref[b.ip]->nb[2];
        GGML_ASSERT((size_t) dst->nb[2] == n);
        tl_copy(backend, en.t->buffer, (char *) en.t->data + en.off + at, dst->buffer, (char *) dst->data + (size_t) e*dst->nb[2], n);
        tl_read_hits++;
        return 1;
    }

    // the chat takes cells [from, to) back
    void tl_take(uint32_t from, uint32_t to) {
        if (!tl_on || to <= from) {
            return;
        }
        ggml_backend_synchronize(devices[tl_dev].backend); // no copy may still go to or from those cells
        // Lamplight 0328: the experts in the cells taken back move deeper into the shelf, the most recently shelved
        // first, into free entries or over the longest shelved ones (the least routed lately); only the coldest are
        // forgotten (the owner, Dec 13: as the chat grows, the least routed experts leave the card first)
        size_t moved = 0;
        if (getenv("LLAMA_MOE_CACHE_TAIL_KEEP_HOT") == nullptr || atoi(getenv("LLAMA_MOE_CACHE_TAIL_KEEP_HOT")) != 0) {
            auto taken = [&](const tl_entry & en) { return en.off < (size_t) to*en.row; };
            std::vector<int32_t> hot, room;
            for (size_t e = 0; e < tl_entries.size(); ++e) {
                const tl_entry & en = tl_entries[e];
                if (en.dead) {
                    continue;
                }
                if (taken(en)) {
                    if (en.key >= 0) {
                        hot.push_back((int32_t) e);
                    }
                } else {
                    room.push_back((int32_t) e);
                }
            }
            std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return tl_entries[a].stamp > tl_entries[b].stamp; });
            // free entries first, then the longest shelved
            std::sort(room.begin(), room.end(), [&](int32_t a, int32_t b) {
                const tl_entry & x = tl_entries[a], & y = tl_entries[b];
                if ((x.key < 0) != (y.key < 0)) {
                    return x.key < 0;
                }
                return x.stamp < y.stamp;
            });
            size_t ri = 0;
            ggml_backend_t backend = devices[tl_dev].backend;
            for (const int32_t h : hot) {
                if (ri >= room.size()) {
                    break;
                }
                tl_entry & src = tl_entries[h];
                tl_entry & dst = tl_entries[room[ri]];
                if (dst.key >= 0 && dst.stamp >= src.stamp) {
                    break; // the rest of the taken ones are colder than anything left
                }
                ri++;
                if (dst.key >= 0) {
                    tl_of.erase(dst.key);
                }
                tl_copy(backend, src.t->buffer, (char *) src.t->data + src.off, dst.t->buffer, (char *) dst.t->data + dst.off, tl_bytes);
                dst.key   = src.key;
                dst.stamp = src.stamp;
                dst.pin   = false;
                tl_of[dst.key] = room[ri - 1];
                tl_fifo.emplace_back(room[ri - 1], dst.stamp);
                src.key = -1;
                moved++;
            }
            if (moved > 0) {
                ggml_backend_synchronize(backend);
                // the fifo goes oldest first again
                std::vector<std::pair<int32_t, uint64_t>> f;
                for (size_t e = 0; e < tl_entries.size(); ++e) {
                    if (!tl_entries[e].dead && tl_entries[e].key >= 0 && !taken(tl_entries[e])) {
                        f.emplace_back((int32_t) e, tl_entries[e].stamp);
                    }
                }
                std::sort(f.begin(), f.end(), [](const auto & a, const auto & b) { return a.second < b.second; });
                tl_fifo.assign(f.begin(), f.end());
                tl_free.erase(std::remove_if(tl_free.begin(), tl_free.end(), [&](int32_t e) { return tl_entries[e].key >= 0; }), tl_free.end());
            }
        }
        tl_moved += moved;
        size_t forgot = 0;
        for (size_t e = 0; e < tl_entries.size(); ++e) {
            tl_entry & en = tl_entries[e];
            if (!en.dead && en.off < (size_t) to*en.row) {
                en.dead = true;
                if (en.key >= 0) {
                    tl_of.erase(en.key);
                    en.key = -1;
                    forgot++;
                }
            }
        }
        for (ggml_tensor * t : tl_tensors) {
            ggml_backend_tensor_memset(t, 0, (size_t) from*t->nb[1], (size_t) (to - from)*t->nb[1]);
        }
        tl_forgot += forgot;
        tl_takes++;
        LLAMA_LOG_INFO("llama_moe_cache: the shelf: the chat took cells %u to %u back, %zu busier experts moved deeper, %zu on the shelf forgotten\n", from, to, moved, forgot);
    }

    // the chat memory was wiped: the shelf is empty, and all of it past the kept cells is lent again
    void tl_lost() {
        if (!tl_on) {
            return;
        }
        ggml_backend_synchronize(devices[tl_dev].backend);
        tl_of.clear();
        tl_fifo.clear();
        tl_free.clear();
        std::vector<std::pair<size_t, int32_t>> order; // farthest from the kept cells last
        for (size_t e = 0; e < tl_entries.size(); ++e) {
            tl_entry & en = tl_entries[e];
            en.key = -1;
            en.dead = false;
            en.pin = false;
            order.emplace_back(en.off/en.row, (int32_t) e);
        }
        std::sort(order.begin(), order.end());
        for (const auto & [cell, e] : order) {
            tl_free.push_back(e);
        }
    }

    // Lamplight 0051: a bank is striped when its slots are not next to each other (borrowed reading lays the first
    // group's banks out slot by slot, so lending slots lends from every bank alike); runs of slots then go one by one
    static bool striped(const ggml_tensor * bank, const ggml_tensor * w) {
        return (size_t) bank->nb[2] != (size_t) w->nb[2];
    }

    // Lamplight 0048 (LLAMA_MOE_CACHE_BORROW=1): borrowed reading. The working memory of the card and the cache share
    // one region: the working memory owns its front (bw_own, the most any graph at the own step or writing needs), the
    // banks follow, group bw_g's first bank first. A bigger graph runs over the front and the start of that bank, so
    // before it runs the slots it covers are emptied: their hot experts move card to card into colder slots further on,
    // the rest are dropped. Nothing is freed or allocated, and the scheduler is not made again; after the read the empty
    // slots fill again from the misses while writing, as at load.
    using bw_from_ptr_t = ggml_backend_buffer_t (*)(ggml_backend_buffer_t, void *, size_t);
    bool          bw_on     = false;
    int32_t       bw_dev    = -1;
    int32_t       bw_g      = -1;
    size_t        bw_own    = 0;   // bytes of the region the working memory owns, from its start
    size_t        bw_lend   = 0;   // bytes after bw_own it may borrow: the slots of group bw_g (0074: of every lent group)
    size_t        bw_step   = 0;   // the measured working memory of the reading step: a read lends that much at once
    size_t        bw_cur_peak = 0; // 0063: the working memory of the graph about to run (rewarm waits while it is lent)
    size_t        bw_small  = 0;   // 0065: graphs up to this much (the own step, borrowed) lend only what they need
    bw_from_ptr_t bw_from_ptr = nullptr;
    ggml_backend_buffer_type_t bw_buft = nullptr; // the card's buffer type, but its buffers come from bw_alloc
    ggml_context_ptr ctx_bw;       // a byte view of one slot, twice per bank of each lent group, for the moves
    std::vector<std::vector<std::pair<ggml_tensor *, ggml_tensor *>>> bw_views; // per group
    // Lamplight 0074 (LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=1, off unless set): a read lends from every group of the
    // card, not just the first. The region holds the groups one after another, each laid out slot by slot (0051), the
    // group of the last layer last, and the cache's other card tensors after them all; a read lends from the front, so
    // the first group's slots go first, then the next's. A lent range that runs past a group's slots also covers its
    // zero slots (the processor share's), which are set to zero again before the next graph that leaves them alone.
    bool bw_all = false;
    std::vector<int32_t> bw_order;      // the lent groups, in region order (bw_g alone without 0074)
    std::vector<size_t>  bw_start;      // per group: where its slots start, from the end of the own part
    std::vector<uint8_t> bw_zero_lost;  // per group: a graph ran over its zero slots
    std::vector<ggml_tensor *> bw_zero_view; // per group: a byte view of its zero slots (and the one after)
    size_t bw_zero_sets = 0;
    bool   bw_zero_test_skip = getenv("LLAMA_MOE_CACHE_BORROW_ALL_GROUPS_TEST_NO_ZERO") != nullptr;
    bool   group_split_ran = false; // Lamplight 0346: 0339 split a group into runs
    bool   bw_vk = false;           // Lamplight 0348: the cache lends through Vulkan
    bool   bw_sync_logged = false;  // Lamplight 0370
    size_t        bw_moved = 0, bw_dropped = 0, bw_clears = 0;

    // Lamplight 0343 (LLAMA_MOE_TOUCH_RAM=1, off unless set): the experts kept in RAM are memory-mapped from the brain
    // file, so the first long read after a load pulls the pages it has not touched yet in one 4 KiB fault at a time
    // (desktop, Dec 19: the first Vulkan read after a load at 393-723 tok/s, the card idle half the time, against
    // 1,100 once warm). Right after the cache is made, a thread asks the system for every cached layer's host experts
    // in big reads (PrefetchVirtualMemory / MADV_WILLNEED) and then reads one byte of every page, so they are in this
    // process's memory before the first read. Only reads; words do not change. Once per process: GUPPI remakes the
    // context right after load, so a thread stopped by that is started again by the next context, from the start
    // (pages already in come back fast).
    std::thread       touch_thread;
    std::atomic<bool> touch_stop { false };

    static std::atomic<bool> & touch_done() {
        static std::atomic<bool> done { false };
        return done;
    }

    void touch_init(const llama_model & model, bool no_alloc) {
        const char * on = getenv("LLAMA_MOE_TOUCH_RAM");
        if (no_alloc || on == nullptr || atoi(on) <= 0) {
            return;
        }
        if (touch_done().load()) {
            return; // an earlier context of this process finished it (one that was stopped early leaves it to the next)
        }
        llama_memory_ranges mr;
        size_t bytes = 0;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                if (phys_of[il] != il) {
                    continue;
                }
                for (const ggml_tensor * t : llama_moe_cache_layer_experts(model.layers[il])) {
                    if (t->data != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
                        mr.push_back({ t->data, ggml_nbytes(t) });
                        bytes += ggml_nbytes(t);
                    }
                }
            }
        }
        if (mr.empty()) {
            return;
        }
        LLAMA_LOG_INFO("llama_moe_cache: the experts in RAM (%.2f MiB) are read into memory in the background (LLAMA_MOE_TOUCH_RAM, Lamplight 0343)\n",
            bytes/1048576.0);
        touch_thread = std::thread([this, mr, bytes]() {
            const int64_t t0 = ggml_time_us();
            llama_prefetch(mr);
            const size_t page = 4096;
            volatile uint8_t sink = 0;
            size_t done = 0;
            for (const llama_memory_range & r : mr) {
                const uint8_t * p = (const uint8_t *) r.addr;
                for (size_t off = 0; off < r.size; off += page) {
                    sink = sink + p[off];
                    if ((off & (((size_t) 64 << 20) - 1)) == 0 && touch_stop.load(std::memory_order_relaxed)) {
                        LLAMA_LOG_INFO("llama_moe_cache: touching the experts in RAM stopped after %.2f of %.2f MiB\n", (done + off)/1048576.0, bytes/1048576.0);
                        return;
                    }
                }
                done += r.size;
            }
            (void) sink;
            touch_done().store(true);
            LLAMA_LOG_INFO("llama_moe_cache: the experts in RAM (%.2f MiB) are in memory after %.1f s (LLAMA_MOE_TOUCH_RAM)\n",
                bytes/1048576.0, (ggml_time_us() - t0)/1e6);
        });
    }

    // called at the end of the constructor; turns borrowing on if it is asked for and can work here
    void bw_init(bool no_alloc) {
        const char * on = getenv("LLAMA_MOE_CACHE_BORROW");
        if (no_alloc || on == nullptr || atoi(on) <= 0) {
            return;
        }
        auto refuse = [](const char * why) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_BORROW NOT USED: %s\n", why);
        };
        int n_dev = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (devices[id].ctx) {
                n_dev++;
                bw_dev = (int32_t) id;
            }
        }
        if (n_dev != 1) {
            refuse("it works with one card only");
            return;
        }
        // Lamplight 0058: next to a processor share, the doorbell (0042) and the learning cache (0031). Those work while
        // writing and borrowing while reading. The zero slots sit after the n_slots cached ones, and a read lends at most
        // the first n_slots slots, so they stay zero; the doorbell's mirrors are made again after each change below.
        if (la_max > 0 || (sp_mode != SP_OFF && sp_mode != SP_DRIVE)) { // 0053: drive stand-ins only touch one-word batches
            refuse("not together with LLAMA_MOE_LOOKAHEAD or LLAMA_MOE_STANDIN (but drive) yet");
            return;
        }
        if (getenv("LLAMA_MOE_CACHE_LEND") != nullptr || getenv("LLAMA_MOE_CACHE_READ_LAYERS") != nullptr) {
            refuse("not together with LLAMA_MOE_CACHE_LEND or LLAMA_MOE_CACHE_READ_LAYERS (it replaces them)");
            return;
        }
        device & d = devices[bw_dev];
        const ggml_tensor * first = ggml_get_first_tensor(d.ctx.get());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].n_slots > 0 && !groups[ig].banks.empty() && groups[ig].banks[0] == first) {
                bw_g = (int32_t) ig;
            }
        }
        if (bw_g < 0) {
            refuse("the cache's first bank was not found");
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        bw_from_ptr = reg ? (bw_from_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_from_ptr") : nullptr;
        if (bw_from_ptr == nullptr && reg) {
            bw_from_ptr = (bw_from_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_buffer_from_ptr"); // the stand-in card of the tests
        }
        if (bw_from_ptr == nullptr && reg) {
            bw_from_ptr = (bw_from_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_buffer_from_ptr"); // Lamplight 0335
            bw_vk = bw_from_ptr != nullptr;
        }
        if (bw_from_ptr == nullptr) {
            refuse("this card's backend can't lend memory (CUDA or Vulkan, or card sharing for tests)");
            return;
        }
        bw_order = { bw_g };
        // Lamplight 0346 vk-lend-all: when 0339 split a group into runs (Vulkan, so no bank spans past 4 GiB), one run lends
        // too little for a bigger step (desktop: 735 MiB against the 899 MiB step 4096 borrows), so every run lends, one
        // after another (0074), unless LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0. Lamplight 0348 vk-lend-groups: on Vulkan every
        // group lends whether or not a split ran (desktop, Dec 20: a GUPPI remake left a 5.6 GB cache, no split, and its
        // first group lent 481 MiB of the 899 MiB step 4096 borrows)
        if (const char * ag = getenv("LLAMA_MOE_CACHE_BORROW_ALL_GROUPS"); ag != nullptr ? atoi(ag) > 0 : (group_split_ran || bw_vk)) {
            bw_all_init();
        }
        size_t n_views = 0;
        for (int32_t ig : bw_order) {
            n_views += 2*groups[ig].banks.size() + 1;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_views*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_bw.reset(ggml_init(params));
        bw_views.assign(groups.size(), {});
        bw_zero_view.assign(groups.size(), nullptr);
        bw_zero_lost.assign(groups.size(), 0);
        bw_start.assign(groups.size(), 0);
        for (int32_t ig : bw_order) {
            const group & g = groups[ig];
            for (const ggml_tensor * bank : g.banks) {
                ggml_tensor * a = ggml_new_tensor_1d(ctx_bw.get(), GGML_TYPE_I8, (int64_t) bank->nb[2]);
                ggml_tensor * b = ggml_new_tensor_1d(ctx_bw.get(), GGML_TYPE_I8, (int64_t) bank->nb[2]);
                bw_views[ig].emplace_back(a, b);
            }
            if (bw_all) {
                // the zero slots and the one after them, laid out slot by slot
                bw_zero_view[ig] = ggml_new_tensor_1d(ctx_bw.get(), GGML_TYPE_I8, (int64_t) (bw_slot_bytes(ig).first*(size_t) (n_zero + 1)));
            }
        }
        bw_buft = ggml_backend_buft_new_alloc_from(d.buft, bw_alloc, this);
        bw_on = true;
        if (const char * rw = getenv("LLAMA_MOE_CACHE_REWARM"); rw != nullptr && atoi(rw) == 0) {
            bw_rewarm_on = false;
        }
        LLAMA_LOG_INFO("llama_moe_cache: borrowed reading on: big reading steps borrow the cache's coldest slots, nothing is freed\n");
        if (bw_all) {
            LLAMA_LOG_INFO("llama_moe_cache: borrowed reading lends from all %zu groups of the cache, one after another (LLAMA_MOE_CACHE_BORROW_ALL_GROUPS)\n", bw_order.size());
        }
    }

    // Lamplight 0074: every group of the card, the one with the last cached layer last (a read's last row looks up
    // the last layer alone, so its slots are lent last and its zero slots never)
    void bw_all_init() {
        auto no = [](const char * why) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! LLAMA_MOE_CACHE_BORROW_ALL_GROUPS NOT USED: %s; the first group alone is lent\n", why);
        };
        if (getenv("LLAMA_MOE_CACHE_BORROW_FIRST_BANK") != nullptr) {
            no("LLAMA_MOE_CACHE_BORROW_FIRST_BANK is set");
            return;
        }
        if (n_zero > 0 && cpu_read > 0) {
            // prompts read with the processor doing the misses look up the zero slots while a read lends
            no("not together with LLAMA_MOE_CACHE_CPU_READ yet");
            return;
        }
        int32_t last = -1;
        for (int32_t il = (int32_t) layers.size() - 1; il >= 0 && last < 0; --il) {
            if (layers[il].ig >= 0 && groups[layers[il].ig].id == bw_dev && groups[layers[il].ig].n_slots > 0) {
                last = layers[il].ig;
            }
        }
        std::vector<int32_t> order;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id != bw_dev || g.n_slots == 0 || g.banks.empty() || (int32_t) ig == last) {
                continue;
            }
            order.push_back((int32_t) ig);
        }
        // the biggest first: a batch of up to 32 tokens that lends a little (0065) then stays inside it, as before
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return (size_t) groups[a].n_slots*groups[a].host_bytes/groups[a].layers.size() > (size_t) groups[b].n_slots*groups[b].host_bytes/groups[b].layers.size();
        });
        if (last >= 0) {
            order.push_back(last);
        }
        if (order.size() < 2) {
            LLAMA_LOG_INFO("llama_moe_cache: LLAMA_MOE_CACHE_BORROW_ALL_GROUPS: the cache has one group, it is lent as before\n");
            return;
        }
        // Lamplight 0348 vk-lend-groups: a group that can't be laid out slot by slot (its block sizes would need too much
        // padding: desktop, Dec 20, 469,760 bytes on a 1,073,152-byte slot) is left out of the lending and placed after
        // the lent ones, instead of all of them going back to the first group alone. LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS=0:
        // the old way (one such group and only the first group lends).
        const char * sk = getenv("LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS");
        const bool skip = sk != nullptr ? atoi(sk) > 0 : true;
        std::vector<int32_t> kept;
        size_t n_left = 0, left_bytes = 0;
        for (int32_t ig : order) {
            if (bw_slot_bytes(ig).first == 0) {
                if (!skip) {
                    no("a group can't be laid out slot by slot");
                    return;
                }
                n_left++;
                for (const ggml_tensor * bank : groups[ig].banks) {
                    left_bytes += (size_t) groups[ig].n_slots*bank->nb[2];
                }
                continue;
            }
            kept.push_back(ig);
        }
        if (n_left > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: borrowed reading leaves %zu of %zu groups (%.2f MiB) out of the lending: they can't be laid out slot by slot (Lamplight 0348)\n",
                n_left, order.size(), left_bytes/1048576.0);
        }
        if (kept.empty()) {
            no("no group can be laid out slot by slot");
            return;
        }
        if (kept.size() == 1) {
            // one group lends, laid out slot by slot, like the plain 0051 layout
            bw_order = kept;
            bw_g = kept[0];
            LLAMA_LOG_INFO("llama_moe_cache: borrowed reading lends one group, laid out slot by slot (the others can't be)\n");
            return;
        }
        order = kept;
        bw_order = order;
        bw_g = order[0];
        bw_all = true;
    }

    // the scheduler's working memory buffers for the card come from here: the front of the region (and past it, what is lent)
    static ggml_backend_buffer_t bw_alloc(void * user_data, size_t size) {
        impl * o = (impl *) user_data;
        device & d = o->devices[o->bw_dev];
        if (!d.buf || o->bw_own == 0) {
            LLAMA_LOG_ERROR("llama_moe_cache: borrowed reading: working memory asked for before the region was made\n");
            return nullptr;
        }
        if (size > o->bw_own + o->bw_lend) {
            LLAMA_LOG_ERROR("llama_moe_cache: borrowed reading: working memory of %.2f MiB asked for, the region lends %.2f MiB\n",
                size/1024.0/1024.0, (o->bw_own + o->bw_lend)/1024.0/1024.0);
            return nullptr;
        }
        ggml_backend_buffer_t res = o->bw_from_ptr(d.buf.get(), ggml_backend_buffer_get_base(d.buf.get()), std::max<size_t>(size, 1));
        if (res == nullptr) {
            LLAMA_LOG_ERROR("llama_moe_cache: borrowed reading: the card refused a buffer over the region\n");
        }
        return res;
    }

    // Lamplight 0051: lay group bw_g's banks out slot by slot (slot s of every bank side by side), so the slots a
    // read borrows come from every bank alike and the whole group can be lent, not just its first bank. The banks then
    // have one stride (the bytes of a slot of all of them); runs of slots are copied one slot at a time.
    bool bw_striped = false;
    std::vector<std::pair<ggml_tensor *, std::array<size_t, 2>>> bw_native; // banks and their views, nb[2] and nb[3]

    // Lamplight 0052: the bytes of one striped slot (0 = no striping), and the bytes the padding adds after the
    // group's last bank. The CUDA matrix kernels take a bank's expert stride in blocks of its own type (nb[2]/type
    // size), so the slot must be a whole number of blocks of every bank's type: a brain with Q4_K gates and Q6_K downs
    // (144 and 210 byte blocks) otherwise reads every expert but the first from the wrong place. Padded up to the
    // least common multiple; if that wastes more than an eighth, the first bank alone is lent (the 0048 layout).
    std::pair<size_t, size_t> bw_slot_bytes(int32_t ig) const {
        if (ig < 0 || getenv("LLAMA_MOE_CACHE_BORROW_FIRST_BANK") != nullptr) {
            return { 0, 0 };
        }
        const group & g = groups[ig];
        size_t slot = 0, unit = 256;
        for (const ggml_tensor * bank : g.banks) {
            if (bank->nb[2] % 256 != 0) {
                LLAMA_LOG_WARN("llama_moe_cache: borrowed reading lends the first bank only: a slot of %zu bytes is not a multiple of 256\n", (size_t) bank->nb[2]);
                return { 0, 0 };
            }
            slot += bank->nb[2];
            unit = std::lcm(unit, ggml_type_size(bank->type));
        }
        const size_t padded = (slot + unit - 1)/unit*unit; // unit is not a power of two (GGML_PAD needs one)
        // Lamplight 0339: a Vulkan shader reads a tensor through one descriptor of at most 4 GiB (maxStorageBufferRange)
        // and indexes it with 32 bits; laid out slot by slot, every bank spans the whole group, and on the desktop
        // (Dec 18, 8.2 GB group) the card faulted past 8 GB at the first borrowed step. So on Vulkan a group whose
        // striped span passes 4 GiB lends its first bank only (LLAMA_MOE_CACHE_GROUP_MAX_MIB, which splits groups, keeps it
        // under on such cards; this catches a run left too big). LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN=N (bytes) checks it on
        // any card, for tests.
        if (bw_dev >= 0 && (size_t) bw_dev < devices.size() && devices[bw_dev].buft != nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(devices[bw_dev].buft);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            const bool vk = (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0) ||
                            (getenv("LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN") != nullptr);
            const size_t span_max = getenv("LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN") ? (size_t) atoll(getenv("LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN")) : ((size_t) 4 << 30) - 1;
            if (vk && padded*(size_t) g.n_slots > span_max) {
                LLAMA_LOG_WARN("llama_moe_cache: borrowed reading lends the first bank only: laid out slot by slot a bank would span %.2f MiB, past what a Vulkan shader reads (%.2f MiB)\n",
                        padded*(double) g.n_slots/1048576.0, span_max/1048576.0);
                return { 0, 0 };
            }
        }
        if ((padded - slot)*8 > slot) {
            LLAMA_LOG_WARN("llama_moe_cache: borrowed reading lends the first bank only: a slot laid out slot by slot would need %zu bytes of padding on %zu\n", padded - slot, slot);
            return { 0, 0 };
        }
        return { padded, (padded - slot)*(size_t) g.n_slots };
    }

    void bw_unstripe() {
        for (auto & [t, nb] : bw_native) {
            t->nb[2] = nb[0];
            t->nb[3] = nb[1];
        }
        bw_native.clear();
        bw_striped = false;
    }

    void bw_stripe(ggml_backend_buffer_t buf, int32_t ig) {
        const size_t slot = bw_slot_bytes(ig).first;
        if (slot == 0) {
            return; // the 0048 layout
        }
        group & g = groups[ig];
        for (const ggml_tensor * bank : g.banks) {
            GGML_ASSERT(slot % ggml_type_size(bank->type) == 0); // 0052: a whole number of blocks for every kernel
        }
        // the banks were placed one after another from banks[0]; slot by slot they fill the same bytes
        device & d = devices[bw_dev];
        const size_t align = ggml_backend_buft_get_alignment(d.buft);
        for (size_t ip = 0; ip + 1 < g.banks.size(); ++ip) {
            if ((char *) g.banks[ip + 1]->data != (char *) g.banks[ip]->data + GGML_PAD(ggml_nbytes(g.banks[ip]), align)) {
                LLAMA_LOG_WARN("llama_moe_cache: borrowed reading lends the first bank only: the banks are not side by side\n");
                return;
            }
        }
        char * base = (char *) g.banks[0]->data;
        size_t at = 0;
        for (ggml_tensor * bank : g.banks) {
            const size_t nb2 = bank->nb[2];
            bw_native.push_back({ bank, { (size_t) bank->nb[2], (size_t) bank->nb[3] } });
            GGML_ASSERT((char *) bank->data >= base);
            bank->data  = base + at;
            bank->nb[2] = slot;
            bank->nb[3] = slot*bank->ne[2];
            at += nb2;
        }
        GGML_ASSERT((size_t) (g.banks.back()->ne[2] - 1)*slot + at <= ggml_backend_buffer_get_size(buf) - (size_t) (base - (char *) ggml_backend_buffer_get_base(buf)));
        // the views of the banks (the experts the graphs read) follow their bank's stride
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            for (ggml_tensor * bank : g.banks) {
                if (t->view_src == bank) {
                    bw_native.push_back({ t, { (size_t) t->nb[2], (size_t) t->nb[3] } });
                    t->nb[2] = slot;
                    t->nb[3] = slot*t->ne[2];
                }
            }
        }
        bw_striped = true;
    }

    // (re)makes the region with own bytes in front of the banks and puts the experts back; true if the region is there
    bool bw_setup(size_t own) {
        if (!bw_on) {
            return false;
        }
        device & d = devices[bw_dev];
        const size_t align = ggml_backend_buft_get_alignment(d.buft);
        own = GGML_PAD(std::max<size_t>(own, 1), align);
        if (bw_own > 0 && own <= bw_own) {
            return true;
        }
        const int64_t t0 = ggml_time_us();
        finish_fill();
        ggml_backend_synchronize(d.backend);
        size_t bytes = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src == nullptr) {
                bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(d.buft, t), align);
            }
            t->data   = nullptr;
            t->buffer = nullptr;
        }
        d.buf.reset();
        bw_unstripe();
        bytes = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src == nullptr) {
                bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(d.buft, t), align);
            }
        }
        size_t pad = 0; // 0052: room for the padded slots after each lent group's last bank
        for (int32_t ig : bw_order) {
            pad += GGML_PAD(bw_slot_bytes(ig).second, align);
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(d.buft, own + bytes + pad + align);
        if (buf == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: !!! borrowed reading NOT USED: no room for a region of %.2f MiB, the cache goes back as it was\n",
                (own + bytes)/1024.0/1024.0);
            bw_on = false;
            bw_own = 0;
            alloc_banks();
            upload_slots([&](int32_t id) { return devices[id].backend; });
            return false;
        }
        ggml_backend_buffer_clear(buf, 0); // the padding of the banks
        ggml_tallocr ta = ggml_tallocr_new(buf);
        ta.offset += own;
        // the lent groups' banks first, in order (0074), then everything else
        std::unordered_set<const ggml_tensor *> placed;
        for (int32_t ig : bw_order) {
            for (ggml_tensor * bank : groups[ig].banks) {
                GGML_ASSERT(ggml_tallocr_alloc(&ta, bank) == GGML_STATUS_SUCCESS);
                placed.insert(bank);
            }
            ta.offset += GGML_PAD(bw_slot_bytes(ig).second, align);
        }
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src == nullptr && placed.count(t) == 0) {
                GGML_ASSERT(ggml_tallocr_alloc(&ta, t) == GGML_STATUS_SUCCESS);
            }
        }
        for (int32_t ig : bw_order) {
            bw_stripe(buf, ig); // Lamplight 0051
        }
        if (bw_all && !bw_striped) {
            GGML_ABORT("MoE cache borrowed reading: LLAMA_MOE_CACHE_BORROW_ALL_GROUPS needs every group laid out slot by slot");
        }
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src != nullptr) {
                GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
            }
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        d.buf.reset(buf);
        d.buf_size = bytes;
        const group & g = groups[bw_g];
        const char * rbase = (const char *) ggml_backend_buffer_get_base(buf);
        bw_own  = (size_t) ((const char *) g.banks[0]->data - rbase);
        bw_lend = (size_t) g.n_slots*g.banks[0]->nb[2]; // striped: a slot of every bank
        if (bw_all) {
            for (int32_t ig : bw_order) {
                const group & gg = groups[ig];
                bw_start[ig] = (size_t) ((const char *) gg.banks[0]->data - rbase) - bw_own;
                bw_zero_lost[ig] = 0;
            }
            const group & gl = groups[bw_order.back()];
            bw_lend = bw_start[bw_order.back()] + (size_t) gl.n_slots*gl.banks[0]->nb[2];
        }
        const auto [up, n] = upload_slots([&](int32_t id) { return devices[id].backend; });
        LLAMA_LOG_INFO("llama_moe_cache: borrowed reading: region %.2f MiB = working memory %.2f MiB + cache %.2f MiB, up to %.2f MiB lent "
            "(%d slots%s); %zu experts put back in %.1f ms\n", ggml_backend_buffer_get_size(buf)/1024.0/1024.0,
            bw_own/1024.0/1024.0, bytes/1024.0/1024.0, bw_lend/1024.0/1024.0, bw_lent_slots_max(), bw_striped ? (pad > 0 ? ", every bank, laid out slot by slot, padded to whole blocks" : ", every bank, laid out slot by slot") : " of the first bank", n, (ggml_time_us() - t0)/1000.0);
        GGML_UNUSED(up);
        return true;
    }

    // Lamplight 0066: borrowing turned off again after the steps were measured, when it gives no bigger reading step
    // (and borrowed writing frees nothing): the region goes back to the plain banks, laid out as without borrowing (no
    // stripes, so runs of experts copy in one go again), and the same experts go back in the same slots.
    void bw_off() {
        if (!bw_on) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        device & d = devices[bw_dev];
        finish_fill();
        ggml_backend_synchronize(d.backend);
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            t->data   = nullptr;
            t->buffer = nullptr;
        }
        d.buf.reset();
        bw_unstripe();
        bw_on   = false;
        bw_own  = 0;
        bw_lend = 0;
        bw_rewarm_keys.clear();
        for (group & g : groups) {
            g.lru.lent_below = 0;
        }
        std::fill(bw_zero_lost.begin(), bw_zero_lost.end(), 0);
        alloc_banks();
        const auto [up, n] = upload_slots([&](int32_t id) { return devices[id].backend; });
        GGML_UNUSED(up);
        db_dirty = true;
        LLAMA_LOG_INFO("llama_moe_cache: borrowed reading off: it gives no bigger reading step here, so the cache stays whole and unstriped (%zu experts put back in %.1f ms)\n",
            n, (ggml_time_us() - t0)/1000.0);
    }

    // Lamplight 0056: rewarm. The experts a long read dropped go back, hottest first, into the slots left empty, in one
    // go when the first small batch (writing) comes, instead of one miss at a time over the next words. Lossless: the same
    // experts, the same words. LLAMA_MOE_CACHE_REWARM=0 turns it off.
    std::vector<std::pair<int32_t, int32_t>> bw_rewarm_keys; // group, key
    bool   bw_rewarm_on = true;
    size_t bw_rewarmed = 0, bw_rewarm_bytes = 0, bw_rewarms = 0;
    double bw_rewarm_ms = 0.0;

    void bw_rewarm(ggml_backend_t backend) {
        if (bw_rewarm_keys.empty()) {
            return;
        }
        std::vector<std::pair<int32_t, int32_t>> all;
        all.swap(bw_rewarm_keys);
        if (!bw_rewarm_on || !bw_on || bw_g < 0) {
            return;
        }
        ig_host(); // Lamplight 0375: rewarm fills the slots the card's plan (0366) sees as free, so start from its state
        for (int32_t ig : bw_order) {
            std::vector<int32_t> keys;
            for (const auto & [kg, key] : all) {
                if (kg == ig) {
                    keys.push_back(key);
                }
            }
            if (!keys.empty()) {
                bw_rewarm_group(backend, ig, keys);
            }
        }
    }

    void bw_rewarm_group(ggml_backend_t backend, int32_t ig, std::vector<int32_t> & keys) {
        const int64_t t0 = ggml_time_us();
        group & g = groups[ig];
        moe_cache_lru & lru = g.lru;
        auto heat = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
        std::sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) { return heat(a) > heat(b); });
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        std::vector<int32_t> free_slots;
        for (int32_t s = 0; s < g.n_slots; ++s) {
            if (lru.key_of[s] < 0) {
                free_slots.push_back(s);
            }
        }
        size_t n = 0, bytes = 0, fi = 0;
        for (int32_t key : keys) {
            if (fi >= free_slots.size()) {
                break;
            }
            const int32_t kl = lru.key_layer(key);
            const int32_t ke = lru.key_expert(key);
            if (lru.slot_map[kl] == nullptr || lru.slot_map[kl][ke] < g.n_slots) {
                continue; // already back, by a miss
            }
            const int32_t s = free_slots[fi++];
            for (size_t ip = 0; ip < layers[kl].experts.size(); ++ip) {
                const ggml_tensor * w = layers[kl].experts[ip];
                const size_t expert_size = w->nb[2];
                llama_grow_wait_ptr((const uint8_t *) w->data + (size_t) ke*expert_size, expert_size); // Lamplight 0299
                ggml_backend_tensor_set_async(backend, g.banks[ip], (const uint8_t *) w->data + (size_t) ke*expert_size, (size_t) s*g.banks[ip]->nb[2], expert_size);
                if (rf_on) {
                    rf_note(w, (const uint8_t *) w->data + (size_t) ke*expert_size, expert_size);
                }
                bytes += expert_size;
            }
            lru.slot_map[kl][ke] = s;
            lru.key_of[s] = key;
            lru.move(s, lru.class_of(key));
            lru.n_filled++;
            n++;
        }
        ggml_backend_synchronize(backend);
        db_dirty = true; // 0058: the doorbell's mirrors follow the slot maps
        bw_rewarmed += n;
        bw_rewarm_bytes += bytes;
        bw_rewarms++;
        bw_rewarm_ms += (ggml_time_us() - t0)/1000.0;
        LLAMA_LOG_INFO("llama_moe_cache: borrowed reading: rewarm put back %zu of %zu dropped experts (%.2f MiB) in %.1f ms before writing\n",
            n, keys.size(), bytes/1048576.0, (ggml_time_us() - t0)/1000.0);
    }

    // before a graph that uses peak bytes of the working memory: empty the slots it would run over
    void bw_before_graph(size_t peak) {
        // Lamplight 0063: a read's last step works out its last token alone in the last layer (one row), which the cache
        // takes as a small batch: its misses and rewarm must not land in the slots this graph's working memory runs over
        bw_cur_peak = peak;
        if (bw_on && bw_g >= 0) {
            for (int32_t ig : bw_order) {
                groups[ig].lru.lent_below = bw_lent_slots(ig, peak);
            }
        }
        if (bw_all && bw_own > 0) {
            bw_zero_restore(peak); // 0074: before this graph, if it leaves them alone
        }
        if (!bw_on || bw_own == 0 || peak <= bw_own) {
            return;
        }
        // lend what the reading step needs at its biggest right away (the attention grows as a read goes on), so the
        // experts move once per read, not a few more with every step
        // 0065: with borrowed writing, a short read (up to the own step) lends only what it needs, so a tool's answer of a
        // few hundred tokens doesn't empty the slots of a whole reading step
        if (bw_small == 0 || peak > bw_small) {
            peak = std::max(peak, std::min(bw_step, bw_own + bw_lend));
        }
        if (peak > bw_own + bw_lend) {
            GGML_ABORT("MoE cache borrowed reading: a graph needs %zu bytes of working memory, only %zu can be lent", peak, bw_own + bw_lend);
        }
        // Lamplight 0370 vk-lend-sync: on Vulkan, copies into the cache (0057's pinned ring, the misses of the last step,
        // read-ahead, the moves below) wait in an open compute context until the next submit, while the graph's inputs
        // are written at once. A copy still waiting for a slot this graph now borrows would land on top of the inputs
        // (positions, row ids) after they were set: the desktop runs lost the card in the first index-reading ops
        // (vk-lend7/8, the indexer's GET_ROWS/SET_ROWS). So the card finishes every queued copy before the inputs are
        // set. The software test (moe-borrow.py, processor) showed the same race: three same-words checks failed
        // without it and pass with it, so it is on for every card. LLAMA_MOE_CACHE_BORROW_SYNC=0 turns it off.
        const char * bsync = getenv("LLAMA_MOE_CACHE_BORROW_SYNC");
        const bool do_sync = bsync ? atoi(bsync) != 0 : true;
        if (do_sync && bw_dev >= 0 && (size_t) bw_dev < devices.size() && devices[bw_dev].backend) {
            ggml_backend_synchronize(devices[bw_dev].backend);
        }
        for (int32_t ig : bw_order) {
            const int32_t dead = bw_lent_slots(ig, peak);
            if (dead > 0) {
                bw_clear_group(ig, dead, peak);
            }
            if (bw_all && ig != bw_order.back() && peak - bw_own > bw_start[ig] + (size_t) groups[ig].n_slots*groups[ig].banks[0]->nb[2]) {
                bw_zero_lost[ig] = 1; // 0074: this graph runs over the group's zero slots
                if (n_zero > 0 && bw_small > 0 && bw_cur_peak <= bw_small) {
                    // a short graph may look up the cache (and its zero slots) while it lends: not expected (the first
                    // group is the biggest), so say it
                    LLAMA_LOG_WARN("llama_moe_cache: !!! borrowed reading: a short graph of %.2f MiB ran past group %d's slots\n", bw_cur_peak/1048576.0, ig);
                }
            }
        }
        if (do_sync && bw_dev >= 0 && (size_t) bw_dev < devices.size() && devices[bw_dev].backend) {
            ggml_backend_synchronize(devices[bw_dev].backend); // 0370: the moves out of the lent slots are done too
            if (!bw_sync_logged) {
                bw_sync_logged = true;
                LLAMA_LOG_INFO("llama_moe_cache: borrowed reading: the card finishes its queued copies before a borrowed step's inputs are set (Lamplight 0370)\n");
            }
        }
    }

    // Lamplight 0074: the slots of group ig a graph of peak bytes runs over
    int32_t bw_lent_slots(int32_t ig, size_t peak) const {
        if (peak <= bw_own) {
            return 0;
        }
        const group & g = groups[ig];
        const size_t nb2   = g.banks[0]->nb[2];
        const size_t start = bw_all ? bw_start[ig] : 0;
        const size_t over  = peak - bw_own;
        if (over <= start) {
            return 0;
        }
        return (int32_t) std::min<size_t>(g.n_slots, (over - start + nb2 - 1)/nb2);
    }

    int32_t bw_lent_slots_max() const {
        int32_t n = 0;
        for (int32_t ig : bw_order) {
            n += groups[ig].n_slots;
        }
        return n;
    }

    // the zero slots a graph ran over are set to zero again, once a graph leaves them alone
    void bw_zero_restore(size_t peak) {
        device & d = devices[bw_dev];
        bool synced = false;
        for (int32_t ig : bw_order) {
            if (!bw_zero_lost[ig]) {
                continue;
            }
            const group & g = groups[ig];
            const size_t nb2 = g.banks[0]->nb[2];
            const size_t zero_end = bw_start[ig] + (size_t) (g.n_slots + n_zero + 1)*nb2;
            if (peak > bw_own && peak - bw_own > bw_start[ig] + (size_t) g.n_slots*nb2) {
                continue; // this graph runs over them too
            }
            if (!synced) {
                ggml_backend_synchronize(d.backend); // the graph that ran over them is done
                synced = true;
            }
            ggml_tensor * z = bw_zero_view[ig];
            z->buffer = d.buf.get();
            z->data   = (char *) g.banks[0]->data + (size_t) g.n_slots*nb2;
            GGML_ASSERT((size_t) ((char *) z->data - (char *) ggml_backend_buffer_get_base(d.buf.get())) + ggml_nbytes(z) <= bw_own + zero_end);
            if (!bw_zero_test_skip) { // the test's way to see that a lost zero slot shows in the words
                ggml_backend_tensor_memset(z, 0, 0, ggml_nbytes(z));
            }
            bw_zero_lost[ig] = 0;
            bw_zero_sets++;
            LLAMA_LOG_INFO("llama_moe_cache: borrowed reading: the zero slots of group %d a read ran over are zero again (%zu times)\n", ig, bw_zero_sets);
        }
        if (synced) {
            db_dirty = true; // 0058: the doorbell's mirrors are made again
        }
    }

    // empty the first dead slots of group ig: their hot experts move card to card into colder slots further on
    void bw_clear_group(int32_t ig, int32_t dead, size_t peak) {
        ig_host(); // Lamplight 0375: the card's plan (0366) may hold a newer state; clear that one, not a stale copy
        group & g = groups[ig];
        moe_cache_lru & lru = g.lru;
        std::vector<int32_t> src;
        for (int32_t s = 0; s < dead; ++s) {
            if (lru.key_of[s] >= 0) {
                src.push_back(s);
            }
        }
        if (src.empty()) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        device & d = devices[bw_dev];
        ggml_backend_synchronize(d.backend); // nothing may still read the slots that are moved over
        auto heat = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
        // the hottest first, into the coldest slots past the lent ones (empty ones first)
        std::sort(src.begin(), src.end(), [&](int32_t a, int32_t b) { return heat(lru.key_of[a]) > heat(lru.key_of[b]); });
        std::vector<int32_t> dst;
        for (int32_t s = dead; s < g.n_slots; ++s) {
            dst.push_back(s);
        }
        std::sort(dst.begin(), dst.end(), [&](int32_t a, int32_t b) {
            const int32_t ka = lru.key_of[a];
            const int32_t kb = lru.key_of[b];
            if ((ka < 0) != (kb < 0)) {
                return ka < 0;
            }
            return ka >= 0 && heat(ka) < heat(kb);
        });
        char * base = (char *) ggml_backend_buffer_get_base(d.buf.get());
        size_t moved = 0, dropped = 0;
        size_t it = 0;
        for (int32_t s : src) {
            const int32_t key = lru.key_of[s];
            const int32_t t   = it < dst.size() ? dst[it] : -1;
            if (t >= 0 && (lru.key_of[t] < 0 || heat(lru.key_of[t]) < heat(key))) {
                it++;
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const ggml_tensor * bank = g.banks[ip];
                    ggml_tensor * a = bw_views[ig][ip].first;
                    ggml_tensor * b = bw_views[ig][ip].second;
                    a->buffer = d.buf.get();
                    b->buffer = d.buf.get();
                    a->data   = (char *) bank->data + (size_t) s*bank->nb[2];
                    b->data   = (char *) bank->data + (size_t) t*bank->nb[2];
                    GGML_ASSERT((char *) a->data >= base && (char *) b->data >= base);
                    ggml_backend_tensor_copy(a, b);
                }
                const int32_t tk = lru.key_of[t];
                if (tk >= 0) {
                    lru.slot_map[lru.key_layer(tk)][lru.key_expert(tk)] = lru.empty;
                    lru.n_filled--;
                }
                lru.key_of[t] = key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = t;
                lru.move(t, lru.class_of(key));
                moved++;
            } else {
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = lru.empty;
                lru.n_filled--;
                dropped++;
                bw_rewarm_keys.push_back({ ig, key }); // 0056: put back before the first written word
            }
            lru.key_of[s] = -1;
            lru.move_head(s, 0);
        }
        db_dirty = true; // 0058: the doorbell's mirrors follow the slot maps
        bw_moved   += moved;
        bw_dropped += dropped;
        bw_clears++;
        LLAMA_LOG_INFO("llama_moe_cache: borrowed reading: %.2f MiB lent (%d slots%s): %zu experts moved on the card, %zu dropped, in %.1f ms\n",
            (peak - bw_own)/1024.0/1024.0, dead, bw_all ? (std::string(" of group ") + std::to_string(ig)).c_str() : "", moved, dropped, (ggml_time_us() - t0)/1000.0);
    }

    bool lend() {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        la_drain();
        finish_fill();
        db_lost();
        if (lent) {
            return false;
        }
        size_t bytes = 0;
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
                bytes += d.buf_size;
                d.buf.reset();
            }
        }
        lent = true;
        LLAMA_LOG_INFO("llama_moe_cache: lent %.2f MiB of the cache to prompt reading\n", bytes/1024.0/1024.0);
        return true;
    }

    // allocate the banks again (empty); the caller uploads what the slots held
    void alloc_banks() {
        // Lamplight 0069: the zones were empty slots, and the slots are made again
        ip_active = false;
        for (size_t ig = 0; ig < ip_zone.size(); ++ig) {
            ip_zone[ig].clear();
            ip_dropped[ig].clear();
        }
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, false, "MoE cache");
            ggml_backend_buffer_clear(d.buf.get(), 0); // the zero slots and the padding
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
        }
    }

    // the same experts go back in the same slots, so the cache is as it was before the read
    // backend_of(device index) gives the backend whose stream does the uploads; returns the bytes and experts uploaded
    template <typename F>
    std::pair<size_t, size_t> upload_slots(F backend_of) {
        ig_host(); // Lamplight 0375: the slots as the card's plan (0366) left them
        size_t bytes = 0;
        size_t n = 0;
        for (group & g : groups) {
            ggml_backend_t backend = backend_of(g.id);
            for (int32_t s = 0; s < g.n_slots;) {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    s++;
                    continue;
                }
                const int32_t kl = g.lru.key_layer(key);
                const int32_t ke = g.lru.key_expert(key);
                // consecutive experts of a layer in consecutive slots go up together
                int32_t c = 1;
                while (!striped(g.banks[0], layers[kl].experts[0]) && s + c < g.n_slots && g.lru.key_of[s + c] == key + c && g.lru.key_layer(key + c) == kl) {
                    c++;
                }
                for (size_t ip = 0; ip < layers[kl].experts.size(); ++ip) {
                    const ggml_tensor * w = layers[kl].experts[ip];
                    const size_t expert_size = w->nb[2];
                    llama_grow_wait_ptr((const uint8_t *) w->data + (size_t) ke*expert_size, (size_t) c*expert_size); // Lamplight 0299
                    ggml_backend_tensor_set_async(backend, g.banks[ip], (const uint8_t *) w->data + (size_t) ke*expert_size, (size_t) s*g.banks[ip]->nb[2], (size_t) c*expert_size);
                    bytes += (size_t) c*expert_size;
                }
                n += c;
                s += c;
            }
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (devices[id].buf) {
                ggml_backend_synchronize(backend_of((int32_t) id));
            }
        }
        return { bytes, n };
    }

    void restore() {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        if (!lent) {
            return;
        }
        db_dirty = true;
        const int64_t t0 = ggml_time_us();
        alloc_banks();
        lent = false;
        const auto [bytes, n] = upload_slots([&](int32_t id) { return devices[id].backend; });
        LLAMA_LOG_INFO("llama_moe_cache: cache back from prompt reading: %zu experts (%.2f MiB) uploaded again in %.1f ms\n",
            n, bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
    }

    // Lamplight 0023: allocate the banks now, upload behind the writing; the cache stays out of use until finish_fill()
    // returns false (and does what restore() does) if a second stream can't be made
    bool restore_behind() {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        if (!lent) {
            return true;
        }
        if (fill_backends.empty()) {
            for (device & d : devices) {
                ggml_backend_t b = ggml_backend_dev_init(ggml_backend_get_device(d.backend), nullptr);
                if (b == nullptr) {
                    for (ggml_backend_t f : fill_backends) {
                        ggml_backend_free(f);
                    }
                    fill_backends.clear();
                    LLAMA_LOG_WARN("llama_moe_cache: no second stream for the refill, the cache goes back before writing\n");
                    restore();
                    return false;
                }
                fill_backends.push_back(b);
            }
        }
        const int64_t t0 = ggml_time_us();
        alloc_banks();
        db_dirty  = true;
        lent      = false;
        filling   = true;
        fill_done = false;
        filler = std::thread([this, t0]() {
            const auto [bytes, n] = upload_slots([&](int32_t id) { return fill_backends[id]; });
            LLAMA_LOG_INFO("llama_moe_cache: cache back from prompt reading: %zu experts (%.2f MiB) uploaded again behind the writing in %.1f ms\n",
                n, bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
            fill_done = true;
        });
        return true;
    }

    // waits for the refill, if one is running, and puts the cache back in use; returns how long it waited, in us
    int64_t finish_fill() {
        if (!filling) {
            return 0;
        }
        const int64_t t0 = ggml_time_us();
        const bool was_done = fill_done;
        if (filler.joinable()) {
            filler.join();
        }
        filling = false;
        const int64_t waited = was_done ? 0 : ggml_time_us() - t0;
        LLAMA_LOG_INFO("llama_moe_cache: cache in use again (waited %.1f ms for the refill)\n", waited/1000.0);
        return waited;
    }

    // Lamplight 0024: switch the banks to whole layers for a long read; returns the number of resident layers
    int32_t begin_read_layout() {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        la_drain();
        db_lost();
        if (reading || lent || filling) {
            return 0;
        }
        const int64_t t0 = ggml_time_us();
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
            }
        }
        saved_key_of.assign(groups.size(), {});
        saved_slot_map.assign(layers.size(), {});
        resident.assign(layers.size(), false);
        int32_t n_res = 0;
        size_t bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            saved_key_of[ig] = g.lru.key_of;
            const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
            int32_t base = 0;
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                if (l.slot_map == nullptr) {
                    continue;
                }
                if (g.lru.P(il) != il) {
                    // 0091: the same entries as its physical layer, saved, placed and put back there
                    resident[il] = resident[g.lru.P(il)];
                    continue;
                }
                int32_t * map = (int32_t *) l.slot_map->data;
                saved_slot_map[il].assign(map, map + l.slot_map->ne[1]);
                if (base + n_exp > g.n_slots) {
                    continue; // no room: this layer reads the stock way (host experts uploaded per batch)
                }
                for (int32_t e = 0; e < n_exp; ++e) {
                    map[e] = base + e;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    llama_grow_wait_ptr(w->data, ggml_nbytes(w)); // Lamplight 0299
                    ggml_backend_tensor_set_async(devices[g.id].backend, g.banks[ip], w->data, (size_t) base*w->nb[2], (size_t) n_exp*w->nb[2]);
                    bytes += (size_t) n_exp*w->nb[2];
                }
                resident[il] = true;
                base += n_exp;
                n_res++;
            }
        }
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
            }
        }
        reading = true;
        LLAMA_LOG_INFO("llama_moe_cache: read layout: %d whole layers on the card (%.2f MiB) in %.1f ms\n",
            n_res, bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
        return n_res;
    }

    // back to the hot experts: the saved placement, uploaded again
    void end_read_layout() {
        ig_host(); // Lamplight 0366: the host reads or changes the cache's state
        if (!reading) {
            return;
        }
        db_dirty = true;
        const int64_t t0 = ggml_time_us();
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].lru.key_of = saved_key_of[ig];
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!saved_slot_map[il].empty()) {
                std::copy(saved_slot_map[il].begin(), saved_slot_map[il].end(), (int32_t *) layers[il].slot_map->data);
            }
        }
        reading = false;
        const auto [bytes, n] = upload_slots([&](int32_t id) { return devices[id].backend; });
        LLAMA_LOG_INFO("llama_moe_cache: hot experts back after the read layout: %zu experts (%.2f MiB) in %.1f ms\n",
            n, bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0);
    }

    void log_stats(bool last = false) const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (lf_mode) { // Lamplight 0107
            size_t pr = 0, de = 0;
            for (const group & g : groups) {
                pr += g.lru.lf_promoted;
                de += g.lru.lf_demoted;
            }
            LLAMA_LOG_INFO("llama_moe_cache: LFRU order: card %zu moved to protected, %zu back to probation; RAM cache %zu protected, %zu back\n",
                pr, de, rc_lf_promoted, rc_lf_demoted);
        }
        if (ig_on) { // Lamplight 0366
            LLAMA_LOG_INFO("llama_moe_cache: planned inside the graph: %zu hits, %zu misses; the state went to the card %zu times and back %zu times\n",
                ig_dev_hits, ig_dev_misses, ig_syncs_up, ig_syncs_down);
        }
        if (ra_on) { // Lamplight 0351
            LLAMA_LOG_INFO("llama_moe_cache: routed ahead: %zu lookups, %zu experts uploaded behind the mixer (%.2f MiB)\n",
                ra_n_calls, ra_n_up, ra_bytes/1024.0/1024.0);
        }
        if (la_n_drive_skipped > 0) { // Lamplight 0389
            LLAMA_LOG_INFO("llama_moe_cache: guessed ahead: %zu experts on the drive alone left to the drive tier\n", la_n_drive_skipped);
        }
        if (la_max > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: looked ahead: %zu experts uploaded ahead (%.2f MiB), %zu of them used (%.1f%%)\n",
                la_n_up, la_bytes/1024.0/1024.0, la_n_used, la_n_up > 0 ? 100.0*la_n_used/la_n_up : 0.0);
            if (la_nd > 1) { // Lamplight 0106
                for (int32_t di = 0; di < la_nd; ++di) {
                    LLAMA_LOG_INFO("llama_moe_cache: looked ahead %d layer(s): %zu experts uploaded ahead, %zu of them used (%.1f%%)\n",
                        la_depth[di], la_n_up_d[di], la_n_used_d[di], la_n_up_d[di] > 0 ? 100.0*la_n_used_d[di]/la_n_up_d[di] : 0.0);
                }
                if (la_n_skipped_busy > 0) {
                    LLAMA_LOG_INFO("llama_moe_cache: looked ahead: %zu times a guess waited, a quarter of the slots were going up already\n", la_n_skipped_busy);
                }
            }
            ll_log();
        }
        if (sp_mode != SP_OFF) {
            LLAMA_LOG_INFO("llama_moe_cache: stood in (%s, at most %d a layer a word): %zu stand-ins in %zu of %lld words, %zu misses copied as before while writing, most %d in a layer for a word\n",
                sp_name(sp_mode), sp_max, sp_n, sp_words + (sp_cur_n > 0), (long long) (sp_word + (sp_last >= 0)), sp_copied, std::max(sp_most_layer, sp_cur_layer));
            if (rf_on) {
                LLAMA_LOG_INFO("llama_moe_cache: RAM floor %.0f MiB: engaged %zu times, %.2f MiB of expert pages given back, %zu working set trims, lowest free %zu MiB\n",
                    rf_floor/1048576.0, rf_engaged, rf_trimmed/1048576.0, rf_ws_trims, rf_min_mib == SIZE_MAX ? (size_t) 0 : rf_min_mib);
            }
            if (sp_mode == SP_DRIVE) {
                std::lock_guard<std::mutex> lock(sd_mutex);
                LLAMA_LOG_INFO("llama_moe_cache: drive stand-ins: %zu misses on the drive alone, %zu stood in (%zu of them by an expert in RAM), %zu background reads done (%.2f MiB), %zu waiting, %zu not queued (queue full)\n",
                    sd_drive_only, sp_n, sd_from_ram, sd_warm_done, sd_warm_bytes.load()/1048576.0, sd_q.size(), sd_warm_dropped);
            }
        }
        standin_log(); // Lamplight 0608
        if (learn_every > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: learned while writing: %zu experts came in\n", n_learned);
        }
        if (db_on) {
            LLAMA_LOG_INFO("llama_moe_cache: doorbell: %zu rings, %zu with processor work, %zu misses brought in a word later (%zu went up, %.2f MiB)\n",
                db_rings, db_rings_cpu, db_deferred, db_up, db_up_bytes/1024.0/1024.0);
        }
        log("ubatch  > 8", stats_large);
        log("prompts read with misses on the CPU", stats_read);
        if (dr_on) {
            LLAMA_LOG_INFO("llama_moe_cache: drive tier: %zu runs read from the drive (%.2f MiB, %.0f MiB/s while reading), %zu misses were in RAM, %zu ring waits\n",
                dr_n, dr_bytes/1048576.0, dr_us > 0 ? dr_bytes/1048576.0/(dr_us/1e6) : 0.0, dr_ram, dr_waits);
            if (dr_lc_n > 0 || dr_lc_map > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: drive tier: layer copies read %zu runs from the drive (%.2f MiB), %.2f MiB were in RAM\n",
                    dr_lc_n, dr_lc_bytes/1048576.0, dr_lc_map/1048576.0);
            }
        }
        if (rc_on) {
            LLAMA_LOG_INFO("llama_moe_cache: RAM cache: %zu misses came from it (%.2f MiB not read from the drive), %zu read from the drive into it, "
                "%zu copied in from the map, %zu passed by (full), %zu from the start fill\n", rc_hits, rc_hit_bytes/1048576.0, rc_from_drive,
                rc_from_map, rc_full, rc_prefilled);
            if (dt_on()) {
                LLAMA_LOG_INFO("llama_moe_cache: map pages given back: %.2f MiB of experts (%zu right after a copy into the RAM cache), "
                    "free RAM ran short %zu times, %zu times that was enough\n", dt_bytes/1048576.0, dt_copied, dt_times, dt_saved);
            }
            // Lamplight 0394: only when it gave back again since the last report, and at the end (npc run 1o printed it
            // 287 times, once per running report)
            if (rp_times > 0 && (rp_times != rp_logged || last)) {
                rp_logged = rp_times;
                LLAMA_LOG_WARN("llama_moe_cache: RAM cache gave %.0f MiB back mid-step in %zu turns (free RAM under %lld MiB)\n",
                    rp_freed/1048576.0, rp_times, (long long) rp_line_mib - 256);
            }
        }
        if (tl_on) {
            LLAMA_LOG_INFO("llama_moe_cache: the shelf: %zu experts put on it, %zu came back from it on the card (%.2f MiB not uploaded), "
                "%zu read from it by large batches (%zu by in-place long reads), %zu forgotten in %zu take-backs\n", tl_saved, tl_hits, tl_hit_bytes/1024.0/1024.0,
                tl_read_hits, tl_ip_hits, tl_forgot, tl_takes);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (sl_losses > sl_logged) { // Lamplight 0511; 0513: only when it changed
            sl_logged = sl_losses;
            LLAMA_LOG_INFO("llama_moe_cache: the slots in the working memory: emptied %zu times by bigger steps, %zu experts gone\n", sl_losses, sl_lost);
        }
        if (ip_reads > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: in-place long reads: %zu reads, %zu experts read where they sit, %zu uploaded (%.2f MiB), "
                "zone up to %zu slots, %zu experts put back before writing in %.1f ms\n", ip_reads, ip_hits, ip_misses, ip_bytes/1048576.0,
                ip_zone_slots, ip_back, ip_back_us/1000.0);
        }
        if (ip_stops > 0) {
            // Lamplight 0110: the stop meter (the scheduler's own queueing after each call is not in it)
            const double span = ip_span_us > 0 ? (double) ip_span_us : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: long reads' stops: %zu layer stops, the card waited for the host %.1f ms (%.0f us a stop, %.1f%% of %.1f ms read), "
                "uploads queued in line %.1f ms (%.1f%%)\n", ip_stops, ip_stop_us/1000.0, (double) ip_stop_us/ip_stops,
                span > 0 ? 100.0*ip_stop_us/span : 0.0, span/1000.0, ip_upload_us/1000.0, span > 0 ? 100.0*ip_upload_us/span : 0.0);
        }
        if (ia_on) {
            LLAMA_LOG_INFO("llama_moe_cache: read ahead: %zu layers sent ahead, %zu experts (%.2f MiB, %zu parts from the RAM cache), "
                "%zu used, %zu groups too small for two halves, %.1f ms waited\n", ia_layers, ia_sent, ia_bytes/1048576.0, ia_from_ram,
                ia_used, ia_single, ia_wait_us/1000.0);
        }
    }
};

// Lamplight 0106 (LLAMA_MOE_LOOKAHEAD_LEARN=1): the learned look-ahead, after Strata-HotRod (MIT,
// github sangharshadhyeta/Strata-HotRod: "the router's own score plus a small correction learned live from the real
// routing", with a contest against the plain router). Adapted from it: rnd() (its la_rand_pm), the seeding, the AdamW
// step and most of its settings (src/kernels/cuda/native_router.cu; notice in licenses/LICENSE-strata-hotrod, 0642). The
// rest is written for this cache: one rank (LLAMA_MOE_LOOKAHEAD_RANK, default 8) instead of HotRod's three, learned on
// the processor instead of the card, from the picks (a softmax over the guess's scores towards the picked experts)
// instead of the router's top 32. It only moves which experts go up ahead, never which are used, so the words cannot
// change.
struct llama_moe_cache::impl::la_learner {
    int32_t n_embd = 0, n_exp = 0, r = 0, nd = 0, n_layer = 0;
    int32_t depth[3] = { 0, 0, 0 };
    static constexpr float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 1e-4f;
    static constexpr float decay = 0.995f;   // the contest's window, about 200 words
    int64_t min_words = 200; // words a pair learns from before it may lead (LLAMA_MOE_LOOKAHEAD_LEARN_MIN, for tests)
    int64_t every = 32;      // words between snapshots sent to the card

    struct pair {
        std::vector<float> A, B, mA, vA, mB, vB; // A [r, n_embd], B [n_exp, r]
        int64_t t = 0;
        double hp = 0.0, hl = 0.0;                // the contest: decayed hits of the plain router and of the learned guess
        bool lead = false;                        // the card's guess has the correction (else B is 0 there)
        bool ready = false;                       // a snapshot waits for the card
        std::vector<float> rA, rB;                // the snapshot
        std::vector<float> upA, upB;              // what was last sent (kept until the next send, after a sync)
        size_t n_plain = 0, n_learn = 0, n_card = 0, n_picks = 0, n_words = 0;
    };
    std::vector<pair> st; // [n_layer*nd]

    struct sample {
        int32_t s, di;
        std::vector<float> x, plain;
        std::vector<int32_t> picks;
    };
    std::deque<sample> q;
    std::mutex qm;   // the queue
    std::mutex sm;   // the pairs' learned state
    std::condition_variable cv;
    bool stop = false;
    size_t dropped = 0;
    std::thread th;

    // from Strata-HotRod's la_rand_pm (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors, Copyright (c) 2026
    // Sangharsh Adhyeta and Strata-HotRod contributors; licenses/LICENSE-strata-hotrod)
    static float rnd(uint64_t key) {
        key ^= key >> 33; key *= 0xff51afd7ed558ccdULL; key ^= key >> 33; key *= 0xc4ceb9fe1a85ec53ULL; key ^= key >> 33;
        return 2.0f*(float) (key >> 40)*(1.0f/16777216.0f) - 1.0f;
    }

    void init() {
        st.resize((size_t) n_layer*nd);
        const float sa = std::sqrt(3.0f/(float) n_embd);
        for (size_t i = 0; i < st.size(); ++i) {
            pair & p = st[i];
            p.A.resize((size_t) r*n_embd);
            for (size_t j = 0; j < p.A.size(); ++j) {
                p.A[j] = sa*rnd(i*0x9E3779B97F4A7C15ULL + j + 1);
            }
            p.B.assign((size_t) n_exp*r, 0.0f); // starts as the plain router
            p.mA.assign(p.A.size(), 0.0f); p.vA.assign(p.A.size(), 0.0f);
            p.mB.assign(p.B.size(), 0.0f); p.vB.assign(p.B.size(), 0.0f);
        }
        th = std::thread([this] { run(); });
    }

    void push(sample && s) {
        {
            std::lock_guard<std::mutex> lock(qm);
            if (q.size() >= 1024) {
                q.pop_front(); // the learner is behind: the oldest word goes
                dropped++;
            }
            q.push_back(std::move(s));
        }
        cv.notify_one();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(qm);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }

    // how many of the picks are in the top |picks| of v
    static size_t hits(const std::vector<float> & v, const std::vector<int32_t> & picks, std::vector<int32_t> & order) {
        const size_t k = std::min(picks.size(), v.size());
        order.resize(v.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
        size_t h = 0;
        for (size_t i = 0; i < k; ++i) {
            h += std::find(picks.begin(), picks.end(), order[i]) != picks.end();
        }
        return h;
    }

    // AdamW, after Strata-HotRod's la_adam (see rnd)
    static void adam(std::vector<float> & w, std::vector<float> & m, std::vector<float> & v, const std::vector<float> & g, float c1, float c2) {
        for (size_t i = 0; i < w.size(); ++i) {
            m[i] = b1*m[i] + (1.0f - b1)*g[i];
            v[i] = b2*v[i] + (1.0f - b2)*g[i]*g[i];
            w[i] -= lr*((m[i]/c1)/(std::sqrt(v[i]/c2) + eps) + wd*w[i]);
        }
    }

    void learn(const sample & s) {
        std::lock_guard<std::mutex> lock(sm);
        pair & p = st[(size_t) s.s*nd + s.di];
        std::vector<float> u(r, 0.0f), pred(s.plain), g(n_exp), gA((size_t) r*n_embd), gB((size_t) n_exp*r), du(r, 0.0f);
        std::vector<int32_t> order;
        for (int32_t j = 0; j < r; ++j) {
            const float * a = p.A.data() + (size_t) j*n_embd;
            float acc = 0.0f;
            for (int32_t h = 0; h < n_embd; ++h) {
                acc += a[h]*s.x[h];
            }
            u[j] = acc;
        }
        for (int32_t e = 0; e < n_exp; ++e) {
            const float * b = p.B.data() + (size_t) e*r;
            for (int32_t j = 0; j < r; ++j) {
                pred[e] += b[j]*u[j];
            }
        }
        // the contest is scored before this word is learned from
        const size_t h_plain = hits(s.plain, s.picks, order);
        const size_t h_learn = hits(pred, s.picks, order);
        p.hp = decay*p.hp + h_plain;
        p.hl = decay*p.hl + h_learn;
        p.n_plain += h_plain;
        p.n_learn += h_learn;
        p.n_card  += p.lead ? h_learn : h_plain;
        p.n_picks += s.picks.size();
        p.n_words++;
        // a softmax over the guess's scores, towards the picks
        float mx = -INFINITY;
        for (float v : pred) {
            mx = std::max(mx, v);
        }
        double z = 0.0;
        for (int32_t e = 0; e < n_exp; ++e) {
            g[e] = std::exp(pred[e] - mx);
            z += g[e];
        }
        for (int32_t e = 0; e < n_exp; ++e) {
            g[e] = (float) (g[e]/z);
        }
        for (int32_t e : s.picks) {
            if (e >= 0 && e < n_exp) {
                g[e] -= 1.0f/(float) s.picks.size();
            }
        }
        for (int32_t e = 0; e < n_exp; ++e) {
            const float * b = p.B.data() + (size_t) e*r;
            float * gb = gB.data() + (size_t) e*r;
            for (int32_t j = 0; j < r; ++j) {
                gb[j] = g[e]*u[j];
                du[j] += b[j]*g[e];
            }
        }
        for (int32_t j = 0; j < r; ++j) {
            float * ga = gA.data() + (size_t) j*n_embd;
            for (int32_t h = 0; h < n_embd; ++h) {
                ga[h] = du[j]*s.x[h];
            }
        }
        p.t++;
        const float c1 = 1.0f - std::pow(b1, (float) p.t), c2 = 1.0f - std::pow(b2, (float) p.t);
        adam(p.A, p.mA, p.vA, gA, c1, c2);
        adam(p.B, p.mB, p.vB, gB, c1, c2);
        // the card's guess follows the contest's winner
        const bool lead = p.t >= min_words && (p.lead ? p.hl >= p.hp : p.hl > 1.01*p.hp);
        if (lead != p.lead || (lead && p.t % every == 0)) {
            p.lead  = lead;
            p.rA    = p.A;
            p.rB    = lead ? p.B : std::vector<float>(p.B.size(), 0.0f);
            p.ready = true;
        }
    }

    void run() {
        for (;;) {
            sample s;
            {
                std::unique_lock<std::mutex> lock(qm);
                cv.wait(lock, [&] { return stop || !q.empty(); });
                if (stop) {
                    return;
                }
                s = std::move(q.front());
                q.pop_front();
            }
            learn(s);
        }
    }

    // a snapshot for source s, depth di, if one waits and the learner is not busy with it (never waits)
    bool take(int32_t s, int32_t di, const float ** a, const float ** b) {
        std::unique_lock<std::mutex> lock(sm, std::try_to_lock);
        if (!lock.owns_lock()) {
            return false;
        }
        pair & p = st[(size_t) s*nd + di];
        if (!p.ready) {
            return false;
        }
        p.upA.swap(p.rA);
        p.upB.swap(p.rB);
        p.ready = false;
        *a = p.upA.data();
        *b = p.upB.data();
        return true;
    }
};

size_t llama_moe_cache::impl::ll_bytes(const llama_model & model, const group & g, ggml_backend_buffer_type_t buft) const {
    const size_t al = ggml_backend_buft_get_alignment(buft);
    const size_t n_embd = model.hparams.n_embd, n_exp = g.ref[0]->ne[2];
    const size_t per = la_nd*(GGML_PAD(n_embd*ll_rank*4, al) + GGML_PAD(ll_rank*n_exp*4, al) + GGML_PAD(n_exp*4, al)) + GGML_PAD(n_embd*4, al);
    return per*g.layers.size();
}

void llama_moe_cache::impl::ll_init(const llama_model & model) {
    int32_t n_exp = 0;
    for (const group & g : groups) {
        if (g.n_slots > 0) {
            n_exp = std::max<int32_t>(n_exp, (int32_t) g.ref[0]->ne[2]);
        }
    }
    if (n_exp == 0) {
        return;
    }
    ll = new la_learner();
    ll->n_embd  = (int32_t) model.hparams.n_embd;
    ll->n_exp   = n_exp;
    ll->r       = ll_rank;
    ll->nd      = la_nd;
    ll->n_layer = (int32_t) layers.size();
    for (int32_t di = 0; di < la_nd; ++di) {
        ll->depth[di] = la_depth[di];
    }
    if (const char * mw = getenv("LLAMA_MOE_LOOKAHEAD_LEARN_MIN"); mw != nullptr && atoi(mw) > 0) {
        ll->min_words = atoi(mw);
        ll->every     = std::max<int64_t>(1, std::min<int64_t>(32, ll->min_words/4));
    }
    ll->init();
    ll_srcs.assign(layers.size(), ll_src());
    LLAMA_LOG_INFO("llama_moe_cache: the look-ahead learns while writing (rank %d, %.2f MiB on the card): each guess is the router plus a correction learned from the picks, used where it guesses better\n",
        ll_rank, [&] { size_t b = 0; for (const group & g : groups) { if (g.n_slots > 0) b += ll_bytes(model, g, devices[g.id].buft); } return b/1048576.0; }());
}

void llama_moe_cache::impl::ll_stop() {
    if (ll != nullptr) {
        ll->shutdown();
    }
}

void llama_moe_cache::impl::ll_shutdown() {
    if (ll != nullptr) {
        ll->shutdown();
        delete ll;
        ll = nullptr;
    }
}

// in layer il's copy callback, before the sync: what layer il's graph copied for the learner (one-word batches only)
void llama_moe_cache::impl::ll_read(ggml_backend_t backend, int32_t il, int64_t n_tok) {
    if (n_tok != 1 || il < 0 || il >= (int32_t) ll_srcs.size()) {
        return;
    }
    if (il <= ll_last_il) {
        ll_word++;
    }
    ll_last_il = il;
    ll_src & s = ll_srcs[il];
    s.word = ll_word;
    bool any = false;
    for (int32_t di = 0; di < la_nd; ++di) {
        s.valid[di] = false;
        llama_moe_cache::guess_learn gl;
        if (get_guess_learn(il, di, 1, &gl) && gl.plain != nullptr && gl.x != nullptr && la_next(il, backend, di) >= 0) {
            s.plain[di].resize(ggml_nelements(gl.plain));
            ggml_backend_tensor_get_async(backend, gl.plain, s.plain[di].data(), 0, ggml_nbytes(gl.plain));
            s.valid[di] = true;
            any = true;
        }
    }
    if (any) {
        s.x.resize(ggml_nelements(layers[il].ll_x));
        ggml_backend_tensor_get_async(backend, layers[il].ll_x, s.x.data(), 0, ggml_nbytes(layers[il].ll_x));
    }
}

// after the sync: layer il's picks finish the samples of the layers that guessed it, and layer il's new corrections go up
void llama_moe_cache::impl::ll_after_sync(ggml_backend_t backend, int32_t il, int64_t n_tok, const int32_t * picks, int32_t n_used) {
    if (n_tok != 1 || il < 0 || il >= (int32_t) ll_srcs.size()) {
        return;
    }
    for (int32_t di = 0; di < la_nd; ++di) {
        const int32_t s = il - la_depth[di];
        if (s < 0 || ll_srcs[s].word != ll_word || !ll_srcs[s].valid[di] || (int32_t) ll_srcs[s].plain[di].size() != ll->n_exp) {
            continue;
        }
        ll_srcs[s].valid[di] = false;
        la_learner::sample smp;
        smp.s = s;
        smp.di = di;
        smp.x = ll_srcs[s].x;
        smp.plain = ll_srcs[s].plain[di];
        smp.picks.assign(picks, picks + n_used);
        ll->push(std::move(smp));
    }
    // the card read this layer's corrections for this word already (they sit before the sync); the next word reads these
    for (int32_t di = 0; di < la_nd; ++di) {
        const float * a = nullptr;
        const float * b = nullptr;
        if (layers[il].ll_a[di] != nullptr && ll->take(il, di, &a, &b)) {
            ggml_backend_tensor_set_async(backend, layers[il].ll_a[di], a, 0, ggml_nbytes(layers[il].ll_a[di]));
            ggml_backend_tensor_set_async(backend, layers[il].ll_b[di], b, 0, ggml_nbytes(layers[il].ll_b[di]));
        }
    }
}

void llama_moe_cache::impl::ll_log() const {
    if (ll == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(ll->sm);
    for (int32_t di = 0; di < la_nd; ++di) {
        size_t np = 0, nl = 0, nc = 0, nk = 0, nw = 0, n_lead = 0, n_pairs = 0;
        for (int32_t s = 0; s < ll->n_layer; ++s) {
            const la_learner::pair & p = ll->st[(size_t) s*la_nd + di];
            if (p.n_words == 0) {
                continue;
            }
            n_pairs++;
            n_lead += p.lead;
            np += p.n_plain; nl += p.n_learn; nc += p.n_card; nk += p.n_picks; nw += p.n_words;
        }
        if (nk == 0) {
            continue;
        }
        LLAMA_LOG_INFO("llama_moe_cache: learned look-ahead %d layer(s): %zu words learned from, picks guessed: plain router %.1f%%, learned %.1f%%, on the card %.1f%%; learned leads in %zu of %zu layers\n",
            la_depth[di], nw, 100.0*np/nk, 100.0*nl/nk, 100.0*nc/nk, n_lead, n_pairs);
    }
    if (ll->dropped > 0) {
        LLAMA_LOG_INFO("llama_moe_cache: learned look-ahead: %zu words not learned from (the learner was behind)\n", ll->dropped);
    }
}

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool ranked_fill, ram_ptr * ram) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, ranked_fill, ram)) {
}

// Lamplight 0614: what ram_take hands on. swap() is its own opposite, so one list of members serves both ways
struct llama_moe_cache::ram_tier {
    bool dr_on = false, dr_all = false, dr_pinned = false;
    std::vector<std::string> dr_paths;
    std::unordered_map<const ggml_tensor *, impl::dr_src> dr_of;
    ggml_backend_buffer_ptr dr_stage_buf;
    std::vector<uint8_t> dr_stage_mem;
    uint8_t * dr_base = nullptr;
    size_t dr_size = 0, dr_n = 0, dr_bytes = 0, dr_ram = 0, dr_waits = 0;
    int64_t dr_us = 0;
    int dr_n_threads = 4;

    bool rc_on = false, rc_pinned = false, rc_pin_ok = false;
    std::vector<impl::rc_class> rc_classes; // moved whole: each class holds places in its own list (0502)
    std::vector<impl::rc_chunk> rc_chunks;
    std::vector<size_t> rc_class_target;
    ggml_backend_buffer_type_t rc_host = nullptr;
    size_t rc_chunk_bytes = 0, rc_max_bytes = 0, rc_gave = 0, rc_took = 0, rc_bytes = 0;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> rc_tensor;
    std::vector<const ggml_tensor *> rc_tensors;
    uint64_t rc_gen = 0;
    size_t rc_hits = 0, rc_from_map = 0, rc_from_drive = 0, rc_full = 0, rc_prefilled = 0, rc_hit_bytes = 0;
    size_t rc_lf_promoted = 0, rc_lf_demoted = 0, rp_times = 0, rp_freed = 0, bg_done = 0, bg_bytes = 0, bg_dropped = 0;

    void swap(impl & c) {
#define RAM_TIER(x) std::swap(x, c.x)
        RAM_TIER(dr_on); RAM_TIER(dr_all); RAM_TIER(dr_pinned); RAM_TIER(dr_paths); RAM_TIER(dr_of); RAM_TIER(dr_stage_buf);
        RAM_TIER(dr_stage_mem); RAM_TIER(dr_base); RAM_TIER(dr_size); RAM_TIER(dr_n); RAM_TIER(dr_bytes); RAM_TIER(dr_ram);
        RAM_TIER(dr_waits); RAM_TIER(dr_us); RAM_TIER(dr_n_threads);
        RAM_TIER(rc_on); RAM_TIER(rc_pinned); RAM_TIER(rc_pin_ok); RAM_TIER(rc_classes); RAM_TIER(rc_chunks);
        RAM_TIER(rc_class_target); RAM_TIER(rc_host); RAM_TIER(rc_chunk_bytes); RAM_TIER(rc_max_bytes); RAM_TIER(rc_gave);
        RAM_TIER(rc_took); RAM_TIER(rc_bytes); RAM_TIER(rc_tensor); RAM_TIER(rc_tensors);
        RAM_TIER(rc_hits); RAM_TIER(rc_from_map); RAM_TIER(rc_from_drive); RAM_TIER(rc_full); RAM_TIER(rc_prefilled); RAM_TIER(rc_hit_bytes);
        RAM_TIER(rc_lf_promoted); RAM_TIER(rc_lf_demoted); RAM_TIER(rp_times); RAM_TIER(rp_freed);
        RAM_TIER(bg_done); RAM_TIER(bg_bytes); RAM_TIER(bg_dropped);
#undef RAM_TIER
        rc_gen = c.rc_gen.exchange(rc_gen);
    }
};

llama_moe_cache::ram_ptr llama_moe_cache::impl::ram_take() {
    if (!dr_on) {
        return nullptr;
    }
    log_stats(true); // the numbers go along
    rc_shutdown();
    dr_shutdown();
    ram_ptr t(new ram_tier());
    t->swap(*this);
    return t;
}

void llama_moe_cache::impl::ram_put(const llama_model & model, ram_ptr t) {
    t->swap(*this);
    for (int i = 0; i < dr_n_threads; ++i) {
        dr_pool.emplace_back([this, i] { dr_worker(i); });
    }
    if (dt_on()) {
        ggml_tensor * w = model.per_layer_tok_embd;
        dt_table = w != nullptr && dt_mapped(w) ? w : nullptr;
    }
}

llama_moe_cache::ram_ptr llama_moe_cache::ram_take() {
    return pimpl->ram_take();
}

void llama_moe_cache::ram_free::operator()(ram_tier * t) const {
    delete t;
}

llama_moe_cache::use_counts llama_moe_cache::use_take() {
    return pimpl->use_take();
}

std::pair<size_t, size_t> llama_moe_cache::use_put(const use_counts & uses) {
    return pimpl->use_put(uses);
}

size_t llama_moe_cache::least_size() const {
    return pimpl->size_least;
}

const char * llama_moe_cache::remake_refuse() const {
    return pimpl->remake_refuse();
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used, cpu_part);
}

int32_t llama_moe_cache::next_layer(int32_t il) const {
    return pimpl->next_layer(il);
}

int32_t llama_moe_cache::guess_target(int32_t il, int32_t di) const {
    return pimpl->la_layer_at(il, di);
}

ggml_tensor * llama_moe_cache::get_route_ahead_map(int32_t il, int64_t n_tokens) const {
    return pimpl->get_route_ahead_map(il, n_tokens);
}

ggml_tensor * llama_moe_cache::get_guess(ggml_context * ctx, int32_t il, int64_t n_tokens, int32_t * k, int32_t di) const {
    return pimpl->get_guess(ctx, il, n_tokens, k, di);
}

int32_t llama_moe_cache::get_guess_depth(int32_t di) const {
    return pimpl->get_guess_depth(di);
}

bool llama_moe_cache::get_guess_learn(int32_t il, int32_t di, int64_t n_tokens, guess_learn * out) const {
    return pimpl->get_guess_learn(il, di, n_tokens, out);
}

ggml_tensor * llama_moe_cache::get_standin_scores(int32_t il, int64_t n_tokens, bool sigmoid) const {
    return pimpl->get_standin_scores(il, n_tokens, sigmoid);
}

ggml_tensor * llama_moe_cache::get_standin_scale(int32_t il) const {
    return pimpl->get_standin_scale(il);
}

ggml_tensor * llama_moe_cache::get_standin_heal(int32_t il) const {
    return pimpl->get_standin_heal(il);
}

ggml_tensor * llama_moe_cache::get_own_mask(int32_t il) const {
    return pimpl->get_own_mask(il);
}

bool llama_moe_lora_share_on() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_LORA_SHARE");
        return v == nullptr || *v == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

int llama_moe_standin_heal_mode() {
    static const int mode = [] {
        const char * v = getenv("LLAMA_MOE_STANDIN_HEAL");
        if (v == nullptr || *v == '\0' || strcmp(v, "0") == 0 || strcmp(v, "off") == 0) {
            return 0;
        }
        return strcmp(v, "all") == 0 ? 2 : 1;
    }();
    return mode;
}

bool llama_moe_lora_is_heal(const llama_adapter_lora * adapter) {
    return adapter != nullptr && (adapter->moe_heal || llama_moe_standin_heal_mode() == 2);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_cpu_map(int32_t il, int64_t n_tokens) const {
    return pimpl->get_cpu_map(il, n_tokens);
}

bool llama_moe_cache::copies(const ggml_tensor * src) const {
    return pimpl->layer_of.count(src) > 0;
}

bool llama_moe_cache::drive_copy(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    return pimpl->dr_copy(backend, w, dst, offset, size);
}

void llama_moe_cache::drive_copy_flush(ggml_backend_t backend) {
    pimpl->dr_copy_flush(backend);
}

bool llama_moe_cache::ram_cache_resize(int64_t mib, int64_t * changed_mib, int64_t * now_mib, int64_t * max_mib) {
    auto & p = *pimpl;
    *changed_mib = 0;
    *now_mib = *max_mib = 0;
    if (!p.rc_on) {
        return false;
    }
    if (mib < 0) {
        for (const auto & d : p.devices) {
            if (d.backend) {
                ggml_backend_synchronize(d.backend); // nothing still reads the pieces given back
            }
        }
        p.ia_wait();
        if (llama_moe_cache::impl::dt_on()) {
            // Lamplight 0574: what the map's pages give back needn't come from the cache
            const double before = p.rf_avail_mib();
            const double after  = p.dt_release(before, before - (double) mib);
            mib = before >= 0 && after > before ? std::min<int64_t>(0, mib + (int64_t) (after - before)) : mib;
        }
        const size_t was = p.rc_bytes;
        const size_t freed = p.rc_shrink((size_t) (-mib)*1048576ull);
        *changed_mib = -(int64_t) (freed >> 20);
        if (freed > 0) {
            LLAMA_LOG_WARN("llama_moe_cache: RAM cache %.0f -> %.0f MiB: gave RAM back to the system (asked %lld MiB)\n",
                was/1048576.0, p.rc_bytes/1048576.0, (long long) -mib);
        }
    } else if (mib > 0) {
        const size_t was = p.rc_bytes;
        const size_t took = p.rc_grow((size_t) mib*1048576ull);
        *changed_mib = (int64_t) (took >> 20);
        if (took > 0) {
            LLAMA_LOG_WARN("llama_moe_cache: RAM cache %.0f -> %.0f MiB: took RAM again (made with %.0f MiB)\n",
                was/1048576.0, p.rc_bytes/1048576.0, p.rc_max_bytes/1048576.0);
        }
    }
    *now_mib = (int64_t) (p.rc_bytes >> 20);
    *max_mib = (int64_t) (p.rc_max_bytes >> 20);
    return true;
}

const void * llama_moe_cache::ram_lookup(const ggml_tensor * w, int32_t e) {
    return pimpl->rc_lookup(w, e);
}

ggml_backend_t llama_moe_cache::scratch_backend(size_t cache_size) const { return pimpl->sl_backend(cache_size); }
void           llama_moe_cache::scratch_begin(const std::vector<scratch_part> & parts, uint32_t max_tokens) { pimpl->sl_begin(parts, max_tokens); }
uint32_t       llama_moe_cache::scratch_fit_tokens() const { return pimpl->sl_fit_tokens(); }
void           llama_moe_cache::scratch_end() { pimpl->sl_end(); }
bool           llama_moe_cache::scratch_on() const { return pimpl->sl_group >= 0; }
uint32_t       llama_moe_cache::scratch_tokens() const { return pimpl->sl_tokens; }
uint64_t       llama_moe_cache::scratch_gen() const { return pimpl->sl_gen; }
void           llama_moe_cache::scratch_lose() { pimpl->sl_lose(); }
void           llama_moe_cache::scratch_run(bool reads) { pimpl->sl_set_run(reads); }
bool           llama_moe_cache::scratch_build(int64_t n_tokens) const {
    pimpl->sl_build = pimpl->sl_group >= 0 && n_tokens <= (int64_t) pimpl->sl_tokens;
    return pimpl->sl_build;
}

bool llama_moe_cache::borrow_on() const {
    return pimpl->bw_on;
}

std::set<const ggml_tensor *> llama_moe_cache::grow_served(std::string & why) const {
    return pimpl->grow_served(why);
}

ggml_backend_t llama_moe_cache::borrow_backend() const {
    return pimpl->bw_on ? pimpl->devices[pimpl->bw_dev].backend : nullptr;
}

ggml_backend_buffer_type_t llama_moe_cache::borrow_buft(ggml_backend_buffer_type_t buft) const {
    if (!pimpl->bw_on || buft != pimpl->devices[pimpl->bw_dev].buft) {
        return buft;
    }
    return pimpl->bw_buft;
}

size_t llama_moe_cache::borrow_lendable() const {
    if (pimpl->bw_on && pimpl->bw_all && pimpl->bw_own > 0) {
        return pimpl->bw_lend; // Lamplight 0074: every group, as laid out
    }
    return pimpl->bw_on ? (size_t) pimpl->groups[pimpl->bw_g].n_slots*pimpl->groups[pimpl->bw_g].banks[0]->nb[2] : 0;
}

bool llama_moe_cache::borrow_setup(size_t own) {
    return pimpl->bw_setup(own);
}

size_t llama_moe_cache::borrow_own() const {
    return pimpl->bw_own;
}

void llama_moe_cache::borrow_off() {
    pimpl->bw_off();
}

void llama_moe_cache::borrow_set_step(size_t bytes) {
    pimpl->bw_step = bytes;
}

void llama_moe_cache::borrow_set_small(size_t bytes) {
    pimpl->bw_small = bytes;
}

void llama_moe_cache::borrow_before_graph(size_t peak) {
    pimpl->bw_before_graph(peak);
}

bool llama_moe_cache::lend() {
    return pimpl->lend();
}

void llama_moe_cache::restore() {
    pimpl->restore();
}

bool llama_moe_cache::is_lent() const {
    return pimpl->lent;
}

bool llama_moe_cache::restore_behind() {
    return pimpl->restore_behind();
}

bool llama_moe_cache::is_filling() const {
    return pimpl->filling;
}

int64_t llama_moe_cache::finish_fill() {
    return pimpl->finish_fill();
}

int32_t llama_moe_cache::begin_read_layout() {
    return pimpl->begin_read_layout();
}

void llama_moe_cache::end_read_layout() {
    pimpl->end_read_layout();
}

bool llama_moe_cache::is_reading() const {
    return pimpl->reading;
}

size_t llama_moe_cache::focus_expert_bytes(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].ig < 0) {
        return 0;
    }
    size_t res = 0;
    for (const ggml_tensor * w : pimpl->layers[il].experts) {
        res += w->nb[2];
    }
    return res;
}

size_t llama_moe_cache::focus_resident() const {
    return pimpl->focus_resident();
}

uint64_t llama_moe_cache::focus_fingerprint() const {
    return pimpl->fingerprint;
}

bool llama_moe_cache::looped() const {
    for (const auto & g : pimpl->groups) {
        for (size_t il = 0; il < g.lru.phys.size(); ++il) {
            if (g.lru.phys[il] != (int32_t) il) {
                return true;
            }
        }
    }
    return false;
}

void llama_moe_cache::focus_place(const std::vector<focus_expert> & keep) {
    pimpl->focus_place(keep);
}

void llama_moe_cache::set_standin(llama_moe_standin * s) {
    if (pimpl->standin != nullptr && s == nullptr) {
        pimpl->standin_log();
    }
    pimpl->standin = s;
}

void llama_moe_cache::standin_run(bool on) {
    pimpl->sc_run = on;
}

void llama_moe_cache::set_ram_drain(void (*fn)(void *), void * user_data) {
    pimpl->rp_drain    = fn;
    pimpl->rp_drain_ud = user_data;
}

bool llama_moe_cache::doorbell_on(int32_t il, int64_t n_tokens, int64_t n_used, int64_t n_embd) const {
    return pimpl->doorbell_on(il, n_tokens, n_used, n_embd);
}

ggml_backend_t llama_moe_cache::doorbell_backend(int32_t il, ggml_backend_t cpu) const {
    return pimpl->doorbell_backend(il, cpu);
}

ggml_tensor * llama_moe_cache::doorbell_ring(ggml_context * ctx, int32_t il, ggml_tensor * cur, ggml_tensor * ids) const {
    return pimpl->doorbell_ring(ctx, il, cur, ids);
}

ggml_tensor * llama_moe_cache::doorbell_join(ggml_context * ctx, int32_t il, ggml_tensor * cached, ggml_tensor * slots) const {
    return pimpl->doorbell_join(ctx, il, cached, slots);
}

void llama_moe_cache::doorbell_side(int32_t il, int64_t n_tokens, int64_t n_used, const doorbell_build_t & build, bool round) const {
    pimpl->doorbell_side(il, n_tokens, n_used, build, round);
}

bool llama_moe_cache::doorbell_between_words(int n_threads) {
    return pimpl->doorbell_between_words(n_threads);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

bool llama_moe_cache::in_graph_wanted(int64_t n_tokens, bool has_cb) const {
    return pimpl->in_graph_wanted(n_tokens, has_cb);
}

ggml_tensor * llama_moe_cache::in_graph_lookup(ggml_context * ctx, bool first, int32_t il, ggml_tensor * ids, std::vector<ggml_tensor *> & nodes) const {
    return pimpl->in_graph_lookup(ctx, first, il, ids, nodes);
}

void llama_moe_cache::in_graph_sync(bool in_graph) {
    pimpl->in_graph_sync(in_graph);
}

void llama_moe_cache::host_experts_quiesce() {
    for (const auto & d : pimpl->devices) {
        if (d.backend) {
            ggml_backend_synchronize(d.backend);
        }
    }
    if (pimpl->rp_drain != nullptr) {
        pimpl->rp_drain(pimpl->rp_drain_ud);
    }
    pimpl->ia_wait();
    pimpl->la_drain();
}

void llama_moe_cache::in_graph_pause(bool pause) {
    auto & m = *pimpl;
    if (pause && m.ig_on) {
        m.ig_host(); // the state comes back to the host, which plans from now on
        m.ig_on     = false;
        m.ig_paused = true;
        LLAMA_LOG_INFO("llama_moe_cache: the in-graph lookup stands down: host experts sit on the file's map (0423)\n");
    } else if (!pause && m.ig_paused) {
        m.ig_on     = true;
        m.ig_paused = false;
        for (auto & g : m.ig) {
            g.host_newer = true; // the host's state goes up before the next graph that plans on the card
        }
        LLAMA_LOG_INFO("llama_moe_cache: the in-graph lookup is back: every host expert is home (0423)\n");
    }
}

void llama_moe_cache::in_graph_flush() {
    if (pimpl->ig_on) {
        pimpl->ig_host();
    }
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::holds(const ggml_tensor * w, int64_t e) const {
    return pimpl->holds(w, e);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

// Lamplight 0049
bool llama_moe_cache::tail_wanted() const {
    return pimpl->tl_want;
}

bool llama_moe_cache::tail_attach(const std::vector<ggml_tensor *> & tensors, uint32_t size, uint32_t keep) {
    return pimpl->tl_attach(tensors, size, keep);
}

void llama_moe_cache::tail_take(uint32_t from, uint32_t to) {
    pimpl->tl_take(from, to);
}

void llama_moe_cache::tail_lost() {
    pimpl->tl_lost();
}

// Lamplight 0109: the brain map's experts in RAM registered with the card (LLAMA_MOE_REGISTER_RAM=1, off unless set).
// The experts the card doesn't keep are uploaded from the brain's memory map, plain pageable memory: the driver copies
// each upload through its own small pinned buffer and returns once the bytes are staged, so the copy is neither
// asynchronous nor at the link's speed. 0057's ring stages long reads through pinned slots by hand. Avalon (freriadoc/
// Avalon, MIT) registers the expert memory itself with the driver on Linux; this is our version of that, for every
// upload from the map (the cache's fills, long reads, stream ahead, op offload). Registering pins the pages: they are
// read in and stay in RAM, so only up to a budget is registered (half of free RAM at start, and at least
// LLAMA_MOE_REGISTER_RAM_KEEP_MIB, default 4096, left free; or LLAMA_MOE_REGISTER_RAM_MIB), layer by layer from the first, and it is refused next to the drive tier
// (0050), whose RAM floor (0054) has to give pages back. The driver refuses read-only file maps on Windows (Avalon #47):
// then it says NOT USED and uploads go as before. Lossless: the map never changes, the same bytes go up.
// LLAMA_MOE_REGISTER_RAM_TEST=1 (tests, the stand-in card has nothing to register with) runs the same bookkeeping
// without the driver; LLAMA_MOE_REGISTER_RAM_TEST_FREE_MIB=N pretends N MiB of free RAM.
namespace {
struct rr_run {
    uintptr_t begin, end;
    bool own; // registered here (else the driver already had it: not unregistered here)
};
struct rr_brain {
    int users = 0;
    std::vector<rr_run> runs; // sorted, not overlapping
    void (*unreg)(void *) = nullptr;
    int  (*reg)(void *, size_t) = nullptr; // Lamplight 0423: to register a released run again
    bool test = false;                     // bookkeeping only (LLAMA_MOE_REGISTER_RAM_TEST)
    std::vector<rr_run> released;          // Lamplight 0423: given back under the free line, the last first
};
std::mutex rr_mutex;
std::map<const llama_model *, rr_brain> rr_brains;
std::atomic<int> rr_count{0};

double rr_avail_mib() {
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys/1048576.0 : -1.0;
#elif defined(__linux__)
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1.0;
    }
    char line[256];
    double kb = -1.0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            kb = atof(line + 13);
            break;
        }
    }
    fclose(f);
    return kb >= 0 ? kb/1024.0 : -1.0;
#elif defined(__APPLE__)
    vm_statistics64_data_t vs;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &cnt) != KERN_SUCCESS) {
        return -1.0;
    }
    return ((double) vs.free_count + vs.inactive_count + vs.purgeable_count)*(double) vm_page_size/1048576.0;
#else
    return -1.0;
#endif
}

size_t rr_page() {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t) p : 4096;
#endif
}

bool rr_flag(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) > 0;
}
} // namespace

void llama_ram_register_open(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
    if (!rr_flag("LLAMA_MOE_REGISTER_RAM") || model.no_alloc()) {
        return;
    }
    const char * who = "llama_ram_register";
    std::lock_guard<std::mutex> lock(rr_mutex);
    if (auto it = rr_brains.find(&model); it != rr_brains.end()) {
        it->second.users++; // another context of the same brain: the same registry
        return;
    }
    if (rr_flag("LLAMA_MOE_DRIVE")) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: not together with the drive tier (LLAMA_MOE_DRIVE), whose RAM floor gives pages back; registered pages can't go\n", who);
        return;
    }
    const bool test = rr_flag("LLAMA_MOE_REGISTER_RAM_TEST");
    using reg_t   = int  (*)(void *, size_t);
    using unreg_t = void (*)(void *);
    reg_t   reg   = nullptr;
    unreg_t unreg = nullptr;
    const char * card = nullptr;
    for (ggml_backend_t be : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        card = card ? card : ggml_backend_dev_name(dev);
        ggml_backend_reg_t breg = ggml_backend_dev_backend_reg(dev);
        reg   = breg ? (reg_t)   ggml_backend_reg_get_proc_address(breg, "ggml_backend_cuda_host_register")   : nullptr;
        unreg = breg ? (unreg_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_cuda_host_unregister") : nullptr;
        if (reg && unreg) {
            card = ggml_backend_dev_name(dev);
            break;
        }
    }
    if (card == nullptr) {
        return; // no card: nothing is uploaded
    }
    if (!(reg && unreg) && !test) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: %s can't register host memory\n", who, card);
        return;
    }
    if (!(reg && unreg)) {
        reg = nullptr; unreg = nullptr; // test mode on the stand-in card: the bookkeeping only
    }

    // the expert tensors left in RAM, in the brain's memory map, in the order of the file (about layer order)
    const uintptr_t page = rr_page();
    std::vector<rr_run> want;
    size_t n_tensors = 0, n_bytes = 0;
    for (const auto & [name, t] : model.tensors_by_name) {
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr || name.find("_exps") == std::string::npos ||
                !ggml_backend_buffer_is_host(t->buffer) || strstr(ggml_backend_buffer_name(t->buffer), "Mapped") == nullptr) {
            continue;
        }
        const uintptr_t b = (uintptr_t) t->data;
        want.push_back({ b & ~(page - 1), (b + ggml_nbytes(t) + page - 1) & ~(page - 1), true });
        n_tensors++;
        n_bytes += ggml_nbytes(t);
    }
    if (want.empty()) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: no expert tensor is read through the brain's memory map in RAM "
            "(with --load-mode none they sit in the card's pinned host memory already)\n", who);
        return;
    }
    std::sort(want.begin(), want.end(), [](const rr_run & a, const rr_run & b) { return a.begin < b.begin; });
    std::vector<rr_run> merged;
    for (const rr_run & r : want) {
        if (!merged.empty() && r.begin <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, r.end); // touching or sharing a page: one run
        } else {
            merged.push_back(r);
        }
    }

    // the budget
    size_t budget = SIZE_MAX;
    const char * cap = getenv("LLAMA_MOE_REGISTER_RAM_MIB");
    if (cap != nullptr && atoll(cap) > 0) {
        budget = (size_t) atoll(cap) << 20;
    } else {
        const char * tf = getenv("LLAMA_MOE_REGISTER_RAM_TEST_FREE_MIB");
        const double avail = tf != nullptr ? atof(tf) : rr_avail_mib();
        const char * kv = getenv("LLAMA_MOE_REGISTER_RAM_KEEP_MIB");
        const double keep = kv != nullptr && atof(kv) >= 0 ? atof(kv) : 4096.0;
        if (avail < 0) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: free RAM is unknown here; set LLAMA_MOE_REGISTER_RAM_MIB\n", who);
            return;
        }
        const double mib = std::min(avail/2.0, avail - keep); // half of free RAM at most, and at least keep stays free
        budget = mib > 0 ? (size_t) (mib*1048576.0) & ~(page - 1) : 0;
    }

    const int64_t t0 = ggml_time_us();
    rr_brain br;
    br.users = 1;
    br.unreg = unreg;
    br.reg   = reg;
    br.test  = test && reg == nullptr;
    size_t done = 0, already = 0;
    bool refused = false, capped = false;
    for (rr_run r : merged) {
        if (done >= budget) {
            capped = true;
            break;
        }
        if (r.end - r.begin > budget - done) {
            r.end = r.begin + ((budget - done) & ~(page - 1)); // the part that fits
            capped = true;
            if (r.end <= r.begin) {
                break;
            }
        }
        const int rc = reg ? reg((void *) r.begin, r.end - r.begin) : 0;
        if (rc < 0) {
            refused = true;
            break;
        }
        r.own = rc == 0;
        already += rc == 1 ? r.end - r.begin : 0;
        br.runs.push_back(r);
        done += r.end - r.begin;
        if (capped) {
            break;
        }
    }
    const double secs = (ggml_time_us() - t0)/1e6;
    if (br.runs.empty()) {
        if (refused) {
            // the note is chosen outside the macro: a #ifdef inside macro arguments is undefined behaviour and
            // MSVC's traditional preprocessor rejects it
#ifdef _WIN32
            const char * win_note = " (Windows refuses read-only file maps; --load-mode none puts the experts in pinned memory instead, if RAM holds them)";
#else
            const char * win_note = "";
#endif
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: the driver refused to register the brain's memory map%s\n", who, win_note);
        } else {
            LLAMA_LOG_WARN("%s: !!! LLAMA_MOE_REGISTER_RAM NOT USED: no room in its RAM budget (%.0f MiB)\n", who, budget/1048576.0);
        }
        return;
    }
    LLAMA_LOG_INFO("%s: %.0f of %.0f MiB of experts in RAM (%zu tensors) registered with %s%s in %zu runs, %.1f s%s%s%s\n",
        who, done/1048576.0, n_bytes/1048576.0, n_tensors, card, reg ? "" : " (test: bookkeeping only)", br.runs.size(), secs,
        capped ? ", the rest is over the RAM budget" : "", refused ? ", the driver refused the rest" : "",
        already ? " (some were registered already)" : "");
    rr_brains.emplace(&model, std::move(br));
    rr_count++;
}

void llama_ram_register_close(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
    std::lock_guard<std::mutex> lock(rr_mutex);
    auto it = rr_brains.find(&model);
    if (it == rr_brains.end() || --it->second.users > 0) {
        return;
    }
    for (ggml_backend_t be : backends) {
        ggml_backend_synchronize(be); // no copy from these pages is still running
    }
    if (it->second.unreg) {
        for (const rr_run & r : it->second.runs) {
            if (r.own) {
                it->second.unreg((void *) r.begin);
            }
        }
    }
    rr_brains.erase(it);
    rr_count--;
}

// Lamplight 0423: see llama-moe-cache.h
size_t llama_ram_register_release(const llama_model & model, size_t bytes) {
    std::lock_guard<std::mutex> lock(rr_mutex);
    auto it = rr_brains.find(&model);
    if (it == rr_brains.end()) {
        return 0;
    }
    rr_brain & br = it->second;
    size_t done = 0;
    for (size_t k = br.runs.size(); k-- > 0 && done < bytes; ) {
        const rr_run r = br.runs[k];
        if (!r.own || (br.unreg == nullptr && !br.test)) {
            continue; // the driver had it before us: not ours to let go
        }
        if (br.unreg) {
            br.unreg((void *) r.begin);
        }
        br.released.push_back(r);
        br.runs.erase(br.runs.begin() + (std::ptrdiff_t) k);
        done += r.end - r.begin;
    }
    return done;
}

size_t llama_ram_register_take(const llama_model & model, size_t bytes) {
    std::lock_guard<std::mutex> lock(rr_mutex);
    auto it = rr_brains.find(&model);
    if (it == rr_brains.end() || it->second.released.empty() || bytes == 0) {
        return 0;
    }
    rr_brain & br = it->second;
    const rr_run r = br.released.back(); // the last given back comes first: one run a call (registering faults its pages in)
    if (br.reg && br.reg((void *) r.begin, r.end - r.begin) < 0) {
        return 0; // refused now: it stays released
    }
    br.released.pop_back();
    br.runs.insert(std::upper_bound(br.runs.begin(), br.runs.end(), r, [](const rr_run & a, const rr_run & b) { return a.begin < b.begin; }), r);
    return r.end - r.begin;
}

void llama_ram_register_state(const llama_model & model, size_t * reg_bytes, size_t * released_bytes, int32_t * n_runs, int32_t * n_released) {
    std::lock_guard<std::mutex> lock(rr_mutex);
    *reg_bytes = 0; *released_bytes = 0; *n_runs = 0; *n_released = 0;
    auto it = rr_brains.find(&model);
    if (it == rr_brains.end()) {
        return;
    }
    for (const rr_run & r : it->second.runs)     { *reg_bytes      += r.end - r.begin; }
    for (const rr_run & r : it->second.released) { *released_bytes += r.end - r.begin; }
    *n_runs     = (int32_t) (it->second.runs.size() + it->second.released.size());
    *n_released = (int32_t) it->second.released.size();
}

size_t llama_ram_registered_bytes() {
    if (rr_count.load(std::memory_order_relaxed) == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(rr_mutex);
    size_t sum = 0;
    for (const auto & [m, br] : rr_brains) {
        for (const rr_run & r : br.runs) {
            sum += r.end - r.begin;
        }
    }
    return sum;
}

bool llama_ram_registered(const void * p, size_t n) {
    if (rr_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    const uintptr_t b = (uintptr_t) p, e = b + n;
    std::lock_guard<std::mutex> lock(rr_mutex);
    for (const auto & [m, br] : rr_brains) {
        auto it = std::upper_bound(br.runs.begin(), br.runs.end(), b, [](uintptr_t x, const rr_run & r) { return x < r.begin; });
        if (it != br.runs.begin() && b >= std::prev(it)->begin && e <= std::prev(it)->end) {
            return true;
        }
    }
    return false;
}
