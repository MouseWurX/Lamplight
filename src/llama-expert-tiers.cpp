#include "llama-expert-tiers.h"
#include "llama.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-load-stream.h" // Lamplight 0201

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

// The three tiers:
//   hot  = the busiest experts copied to the card (llama.cpp's --moe-cache-mib, filled from a ranking by 0016)
//   warm = the next busiest experts pinned in RAM (this file): never dropped back to the disk
//   cold = the rest: left to the operating system; with LLAMA_EXPERT_READ_WHOLE=1 a cold expert that is picked is read
//          from the disk in one go instead of a few pages at a time (ggml-cpu, ggml_cpu_expert_read_whole)
//
// LLAMA_EXPERT_WARM_MIB=N       how much RAM the warm tier may pin, in MiB (off unless set and > 0)
// LLAMA_EXPERT_WARM_RANKING=P   the ranking file (the same "bob-moe-ranking 2" file as 0016); if unset,
//                               LLAMA_MOE_CACHE_RANKING is used
// The experts are pinned busiest first (ties by layer, then expert, so one file always pins the same set). Only experts
// whose bytes sit in host memory are pinned; layers on the card are skipped. A ranking made on another brain, or one
// that doesn't fit this brain, is refused out loud and nothing is pinned.

// gate, up, down or gate_up, down: the same tensors, in the same order, as 0016's fingerprint
static std::vector<ggml_tensor *> tiers_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

// Must stay the same as 0016's model_fingerprint() in llama-moe-cache.cpp, so one ranking file serves both tiers.
static uint64_t tiers_fingerprint(const llama_model & model) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void * p, size_t n) { const uint8_t * b = (const uint8_t *) p; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; } };
    for (size_t il = 0; il < model.layers.size(); ++il) {
        for (const ggml_tensor * t : tiers_layer_experts(model.layers[il])) {
            const int32_t type = (int32_t) t->type;
            mix(&il, sizeof(il));
            mix(&type, sizeof(type));
            mix(t->ne, sizeof(t->ne));
            const size_t n = std::min<size_t>(64, t->nb[2]);
            for (const size_t off : { (size_t) 0, (size_t) (t->ne[2] - 1)*t->nb[2] + t->nb[2] - n }) {
                uint8_t buf[64];
                ggml_backend_tensor_get(t, buf, off, n);
                mix(buf, n);
            }
        }
    }
    return h;
}

static size_t tiers_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (size_t) si.dwPageSize;
#else
    return (size_t) sysconf(_SC_PAGESIZE);
#endif
}

static bool g_warm_pinned = false;

bool llama_expert_tiers_warm_pinned() { return g_warm_pinned; }

// Lamplight 0286: the warm tier keeps its ranking and its locks per brain, so it can let go of the coldest pinned
// experts live (llama_model_warm_pin with a negative size, POST /context {"trim_ram": {"unpin": N}}) and pin the next
// ranked ones when RAM frees up again ({"trim_ram": {"pin": N}}). GUPPI uses both to keep RAM free (LLAMA_GUPPI_RAM=1).
namespace {
struct warm_expert {
    size_t bytes = 0;
    std::vector<std::unique_ptr<llama_mlock>> locks;
};
struct warm_state {
    bool ranked = false;                          // the ranking was read and checked
    std::string why;                              // why there is no ranking
    std::vector<std::tuple<double, int, int>> cand; // (count, layer, expert), busiest first
    size_t next = 0;                              // the first ranked expert not looked at yet
    std::vector<std::pair<size_t, warm_expert>> pinned; // (index in cand, locks), in rank order
    size_t pinned_bytes = 0;
    size_t n_on_card    = 0;
    bool   refused      = false;                  // the system refused a lock: pin no more
};
std::mutex g_warm_mtx;
std::map<const llama_model *, warm_state> g_warm;
}

// reads and checks the ranking into st (once)
static bool warm_rank(const llama_model & model, warm_state & st) {
    if (st.ranked) {
        return true;
    }
    if (!st.why.empty()) {
        return false;
    }
    const char * path = getenv("LLAMA_EXPERT_WARM_RANKING");
    if (path == nullptr || *path == '\0') {
        path = getenv("LLAMA_MOE_CACHE_RANKING");
    }
    auto refuse = [&](const std::string & why) {
        st.why = why;
        LLAMA_LOG_WARN("%s: !!! warm experts NOT PINNED: %s (%s). Nothing is pinned; the operating system manages the RAM as usual.\n",
            __func__, why.c_str(), path ? path : "no ranking file");
        return false;
    };
    if (path == nullptr || *path == '\0') {
        return refuse("no ranking file is set (LLAMA_EXPERT_WARM_RANKING or LLAMA_MOE_CACHE_RANKING)");
    }
    if (!llama_mlock::SUPPORTED) {
        return refuse("this system can't pin memory");
    }
    const uint32_t n_expert = model.hparams.n_expert;
    if (n_expert == 0) {
        return refuse("this brain has no experts");
    }
    if (model.hparams.n_expert_varies()) {
        refuse("this brain's layers have different expert counts (a cut brain)"); // Lamplight 0312
        return;
    }

    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return refuse("the file can't be opened");
    }
    char magic[32] = {0};
    int version = 0;
    unsigned long long fp = 0;
    char stamp[256] = {0};
    if (fscanf(f, "%31s %d %llx %255s", magic, &version, &fp, stamp) != 4 || strcmp(magic, "bob-moe-ranking") != 0 || version != 2) {
        fclose(f);
        return refuse("not a bob-moe-ranking 2 file");
    }
    const uint64_t fingerprint = tiers_fingerprint(model);
    if ((uint64_t) fp != fingerprint) {
        fclose(f);
        char why[128];
        snprintf(why, sizeof(why), "made on another brain (fingerprint %016llx, this brain %016llx)", fp, (unsigned long long) fingerprint);
        return refuse(why);
    }
    std::vector<std::tuple<double, int, int>> cand;
    int il = 0, e = 0;
    double count = 0.0;
    size_t n_bad = 0;
    int got = 0;
    while ((got = fscanf(f, "%d %d %lf", &il, &e, &count)) == 3) {
        if (il < 0 || (size_t) il >= model.layers.size() || e < 0 || (uint32_t) e >= n_expert || !(count > 0.0)) {
            n_bad++;
            continue;
        }
        cand.emplace_back(count, il, e);
    }
    const bool tail_ok = got == EOF;
    fclose(f);
    if (!tail_ok || n_bad > 0 || cand.empty()) {
        char why[160];
        snprintf(why, sizeof(why), "%s (%zu lines read, %zu naming a layer or expert this brain doesn't have)",
            !tail_ok ? "a line that can't be read" : cand.empty() ? "no experts in it" : "it doesn't fit this brain", cand.size() + n_bad, n_bad);
        return refuse(why);
    }
    // the busiest first; ties by layer, then expert
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
        if (std::get<0>(a) != std::get<0>(b)) { return std::get<0>(a) > std::get<0>(b); }
        if (std::get<1>(a) != std::get<1>(b)) { return std::get<1>(a) < std::get<1>(b); }
        return std::get<2>(a) < std::get<2>(b);
    });
    cand.erase(std::unique(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
        return std::get<1>(a) == std::get<1>(b) && std::get<2>(a) == std::get<2>(b); }), cand.end());
    st.cand   = std::move(cand);
    st.ranked = true;
    return true;
}

// pins the next ranked experts until budget bytes more are pinned, or the system refuses; returns the bytes pinned
static size_t warm_pin_more(const llama_model & model, warm_state & st, size_t budget, size_t * n_new) {
    const size_t page = tiers_page_size();
    size_t added = 0;
    *n_new = 0;
    g_warm_pinned = true;
    while (st.next < st.cand.size() && !st.refused) {
        const auto & c = st.cand[st.next];
        const llama_layer & layer = model.layers[std::get<1>(c)];
        const int ex = std::get<2>(c);
        std::vector<std::pair<uintptr_t, size_t>> ranges;
        size_t need = 0;
        for (const ggml_tensor * t : tiers_layer_experts(layer)) {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) || t->data == nullptr) {
                continue;
            }
            const uintptr_t p = (uintptr_t) t->data + (size_t) ex*t->nb[2];
            const uintptr_t a = p & ~(uintptr_t) (page - 1);
            ranges.emplace_back(a, (size_t) (p + t->nb[2] - a));
            need += t->nb[2];
        }
        if (ranges.empty()) {
            st.n_on_card++;
            st.next++;
            continue; // this layer's experts sit on the card
        }
        if (added + need > budget) {
            break;
        }
        warm_expert we;
        we.bytes = need;
        for (const auto & r : ranges) {
            auto ml = std::make_unique<llama_mlock>();
            ml->init((void *) r.first);
            ml->grow_to(r.second);
            const bool ok = !ml->failed();
            we.locks.push_back(std::move(ml));
            if (!ok) {
                st.refused = true; // llama_mlock has logged why; the system's limit is reached, so stop here
                break;
            }
        }
        if (st.refused) {
            for (auto & ml : we.locks) {
                ml->unlock();
            }
            break;
        }
        st.pinned.emplace_back(st.next, std::move(we));
        st.pinned_bytes += need;
        added += need;
        (*n_new)++;
        st.next++;
    }
    return added;
}

// the RAM free now less the headroom, in bytes; SIZE_MAX when the free RAM can't be read
static size_t warm_room(double headroom_mib, double * avail_out) {
    const llama_host_mem m = llama_host_mem_now();
    *avail_out = m.avail_mib;
    if (m.avail_mib <= 0) {
        return SIZE_MAX;
    }
    return (size_t) (std::max(0.0, m.avail_mib - headroom_mib) * 1048576.0);
}

static double warm_headroom_mib() {
    const char * hs = getenv("LLAMA_EXPERT_WARM_HEADROOM_MIB");
    return hs && *hs ? atof(hs) : 3072.0;
}

void llama_expert_tiers_pin_warm(const llama_model & model) {
    const char * mib_s = getenv("LLAMA_EXPERT_WARM_MIB");
    if (mib_s == nullptr || *mib_s == '\0') {
        return;
    }
    const unsigned long long mib = strtoull(mib_s, nullptr, 10);
    if (mib == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_warm_mtx);
    if (g_warm.count(&model)) {
        return; // once per brain
    }
    warm_state & st = g_warm[&model];
    if (!warm_rank(model, st)) {
        return;
    }
    size_t budget = (size_t) mib * 1024 * 1024;
    // Lamplight 0201 (idea from PolyStrata 6aab3e6a, bounded pinned pool): never pin into the last
    // LLAMA_EXPERT_WARM_HEADROOM_MIB (default 3072) of the RAM that is free now, so pinning can't starve the rest of
    // the system. On Windows "available" includes the file cache, which may hold this brain's own pages, so the cap
    // can still be generous there.
    {
        const double headroom_mib = warm_headroom_mib();
        double avail_mib = 0;
        const size_t room = warm_room(headroom_mib, &avail_mib);
        if (room < budget) {
            budget = room;
            LLAMA_LOG_WARN("%s: warm experts capped at %.0f MiB of the %llu MiB asked: %.0f MiB of RAM free, %.0f MiB kept free (LLAMA_EXPERT_WARM_HEADROOM_MIB)\n",
                __func__, room/1048576.0, mib, avail_mib, headroom_mib);
        }
    }
    size_t n_new = 0;
    const size_t pinned = warm_pin_more(model, st, budget, &n_new);
    LLAMA_LOG_INFO("%s: warm experts: %zu experts pinned in RAM, %.1f MiB of the %llu MiB allowed (%zu ranked experts sit on the card, %zu ranked in all)%s\n",
        __func__, n_new, pinned/1024.0/1024.0, mib, st.n_on_card, st.cand.size(),
        st.refused ? "; stopped early: the system refused to pin more (on Linux raise 'ulimit -l', on Windows the working set limit)" : "");
}

struct llama_warm_pin llama_model_warm_pin(const struct llama_model * model, int64_t mib) {
    llama_warm_pin res = {};
    if (model == nullptr) {
        snprintf(res.why, sizeof(res.why), "no brain");
        return res;
    }
    std::lock_guard<std::mutex> lock(g_warm_mtx);
    warm_state & st = g_warm[model];
    if (mib < 0) {
        // unpin the coldest pinned experts first, until -mib MiB are given back
        const size_t want = (size_t) (-mib) << 20;
        size_t freed = 0;
        while (!st.pinned.empty() && freed < want) {
            auto & last = st.pinned.back();
            for (auto & ml : last.second.locks) {
                ml->unlock();
            }
            freed           += last.second.bytes;
            st.pinned_bytes -= last.second.bytes;
            st.next          = std::min(st.next, last.first); // pin more starts here again
            st.pinned.pop_back();
            res.n_experts--;
        }
        st.refused = false; // the system may take a lock again now
        res.ok          = true;
        res.changed_mib = -(int64_t) (freed >> 20);
        if (st.pinned.empty() && freed < want) {
            snprintf(res.why, sizeof(res.why), "%s", freed == 0 ? "nothing was pinned" : "everything pinned was given back");
        }
    } else if (mib > 0) {
        if (!warm_rank(*model, st)) {
            snprintf(res.why, sizeof(res.why), "%s", st.why.c_str());
        } else {
            double avail_mib = 0;
            const size_t room = warm_room(warm_headroom_mib(), &avail_mib);
            const size_t budget = std::min(room, (size_t) mib << 20);
            size_t n_new = 0;
            const size_t added = warm_pin_more(*model, st, budget, &n_new);
            res.ok          = true;
            res.changed_mib = (int64_t) (added >> 20);
            res.n_experts   = (int32_t) n_new;
            if (added == 0) {
                snprintf(res.why, sizeof(res.why), "%s", st.next >= st.cand.size() ? "every ranked expert in RAM is pinned" :
                    st.refused ? "the system refused to pin more" : "no RAM to spare above the headroom (LLAMA_EXPERT_WARM_HEADROOM_MIB)");
            }
        }
    } else {
        res.ok = true;
    }
    res.pinned_mib  = (int64_t) (st.pinned_bytes >> 20);
    res.n_pinned    = (int32_t) st.pinned.size();
    res.n_ranked    = (int32_t) st.cand.size();
    return res;
}

void llama_expert_tiers_forget(const llama_model & model) {
    std::lock_guard<std::mutex> lock(g_warm_mtx);
    auto it = g_warm.find(&model);
    if (it == g_warm.end()) {
        return;
    }
    for (auto & pe : it->second.pinned) {
        for (auto & ml : pe.second.locks) {
            ml->unlock();
        }
    }
    g_warm.erase(it);
}
