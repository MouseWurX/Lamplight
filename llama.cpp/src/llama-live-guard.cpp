// Lamplight 0175 (LLAMA_LIVE_GUARD=1, off unless set): GUPPI's live part, moved from Bob into the engine.
//
// Bob's GUPPI (app/src/guppi-heat.js, conductor.js) did two things while a brain runs. Both now happen here, right
// before each decode, with no round trip through Bob:
//
//  1. Heat. At most every LLAMA_LIVE_GUARD_EVERY_MS (10 s) it reads why the card's clocks are held down (NVML's clocks
//     event reasons, the bits nvidia-smi shows). While the card is slowed for heat (driver or hardware thermal), by a
//     hardware slowdown or by the power brake, every decode reads at the chat step at most (the biggest bursts of work
//     on the card are the big reading steps). Once no such reason has shown for LLAMA_LIVE_GUARD_CLEAR_MS (60 s) the
//     steps go back to normal. The power cap under load and an idle card are normal and change nothing.
//     NVML is loaded at run time (nvml.dll / libnvidia-ml.so.1), so this works on NVIDIA cards with the CUDA and the
//     Vulkan builds, on Windows and Linux. Other cards (AMD, Intel, Apple) give no reading and nothing changes there.
//
//  2. The card memory edge. Before a decode that would read at a step bigger than the chat step, it reads each card's
//     free memory (ggml's own figure for the backend: cudaMemGetInfo, or WDDM's budget with GGML_CUDA_WDDM_BUDGET=1;
//     Vulkan's memory budget) and, on Windows, this program's use of shared system memory (DXGI, every adapter, this
//     process only). When a card is under LLAMA_LIVE_GUARD_MARGIN_MIB (512) free, or the shared use is over
//     LLAMA_LIVE_GUARD_SPILL_MIB (512) (the card spilled; counted from zero, not from when the context was made, since
//     the laptop A/B showed a spill made while loading: 1.9 GB that a rise never saw), the step is capped at the chat step,
//     as Bob's GUPPI stepped back (halving would not help: the free figure doesn't move with the step, since the working
//     memory was set aside for the full step when the context was made). The cap holds until the context is made
//     again. A smaller step works in less of the card's working memory; the memory itself goes back only when the
//     context is made again (the server's POST /context does that, see server-context.cpp's guard after a step change).
//
// Same words: only the reading step changes, which changes no answer beyond the summing order.
// The chat step is LLAMA_LIVE_GUARD_CHAT_STEP, else the step the first context in this program was made with.
// Tests: LLAMA_LIVE_GUARD_TEST_THROTTLE=<file> (a hex mask read at each heat read, in place of NVML) and
// LLAMA_LIVE_GUARD_TEST_FREE=<file> (free MiB, in place of every card's figure), so a test runs on the processor.

#include "llama-live-guard.h"
#include "llama-impl.h"
#include "llama-moe-cache.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#else
#include <dlfcn.h>
#endif

static int64_t env_int(const char * k, int64_t d) {
    const char * v = getenv(k);
    if (v == nullptr || *v == '\0') {
        return d;
    }
    char * end = nullptr;
    const long long x = strtoll(v, &end, 10);
    return end != v && x >= 0 ? (int64_t) x : d;
}

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool read_file_num(const char * path, int64_t * out, bool hex) {
    std::ifstream f(path);
    std::string s;
    if (!f || !(f >> s)) {
        return false;
    }
    char * end = nullptr;
    const long long x = strtoll(s.c_str(), &end, hex ? 16 : 10);
    if (end == s.c_str()) {
        return false;
    }
    *out = (int64_t) x;
    return true;
}

// nvidia-smi's clocks_event_reasons bits
static const uint32_t HEAT_BITS = 0x8 /* hw slowdown */ | 0x20 /* sw thermal */ | 0x40 /* hw thermal */ | 0x80 /* power brake */;

static std::string heat_names(uint32_t m) {
    std::string s;
    const struct { uint32_t b; const char * n; } names[] = {
        { 0x20, "driver thermal slowdown" }, { 0x40, "hardware thermal slowdown" }, { 0x8, "hardware slowdown" }, { 0x80, "hardware power brake" },
    };
    for (const auto & n : names) {
        if (m & n.b) {
            s += s.empty() ? "" : ", ";
            s += n.n;
        }
    }
    return s;
}

// ---- NVML, loaded at run time --------------------------------------------------------------------------------------

namespace {
typedef int   nvml_ret;
typedef void * nvml_dev;
struct nvml_api {
    bool ok = false;
    nvml_ret (*init)() = nullptr;
    nvml_ret (*count)(unsigned int *) = nullptr;
    nvml_ret (*by_index)(unsigned int, nvml_dev *) = nullptr;
    nvml_ret (*by_pci)(const char *, nvml_dev *) = nullptr;
    nvml_ret (*reasons)(nvml_dev, unsigned long long *) = nullptr;
};
}

static nvml_api & nvml() {
    static nvml_api api;
    static std::once_flag once;
    std::call_once(once, [] {
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvml.dll");
        if (h == nullptr) {
            char path[MAX_PATH];
            const DWORD n = GetEnvironmentVariableA("ProgramW6432", path, MAX_PATH);
            if (n > 0 && n < MAX_PATH - 48) {
                snprintf(path + n, MAX_PATH - n, "%s", "\\NVIDIA Corporation\\NVSMI\\nvml.dll");
                h = LoadLibraryA(path);
            }
        }
        auto sym = [&](const char * s) -> void * { return h ? (void *) GetProcAddress(h, s) : nullptr; };
#else
        void * h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (h == nullptr) {
            h = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        }
        auto sym = [&](const char * s) -> void * { return h ? dlsym(h, s) : nullptr; };
#endif
        if (h == nullptr) {
            return;
        }
        api.init     = (nvml_ret (*)()) sym("nvmlInit_v2");
        api.count    = (nvml_ret (*)(unsigned int *)) sym("nvmlDeviceGetCount_v2");
        api.by_index = (nvml_ret (*)(unsigned int, nvml_dev *)) sym("nvmlDeviceGetHandleByIndex_v2");
        api.by_pci   = (nvml_ret (*)(const char *, nvml_dev *)) sym("nvmlDeviceGetHandleByPciBusId_v2");
        // the newer name first (driver 535 and up), the older one before
        api.reasons  = (nvml_ret (*)(nvml_dev, unsigned long long *)) sym("nvmlDeviceGetCurrentClocksEventReasons");
        if (api.reasons == nullptr) {
            api.reasons = (nvml_ret (*)(nvml_dev, unsigned long long *)) sym("nvmlDeviceGetCurrentClocksThrottleReasons");
        }
        api.ok = api.init && api.count && api.by_index && api.reasons && api.init() == 0;
    });
    return api;
}

// the throttle mask over the given cards (by PCI bus id), or over every NVIDIA card when none can be matched;
// false when nothing was read
static bool nvml_mask(const std::vector<std::string> & pci, uint32_t * out) {
    nvml_api & a = nvml();
    if (!a.ok) {
        return false;
    }
    std::vector<nvml_dev> devs;
    for (const auto & p : pci) {
        nvml_dev d = nullptr;
        if (!p.empty() && a.by_pci && a.by_pci(p.c_str(), &d) == 0 && d) {
            devs.push_back(d);
        }
    }
    if (devs.empty()) {
        unsigned int n = 0;
        if (a.count(&n) != 0) {
            return false;
        }
        for (unsigned int i = 0; i < n; ++i) {
            nvml_dev d = nullptr;
            if (a.by_index(i, &d) == 0 && d) {
                devs.push_back(d);
            }
        }
    }
    bool any = false;
    uint32_t m = 0;
    for (nvml_dev d : devs) {
        unsigned long long r = 0;
        if (a.reasons(d, &r) == 0) {
            m |= (uint32_t) r;
            any = true;
        }
    }
    *out = m;
    return any;
}

// ---- this program's shared (system) memory use on Windows, MiB -------------------------------------------------------

static int64_t shared_use_mib() {
#if defined(_WIN32)
    static HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) {
        return -1;
    }
    typedef HRESULT (WINAPI * create_factory_t)(REFIID, void **);
    const create_factory_t create = (create_factory_t) (void *) GetProcAddress(dxgi, "CreateDXGIFactory1");
    IDXGIFactory1 * factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void **) &factory)) || factory == nullptr) {
        return -1;
    }
    int64_t sum = 0;
    bool any = false;
    IDXGIAdapter1 * adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        // only cards with memory of their own: built-in graphics live in shared memory by design
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && desc.DedicatedVideoMemory >= (512ull << 20)) {
            IDXGIAdapter3 * a3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void **) &a3)) && a3 != nullptr) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info;
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                    sum += (int64_t) (info.CurrentUsage >> 20);
                    any = true;
                }
                a3->Release();
            }
        }
        adapter->Release();
        adapter = nullptr;
    }
    factory->Release();
    // Lamplight 0325: RAM registered with the card (0109, LLAMA_MOE_REGISTER_RAM) is page-locked and Windows counts it
    // as this program's shared memory, but it is RAM the card reads by design, not a spill (desktop 5070 Ti, Dec 13: the half of
    // free RAM 0109 registers, 8576 MiB, read as a spill; the guard held reads at step 256 and GUPPI emptied the cache)
    // Lamplight 0328: all page-locked RAM CUDA holds for this program (pinned buffers too: a 27B with every layer on the
    // card showed a spill strain), or 0109's registered RAM where the backend can't say
    if (any) {
        static const auto pinned_fn = [] {
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
            return reg ? (int64_t (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pinned_bytes") : nullptr;
        }();
        // Lamplight 0373: Vulkan's upload rings (0339) are host memory the card reads by design, counted the same way
        static const auto vk_host_fn = [] {
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
            return reg ? (int64_t (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_host_bytes") : nullptr;
        }();
        const int64_t pinned = std::max<int64_t>(pinned_fn ? pinned_fn() : 0, (int64_t) llama_ram_registered_bytes())
                             + (vk_host_fn ? vk_host_fn() : 0);
        sum = std::max<int64_t>(0, sum - (pinned >> 20));
    }
    return any ? sum : -1;
#else
    return -1;
#endif
}

// Lamplight 0572: card memory the Vulkan backend found in the PC's RAM as it was made (GGML_VK_HOME_CHECK). DXGI counts it as
// on the card, so the figure above misses it. It caps no step (a smaller one reads slower still); GUPPI makes the context again.
// -1 = nobody looks
static int64_t vk_away_mib() {
    static const auto fn = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
        return reg ? (int64_t (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_away_mib") : nullptr;
    }();
    return fn ? fn() : -1;
}

// ---- the guard ------------------------------------------------------------------------------------------------------

bool llama_live_guard::enabled() {
    static const bool on = [] { const char * v = getenv("LLAMA_LIVE_GUARD"); return v && v[0] == '1'; }();
    return on;
}

static std::atomic<uint32_t> g_first_step{0};

llama_live_guard::llama_live_guard(std::vector<ggml_backend_dev_t> gpus_, uint32_t n_ubatch_) : gpus(std::move(gpus_)), n_ubatch(n_ubatch_) {
    uint32_t expect = 0;
    g_first_step.compare_exchange_strong(expect, n_ubatch);
    const int64_t chat_env = env_int("LLAMA_LIVE_GUARD_CHAT_STEP", 0);
    chat        = (uint32_t) std::max<int64_t>(32, chat_env > 0 ? chat_env : (int64_t) g_first_step.load());
    margin      = (uint32_t) env_int("LLAMA_LIVE_GUARD_MARGIN_MIB", 512);
    every_ms    = env_int("LLAMA_LIVE_GUARD_EVERY_MS", 10000);
    clear_ms    = env_int("LLAMA_LIVE_GUARD_CLEAR_MS", 60000);
    spill_limit = env_int("LLAMA_LIVE_GUARD_SPILL_MIB", 512);
    for (ggml_backend_dev_t d : gpus) {
        ggml_backend_dev_props p;
        memset(&p, 0, sizeof(p));
        ggml_backend_dev_get_props(d, &p);
        pci.emplace_back(p.device_id ? p.device_id : "");
    }
    shared0 = shared_use_mib();
    spill   = shared0;
    spill_at = now_ms();
    if (shared0 > spill_limit) {
        LLAMA_LOG_WARN("live guard (0175): !!! the card already spilled %lld MiB into shared memory as this context was made: "
                       "the brain and its context don't fit on the card, so it runs many times slower; a smaller context "
                       "or fewer layers on the card fit\n", (long long) shared0);
    }
    LLAMA_LOG_WARN("live guard (0175): on, chat step %u, step %u, %u MiB kept free on %zu card(s), heat read every %.0f s%s\n",
        chat, n_ubatch, margin, gpus.size(), every_ms/1000.0, shared0 >= 0 ? ", spill watched (Windows)" : "");
}

void llama_live_guard::read_heat(int64_t now) {
    if (heat_at >= 0 && now - heat_at < every_ms) {
        return;
    }
    heat_at = now;
    uint32_t m = 0;
    bool got = false;
    if (const char * t = getenv("LLAMA_LIVE_GUARD_TEST_THROTTLE"); t && *t) {
        int64_t x = 0;
        got = read_file_num(t, &x, true);
        m = (uint32_t) x;
    } else {
        got = nvml_mask(pci, &m);
    }
    if (!got) {
        return; // unknown: no change
    }
    heat_read = true;
    mask = m;
    if (m & HEAT_BITS) {
        const std::string w = heat_names(m & HEAT_BITS);
        if (!hot) {
            hot_since = now;
            LLAMA_LOG_WARN("live guard (0175): the card is slowed (%s), so reading steps are held to the chat step %u until it clears\n", w.c_str(), chat);
        }
        why = w;
        hot = true;
        clear_since = 0;
        return;
    }
    if (!hot) {
        return;
    }
    if (clear_since == 0) {
        clear_since = now;
    }
    if (now - clear_since >= clear_ms) {
        hot = false;
        why.clear();
        clear_since = 0;
        LLAMA_LOG_WARN("live guard (0175): the card has been clear of heat and power limits for %.0f s, so the steps go back to normal\n", clear_ms/1000.0);
    }
}

int64_t llama_live_guard::free_mib() {
    if (const char * t = getenv("LLAMA_LIVE_GUARD_TEST_FREE"); t && *t) {
        // one number (free MiB at any step), or "step:free" pairs (free MiB by this context's step, for the ramp test)
        FILE * f = fopen(t, "r");
        if (f == nullptr) {
            return -1;
        }
        char buf[512] = {0};
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = 0;
        if (strncmp(buf, "line", 4) == 0) { // "line A B": free = A - B * step, MiB
            double a = 0, b = 0;
            return sscanf(buf + 4, "%lf %lf", &a, &b) == 2 ? (int64_t) (a - b * n_ubatch) : -1;
        }
        if (strchr(buf, ':') == nullptr) {
            int64_t x = 0;
            return read_file_num(t, &x, false) ? x : -1;
        }
        int64_t got = -1;
        for (char * p = buf; *p;) {
            char * e = nullptr;
            const long long ub = strtoll(p, &e, 10);
            if (e == p || *e != ':') {
                break;
            }
            p = e + 1;
            const long long fr = strtoll(p, &e, 10);
            if (e == p) {
                break;
            }
            if ((uint32_t) ub == n_ubatch) {
                got = fr;
            }
            p = e;
            while (*p == ' ' || *p == '\n' || *p == '\r' || *p == ',') {
                p++;
            }
        }
        return got;
    }
    int64_t lo = -1;
    for (ggml_backend_dev_t d : gpus) {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        if (tot == 0) {
            continue;
        }
        const int64_t f = (int64_t) (fr >> 20);
        lo = lo < 0 ? f : std::min(lo, f);
    }
    return lo;
}

void llama_live_guard::check_edge(uint32_t want) {
    min_free = free_mib();
    spill    = shared0 >= 0 ? shared_use_mib() : -1;
    spill_at = now_ms();
    const bool tight   = min_free >= 0 && min_free < (int64_t) margin;
    // Lamplight 0335: a card with room to spare didn't spill: on Vulkan under Windows the host-side buffers count as
    // this program's shared memory (~530 MiB on the desktop, Dec 18, with 1.8 GB of the card free, capping every read
    // at step 256)
    const bool spilled = spill > spill_limit && !(min_free >= 0 && min_free >= (int64_t) margin + 512);
    if (!tight && !spilled) {
        return;
    }
    const uint32_t from = cap > 0 ? std::min(cap, want) : want;
    if (from <= chat) {
        return;
    }
    cap = chat;
    n_edge++;
    if (spilled) {
        LLAMA_LOG_WARN("live guard (0175): !!! the card spilled %lld MiB into shared memory, so the step is capped at %u (was %u) until the context is made again\n", (long long) spill, cap, from);
    } else {
        LLAMA_LOG_WARN("live guard (0175): !!! a card has %lld MiB free (keeps %u), so the step is capped at %u (was %u) until the context is made again\n", (long long) min_free, margin, cap, from);
    }
}

uint32_t llama_live_guard::step(uint32_t want, uint32_t n_tokens) {
    const int64_t now = now_ms();
    read_heat(now);
    if (shared0 >= 0 && now - spill_at >= every_ms) { // keep the spill figure in the replies fresh, at the heat cadence
        spill    = shared_use_mib();
        spill_at = now;
    }
    uint32_t use = want;
    const bool big = n_tokens > chat && want > chat;
    if (big) {
        check_edge(want);
        if (cap > 0) {
            use = std::min(use, cap);
        }
        if (hot) {
            use = std::min(use, chat);
            n_hot++;
        }
    }
    if (big) {
        if (use != want && use != last_used) {
            LLAMA_LOG_INFO("live guard (0175): reading %u tokens at step %u (asked %u)%s\n", n_tokens, use, want, hot ? ", the card is slowed" : "");
        }
        last_used = use;
    }
    return use;
}

void llama_live_guard::state(llama_live_guard_state * out) const {
    out->on            = true;
    out->hot           = hot;
    out->heat_read     = heat_read;
    out->throttle_mask = mask;
    out->chat_step     = chat;
    out->step_cap      = cap;
    out->last_step     = last_used;
    out->min_free_mib  = min_free;
    out->spill_mib     = spill;
    out->away_mib      = vk_away_mib();
    out->n_hot         = n_hot;
    out->n_edge        = n_edge;
    snprintf(out->why, sizeof(out->why), "%s", why.c_str());
}
