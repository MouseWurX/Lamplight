// Lamplight 0287 (on unless LLAMA_GUPPI=0, 0324): GUPPI, the Governor of Unified Placement, Paging, and Inference: the
// engine's own fitter.
//
// Bob's GUPPI used to pick the chat size, the reading step and the cache sizes outside the engine and pass them in as
// flags. The owner asked (Dec 6) for every dial to be set by GUPPI inside the engine, never by hand. Before the brain
// loads, GUPPI:
//   1. reads the brain's file (native chat size, which layers keep chat memory, how big the experts are) and the
//      machine (each card's free memory, free RAM);
//   2. measures, without loading any weights (the same no_alloc pass --fit uses), what the brain, its chat memory and
//      its working memory take on each card at two chat sizes, so the cost of every further token of chat is a measured
//      line, not a guess;
//   3. picks the sharpest chat memory that gives the brain its native chat size (Qwen 4: 1,048,576) and still leaves the
//      expert cache a floor (a quarter of the card): f16, then q8_0, then (Turbo only, LLAMA_GUPPI_TURBO=1) Progressive
//      Memory (0039): a 4-bit body with the newest words again at 8 bits, then 3-bit and 2-bit bodies with 8 and 4-bit
//      rings, pushing older chat deeper. If even the deepest allowed memory can't hold the native size, the chat gets
//      smaller. YaRN past the native size (up to 4x) only with LLAMA_GUPPI_YARN=1, and only where memory allows;
//   4. leaves the experts in RAM when the brain doesn't fit the card with that chat, and lets the expert cache fill
//      what is left (0061), shrunk again by the measured working memory of the reading step (0072), so the cache
//      shrinks as the chat grows; the 256K test on the 5070 Ti (cache 8000: 22 t/s, 4000 to 6000: 61 to 72) is that
//      edge;
//   5. picks the reading step from the card (2048 on 12 GB and up, the step that beat FLYX), and turns the live guard
//      (0175) on so a step the card can't hold at the moment is taken down live.
// Each choice is logged with its numbers ("guppi: ..."), and POST /context {"guppi": true} answers with them.
// Off, nothing changes. A dial set by hand (command line, environment, config file) stays as set and GUPPI plans around it
// (0631); LLAMA_GUPPI_HAND=0 brings back the old way, where GUPPI's pick replaced it.

#include "server-guppi.h"

#include "common.h"
#include "fit.h"
#include "mtmd.h" // Lamplight 0353: the picture reader's card memory
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "../../src/llama-ext.h" // Lamplight 0670: llama_model_file_repeats

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define GUP_INF(fmt, ...) LOG_INF("guppi: " fmt, __VA_ARGS__)
#define GUP_WRN(fmt, ...) LOG_WRN("guppi: " fmt, __VA_ARGS__)

static common_json g_plan = nullptr;
static bool g_mask_pos_by_guppi = false;
static std::string g_exps_cpu_regex; // the experts-in-RAM pattern, kept alive for the override's pointer // GUPPI set LLAMA_KQ_MASK_POS=1 (0026), so it may take it away for rings

static std::string env_str(const char * k) {
    const char * v = getenv(k);
    return v ? std::string(v) : std::string();
}

// Lamplight 0496: how much RAM the card's driver pins at most, MiB, -1 no known cap. On Windows the CUDA driver pins at
// most half of the RAM (cudaMallocHost / cudaHostRegister refuse past it; NVIDIA forums), so the experts past that
// half lie in plain RAM, which the in-graph lookup (0366) can't read at their host address. Tests set
// LLAMA_GUPPI_TEST_PIN_CAP_MIB.
// Lamplight 0518: the Vulkan driver stops at about the same place (npc, 32 GB, iq2-11: 14679 MiB pinned, then refused;
// 0517 sends the rest to plain RAM), so the cap counts on Vulkan too. LLAMA_GUPPI_VK_PIN_CAP=0 keeps it CUDA only.
static double guppi_pin_cap_mib(bool cuda) {
    if (const char * t = getenv("LLAMA_GUPPI_TEST_PIN_CAP_MIB"); t != nullptr) {
        return atof(t);
    }
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    const char * vk_cap = getenv("LLAMA_GUPPI_VK_PIN_CAP");
    const bool counts = cuda || vk_cap == nullptr || atoi(vk_cap) != 0;
    if (counts && GlobalMemoryStatusEx(&ms)) {
        return ms.ullTotalPhys/2.0/1048576.0;
    }
#endif
    (void) cuda;
    return -1.0;
}

static bool env_on(const char * k) {
    const std::string v = env_str(k);
    return v == "1" || v == "on" || v == "true";
}

static double env_num(const char * k, double def) {
    const std::string v = env_str(k);
    return v.empty() ? def : atof(v.c_str());
}

// Lamplight 0328: every key GUPPI sets is remembered as it was, so a second plan (after a load over the card) starts
// from the owner's keys, not from the first plan's
static std::map<std::string, std::pair<bool, std::string>> g_env_orig;
static void env_remember(const char * k) {
    if (g_env_orig.find(k) == g_env_orig.end()) {
        const char * v = getenv(k);
        g_env_orig[k] = { v != nullptr, v ? std::string(v) : std::string() };
    }
}

static void env_set(const char * k, const std::string & v) {
    env_remember(k);
#ifdef _WIN32
    _putenv_s(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}

static void env_unset(const char * k) {
    env_remember(k);
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

// Lamplight 0421: does this card's driver register the brain's memory map (0109)? Maps the first 4 MiB of the file
// read-only, as the load will, and asks the card to register it. 0: yes, -1: refused, 1: can't tell (no such card
// call, or the file can't be mapped). Rented containers refuse it ("operation not supported"; RunPod L40S, Dec 21),
// and with 0109 refused GUPPI's CUDA plan fell back to the plain map: Mistral 5 Nano wrote 34.7 tok/s there against
// 47.6 with the experts pinned by hand. LLAMA_GUPPI_TEST_REGISTER_REFUSED=1 (tests) pretends a refusal.
static int guppi_probe_register(const std::string & path, ggml_backend_dev_t dev) {
    if (env_str("LLAMA_GUPPI_TEST_REGISTER_REFUSED") == "1") {
        return -1;
    }
    ggml_backend_reg_t breg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using reg_t   = int  (*)(void *, size_t);
    using unreg_t = void (*)(void *);
    reg_t   reg   = breg ? (reg_t)   ggml_backend_reg_get_proc_address(breg, "ggml_backend_cuda_host_register")   : nullptr;
    unreg_t unreg = breg ? (unreg_t) ggml_backend_reg_get_proc_address(breg, "ggml_backend_cuda_host_unregister") : nullptr;
    if (reg == nullptr || unreg == nullptr || path.empty()) {
        return 1;
    }
    int r = 1;
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return 1;
    }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(f, &sz);
    const size_t n = (size_t) std::min<long long>(sz.QuadPart, 4ll << 20);
    HANDLE m = n > 0 ? CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    if (m != nullptr) {
        void * p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, n);
        if (p != nullptr) {
            r = reg(p, n);
            if (r == 0) {
                unreg(p);
            }
            UnmapViewOfFile(p);
        }
        CloseHandle(m);
    }
    CloseHandle(f);
#else
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return 1;
    }
    struct stat st = {};
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    size_t n = fstat(fd, &st) == 0 ? (size_t) std::min<long long>((long long) st.st_size, 4ll << 20) : 0;
    n = n / page * page;
    if (n > 0) {
        void * p = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) {
            r = reg(p, n);
            if (r == 0) {
                unreg(p);
            }
            munmap(p, n);
        }
    }
    close(fd);
#endif
    return r < 0 ? -1 : (r == 0 ? 0 : 1);
}

void guppi_env_restore() {
    for (const auto & [k, v] : g_env_orig) {
        if (v.first) {
#ifdef _WIN32
            _putenv_s(k.c_str(), v.second.c_str());
#else
            setenv(k.c_str(), v.second.c_str(), 1);
#endif
        } else {
#ifdef _WIN32
            _putenv_s(k.c_str(), "");
#else
            unsetenv(k.c_str());
#endif
        }
    }
    g_env_orig.clear();
}

static int64_t g_card_over_mib = 0;
int64_t guppi_card_over_mib() {
    return g_card_over_mib;
}

// Lamplight 0324: on by default (the owner, Dec 13: "turn him on"; his rule since Dec 6: every dial set by GUPPI).
// LLAMA_GUPPI=0 (or off/false) turns it off, for hand-set lab runs and the tests of single keys.
bool guppi_enabled() {
    const std::string v = env_str("LLAMA_GUPPI");
    return !(v == "0" || v == "off" || v == "false");
}

common_json guppi_plan_json() {
    return g_plan;
}

// ---- the brain's file ----

struct guppi_brain {
    bool        ok = false;
    std::string arch;
    uint32_t    n_ctx_train = 0;
    bool        swa = false;       // a sliding window: Progressive Memory can't run on it
    bool        mla = false;       // MLA chat memory: no Progressive Memory either
    uint64_t    bytes = 0;         // all weights
    uint64_t    exps_bytes = 0;    // the expert tables
    int         n_kv_layers = 0;   // layers that keep chat memory
    int64_t     head_k = 0, head_v = 0; // a head's width in K and V (a chat memory type's block must divide it)
    bool        mtp_head = false;  // an MTP head in the brain's own file (blk.N.nextn.*)
    int         mtp_layer = -1;    // its block
    int         n_blocks = 0;      // blocks in the file (0648)
    int64_t     n_embd = 0, n_expert_used = 0;
    std::map<int, uint64_t> exps_layer;                      // 0341: each layer's expert tables
    std::map<int, std::vector<int>> exps_again;              // 0670: a layer -> the later ones that read its expert tables (one copy)
    uint64_t    again_bytes = 0;   // 0670: bytes of the file that repeat an earlier layer and take no memory of their own
    std::vector<std::pair<std::string, uint64_t>> tensors; // 0341: every tensor's name and size (hand-set RAM placements)
};

static int64_t gguf_int(const gguf_context * g, const std::string & key, int64_t def) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        return def;
    }
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(g, id);
        case GGUF_TYPE_ARRAY:  {
            // per-layer values (a sliding window per layer): any non-zero counts
            if (gguf_get_arr_type(g, id) == GGUF_TYPE_UINT32 || gguf_get_arr_type(g, id) == GGUF_TYPE_INT32) {
                const int32_t * d = (const int32_t *) gguf_get_arr_data(g, id);
                int64_t m = 0;
                for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i) {
                    m = std::max<int64_t>(m, d[i]);
                }
                return m;
            }
            if (gguf_get_arr_type(g, id) == GGUF_TYPE_BOOL) {
                const int8_t * d = (const int8_t *) gguf_get_arr_data(g, id);
                for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i) {
                    if (d[i]) {
                        return 1;
                    }
                }
                return 0;
            }
            return def;
        }
        default: return def;
    }
}

// Lamplight 0525: a brain split over several files is asked for by its first one, and the loader finds the rest. GUPPI
// read only that first file, which may hold no weights at all (DeepSeek V4.1 Flash 1214 GSQ-RCO, 5 files): it saw no
// experts, planned "the whole brain on the card" and never sent them to RAM or turned the expert cache on
static std::vector<std::string> guppi_all_files(const std::vector<std::string> & paths) {
    std::vector<std::string> res;
    auto add = [&](const std::string & path) {
        if (std::find(res.begin(), res.end(), path) == res.end()) {
            res.push_back(path);
        }
    };
    if (env_str("LLAMA_GUPPI_SPLIT_FILES") == "0") {
        return paths; // the old way, for an A/B
    }
    for (const auto & path : paths) {
        add(path);
        gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(path.c_str(), ip);
        if (g == nullptr) {
            continue; // guppi_read_brain says so
        }
        int n_split = 0;
        if (const int64_t id = gguf_find_key(g, "split.count"); id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_UINT16) {
            n_split = gguf_get_val_u16(g, id);
        }
        gguf_free(g);
        std::vector<char> prefix(path.size() + 64, 0), part(path.size() + 64, 0);
        if (n_split > 1 && llama_split_prefix(prefix.data(), prefix.size(), path.c_str(), 0, n_split) > 0) {
            for (int i = 1; i < n_split; ++i) {
                // a part that isn't there (a word table given by --ple from elsewhere) is the loader's to judge
                if (llama_split_path(part.data(), part.size(), prefix.data(), i, n_split) > 0 && std::ifstream(part.data()).good()) {
                    add(part.data());
                }
            }
        }
    }
    return res;
}

static guppi_brain guppi_read_brain(const std::vector<std::string> & paths_given) {
    const std::vector<std::string> paths = guppi_all_files(paths_given);
    guppi_brain b;
    std::set<int> kv_layers;
    for (size_t f = 0; f < paths.size(); ++f) {
        gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(paths[f].c_str(), ip);
        if (g == nullptr) {
            GUP_WRN("can't read %s\n", paths[f].c_str());
            return b;
        }
        if (f == 0) {
            const int64_t id = gguf_find_key(g, "general.architecture");
            b.arch = id >= 0 ? gguf_get_val_str(g, id) : "";
            b.n_ctx_train = (uint32_t) gguf_int(g, b.arch + ".context_length", 0);
            b.swa = gguf_int(g, b.arch + ".attention.sliding_window", 0) > 0;
            b.mla = gguf_int(g, b.arch + ".attention.kv_lora_rank", 0) > 0;
            const int64_t n_embd = gguf_int(g, b.arch + ".embedding_length", 0);
            b.n_embd = n_embd;
            b.n_expert_used = gguf_int(g, b.arch + ".expert_used_count", 0);
            const int64_t n_head = gguf_int(g, b.arch + ".attention.head_count", 0);
            const int64_t hd     = n_head > 0 ? n_embd / n_head : 0;
            b.head_k = gguf_int(g, b.arch + ".attention.key_length", hd);
            b.head_v = gguf_int(g, b.arch + ".attention.value_length", hd);
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const std::string name = gguf_get_tensor_name(g, i);
            const uint64_t sz = gguf_get_tensor_size(g, i);
            b.bytes += sz;
            // 0525: a word table in a later part (Qwen 4 GSQ-RCO: 21 GB) is read from the drive row by row; it stays out of the
            // hand-set RAM count as before, so such a brain's plan is the same
            if (f < paths_given.size() || name.find("per_layer_token_embd") == std::string::npos) {
                b.tensors.emplace_back(name, sz);
            }
            int il = -1;
            char rest[96] = {0};
            const bool in_blk = sscanf(name.c_str(), "blk.%d.%95s", &il, rest) == 2;
            if (name.find("_exps") != std::string::npos) {
                b.exps_bytes += sz;
                if (in_blk) {
                    b.exps_layer[il] += sz;
                }
            }
            if (in_blk) {
                b.n_blocks = std::max(b.n_blocks, il + 1);
                const std::string r = rest;
                if (r == "nextn.eh_proj.weight") {
                    b.mtp_head = true;
                    b.mtp_layer = il;
                }
                if (r == "attn_k.weight" || r == "attn_qkv.weight" || r == "attn_kv_a_mqa.weight" || r == "attn_k_b.weight" ||
                    r == "attn_kv.weight") { // DeepSeek V4, V4.1 (0525)
                    kv_layers.insert(il);
                }
            }
        }
        gguf_free(g);
    }
    // Lamplight 0670: with one copy of the layers the file repeats (0669, LLAMA_ONE_COPY=1), the repeats take no memory, so
    // they count neither as experts to place nor as RAM needed. The measuring passes load the same way and see it themselves
    if (const auto again = llama_model_file_repeats(paths); !again.empty()) {
        std::vector<std::pair<std::string, uint64_t>> kept;
        for (const auto & t : b.tensors) {
            const auto it = again.find(t.first);
            if (it == again.end()) {
                kept.push_back(t);
                continue;
            }
            b.again_bytes += t.second;
            int il = -1, first = -1;
            if (t.first.find("_exps") != std::string::npos && sscanf(t.first.c_str(), "blk.%d.", &il) == 1 &&
                    sscanf(it->second.c_str(), "blk.%d.", &first) == 1) {
                b.exps_bytes -= t.second;
                b.exps_layer.erase(il); // a layer's experts repeat together or not at all
                auto & v = b.exps_again[first];
                if (std::find(v.begin(), v.end(), il) == v.end()) {
                    v.push_back(il);
                }
            }
        }
        b.tensors = std::move(kept);
    }
    b.n_kv_layers = (int) kv_layers.size();
    b.ok = !b.arch.empty();
    return b;
}

// Lamplight 0629: an MTP head in a file of its own beside the brain ("mtp-<name>.gguf", as Unsloth and ggml-org ship them).
// Lightsmith and Bob look for it and pass it with -md; now a plain "llama-server -m brain.gguf" finds it too. The file must
// say it is a head for this brain: the same architecture and width, the head's own tensors, and not a second whole brain.
// Several fit: the one whose name is most like the brain's.
static std::string guppi_mtp_beside(const std::string & brain_path, const guppi_brain & b) {
    namespace fs = std::filesystem;
    auto lower = [](std::string t) {
        for (char & c : t) {
            c = (char) std::tolower((unsigned char) c);
        }
        return t;
    };
    auto is_sep = [](char c) { return c == '-' || c == '_' || c == '.'; };
    std::string best;
    size_t best_like = 0;
    std::error_code ec;
    const fs::path me = fs::u8path(brain_path);
    const fs::path dir = me.has_parent_path() ? me.parent_path() : fs::path(".");
    const std::string want = lower(me.filename().u8string());
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().u8string());
        if (name == want || name.size() < 5 || name.compare(name.size() - 5, 5, ".gguf") != 0) {
            continue;
        }
        // "mtp" as a word of its own in the name; what is left is compared with the brain's name
        size_t at = std::string::npos;
        for (size_t i = name.find("mtp"); i != std::string::npos; i = name.find("mtp", i + 1)) {
            if ((i == 0 || is_sep(name[i - 1])) && is_sep(name[i + 3])) {
                at = i;
                break;
            }
        }
        if (at == std::string::npos) {
            continue;
        }
        const std::string rest = at == 0 ? name.substr(4) : name.substr(0, at - 1) + name.substr(at + 3);
        size_t like = 0;
        while (like < rest.size() && like < want.size() && rest[like] == want[like]) {
            ++like;
        }
        if (!best.empty() && (like < best_like || (like == best_like && it->path().u8string() > best))) {
            continue;
        }
        gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        const std::string path = it->path().u8string();
        gguf_context * g = gguf_init_from_file(path.c_str(), ip);
        if (g == nullptr) {
            continue;
        }
        const int64_t id = gguf_find_key(g, "general.architecture");
        const std::string arch = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : "";
        bool     head  = false, whole = false;
        uint64_t bytes = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const std::string t = gguf_get_tensor_name(g, i);
            bytes += gguf_get_tensor_size(g, i);
            head  = head  || t.find(".nextn.eh_proj.weight") != std::string::npos;
            whole = whole || t.compare(0, 6, "blk.0.") == 0;
        }
        const bool fits = arch == b.arch && head && gguf_int(g, arch + ".embedding_length", 0) == b.n_embd && !whole && bytes < b.bytes;
        gguf_free(g);
        if (fits) {
            best      = path;
            best_like = like;
        }
    }
    return best;
}

void guppi_mtp_check(common_params & p) {
    auto & types = p.speculative.types;
    const auto it = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    if (it == types.end() || p.speculative.has_dft() || p.model.path.empty()) {
        return;
    }
    const guppi_brain b = guppi_read_brain(p.model.get_paths());
    if (!b.ok || b.mtp_head) {
        return; // an unreadable file is the loader's to report
    }
    if (guppi_enabled() && env_str("LLAMA_GUPPI_MTP_FILE") != "0") {
        const std::string beside = guppi_mtp_beside(p.model.get_paths().front(), b);
        if (!beside.empty()) {
            p.speculative.draft.mparams.path = beside;
            GUP_INF("the brain's file holds no MTP weights; the MTP head beside it is used: %s (LLAMA_GUPPI_MTP_FILE=0 leaves it out)\n", beside.c_str());
            return;
        }
    }
    types.erase(std::remove(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP), types.end());
    if (types.empty()) {
        types = { COMMON_SPECULATIVE_TYPE_NONE };
    }
    GUP_WRN("%s", "!!! --spec-type draft-mtp NOT USED: the brain's file holds no MTP weights (a header can still name them); it runs without MTP\n");
}

// ---- chat memory layouts ----

struct guppi_layout {
    ggml_type main = GGML_TYPE_F16;
    std::vector<std::pair<ggml_type, int64_t>> rings; // (type, window), sharpest first
    bool turbo = false;

    std::string tiers() const {
        std::string s;
        for (const auto & r : rings) {
            s += (s.empty() ? "" : ",") + std::string(ggml_type_name(r.first)) + ":" + std::to_string(r.second);
        }
        return s;
    }
    std::string name() const {
        std::string s = ggml_type_name(main);
        if (!rings.empty()) {
            s += " + newest words at " + tiers();
        }
        return s;
    }
};

static double bpe(ggml_type t) {
    return (double) ggml_type_size(t) / (double) ggml_blck_size(t);
}

static int64_t round_down(int64_t v, int64_t m) {
    return v / m * m;
}

// the layouts to try, sharpest first. n: the chat size they are for (ring windows grow with it)
static std::vector<guppi_layout> guppi_layouts(int64_t n, bool turbo, bool floor_f16, bool tiers_ok) {
    std::vector<guppi_layout> res;
    auto add = [&](ggml_type main, std::vector<std::pair<ggml_type, int64_t>> rings, bool t) {
        guppi_layout L;
        L.main  = main;
        L.turbo = t;
        int64_t last = 0;
        for (auto & r : rings) {
            r.second = std::max<int64_t>(256, round_down(r.second, 256));
            if (r.second <= last || r.second >= n) {
                return; // windows must grow and stay under the chat size
            }
            last = r.second;
        }
        L.rings = rings;
        res.push_back(L);
    };
    add(GGML_TYPE_F16, {}, false);
    if (!floor_f16) {
        add(GGML_TYPE_Q8_0, {}, false);
    }
    if (!turbo) {
        return res;
    }
    if (tiers_ok) {
        add(GGML_TYPE_Q4_0, {{GGML_TYPE_Q8_0, std::min<int64_t>(65536, n/4)}}, true);
        add(GGML_TYPE_Q4_0, {{GGML_TYPE_Q8_0, 8192}}, true);
        add(GGML_TYPE_Q3_0, {{GGML_TYPE_Q8_0, 8192}, {GGML_TYPE_Q4_0, std::min<int64_t>(262144, n/2)}}, true);
        add(GGML_TYPE_Q3_0, {{GGML_TYPE_Q8_0, 8192}, {GGML_TYPE_Q4_0, 65536}}, true);
        add(GGML_TYPE_Q2_KV, {{GGML_TYPE_Q8_0, 8192}, {GGML_TYPE_Q4_0, 65536}, {GGML_TYPE_Q3_0, std::min<int64_t>(262144, n/2)}}, true);
        add(GGML_TYPE_Q2_KV, {{GGML_TYPE_Q8_0, 4096}, {GGML_TYPE_Q4_0, 32768}}, true);
    } else {
        add(GGML_TYPE_Q4_0, {}, true);
        add(GGML_TYPE_Q3_0, {}, true);
        add(GGML_TYPE_Q2_KV, {}, true);
    }
    return res;
}

// drops the layouts whose types this brain's heads can't hold (a block must divide a head's width)
static ggml_type g_kv_by_hand = GGML_TYPE_COUNT; // Lamplight 0631: the chat memory type the user asked for

static std::vector<guppi_layout> guppi_layouts_for(const guppi_brain & b, int64_t n, bool turbo, bool floor_f16, bool tiers_ok) {
    std::vector<guppi_layout> res;
    if (g_kv_by_hand != GGML_TYPE_COUNT) {
        guppi_layout L;
        L.main = g_kv_by_hand;
        return { L };
    }
    auto fits = [&](ggml_type t) {
        const int64_t bs = ggml_blck_size(t);
        return (b.head_k <= 0 || b.head_k % bs == 0) && (b.head_v <= 0 || b.head_v % bs == 0);
    };
    for (const auto & L : guppi_layouts(n, turbo, floor_f16, tiers_ok)) {
        bool ok = fits(L.main);
        for (const auto & r : L.rings) {
            ok = ok && fits(r.first);
        }
        if (ok) {
            res.push_back(L);
        }
    }
    return res;
}

// ---- measuring ----

struct guppi_measure {
    bool ok = false;
    std::vector<int64_t> need, ctx, cmp, free, total; // per card, bytes
    std::vector<std::string> name;
    int64_t host_need = 0;
    int64_t shared_mib = 0; // Lamplight 0466: the guesser's working memory that lies inside the main brain's
    int64_t extra_mib = 0; // what the guesser (a draft brain or an MTP head's context) adds on the cards
};

// the guesser's context, made the way load_model makes it (common_base_params_to_speculative), at the same chat size
// and memory. An MTP context runs on the main brain's weights, so only its chat and working memory count; a separate
// draft brain counts whole. Its chat memory follows the main one: GUPPI sets the draft's cache type to the pick too.
static bool guppi_has_guesser(const common_params & p, bool * mtp = nullptr) {
    const bool m = std::find(p.speculative.types.begin(), p.speculative.types.end(),
                             COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
    if (mtp) {
        *mtp = m && !p.speculative.has_dft();
    }
    return m || p.speculative.has_dft();
}

static void guppi_add_guesser(const common_params & p, int64_t n_ctx, ggml_type kv, int32_t ub, llama_context * ctx_main, guppi_measure & m) {
    if (!m.ok || !guppi_has_guesser(p)) {
        return;
    }
    // as common_fit_apply: an MTP guesser always gets an MTP context (also when its head comes in its own file, -md),
    // and only a separate file's weights count again. A main-type context on an MTP-only file crashed (rival bench, Dec 6:
    // qwen35 build_qkvz on a tensor the MTP file doesn't have).
    const bool spec_mtp = std::find(p.speculative.types.begin(), p.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
    const bool mtp = !p.speculative.has_dft(); // shares the main brain's weights
    common_params pp = p;
    pp.n_ctx    = (int32_t) n_ctx;
    pp.n_ubatch = ub;
    pp.n_batch  = std::max(pp.n_batch, ub);
    pp.speculative.draft.cache_type_k = kv;
    pp.speculative.draft.cache_type_v = kv;
    common_params pd = common_base_params_to_speculative(pp);
    llama_model_params   mpd = common_model_params_to_llama(pd);
    llama_context_params cpd = common_context_params_to_llama(pd);
    cpd.n_ctx = (uint32_t) n_ctx;
    if (spec_mtp) {
        cpd.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cpd.n_rs_seq = 0;
    // Lamplight 0486: as common_speculative_init_result. A DFlash or DSpark guesser reads the main brain's layers and word
    // tables and can't be made without it, so GUPPI couldn't measure one and planned nothing
    if (!spec_mtp) {
        cpd.ctx_other = ctx_main;
    }
    if (kv != GGML_TYPE_F16) {
        cpd.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    try {
        auto rows = common_fit_measure(pd.model.get_paths(), &mpd, &cpd, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
        // Lamplight 0466: the guesser runs in the main brain's working memory when that holds it on every card (the same
        // rule as llama_context::sched_new_child, which keeps it inside what the own step needs)
        if (env_num("LLAMA_SHARE_COMPUTE_BUFFERS", 0) != 0 && env_num("LLAMA_MOE_CACHE_BORROW_WRITE", 0) == 0) {
            bool fits = true;
            for (const auto & r : rows) {
                if (r.kind == common_memory_breakdown_row::DEVICE) {
                    const auto it = std::find(m.name.begin(), m.name.end(), r.name);
                    fits = fits && it != m.name.end() && (int64_t) r.compute <= m.cmp[it - m.name.begin()];
                }
            }
            for (auto & r : rows) {
                if (fits && r.kind == common_memory_breakdown_row::DEVICE) {
                    m.shared_mib += (int64_t) r.compute >> 20;
                    r.compute = 0;
                }
            }
        }
        for (const auto & r : rows) {
            const int64_t model = mtp ? 0 : (int64_t) r.model;
            if (r.kind == common_memory_breakdown_row::DEVICE) {
                bool found = false;
                for (size_t i = 0; i < m.name.size(); ++i) {
                    if (m.name[i] == r.name) {
                        m.need[i] += model + (int64_t) (r.context + r.compute);
                        m.ctx[i]  += (int64_t) r.context;
                        m.cmp[i]  += (int64_t) r.compute;
                        found = true;
                        break;
                    }
                }
                if (!found && !m.need.empty()) {
                    m.need[0] += model + (int64_t) (r.context + r.compute); // a card the main brain doesn't use
                }
                m.extra_mib += (model + (int64_t) (r.context + r.compute)) >> 20;
            } else if (r.kind == common_memory_breakdown_row::BUFFER_TYPE) {
                // Lamplight 0486: on a card the guesser itself doesn't use: the main brain's layer inputs it reads
                const auto it = std::find(m.name.begin(), m.name.end(), r.name);
                if (it != m.name.end()) {
                    m.need[it - m.name.begin()] += (int64_t) r.context;
                    m.ctx[it - m.name.begin()]  += (int64_t) r.context;
                    m.extra_mib += (int64_t) r.context >> 20;
                }
            } else if (r.kind == common_memory_breakdown_row::HOST) {
                m.host_need += model + (int64_t) (r.context + r.compute);
            }
        }
    } catch (const std::exception & e) {
        // counted as nothing would be the 2.2 tok/s spill of Dec 6 again: the measure fails instead
        GUP_WRN("measuring the guesser at %lld tokens failed: %s\n", (long long) n_ctx, e.what());
        m.ok = false;
    }
}

common_speculative_output_limits server_output_limits(const common_params & params); // server-context.cpp

static guppi_measure guppi_measure_at(const common_params & p, const llama_model_params & mp, int64_t n_ctx,
                                      const guppi_layout & L, int32_t ub) {
    guppi_measure m;
    llama_context_params cp = common_context_params_to_llama(p);
    cp.n_ctx    = (uint32_t) n_ctx;
    cp.n_ubatch = (uint32_t) ub;
    cp.n_batch  = std::max<uint32_t>(cp.n_batch, (uint32_t) ub);
    // the outputs a batch holds, as load_model sets them. Left at 0 the context reserves a row of scores for every
    // token of a step (2048 x a 248K vocabulary = 1.9 GB on the card for a 27B): the 5090 sweep (Dec 7) left 2 GB
    // of a 16 GB card unused, and a 27B with its MTP file got 4K of chat where 30K+ fit.
    if (p.n_outputs_max <= 0) {
        common_params po = p;
        po.n_batch = (int32_t) cp.n_batch;
        const auto lim = server_output_limits(po);
        cp.n_outputs_max         = (uint32_t) (lim.total + std::min(std::max(0, p.prompt_odds_max), (int32_t) cp.n_batch));
        cp.n_outputs_max_per_seq = (uint32_t) lim.per_seq;
    }
    cp.type_k   = L.main;
    cp.type_v   = L.main;
    cp.moe_cache_size = 0; // GUPPI keeps the cache's floor itself
    if (L.main != GGML_TYPE_F16 || !L.rings.empty()) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    common_fit_kept kept;
    const std::string tiers_old = env_str("LLAMA_KV_TIERS");
    if (L.rings.empty()) {
        env_unset("LLAMA_KV_TIERS");
    } else {
        env_set("LLAMA_KV_TIERS", L.tiers());
    }
    if (g_mask_pos_by_guppi) {
        if (L.rings.empty()) { env_set("LLAMA_KQ_MASK_POS", "1"); } else { env_unset("LLAMA_KQ_MASK_POS"); }
    }
    try {
        const auto rows = common_fit_measure(p.model.get_paths(), &mp, &cp, nullptr, nullptr, GGML_LOG_LEVEL_ERROR, &kept);
        for (const auto & r : rows) {
            if (r.kind == common_memory_breakdown_row::DEVICE) {
                m.need.push_back((int64_t) (r.model + r.context + r.compute));
                m.ctx.push_back((int64_t) r.context);
                m.cmp.push_back((int64_t) r.compute);
                m.free.push_back(r.free);
                m.total.push_back(r.total);
                m.name.push_back(r.name);
            } else if (r.kind == common_memory_breakdown_row::HOST) {
                m.host_need = (int64_t) (r.model + r.context + r.compute);
            }
        }
        m.ok = true;
    } catch (const std::exception & e) {
        GUP_WRN("measuring at %lld tokens failed: %s\n", (long long) n_ctx, e.what());
    }
    // the guesser shares the cards (Dec 6: a 27B with its MTP guesser at 256K was sized without it and spilled)
    const std::vector<int64_t> need_main = m.need;
    guppi_add_guesser(p, n_ctx, L.main, ub, kept.ctx.get(), m);
    if (env_str("LLAMA_GUPPI_DEBUG") == "1") {
        for (size_t i = 0; i < m.need.size(); ++i) {
            GUP_INF("measure %s n=%lld ub=%d: need %lld MiB (main %lld, ctx %lld, cmp %lld), guesser total %lld MiB, RAM %lld MiB\n",
                    L.name().c_str(), (long long) n_ctx, ub, (long long) (m.need[i] >> 20),
                    (long long) (i < need_main.size() ? need_main[i] >> 20 : -1), (long long) (m.ctx[i] >> 20),
                    (long long) (m.cmp[i] >> 20), (long long) m.extra_mib, (long long) (m.host_need >> 20));
        }
    }
    if (tiers_old.empty()) {
        env_unset("LLAMA_KV_TIERS");
    } else {
        env_set("LLAMA_KV_TIERS", tiers_old);
    }
    return m;
}

// the measured line: what a card holds with no chat (base), and per token of chat at f16 (kv) and of working memory (cmp)
struct guppi_line {
    std::vector<double> base, kv, cmp;
};

static bool guppi_fit_line(const guppi_measure & a, int64_t na, const guppi_measure & b, int64_t nb, guppi_line & out) {
    if (!a.ok || !b.ok || a.need.size() != b.need.size() || nb <= na) {
        return false;
    }
    out = {};
    for (size_t i = 0; i < a.need.size(); ++i) {
        const double kv  = std::max(0.0, (double) (b.ctx[i] - a.ctx[i]) / (nb - na));
        const double cmp = std::max(0.0, (double) (b.cmp[i] - a.cmp[i]) / (nb - na));
        out.kv.push_back(kv);
        out.cmp.push_back(cmp);
        out.base.push_back((double) a.need[i] - (kv + cmp)*na);
    }
    return true;
}

// Lamplight 0648: the card each block goes to (-1 = RAM), by the loader's own rule (llama_model::load_tensors): shares by
// --tensor-split, else by free memory; n_gpu_layers < 0 is all of them
static std::vector<int> guppi_layer_cards(int n_blocks, int n_gpu_layers, const float * tensor_split, const std::vector<int64_t> & card_free) {
    const size_t n = card_free.size();
    const bool   by_free = std::all_of(tensor_split, tensor_split + n, [](float x) { return x == 0.0f; });
    std::vector<float> splits(n);
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += by_free ? (float) card_free[i] : tensor_split[i];
        splits[i] = sum;
    }
    for (size_t i = 0; i < n; ++i) {
        splits[i] = sum != 0.0f ? splits[i]/sum : (float) (i + 1)/n;
    }
    const int on    = n_gpu_layers < 0 ? n_blocks + 1 : std::min(n_gpu_layers, n_blocks + 1);
    const int start = n_blocks + 1 - on;
    std::vector<int> res(n_blocks, -1);
    for (int il = start; il < n_blocks; ++il) {
        const int c = std::upper_bound(splits.begin(), splits.end(), (float) (il - start)/on) - splits.begin();
        res[il] = std::min(c, (int) n - 1);
    }
    return res;
}

// what each card needs for layout L at n tokens of chat, from the f16 line
static std::vector<double> guppi_predict(const guppi_line & ln, const guppi_layout & L, int64_t n, int n_kv_layers) {
    const double slack = std::max(256.0, env_num("LLAMA_KV_TIERS_SLACK", 8192));
    std::vector<double> res;
    for (size_t i = 0; i < ln.base.size(); ++i) {
        double v = ln.base[i] + ln.cmp[i]*n + ln.kv[i]*n*bpe(L.main)/2.0;
        for (const auto & r : L.rings) {
            v += ln.kv[i]*(r.second + slack)*bpe(r.first)/2.0;
        }
        if (!L.rings.empty() || L.main != GGML_TYPE_F16) {
            // one layer's chat read as f16 for a batch: 0039's mode 2, and the card's flash attention turning a
            // quantized cache into f16 for a long read (the desktop check: every plan was over without this)
            v += ln.kv[i]*n/std::max(1, n_kv_layers);
        }
        res.push_back(v);
    }
    return res;
}

static bool guppi_fits(const std::vector<double> & need, const std::vector<int64_t> & avail, double floor) {
    double sum_need = 0, sum_avail = 0;
    for (size_t i = 0; i < need.size(); ++i) {
        if (need[i] > (double) avail[i]) {
            return false;
        }
        sum_need  += need[i];
        sum_avail += (double) avail[i];
    }
    return sum_need + floor <= sum_avail;
}

// Lamplight 0630: two backends' devices are one card (the loader's own test: llama.cpp, llama_model_load)
bool guppi_same_card(ggml_backend_dev_t a, ggml_backend_dev_t b) {
    ggml_backend_dev_props pa, pb;
    ggml_backend_dev_get_props(a, &pa);
    ggml_backend_dev_get_props(b, &pb);
    return pa.device_id != nullptr && pb.device_id != nullptr && strcmp(pa.device_id, pb.device_id) == 0;
}

// ---- the plan ----

// Lamplight 0651: set while GUPPI plans again without the guesser, because its first plan left too little chat beside it
static bool g_vk_guesser_left = false;

void guppi_plan_load(common_params & p) {
    if (!guppi_enabled()) {
        return;
    }
    const common_params p_asked = p; // 0651: a second plan starts from what was asked for
    const int64_t t0 = ggml_time_us();
    common_json plan = common_json::object();
    std::vector<std::string> notes;

    const guppi_brain b = guppi_read_brain(p.model.get_paths());
    if (!b.ok) {
        GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain's file can't be read\n");
        return;
    }
    if (b.again_bytes > 0) { // 0670
        notes.push_back("one copy of the layers the brain's file repeats: " + std::to_string(b.again_bytes >> 20) + " MiB less to place");
    }

    // Lamplight 0631: what the user set by hand stays, and GUPPI plans the rest around it. "-c 0" means the brain's own size
    // and stays GUPPI's business. LLAMA_GUPPI_HAND=0: GUPPI's pick replaces the hand-set one (the way before 0631)
    // Lightsmith and Bob from before 0631 pass their own defaults (-c, -ub, --fit), which GUPPI has replaced so far; they would
    // lose speed if those counted as the user's. They can be told by the live refusal dial, which both switch on through the
    // environment, so with it the old way stays until the app says LLAMA_GUPPI_HAND=1: "what I pass is the user's own choice".
    const bool    hand_app = env_str("LLAMA_GUPPI_HAND").empty() && env_on("LAMPLIGHT_REFUSAL_DIAL");
    const bool    hand_on  = env_str("LLAMA_GUPPI_HAND") != "0" && !hand_app;
    auto          hand     = [&](const char * arg) { return hand_on && p.is_by_hand(arg); };
    const int64_t hand_ctx = hand("--ctx-size") && p.n_ctx > 0 ? p.n_ctx : 0;
    const bool    hand_kv  = hand("--cache-type-k") || hand("--cache-type-v");
    const bool    hand_ub  = hand("--ubatch-size") && p.n_ubatch > 0;
    const bool    hand_fit = hand("--fit") && !p.fit_params;
    g_kv_by_hand = GGML_TYPE_COUNT;
    if (hand_kv) { // of two types the wider one is planned with, so the plan is never short
        g_kv_by_hand = bpe(p.cache_type_k) >= bpe(p.cache_type_v) ? p.cache_type_k : p.cache_type_v;
    } else if (hand("--flash-attn") && p.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        g_kv_by_hand = GGML_TYPE_F16; // 8-bit chat memory needs flash attention
    }
    if (hand_app) {
        notes.push_back("started by an app that passes its own defaults: GUPPI picks over them (LLAMA_GUPPI_HAND=1 keeps what is passed)");
    }
    {
        std::string kept;
        auto add = [&](bool on, const std::string & what) { if (on) { kept += (kept.empty() ? "" : ", ") + what; } };
        add(hand_ctx > 0, "chat size " + std::to_string(hand_ctx));
        add(hand_kv, std::string("chat memory ") + ggml_type_name(p.cache_type_k) + "/" + ggml_type_name(p.cache_type_v));
        add(hand_ub, "reading step " + std::to_string(p.n_ubatch));
        add(hand_fit, "--fit off");
        add(hand("--moe-cache-mib"), "expert cache " + std::to_string(p.moe_cache_size >> 20) + " MiB");
        add(hand("--spec-type"), "the guesser (--spec-type)");
        add(hand("--spec-draft-n-max"), "guesses a round " + std::to_string(p.speculative.draft.n_max));
        add(hand("--cache-reuse"), "prompt reuse " + std::to_string(p.n_cache_reuse));
        if (!kept.empty()) {
            notes.push_back("set by hand and kept: " + kept + " (LLAMA_GUPPI_HAND=0 lets GUPPI pick them)");
        }
        // for apps that show who chose what: the options that were passed and stay; everything else in the plan is GUPPI's pick.
        // Placement and the number of chats stay by any way of starting
        common_json by_hand = common_json::array();
        for (const char * o : { "--ctx-size", "--cache-type-k", "--cache-type-v", "--ubatch-size", "--batch-size", "--fit", "--flash-attn",
                                "--moe-cache-mib", "--spec-type", "--spec-draft-n-max", "--cache-reuse" }) {
            if (hand(o) && !(std::string(o) == "--ctx-size" && hand_ctx == 0)) {
                by_hand.push_back(o);
            }
        }
        for (const char * o : { "--n-gpu-layers", "--n-cpu-moe", "--cpu-moe", "--override-tensor", "--parallel", "--cache-ram" }) {
            if (p.is_by_hand(o)) {
                by_hand.push_back(o);
            }
        }
        plan["by_hand"] = by_hand;
    }

    // 0026: flash attention reads each word's and each cell's position instead of a mask table, so a step's mask
    // (step x chat x 2 bytes: 2 GiB at a 4096 step and 256K of chat) never takes card memory. Card-tested (5090 held to
    // 16 GB, Dec 7, 27B): same words, same speed, GUPPI's chat 48K -> 53K; the leftovers audit (Dec 8): 256 MiB freed at
    // 32K with a 4096 step. Set before the measures, so the plan counts the room. It falls back to the table by itself
    // where it can't run (Vulkan, Metal, no flash attention, layers split). A hand-set value stays.
    // Progressive Memory's rings need the table (0039), so a layout with rings is measured and run without it.
    // Lamplight 0506: not for a brain with a sliding window on CUDA (Gemma 4 E4B, Bob #89, Dec 24): there the position
    // mask wrote broken words at reading steps of 2048 and up (release 55; the table, the processor and steps of 512 and
    // 1024 were clean). The table until the kernel is fixed; LLAMA_GUPPI_MASK_POS_SWA=1 sets it anyway.
    g_mask_pos_by_guppi = false;
    if (env_str("LLAMA_KQ_MASK_POS").empty()) {
        if (b.swa && env_str("LLAMA_GUPPI_MASK_POS_SWA") != "1") {
            GUP_INF("%s", "  the position mask (0026) stays off: this brain has a sliding window (LLAMA_GUPPI_MASK_POS_SWA=1 sets it)\n");
        } else {
            env_set("LLAMA_KQ_MASK_POS", "1");
            g_mask_pos_by_guppi = true;
        }
    }
    bool mtp_by_guppi = false;
    // Qwen 4's MTP head drafts by default when the brain's file carries one (the owner, Dec 8: words repeat exactly with
    // it on, so it goes on; 5090 run 2 of the MTP-heads test: n-max 3 best on CUDA, 196/147/167 tok/s against 86 plain,
    // a tie on Vulkan). Only when no guesser was asked for; LLAMA_GUPPI_MTP=0 keeps it off. It is measured as the
    // guesser below like a hand-set one.
    // Lamplight 0629: the head may also sit in its own file beside the brain, and LLAMA_GUPPI_MTP_ARCHS (comma list, "all")
    // names the brains it goes on for: Qwen 4, the only one measured on a card. Others wait for a card run (0034's gate pauses them
    // while under 30% of the guesses are kept; all but Qwen 4, whose repeat guesser weighs each round).
    bool        mtp_file_by_guppi = false;
    const bool  mtp_asked_none = !hand("--spec-type") && !p.speculative.has_dft() && (p.speculative.types.empty() ||
         p.speculative.types == std::vector<common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE });
    // Mistral 5 Nano was measured too and writes slower with its head on a 16 GB card. What the plan can't place comes off again below.
    const std::string mtp_archs = env_str("LLAMA_GUPPI_MTP_ARCHS");
    const bool mtp_arch = mtp_archs.empty() ? b.arch == "qwen4exp" :
                          mtp_archs == "all" || ("," + mtp_archs + ",").find("," + b.arch + ",") != std::string::npos;
    if (mtp_asked_none && env_str("LLAMA_GUPPI_MTP") != "0" && mtp_arch) {
        std::string beside;
        if (!b.mtp_head && env_str("LLAMA_GUPPI_MTP_FILE") != "0") {
            beside = guppi_mtp_beside(p.model.get_paths().front(), b);
        }
        if (b.mtp_head || !beside.empty()) {
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            mtp_by_guppi = true;
            if (!beside.empty()) {
                p.speculative.draft.mparams.path = beside;
                mtp_file_by_guppi = true;
                notes.push_back("the MTP head beside the brain is used: " + beside + " (LLAMA_GUPPI_MTP_FILE=0 leaves it out)");
            }
            notes.push_back(std::string("MTP drafting on (the brain ") + (beside.empty() ? "carries" : "has") + " " +
                            (b.arch == "qwen4exp" ? "Qwen 4's MTP head" : "an MTP head") + "; draft n-max " +
                            std::to_string(p.speculative.draft.n_max) + "; LLAMA_GUPPI_MTP=0 turns it off)");
            if (b.arch != "qwen4exp" && env_str("LLAMA_SPEC_GATE").empty()) {
                env_set("LLAMA_SPEC_GATE", "0.3");
                notes.push_back("guessing pauses while fewer than 30% of the guesses are kept (LLAMA_SPEC_GATE=0.3)");
            }
        }
    }
    // Lamplight 0556: the repeat guesser beside Qwen 4's MTP head: it takes the rounds of text that was read or written
    // before. Its rounds go back up to 15 words, which the delta-net memory does by replay (0130), not by 15 more states.
    // Lamplight 0559: card-tested on CUDA and Vulkan, one chat and four; LLAMA_GUPPI_REPEAT=0 turns it off.
    bool   repeat_on  = false;
    double repeat_mib = 0;        // Lamplight 0575: the RAM the plan keeps for it
    bool   repeat_replay = false; // and whether LLAMA_RS_REPLAY is ours to take back
    // Lamplight 0577: --spec-type adds to the default list, so MTP asked for by hand reads "none, draft-mtp"
    std::vector<common_speculative_type> types_asked = p.speculative.types;
    types_asked.erase(std::remove(types_asked.begin(), types_asked.end(), COMMON_SPECULATIVE_TYPE_NONE), types_asked.end());
    if (b.arch == "qwen4exp" && env_str("LLAMA_GUPPI_REPEAT") != "0" &&
        types_asked == std::vector<common_speculative_type>{ COMMON_SPECULATIVE_TYPE_DRAFT_MTP }) {
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        if (env_str("LLAMA_RS_REPLAY").empty()) {
            env_set("LLAMA_RS_REPLAY", "1");
            repeat_replay = true;
        }
        repeat_on  = true;
        repeat_mib = std::max(0.0, env_num("LLAMA_GUPPI_REPEAT_RAM_MIB", 512));
    }

    const bool turbo     = env_on("LLAMA_GUPPI_TURBO");
    const bool yarn      = env_on("LLAMA_GUPPI_YARN");
    const bool floor_f16 = env_str("LLAMA_GUPPI_KV_FLOOR") == "f16";
    int64_t margin       = (int64_t) (env_num("LLAMA_GUPPI_MARGIN_MIB", 1024) * 1048576.0);
    // a unified chat memory (-np auto) is one pool all chats share: the native size once; else once per chat.
    // Progressive Memory needs one chat at a time (-np 1).
    // Lamplight 0427: several chats of a brain with experts (which go to RAM on a small card) share one chat memory
    // (-kvu): any chat may grow into the room the others don't use, instead of each slot owning a fixed 1/n of it, and
    // the plan sizes one shared chat floor (64K) rather than 64K a slot (npc vkgap1, Dec 22: 64K x 8 slots took 393K of
    // chat and left Vulkan's expert cache 220 MiB; a 64K total floor gave 8 chats 56 -> 92 tok/s on Vulkan, 103 -> 125 on
    // CUDA). With --cache-ram an idle chat is also saved to RAM and its cells freed for the busy ones (upstream, unified
    // only). LLAMA_GUPPI_SLOT_UNIFIED=0 keeps a memory per slot (then the shared floor below, 8K a slot at least);
    // a hand-set LLAMA_GUPPI_CHAT_FLOOR keeps the old plan
    bool slot_unified = false;
    if (p.n_parallel > 1 && !p.kv_unified && b.exps_bytes > 0 && env_str("LLAMA_GUPPI_SLOT_UNIFIED") != "0" &&
        env_str("LLAMA_GUPPI_CHAT_FLOOR").empty() && env_num("LLAMA_GUPPI_SLOT_CHAT_FLOOR", 8192) > 0) {
        p.kv_unified = true;
        slot_unified = true;
    }
    const int n_seq      = p.kv_unified ? 1 : std::max(1, p.n_parallel);
    bool tiers_ok        = p.n_parallel == 1 && !b.swa && !b.mla && p.split_mode != LLAMA_SPLIT_MODE_TENSOR && env_str("LLAMA_KV_SPLIT").empty();
    // Lamplight 0328: the shelf (0049). GUPPI loads the biggest chat the card holds with the experts in RAM and lends
    // the part the chat hasn't reached to the expert cache; as the chat grows it takes that back, the least routed
    // experts leaving the card first. The chat never spills to RAM. (The owner, Dec 13: "always load with the option
    // that gives him the most mobility of movement with his dials and then go to the optimal settings for the
    // available resources"; "load with 1 million chat context and then lend all of it but 32k or 64k to speed".)
    // One chat at a time, plain (untiered) chat memory, no Turbo. Off until a card run shows it wins (the desktop,
    // Dec 14-15, Qwen 4 GSQ with MTP: shelf on 16-33 tok/s on a cold first pass against 44 with the 64K chat and its
    // bigger cache; on Vulkan the full-size MTP chat didn't fit the card): LLAMA_GUPPI_SHELF=1 turns it on.
    bool shelf = env_str("LLAMA_GUPPI_SHELF") == "1" && !turbo && p.split_mode != LLAMA_SPLIT_MODE_TENSOR && !b.swa && !b.mla && env_str("LLAMA_KV_SPLIT").empty() &&
                 env_str("LLAMA_MOE_CACHE_TAIL") != "0" && env_str("LLAMA_MOE_CACHE_LEND").empty() &&
                 env_str("LLAMA_MOE_CACHE_READ_LAYERS").empty() && env_str("LLAMA_MOE_LOOKAHEAD").empty() &&
                 env_str("LLAMA_MOE_STANDIN").empty();
    if (shelf && p.n_parallel != 1) {
        shelf = false;
        notes.push_back("the shelf (chat room lent to the expert cache) needs one chat at a time (-np 1); off");
    }
    if (p.n_parallel != 1 && env_on("LLAMA_GUPPI_TURBO")) {
        notes.push_back("Progressive Memory needs one chat at a time (-np 1); plain types only");
    }

    // the cards
    std::vector<ggml_backend_dev_t> gpus;
    int64_t card_total = 0, card_total_max = 0;
    // Lamplight 0486: the brain split by tensor (-sm tensor): every card holds its slice of each layer and works on every
    // step, so the plan has a line for each card (its own weights, chat and working memory) and the tightest card sets
    // the chat. The expert cache (0041) can't work across a split, so experts that don't fit stay in RAM and the
    // processor runs them. Tricks only tested on one card stay off with it.
    const bool split_tensor = p.split_mode == LLAMA_SPLIT_MODE_TENSOR && p.n_gpu_layers != 0;
    // Lamplight 0335: only the cards the brain will use: the ones asked with -dev, else the separate cards, and built-in
    // graphics only when there is none (as llama_model_load picks). The desktop (Dec 17) has a 5070 Ti and the
    // processor's own graphics, both seen by Vulkan: counting both doubled the expert cache's floor (8045 MiB, CUDA
    // 4068) on a 16 GB card, and every Vulkan row filled the card past its plan.
    std::vector<ggml_backend_dev_t> igpus;
    std::vector<ggml_backend_dev_t> asked;
    for (ggml_backend_dev_t d : p.devices) {
        if (d != nullptr) {
            asked.push_back(d);
        }
    }
    const bool no_card = !p.devices.empty() && asked.empty(); // 0631: --device none by hand, planned as if the card were there before
    for (size_t i = 0; i < ggml_backend_dev_count() && !no_card; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (!asked.empty() && std::find(asked.begin(), asked.end(), d) == asked.end()) {
            continue;
        }
        // Lamplight 0630: a release folder holds the CUDA and the Vulkan backend, and an NVIDIA card is then seen by both. The
        // loader takes the first and skips the other (same PCI id); GUPPI counted two cards and planned Vulkan's rules for a
        // CUDA card. Now the plan skips it too, so nobody has to leave a file out of the folder.
        if (asked.empty() && t == GGML_BACKEND_DEVICE_TYPE_GPU && env_str("LLAMA_GUPPI_ONE_CARD") != "0") {
            const auto twin = std::find_if(gpus.begin(), gpus.end(), [&](ggml_backend_dev_t o) { return guppi_same_card(o, d); });
            if (twin != gpus.end()) {
                notes.push_back(std::string(ggml_backend_dev_name(d)) + " is the same card as " + ggml_backend_dev_name(*twin) + ", counted once");
                continue;
            }
        }
        (t == GGML_BACKEND_DEVICE_TYPE_IGPU && asked.empty() ? igpus : gpus).push_back(d);
    }
    if (gpus.empty()) {
        gpus = igpus;
    } else if (!igpus.empty()) {
        notes.push_back("built-in graphics left out of the plan (the brain uses the separate card" + std::string(gpus.size() > 1 ? "s" : "") + ")");
    }
    // Lamplight 0579 guppi-true-free: plan, cache fill, live guard and game check all read the card's free memory with what other
    // programs really hold taken off. Desktop 5070 Ti with 3 GB of the card held by another program (npc dense6, Dec 27, two runs
    // each): Qwen 4 on CUDA read 4K at 2628 and 2638 tok/s with it, 737 and 743 without, in the words of an empty card. Only there:
    // Qwen 4 on Vulkan was level, and a dense brain that no longer fits went from 99K of chat to 4K and gained nothing.
    // LLAMA_GUPPI_TRUE_FREE=1 sets it for every brain and card, 0 never; a hand-set GGML_CARD_TRUE_FREE wins.
    // Lamplight 0650 guppi-vk-guesser-true-free: also for a dense brain with a DFlash guesser on one Vulkan card (0592). In the first
    // long read the driver takes up to 1.6 GB outside our buffers there. Same desktop, npc dense9 and dense10 (Dec 28, Glimmer 1.5 30B):
    // with 2 GB or more of the card really free beside the plan every run kept 72-79 tok/s; with another program holding 1.2 GB (1.8 GB
    // free) one of three fell to 21 after the first answer, with 1.8 GB held (1.2 GB free) both did.
    bool vk_others = false; // 0652: a dense brain on Vulkan beside programs that hold a good part of the card
    if (!gpus.empty() && env_str("GGML_CARD_TRUE_FREE").empty()) {
        bool cuda = env_str("LLAMA_GUPPI_TEST_BACKEND") == "CUDA";
        bool vk   = env_str("LLAMA_GUPPI_TEST_BACKEND") == "Vulkan"; // 0650
        for (ggml_backend_dev_t d : gpus) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
            cuda = cuda || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "CUDA");
            vk   = vk   || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "Vulkan");
        }
        const auto & types = p.speculative.types;
        const bool vk_guesser = vk && gpus.size() == 1 && p.n_gpu_layers != 0 && b.exps_bytes == 0 && env_str("LLAMA_GUPPI_VK_GUESSER_ROOM") != "0" &&
            (g_vk_guesser_left || (env_str("LLAMA_GUPPI_VK_GUESSER") != "0" &&
             std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != types.end()));
        // Lamplight 0652 guppi-vk-dense-others: and for every other dense brain on one Vulkan card. When others hold more than the
        // share Windows keeps back anyway, the plan also leaves the driver 1024 MiB of its own, not 512, as 0592 does. Same desktop,
        // Glimmer 1.5 30B without a guesser and 1.8 GB held (dense11, Dec 29): 15 tok/s after the first answer in two runs of two with
        // a plan that didn't see it; 51-53 in three of three with this room (the runs whose guesser was left out). A card nobody
        // else uses keeps its plan.
        const bool vk_dense = vk && gpus.size() == 1 && p.n_gpu_layers != 0 && b.exps_bytes == 0 && !vk_guesser &&
            (env_str("LLAMA_GUPPI_VK_GUESSER_ROOM") != "0" ||
             std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) == types.end());
        size_t free0 = 0, free1 = 0, tot0 = 0;
        ggml_backend_dev_memory(gpus[0], &free0, &tot0);
        if (env_num("LLAMA_GUPPI_TRUE_FREE", (cuda && b.exps_bytes > 0) || vk_guesser || vk_dense ? 1 : 0) != 0) {
            env_set("GGML_CARD_TRUE_FREE", "1");
            notes.push_back("the card's free memory leaves out what other programs hold (GGML_CARD_TRUE_FREE=1, card-tested; LLAMA_GUPPI_TRUE_FREE=0 off)");
            ggml_backend_dev_memory(gpus[0], &free1, &tot0);
            vk_others = vk_dense && free1 + (64u << 20) < free0;
        }
    }
    for (ggml_backend_dev_t d : gpus) {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        card_total += (int64_t) tot;
        card_total_max = std::max<int64_t>(card_total_max, (int64_t) tot);
    }
    // tests only: every card has this much free (and in all), KiB
    const double test_card_kib = env_num("LLAMA_GUPPI_TEST_CARD_KIB", -1);
    if (test_card_kib >= 0 && !gpus.empty()) {
        card_total     = (int64_t) (test_card_kib*1024) * (int64_t) gpus.size();
        card_total_max = (int64_t) (test_card_kib*1024);
    }
    const bool on_card = !gpus.empty() && p.n_gpu_layers != 0;
    // Lamplight 0335: a bigger margin on Vulkan. The desktop (Dec 17, Qwen 4 GSQ + MTP, two runs, 7 Vulkan rows): every
    // slow row had spilled into shared RAM at load or in the 48K read (shared 1.5-2.4 GB against a 1.26 GB baseline;
    // writes 3-13 tok/s), every fast row hadn't (writes 42-55), whatever the chat memory type (q8_0 and f16 were each
    // fast once and slow once). The plan with a 1024 MiB margin left the card at 0-511 MiB free during the read.
    // LLAMA_GUPPI_MARGIN_MIB set by hand wins; LLAMA_GUPPI_VK_MARGIN_MIB sets the Vulkan one (default 2048).
    bool on_vk = env_str("LLAMA_GUPPI_TEST_BACKEND") == "Vulkan";
    for (ggml_backend_dev_t d : gpus) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        on_vk = on_vk || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "Vulkan");
    }
    if (on_card && env_str("LLAMA_GUPPI_MARGIN_MIB").empty()) {
        const bool vk = on_vk;
        const int64_t vk_margin = (int64_t) (env_num("LLAMA_GUPPI_VK_MARGIN_MIB", 1024) * 1048576.0);
        if (vk && vk_margin > margin) {
            margin = vk_margin;
            notes.push_back("Vulkan keeps " + std::to_string(margin >> 20) + " MiB of the card free (LLAMA_GUPPI_VK_MARGIN_MIB)");
        }
        // npc Dec 17 (2 GB margin, 3 rows): the margin cost chat (49K, not 64K) and the card still filled at the first
        // whole step, ~1.7 GB past what it held after load (scratch logging showed <300 MiB of new buffers: the rest
        // was memory made at load but only counted by Windows once touched). So on Vulkan the warm-up reads one whole
        // step, and the live check gives the expert cache back when the card is short while nothing works.
        if (vk && env_str("LLAMA_GUPPI_VK_WARM") != "0" && env_str("LLAMA_WARMUP_FULL_STEP").empty()) {
            env_set("LLAMA_WARMUP_FULL_STEP", "1");
            notes.push_back("Vulkan: the warm-up reads one whole step so the card's real use shows before the first prompt (LLAMA_GUPPI_VK_WARM=0 off)");
        }
    }
    // Lamplight 0571 guppi-vk-home: Windows can put a new card buffer into the PC's RAM though the card has room, and every word
    // then works over PCIe; 0572 times each big one and gets another. Desktop 5070 Ti, Dec 27 (Mistral 5 Nano IQ2_XXS, 3929
    // tokens read): 142-156 tok/s with it, 57 and 113 when only looking (writes 18-24, and 3 once most of the cache was out
    // there), all 30 buffers came back, the same words. Read once, at the first card buffer, so this comes before the first
    // measure. LLAMA_GUPPI_VK_HOME=0 off; a hand-set GGML_VK_HOME_CHECK wins.
    // Lamplight 0591 left it off for every dense brain: with it Glimmer 1.5 30B and its guesser on that desktop fell to about 20 tok/s
    // after the first answer in 7 of 10 runs (npc dense4 to dense7), as the driver's own memory found no room later. But without it all
    // five runs of dense8 (Dec 28) wrote 26 tok/s from the start: 1783 MiB less was on the card, the size of the brain's and the
    // guesser's working memory together.
    // Lamplight 0592 guppi-vk-guesser-room: so a dense brain with a DFlash guesser gets the check AND a bigger spare for the driver
    // (1024 MiB, not 512, see LLAMA_GUPPI_VK_WHOLE_SPARE_MIB below). LLAMA_GUPPI_VK_GUESSER_ROOM=0: as 0591 left it.
    // Same desktop, dense9 (Dec 28), three runs each, tok/s: this 72-79 (57K chat), as 0591 left it 38-41 (106K), the check alone
    // 20-22 after the first answer, the bigger spare alone 72-79, no guesser 52-54 (234K).
    // Lamplight 0593 guppi-vk-guesser-out: LLAMA_GUPPI_VK_GUESSER=0 leaves a DFlash guesser out beside a dense brain on Vulkan.
    const auto & vk_types = p.speculative.types;
    bool vk_dense_dflash = on_card && on_vk && gpus.size() == 1 && b.exps_bytes == 0 &&
        std::find(vk_types.begin(), vk_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != vk_types.end();
    if (vk_dense_dflash && g_vk_guesser_left) { // 0651, see the end of the plan
        p.speculative.types         = { COMMON_SPECULATIVE_TYPE_NONE };
        p.speculative.draft.mparams = {};
        vk_dense_dflash = false;
        notes.push_back("the guesser is left out: beside it, the driver's room and what other programs hold, the card has too little left for "
                        "the chat (LLAMA_GUPPI_VK_GUESSER=1 keeps it, 0651)");
        GUP_WRN("LLAMA_GUPPI: %s\n", notes.back().c_str());
    } else if (vk_dense_dflash && env_str("LLAMA_GUPPI_VK_GUESSER") == "0") {
        p.speculative.types         = { COMMON_SPECULATIVE_TYPE_NONE };
        p.speculative.draft.mparams = {};
        vk_dense_dflash = false;
        notes.push_back("the guesser is left out beside a dense brain on Vulkan (LLAMA_GUPPI_VK_GUESSER=0, 0593)");
        GUP_WRN("LLAMA_GUPPI: %s\n", notes.back().c_str());
    }
    const bool vk_guesser_room = (vk_dense_dflash || g_vk_guesser_left) && env_str("LLAMA_GUPPI_VK_GUESSER_ROOM") != "0";
    if (on_card && on_vk && env_str("GGML_VK_HOME_CHECK").empty() &&
        env_num("LLAMA_GUPPI_VK_HOME", b.exps_bytes > 0 || vk_guesser_room ? 1 : 0) != 0) {
        env_set("GGML_VK_HOME_CHECK", "1");
        notes.push_back("Vulkan: card memory that lands in the PC's RAM is noticed and asked for again (GGML_VK_HOME_CHECK=1, card-tested; "
                        "LLAMA_GUPPI_VK_HOME=0 off)");
    }
    // Lamplight 0466, 0475: the guesser runs in the main brain's working memory (llama-context.cpp share-work), and the plan
    // counts it so; the room goes to the expert cache. On by default for Qwen 4 with MTP and one chat on Vulkan. Desktop
    // 5070 Ti, Dec 23 (Qwen 4 35B GSQ-RCO IQ3_XXS, 48K read, 2 runs each way): 638 MiB more expert cache, reads 1871-1880
    // -> 1921 tok/s, writes 96-97 -> 100 and 127, the same words. CUDA got 467 MiB more and the same speed, so it stays off
    // there. LLAMA_GUPPI_SHARE_WORK=0 off, =1 on everywhere; a hand-set LLAMA_SHARE_COMPUTE_BUFFERS wins.
    if (env_str("LLAMA_SHARE_COMPUTE_BUFFERS").empty()) {
        bool mtp = false;
        const bool guesser = guppi_has_guesser(p, &mtp);
        const bool tested  = b.arch == "qwen4exp" && mtp && on_card && on_vk && !split_tensor && (p.n_parallel == 1 || p.n_parallel_auto);
        if (guesser && env_num("LLAMA_GUPPI_SHARE_WORK", tested ? 1 : 0) != 0) {
            env_set("LLAMA_SHARE_COMPUTE_BUFFERS", "1");
            notes.push_back("the guesser runs in the main brain's working memory (LLAMA_SHARE_COMPUTE_BUFFERS=1, 0466; LLAMA_GUPPI_SHARE_WORK=0 off)");
        }
    }
    // Lamplight 0632: how many words MTP guesses a round is GUPPI's too, unless --spec-draft-n-max says it. The plan sets the most
    // it may take (7 for a dense brain on CUDA, whose exact rounds hold 8 rows; 4 on Vulkan, where more filled a 16 GB card,
    // 0555; 3 with experts, where each guessed word reads its own), less where the card is short; while writing, the server
    // times rounds of different lengths once and then picks each round's length from how many guesses are kept (guppi_guess).
    // Qwen 4 keeps 3: card-tested, and its repeat guesser weighs the rounds. Off until a card run shows a gain:
    // LLAMA_GUPPI_GUESS=1 turns it on, =2 to 7 also sets the most.
    bool guess_tune = false;
    if (types_asked == std::vector<common_speculative_type>{ COMMON_SPECULATIVE_TYPE_DRAFT_MTP } && b.arch != "qwen4exp" &&
        !hand("--spec-draft-n-max") && env_num("LLAMA_GUPPI_GUESS", 0) > 0 && env_str("LLAMA_SPEC_TREE").empty() && env_str("LLAMA_SPEC_TUNE").empty()) {
        const int asked = (int) env_num("LLAMA_GUPPI_GUESS", 0);
        const int most  = asked > 1 ? asked : !on_card || b.exps_bytes > 0 || split_tensor ? 3 : on_vk ? 4 : 7;
        p.speculative.draft.n_max = std::max(1, std::min(7, most));
        env_set("LLAMA_SPEC_TUNE", "1");
        guess_tune = true;
    }
    // Lamplight 0555: a dense brain with a DFlash guesser on one card checks its guesses with plain decoding's bits and one read
    // of each weight for the whole round. Desktop 5070 Ti, Dec 26, Muse Glimmer 1.5 30B IQ3_XXS, code/explain/summary tok/s:
    //   CUDA (0552 with 0232 and 0233): plain 61/56/61, 3 guesses 109/102/115, 7 guesses 113/97/125; 0552 alone 65/61/69 at 7,
    //     so the three keys go together
    //   Vulkan (0243 with 0554): plain 48/49/50, 3 guesses 69/75/78 (45/46/51 without 0554). Past 4 guesses the card filled up
    //     and Windows moved the guesser to RAM (24-51 tok/s), so more guesses leave the keys alone
    // The kernels read the keys once, at the first tensor placed (CUDA) or when the card is made (Vulkan), so this comes before
    // the first measure. A hand-set key leaves them all alone; LLAMA_GUPPI_ROUNDS=0 off, =1 for the other guessers too (MTP
    // asked for by hand, a small brain: not measured with these keys on today's engine). Lamplight 0629: MTP that GUPPI turned
    // on for a dense brain gets them too, so its words are plain decoding's.
    {
        const auto & sp_types = p.speculative.types;
        const bool dflash = std::find(sp_types.begin(), sp_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != sp_types.end();
        if (on_card && gpus.size() == 1 && b.exps_bytes == 0 && guppi_has_guesser(p) && env_num("LLAMA_GUPPI_ROUNDS", dflash || mtp_by_guppi ? 1 : 0) != 0) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpus[0]);
            const std::string  backend = reg != nullptr ? ggml_backend_reg_name(reg) : "";
            const char * off = "(LLAMA_GUPPI_ROUNDS=0 off, 0555)";
            if (!on_vk && (backend == "CUDA" || env_str("LLAMA_GUPPI_TEST_BACKEND") == "CUDA") && env_str("GGML_CUDA_EXACT_ROUNDS").empty() &&
                env_str("GGML_CUDA_FLYX_ROUNDS").empty() && env_str("GGML_CUDA_FLYX_STAGE_ONCE").empty()) {
                env_set("GGML_CUDA_EXACT_ROUNDS", "1");
                env_set("GGML_CUDA_FLYX_ROUNDS", "1");
                env_set("GGML_CUDA_FLYX_STAGE_ONCE", "1");
                notes.push_back(std::string("guesses are checked with plain decoding's bits and one weight read a round ") + off);
                // Lamplight 0567: these kernels and the guesser's own scratch take 0.4-0.5 GB no plan sees; 1024 MiB left 459-720 free,
                // and under 512 the live guard halves the reading step in the middle of a prompt (5 of 8 long reads, Dec 26)
                if (env_str("LLAMA_GUPPI_MARGIN_MIB").empty()) {
                    margin += (int64_t) (env_num("LLAMA_GUPPI_ROUNDS_SPARE_MIB", 256) * 1048576.0);
                }
            }
            if (on_vk && p.speculative.draft.n_max <= 4 && env_str("GGML_VK_EXACT_ROUNDS").empty() && env_str("GGML_VK_ROUNDS_Q8").empty()) {
                auto fn = backend == "Vulkan" ? (bool (*)(void)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_device_made") : nullptr;
                if (fn != nullptr && fn()) {
                    notes.push_back("the card was made before the plan, so guesses are checked the old way (0555)");
                } else {
                    env_set("GGML_VK_EXACT_ROUNDS", "1");
                    env_set("GGML_VK_ROUNDS_Q8", "1");
                    notes.push_back(std::string("guesses are checked with plain decoding's bits and one weight read a round, 8-bit activations ") + off);
                }
            }
        }
    }
    // Lamplight 0587: on Vulkan, IQ2, IQ3 and IQ4_NL weights are multiplied with 8-bit activations (0554, 0581, 0582), as CUDA does.
    // Desktop 5070 Ti, Dec 27 and 28, writing tok/s without -> with: Nano 95B WICK-2-R 36-39 -> 39-40, Glimmer 1.5 30B WICK without a
    // guesser 48-50 -> 53-54; Qwen 4 35B WICK-3-R spends 4-5% less time a round of guesses. The words are another rounding's and
    // repeat. A dense brain with a guesser is 0555's business. The key is read when the card is made, so this comes before the first
    // measure. LLAMA_GUPPI_VK_Q8=0 off; a hand-set key wins.
    if (on_card && on_vk && gpus.size() <= 1 && (b.exps_bytes > 0 || !guppi_has_guesser(p)) && env_str("GGML_VK_ROUNDS_Q8").empty() &&
        env_str("LLAMA_GUPPI_VK_Q8") != "0") {
        ggml_backend_reg_t reg = gpus.empty() ? nullptr : ggml_backend_dev_backend_reg(gpus[0]);
        auto fn = reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "Vulkan" ?
            (bool (*)(void)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_device_made") : nullptr;
        if (fn != nullptr && fn()) {
            notes.push_back("the card was made before the plan, so IQ2 and IQ3 weights keep the float kernels (0587)");
        } else {
            env_set("GGML_VK_ROUNDS_Q8", "1");
            notes.push_back("Vulkan: IQ2, IQ3 and IQ4_NL weights are multiplied with 8-bit activations (GGML_VK_ROUNDS_Q8=1, card-tested; "
                            "LLAMA_GUPPI_VK_Q8=0 off)");
        }
    }
    // Lamplight 0588: a DFlash guesser with a window reads only the end of a prompt (0584): the same guesses and words. Desktop
    // 5070 Ti, Dec 27, Glimmer 1.5 30B on CUDA: a 25K prompt 1805-1812 -> 1840-1849 tok/s. LLAMA_GUPPI_PROMPT_SKIP=0 off.
    {
        const auto & sp_types = p.speculative.types;
        const bool dflash = std::find(sp_types.begin(), sp_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != sp_types.end();
        if (on_card && dflash && env_str("LLAMA_SPEC_PROMPT_SKIP").empty() && env_str("LLAMA_GUPPI_PROMPT_SKIP") != "0") {
            env_set("LLAMA_SPEC_PROMPT_SKIP", "1");
            notes.push_back("the guesser reads only the end of a prompt that it can see (LLAMA_SPEC_PROMPT_SKIP=1, 0584; LLAMA_GUPPI_PROMPT_SKIP=0 off)");
        }
    }
    // Lamplight 0567: a DFlash guesser beside a dense brain takes less of the card. (1) It reads the brain's rows in steps of 256
    // instead of the brain's own step, so its working memory (0.2 GB at step 512, 0.5 GB at 2048 for a 6656-wide brain) is small
    // enough to live inside the brain's (0466). (2) The rows kept for it are one batch of 5 x 6656 floats a word (260 MiB at the
    // default batch of 2048): the batch is no longer than the reading step. Measured for Muse Glimmer 1.5 30B: 420 MiB less at
    // step 512, 555 MiB at 2048. Only the guesses are read in other steps, so the words stay. A hand-set
    // --spec-draft-n-ubatch, -b or LLAMA_SHARE_COMPUTE_BUFFERS stays; LLAMA_GUPPI_GUESSER_LEAN=0 off.
    bool guesser_lean = false;
    {
        const auto & sp_types = p.speculative.types;
        const bool dflash = std::find(sp_types.begin(), sp_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != sp_types.end();
        guesser_lean = dflash && on_card && gpus.size() == 1 && b.exps_bytes == 0 && env_str("LLAMA_GUPPI_GUESSER_LEAN") != "0";
        if (guesser_lean) {
            if (p.speculative.draft.n_ubatch <= 0) {
                p.speculative.draft.n_ubatch = 256;
            }
            if (p.n_batch == common_params().n_batch) {
                p.n_batch = 512; // raised to the reading step below
            }
            if (env_str("LLAMA_SHARE_COMPUTE_BUFFERS").empty() && env_str("LLAMA_GUPPI_SHARE_WORK") != "0") {
                env_set("LLAMA_SHARE_COMPUTE_BUFFERS", "1");
            }
            // Lamplight 0568: the plan measures the brain without the rows it keeps for the guesser; with this the working memory
            // stays that size and is not made again on the full card at the first prompt
            if (env_str("LLAMA_DFLASH_ROWS_EARLY").empty()) {
                env_set("LLAMA_DFLASH_ROWS_EARLY", "1");
            }
            notes.push_back("the guesser reads in steps of " + std::to_string(p.speculative.draft.n_ubatch) + " and works in the main brain's memory (LLAMA_GUPPI_GUESSER_LEAN=0 off, 0567)");
        }
    }
    // Lamplight 0444: on CUDA, Qwen 4's attention reads lists of the picked cells instead of a mask over the whole chat. Desktop
    // 5070 Ti, Dec 23 (Qwen 4 35B GSQ-RCO IQ3_XXS, MTP n-max 3, the server's default slots, one chat, 20 replies a run at a 45K chat, 3 runs each way): 103-105
    // -> 108-118 tok/s, reads 2645-2797 -> 2875-2921. The words change with it (another summing order) and repeat, so it goes
    // on only with an MTP guesser and only on CUDA (Vulkan was slower). The lists need one chat memory: one slot, or several that
    // share it (four chats writing at once, 6 runs each way: 82-87 -> 89-104 tok/s together). Set before the measures, as the
    // context's working memory is smaller with it. LLAMA_GUPPI_QSA_ROWS=0 off; a hand-set key wins.
    bool qsa_rows_by_guppi = false;
    if (b.arch == "qwen4exp" && on_card && !on_vk && !split_tensor && (p.n_parallel == 1 || p.kv_unified) && env_str("LLAMA_GUPPI_QSA_ROWS") != "0" &&
        env_str("LLAMA_QSA_ROWS").empty() && env_str("LLAMA_KV_TIERS").empty()) {
        bool on_cuda = env_str("LLAMA_GUPPI_TEST_BACKEND") == "CUDA";
        for (ggml_backend_dev_t d : gpus) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
            on_cuda = on_cuda || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "CUDA");
        }
        bool mtp = false;
        if (on_cuda && guppi_has_guesser(p, &mtp) && (mtp || mtp_file_by_guppi)) {
            env_set("LLAMA_QSA_ROWS", "1");
            qsa_rows_by_guppi = true;
        }
    }
    // Lamplight 0353 guppi-mmproj: the picture reader (--mmproj) loads on the cards after the brain, so its weights and
    // its worst-case working memory are kept out of the room GUPPI sizes the chat, the expert cache and the fit in. Before,
    // only the fit at load counted it (server-context adds it to the fit target), after GUPPI had already given that room
    // to the chat; with Muse Glimmer 1.5 (a 1.8B vision tower, up to 4096 picture rows) that is gigabytes on a 16 GB
    // card. Measured with the same no-weights pass the server uses (mtmd_get_memory_usage). LLAMA_GUPPI_MMPROJ=0: the
    // old way. Tests only: LLAMA_GUPPI_TEST_MMPROJ_MIB pretends the reader needs that much on every card.
    std::map<std::string, int64_t> mm_on_card; // card name -> bytes
    int64_t mm_mib = 0;
    bool mm_moved = false; // 0361
    if (on_card && env_str("LLAMA_GUPPI_MMPROJ") != "0") {
        if (!p.mmproj.path.empty() && p.mmproj_use_gpu) {
            mtmd_context_params mpp = mtmd_context_params_default();
            mpp.use_gpu          = true;
            mpp.device           = p.mmproj_device;
            mpp.print_timings    = false;
            mpp.n_threads        = p.cpuparams.n_threads;
            mpp.flash_attn_type  = p.flash_attn_type;
            mpp.warmup           = p.warmup;
            mpp.image_min_tokens = p.image_min_tokens;
            mpp.image_max_tokens = p.image_max_tokens;
            mpp.batch_max_tokens = p.mtmd_batch_max_tokens;
            const mtmd_memory_usage u = mtmd_get_memory_usage(p.mmproj.path.c_str(), mpp);
            for (const auto & [dev, size] : u.backend_mem_usage) {
                const auto t = ggml_backend_dev_type(dev);
                if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    mm_on_card[ggml_backend_dev_name(dev)] += (int64_t) size;
                }
            }
            if (u.backend_mem_usage.empty()) {
                notes.push_back("the picture reader couldn't be measured; its room is left to the fit at load");
            }
        }
        if (const double tm = env_num("LLAMA_GUPPI_TEST_MMPROJ_MIB", -1); tm >= 0) {
            for (ggml_backend_dev_t d : gpus) {
                mm_on_card[ggml_backend_dev_name(d)] = (int64_t) (tm * 1048576.0);
            }
        }
        for (const auto & [name, bytes] : mm_on_card) {
            mm_mib = std::max<int64_t>(mm_mib, bytes >> 20);
        }
        if (mm_mib > 0) {
            notes.push_back("the picture reader keeps " + std::to_string(mm_mib) + " MiB of the card for itself (LLAMA_GUPPI_MMPROJ=0 off)");
        }
    }

    // Lamplight 0596: LoRAs named at start (--lora) load before the chat and the expert cache, so the plan leaves their room
    // on each card. By file size: the part of a LoRA on experts kept in RAM goes there, so this can only be too careful.
    int64_t lora_bytes = 0;
    if (on_card) {
        for (const auto & la : p.lora_adapters) {
            std::error_code ec;
            const auto n = la.path.empty() ? 0 : std::filesystem::file_size(std::filesystem::u8path(la.path), ec);
            lora_bytes += ec ? 0 : (int64_t) n;
        }
        if (lora_bytes > 0) {
            notes.push_back("the LoRAs keep " + std::to_string((lora_bytes >> 20) + 1) + " MiB of the card");
        }
    }

    double ram_res = -1, ram_avail = -1, ram_commit = -1;
    llama_host_ram_mib(&ram_res, &ram_avail, &ram_commit);
    if (const double tr = env_num("LLAMA_GUPPI_TEST_RAM_AVAIL_MIB", -1); tr >= 0) {
        ram_avail = tr; // tests only: a pretended free RAM for the plan (0341)
    }

    // Lamplight 0575 guppi-repeat-ram: the plan counts the repeat guesser's RAM: 29 MiB for the text it holds, the pending
    // rows in saved chats and what its longer rounds work with. On the desktop 5070 Ti (Dec 26, Qwen 4 35B WICK-3-R) free RAM
    // was at most 444 MiB lower with it, one chat or four, CUDA or Vulkan. It comes off the free RAM before anything is
    // placed. Where free RAM can't hold the experts and the guesser both, the experts come first and it stays off.
    // LLAMA_GUPPI_REPEAT_RAM_MIB sets the room (default 512, 0: not counted, and never left out for RAM).
    const double ram_whole = ram_avail; // before the guesser's room
    auto repeat_fits = [&](double experts_mib) {
        return repeat_mib <= 0 || ram_avail < 0 || ram_avail - env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072) >= experts_mib;
    };
    auto repeat_off = [&](double experts_mib) {
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        if (repeat_replay) {
            env_unset("LLAMA_RS_REPLAY");
        }
        notes.push_back("the repeat guesser stays off: free RAM (" + std::to_string((int64_t) ram_whole) + " MiB, " +
                        std::to_string((int64_t) env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072)) + " kept free) can't hold the experts (" +
                        std::to_string((int64_t) experts_mib) + " MiB) and its " + std::to_string((int64_t) repeat_mib) +
                        " MiB, and the experts come first (LLAMA_GUPPI_REPEAT_RAM_MIB=0 keeps it on)");
        ram_avail  = ram_whole;
        repeat_mib = 0;
        repeat_on  = false;
    };
    if (repeat_mib > 0 && ram_avail >= 0) {
        ram_avail = std::max(0.0, ram_avail - repeat_mib);
        if (!on_card && !repeat_fits((double) b.exps_bytes/1048576.0)) {
            repeat_off((double) b.exps_bytes/1048576.0);
        }
    }

    // Lamplight 0520 guppi-vk-tight: on Vulkan, when free RAM can't hold every expert (so 0341 keeps some expert layers
    // on the card and the expert cache gets what is left), the matrix shaders go off coopmat2 and the pinned spare falls
    // from 3072 to 1024 MiB. With coopmat2 the driver takes ~2 GB of the card outside our buffers at once (0385 trace:
    // +2020 MiB in one graph after warm-up), and with the static layers and the 3072 spare that overfills the card: the
    // device is lost (npc Dec 24, 5070 Ti, 32 GB RAM, Mistral 5 Nano WICK-2-R IQ2_XXS, iq2-12/14/20: every default
    // row). With GGML_VK_DISABLE_COOPMAT2=1 the driver takes 163-345 MiB, and 1024 spare ran twice with the same words in
    // all four writes (iq2-17 g3, iq2-20 h3: writes 42.2-45.3 tok/s, reads 653/683). Flash attention alone off coopmat2
    // (0519) still let the driver take 1.1-2.1 GB and lost the device in 2 of 3 rows. A card picks its shaders when it is
    // made, so this is decided before GUPPI's first measure; if the card is made already, coopmat2 and the 3072 spare
    // stay. LLAMA_GUPPI_VK_TIGHT=0: old; a hand-set GGML_VK_DISABLE_COOPMAT2 or LLAMA_GUPPI_VK_PINNED_SPARE_MIB is kept.
    {
        bool vk_dev = env_str("LLAMA_GUPPI_TEST_BACKEND") == "Vulkan";
        ggml_backend_reg_t vk_reg = nullptr;
        for (ggml_backend_dev_t d : gpus) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
            if (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "Vulkan") {
                vk_dev = true;
                vk_reg = reg;
            }
        }
        const double ram_keep = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
        const double exps_mib = (double) b.exps_bytes/1048576.0;
        // 0575: when RAM is short the repeat guesser goes first, so its room doesn't count here
        const bool ram_short = ram_whole >= 0 && exps_mib > 0 && exps_mib > ram_whole - ram_keep;
        if (vk_dev && on_card && ram_short && env_str("LLAMA_GUPPI_VK_TIGHT") != "0") {
            bool made = env_str("LLAMA_GUPPI_TEST_VK_MADE") == "1"; // tests only: a card made already
            if (vk_reg != nullptr) {
                auto fn = (bool (*)(void)) ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_vk_device_made");
                made = made || (fn != nullptr && fn());
            }
            bool cm2_off = getenv("GGML_VK_DISABLE_COOPMAT2") != nullptr;
            if (!cm2_off && !made) {
                env_set("GGML_VK_DISABLE_COOPMAT2", "1");
                cm2_off = true;
                notes.push_back("Vulkan with free RAM short of the experts (" + std::to_string((int64_t) exps_mib) + " MiB, " +
                                std::to_string((int64_t) ram_whole) + " MiB free): the matrix shaders go off coopmat2, so the "
                                "driver keeps ~0.3 GB of the card instead of ~2 GB (LLAMA_GUPPI_VK_TIGHT=0 off, 0520)");
            } else if (!cm2_off) {
                notes.push_back("Vulkan with free RAM short of the experts: the card was made before the plan, so coopmat2 "
                                "and the 3072 MiB spare stay (0520)");
            }
            if (cm2_off && env_str("LLAMA_GUPPI_VK_PINNED_SPARE_MIB").empty()) {
                env_set("LLAMA_GUPPI_VK_PINNED_SPARE_MIB", "1024");
                notes.push_back("Vulkan off coopmat2: the pinned spare is 1024 MiB, not 3072 (0520)");
            }
        }
    }

    // the reading step: 2048 beat FLYX on the 5070 Ti (16 GB); smaller cards get smaller steps, and the live guard
    // takes a step down live when the card can't hold it at the moment
    int32_t ub = 512;
    if (on_card) {
        ub = card_total_max >= (12ll << 30) ? 2048 : card_total_max >= (6ll << 30) ? 1024 : 512;
    }
    if (const std::string u = env_str("LLAMA_GUPPI_UBATCH"); !u.empty() && atoi(u.c_str()) >= 32) {
        ub = atoi(u.c_str()); // tests and the lab's A/B runs only
    } else if (const double ts = env_num("LLAMA_GUPPI_TEST_STEP", 0); ts >= 32) {
        ub = (int32_t) ts; // tests only: a pretended card's first step, which GUPPI may still take down (0325)
    }

    if (hand_ub) { // 0631; a step is never longer than the batch
        ub = std::min(p.n_ubatch, p.n_batch);
    } else if (hand("--batch-size") && p.n_batch >= 32) {
        ub = std::min(ub, p.n_batch);
    }
    const bool step_by_hand = hand_ub || (hand("--batch-size") && p.n_batch <= ub);

    const int64_t native = b.n_ctx_train > 0 ? (int64_t) b.n_ctx_train : 4096;
    const int64_t target = hand_ctx > 0 ? hand_ctx : native * n_seq;
    const int64_t least  = std::min<int64_t>(4096, target); // the smallest chat worth planning
    const int64_t na = std::min<int64_t>(4096, std::max<int64_t>(256, round_down(target/4, 256)));
    const int64_t nb = std::min<int64_t>(16384, std::max<int64_t>(na + 256, round_down(target, 256)));

    // the chat the brain's weights are kept on the card for: below it the experts go to RAM (rival bench, Dec 6: a 16 GB
    // card kept gpt-oss-20b's native 131K at f16 with the experts in RAM, 35 tok/s, where the whole brain fits the card
    // with a shorter chat). The weights come first, then the chat shrinks or its memory goes to 8 bits.
    int64_t chat_floor = std::min<int64_t>(target, (int64_t) env_num("LLAMA_GUPPI_CHAT_FLOOR", 65536) * n_seq);
    // Lamplight 0427: with several slots the floor is the one-chat floor (64K) shared by the slots, at least
    // LLAMA_GUPPI_SLOT_CHAT_FLOOR (8192) each, instead of 64K for every slot. 64K x 8 slots asked for 524K of chat: the
    // card held 393K (5.6 GB) and the expert cache fell to 220 MiB on Vulkan (npc vkgap1, Dec 22, Qwen 4 35B, 8 slots of
    // ~7K: summed writes 56 -> 92 tok/s and reads 1054 -> 1719 with 8K a slot; CUDA 103 -> 125, 1824 -> 2068).
    // LLAMA_GUPPI_SLOT_CHAT_FLOOR=0 keeps 64K a slot; a hand-set LLAMA_GUPPI_CHAT_FLOOR keeps its old meaning (per slot)
    bool slot_floor = false;
    if (n_seq > 1 && env_str("LLAMA_GUPPI_CHAT_FLOOR").empty() && env_num("LLAMA_GUPPI_SLOT_CHAT_FLOOR", 8192) > 0) {
        const int64_t per = (int64_t) env_num("LLAMA_GUPPI_SLOT_CHAT_FLOOR", 8192);
        const int64_t shared = round_down(std::max<int64_t>(65536, per * n_seq), 256);
        if (shared < chat_floor) {
            chat_floor = std::min<int64_t>(target, shared);
            slot_floor = true;
        }
    }

    if (hand_ctx > 0) {
        chat_floor = target;
        slot_floor = false;
    }

    llama_model_params mp = common_model_params_to_llama(p);
    bool experts_home = false; // the experts stay in RAM and the expert cache holds the busy ones on the card
    uint64_t exps_home_bytes = b.exps_bytes; // 0341: the experts that live in RAM (less those kept on the card)
    double   hand_host_mib = 0;              // 0341: other tensors sent to RAM by hand
    const bool user_overrides = !p.tensor_buft_overrides.empty() && p.tensor_buft_overrides[0].pattern != nullptr;
    // Lamplight 0340: hand-set overrides that place no expert (Lightsmith, Dec 18: -ot per_layer_token_embd=CPU) leave
    // the experts to GUPPI, which sends them home behind the hand-set ones instead of squeezing the chat to 4096 and
    // leaving the rest to the fit (UD-Q4_K_XL on 16 GB: 4,096 x 2 chat, 3.5 tok/s). LLAMA_GUPPI_OT_EXPERTS=0: old
    bool user_places_experts = false;
    if (user_overrides) {
        static const char * probe[] = { "blk.0.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight", "blk.2.ffn_gate_exps.weight",
                                        "blk.3.ffn_gate_up_exps.weight", "blk.39.ffn_up_exps.weight", "blk.0.ffn_up_chexps.weight" };
        for (const auto & o : p.tensor_buft_overrides) {
            if (o.pattern == nullptr) {
                break;
            }
            try {
                const std::regex re(o.pattern);
                for (const char * t : probe) {
                    user_places_experts = user_places_experts || std::regex_search(t, re);
                }
            } catch (const std::exception &) {
                user_places_experts = true; // a pattern we can't read: keep the old way, hands off
            }
        }
        if (env_str("LLAMA_GUPPI_OT_EXPERTS") == "0") {
            user_places_experts = true;
        }
    }
    const bool experts_by_hand = user_overrides && user_places_experts;

    guppi_layout sharp;
    guppi_line   line;
    std::vector<int64_t> avail;
    std::vector<int64_t> dev_free; // what each card reports free, in the loader's order (0648)
    bool have_line = false;
    int64_t host_base = 0; // Lamplight 0524: the RAM the brain asks for at the smallest chat (its weights, most of it)
    // whether what a chat or step works with in RAM past that is over the free RAM (what the card can't run runs there)
    auto host_over = [&](const guppi_measure & m) {
        return on_card && ram_avail >= 0 &&
               (double) (m.host_need - host_base)/1048576.0 > std::max(0.0, ram_avail - env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072));
    };

    auto measure_line = [&]() {
        const guppi_measure a = guppi_measure_at(p, mp, na, sharp, ub);
        const guppi_measure c = guppi_measure_at(p, mp, nb, sharp, ub);
        host_base = a.host_need;
        avail.clear();
        dev_free = a.free;
        if (on_card) {
            have_line = guppi_fit_line(a, na, c, nb, line);
            for (size_t i = 0; have_line && i < a.free.size(); ++i) {
                const int64_t fr = test_card_kib >= 0 ? (int64_t) (test_card_kib*1024) : a.free[i];
                const auto mm = i < a.name.size() ? mm_on_card.find(a.name[i]) : mm_on_card.end();
                avail.push_back(std::max<int64_t>(0, fr - margin - lora_bytes - (mm != mm_on_card.end() ? mm->second : 0))); // 0353, 0596
            }
        } else {
            // no card: the chat memory lives in RAM, and LLAMA_GUPPI_RAM_FREE_MIB stays free for the rest of the computer
            have_line = a.ok && c.ok;
            const double kv = std::max(0.0, (double) (c.host_need - a.host_need) / (nb - na));
            line.kv   = { kv };
            line.cmp  = { 0.0 };
            line.base = { (double) a.host_need - kv*na };
            const double keep = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
            avail.push_back((int64_t) (std::max(0.0, ram_avail - keep) * 1048576.0));
        }
    };

    measure_line();

    // Lamplight 0629: MTP that GUPPI turned on goes again when it can't be made for this brain, or when a dense brain keeps no
    // room for LLAMA_GUPPI_MTP_CHAT_MIN (16K) of chat beside it: a layer moved to RAM costs more than guessing brings. First the
    // guesses a round come down to 3 (0632: each may hold a state of a delta-net's memory), then the reading step halves.
    auto mtp_off = [&](const std::string & why) {
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
        p.speculative.draft.mparams.path.clear();
        p.speculative.draft.n_max = common_params().speculative.draft.n_max;
        if (guess_tune) {
            env_unset("LLAMA_SPEC_TUNE");
        }
        if (repeat_on) {
            if (repeat_replay) {
                env_unset("LLAMA_RS_REPLAY");
            }
            ram_avail  = ram_whole;
            repeat_mib = 0;
            repeat_on  = false;
        }
        mtp_by_guppi = mtp_file_by_guppi = guess_tune = false;
        notes.push_back("MTP drafting off: " + why);
    };
    if (mtp_by_guppi && !have_line) {
        mtp_off("the brain couldn't be measured with its MTP head");
        measure_line();
    } else if (mtp_by_guppi && on_card && b.exps_bytes == 0) {
        const int64_t chat_min = std::min<int64_t>(target, hand_ctx > 0 ? target : (int64_t) env_num("LLAMA_GUPPI_MTP_CHAT_MIN", 16384) * n_seq);
        auto holds = [&]() {
            const auto layouts = guppi_layouts_for(b, target, false, floor_f16, false);
            return have_line && !layouts.empty() && guppi_fits(guppi_predict(line, layouts.back(), chat_min, b.n_kv_layers), avail, 0);
        };
        const int32_t ub_was = ub;
        while (!holds()) {
            if (guess_tune && p.speculative.draft.n_max > 3) {
                p.speculative.draft.n_max = 3;
            } else if (ub > 512 && !step_by_hand && env_str("LLAMA_GUPPI_UBATCH").empty()) {
                ub /= 2;
            } else {
                ub = ub_was;
                mtp_off("no room for " + std::to_string(chat_min) + " tokens of chat beside the whole brain and its MTP head (LLAMA_GUPPI_MTP_CHAT_MIN)");
                measure_line();
                break;
            }
            measure_line();
        }
        if (ub != ub_was) {
            notes.push_back("reading step " + std::to_string(ub_was) + " -> " + std::to_string(ub) + ": room for the MTP head");
        }
    }
    if (guess_tune) {
        notes.push_back("the server finds how many words to guess a round, up to " + std::to_string(p.speculative.draft.n_max) +
                        ", from timed rounds and the guesses kept (LLAMA_SPEC_TUNE=1; LLAMA_GUPPI_GUESS=0 off)");
    }
    if (!have_line) {
        GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured\n");
        return;
    }

    // Lamplight 0361 guppi-mmproj-ram: a dense brain that doesn't fit beside the picture reader even with the smallest
    // chat (4096) loses layers to RAM, and every written word pays for them (stand-in L40S held at 15 GB, Dec 20: Muse
    // Glimmer 1.5 30B UD-Q4_K_XL with its 3.9 GB BF16 reader on the card kept 35 of 52 layers there and wrote 1.6 tok/s).
    // Writing comes first, so the reader moves to RAM and reads pictures on the processor; its room goes back to the
    // brain. MoE brains keep the reader: their experts go home first. LLAMA_GUPPI_MMPROJ_RAM=0: never move it.
    if (on_card && mm_mib > 0 && b.exps_bytes == 0 && p.mmproj_use_gpu && env_str("LLAMA_GUPPI_MMPROJ_RAM") != "0") {
        const auto layouts = guppi_layouts_for(b, target, false, floor_f16, false);
        if (!layouts.empty() && !guppi_fits(guppi_predict(line, layouts.back(), na, b.n_kv_layers), avail, 0)) {
            p.mmproj_use_gpu = false;
            p.mmproj_device  = nullptr;
            mm_moved         = true;
            notes.push_back("the brain doesn't fit beside the picture reader (" + std::to_string(mm_mib) +
                            " MiB), so the reader reads on the processor from RAM and the card keeps the brain "
                            "(LLAMA_GUPPI_MMPROJ_RAM=0 off)");
            mm_on_card.clear();
            mm_mib = 0;
            measure_line();
            if (!have_line) {
                GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured\n");
                return;
            }
        }
    }

    // Lamplight 0476: on Vulkan a brain held whole on the card still needs room for the driver's own share of the card
    // (memory outside our buffers, made the first time long-chat attention runs; vk-driver-mem notes, 0392). With the
    // experts in RAM 0383/0392's fill spare holds it; with the whole brain on the card only the margin did. Bob's card-size
    // test (handoffs #89, Dec 23, RTX A5000 24 GB, Qwen 4 GSQ-RCO IQ3_XXS + MTP, 228K q8_0 chat): the plan held 23147 MiB,
    // the card peaked 926 MiB past it at 24073 MiB, 491 MiB free, under the live guard's 512, which capped the reading
    // step at 256. So on Vulkan a whole-card plan keeps LLAMA_GUPPI_VK_WHOLE_SPARE_MIB (512) more free, taken from the chat
    // (no expert cache to give up). A hand-set LLAMA_GUPPI_MARGIN_MIB wins; 0 turns it off.
    const int64_t vk_whole_spare = on_vk && on_card && env_str("LLAMA_GUPPI_MARGIN_MIB").empty() ?
        (int64_t) (std::max(0.0, env_num("LLAMA_GUPPI_VK_WHOLE_SPARE_MIB", vk_guesser_room || vk_others ? 1024 : 512)) * 1048576.0) : 0; // 0592, 0652
    auto minus_spare = [&](const std::vector<int64_t> & v) {
        std::vector<int64_t> o(v);
        for (auto & x : o) {
            x = std::max<int64_t>(0, x - vk_whole_spare);
        }
        return o;
    };
    // all on the card if the brain fits with its native chat at the sharpest memory allowed; else the experts stay home
    if (on_card && b.exps_bytes > 0 && !experts_by_hand) {
        const auto layouts = guppi_layouts_for(b, target, false, floor_f16, false);
        // Lamplight 0328: the whole brain on the card while it holds LLAMA_GUPPI_WHOLE_CHAT_MIN (32K) of chat, as the
        // fastest place for every expert (the desktop, Dec 13: Qwen 4 GSQ whole on the card at 32K wrote 127 plain and
        // 140 with MTP, where the 64K floor had sent its experts to RAM)
        const int64_t whole_min0 = hand_ctx > 0 ? target : std::min<int64_t>(chat_floor, (int64_t) env_num("LLAMA_GUPPI_WHOLE_CHAT_MIN", 32768) * n_seq);
        const int64_t whole_min  = shelf ? target : whole_min0; // with the shelf: the most room to move, the native chat with the experts in RAM lent its unused part
        // Lamplight 0524: experts the card refuses (a table past its limit for one buffer) were measured in RAM already, so
        // the brain only looks like it fits whole (a hand-set -ngl leaves layers in RAM on purpose)
        double on_cards = 0;
        for (const double v : line.base) { on_cards += v; }
        const bool fits_all = (p.n_gpu_layers >= 0 || on_cards >= (double) b.exps_bytes) &&
                              guppi_fits(guppi_predict(line, layouts.back(), whole_min, b.n_kv_layers), minus_spare(avail), 0); // 0476
        if (!fits_all) {
            experts_home = true;
            // Lamplight 0670: with several cards, a repeat whose layer sits on another card than the first one's keeps experts
            // of its own in RAM (each card's expert cache knows its layers by their weights)
            if (!b.exps_again.empty() && avail.size() > 1 && dev_free.size() == avail.size()) {
                const std::vector<int> card_of = guppi_layer_cards(b.n_blocks, p.n_gpu_layers, p.tensor_split, dev_free);
                for (const auto & [first, later] : b.exps_again) {
                    std::set<int> cards = { card_of.at(first) };
                    for (const int il : later) {
                        if (cards.insert(card_of.at(il)).second && b.exps_layer.count(first)) {
                            exps_home_bytes += b.exps_layer.at(first);
                        }
                    }
                }
            }
            // the first free entry of the padded list (arg.cpp pads it for the fit), keeping the end marker
            auto it = std::find_if(p.tensor_buft_overrides.begin(), p.tensor_buft_overrides.end(),
                                   [](const llama_model_tensor_buft_override & o) { return o.pattern == nullptr; });
            // the MTP head's own experts stay on the card: it reads every prompt step as well (Avalon A/B, Dec 8: Qwen 4
            // with its head in RAM read 412 tok/s against 3,103 without MTP)
            llama_model_tensor_buft_override ov = llm_ffn_exps_cpu_override();
            bool mtp_guess = false;
            const bool spec_mtp_here = guppi_has_guesser(p, &mtp_guess) && mtp_guess;
            std::vector<int> exps_on_card; // layers whose experts stay on the card
            if (spec_mtp_here && b.mtp_head && b.mtp_layer >= 0) {
                exps_on_card.push_back(b.mtp_layer);
                exps_home_bytes -= b.exps_layer.count(b.mtp_layer) ? b.exps_layer.at(b.mtp_layer) : 0;
                notes.push_back("the MTP head's experts stay on the card");
            }
            // Lamplight 0341: experts that RAM can't hold stay on the card, whole layers from the last one down (Lightsmith,
            // Dec 18, handoffs #77: UD-Q4_K_XL with every expert in RAM ran 0.3 GB short of RAM, read the rest from the
            // drive and wrote 29.5 tok/s where --n-cpu-moe 22 wrote 55). Tensors sent to RAM by hand count against RAM too.
            // LLAMA_GUPPI_STATIC_EXPS=0: old; LLAMA_GUPPI_STATIC_EXPS_MIB=N keeps at least N MiB of experts on the card (A/B)
            {
                double hand_host = 0;
                for (const auto & t : b.tensors) {
                    if (t.first.find("_exps") != std::string::npos) {
                        continue;
                    }
                    for (const auto & o : p.tensor_buft_overrides) {
                        if (o.pattern == nullptr || o.buft == nullptr) {
                            break;
                        }
                        try {
                            if (std::regex_search(t.first, std::regex(o.pattern))) {
                                if (ggml_backend_buft_is_host(o.buft)) {
                                    hand_host += (double) t.second;
                                }
                                break;
                            }
                        } catch (const std::exception &) {
                            break;
                        }
                    }
                }
                hand_host_mib = hand_host / 1048576.0;
                if (repeat_on && !repeat_fits((double) exps_home_bytes/1048576.0)) { // 0575, measured again below
                    repeat_off((double) exps_home_bytes/1048576.0);
                }
                const double ram_keep = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
                double want_mib = 0;
                if (env_str("LLAMA_GUPPI_STATIC_EXPS") != "0" && ram_avail >= 0) {
                    want_mib = (double) exps_home_bytes/1048576.0 + hand_host_mib - (ram_avail - ram_keep);
                }
                // at most half the card: the chat and the cache need the rest
                const double cap_mib = (double) (card_total >> 20) / 2.0;
                // Lamplight 0381: RAM short by more than the card could take: the drive tier (0350/0363) reads the rest
                // anyway, and layers kept here only starve the expert cache of every other layer (npc run 1i, Mistral 5
                // Nano: 4 layers, 6.5 GB, kept; the cache got 79 slots, 0.3 tokens' worth, so reads went by the map)
                if (want_mib > cap_mib && env_str("LLAMA_GUPPI_STATIC_EXPS_DRIVE") != "1") {
                    notes.push_back("no expert layers kept on the card: RAM is " + std::to_string((int64_t) want_mib) +
                                    " MiB short, more than half the card; the drive tier reads the rest and the card goes to the expert cache");
                    want_mib = 0;
                }
                want_mib = std::max(want_mib, env_num("LLAMA_GUPPI_STATIC_EXPS_MIB", 0));
                double kept_mib = 0;
                int n_kept = 0;
                // Lamplight 0648: with several cards the layers kept come from every card in turn, each card's last ones first.
                // Taken from the brain's end alone they all sat on the last cards (Models, handoffs #194: Ergo on four 44.6 GiB
                // cards kept 21 layers, 72 GiB of them on the last card): nothing fit, the chat fell from 24K to 4K and the
                // expert cache got no room. LLAMA_GUPPI_STATIC_EXPS_SPREAD=0: the old way
                const auto keep_layer = [&](int il, uint64_t bytes) {
                    exps_on_card.push_back(il);
                    exps_home_bytes -= bytes;
                    kept_mib += (double) bytes/1048576.0;
                    ++n_kept;
                };
                const bool spread = want_mib > 0 && avail.size() > 1 && dev_free.size() == avail.size() && !split_tensor &&
                                    p.split_mode == LLAMA_SPLIT_MODE_LAYER && env_str("LLAMA_GUPPI_STATIC_EXPS_SPREAD") != "0";
                if (spread) {
                    const std::vector<int> card_of = guppi_layer_cards(b.n_blocks, p.n_gpu_layers, p.tensor_split, dev_free);
                    std::vector<std::vector<std::pair<int, uint64_t>>> left(avail.size()); // each card's expert layers, the last one at the back
                    for (const auto & lt : b.exps_layer) {
                        const int c = lt.first >= 0 && lt.first < (int) card_of.size() ? card_of[lt.first] : -1;
                        if (c >= 0 && std::find(exps_on_card.begin(), exps_on_card.end(), lt.first) == exps_on_card.end()) {
                            left[c].push_back(lt);
                        }
                    }
                    // what each card holds without its experts (the line was measured with all of them on the cards)
                    std::vector<double> held = guppi_predict(line, sharp, chat_floor, b.n_kv_layers);
                    for (const auto & lt : b.exps_layer) {
                        const int c = lt.first >= 0 && lt.first < (int) card_of.size() ? card_of[lt.first] : -1;
                        if (c >= 0 && std::find(exps_on_card.begin(), exps_on_card.end(), lt.first) == exps_on_card.end()) {
                            held[c] = std::max(0.0, held[c] - (double) lt.second);
                        }
                    }
                    while (kept_mib < want_mib) {
                        int    best = -1;
                        double least = 0.75; // the last quarter of a card is the expert cache's floor
                        for (size_t c = left.size(); c-- > 0;) {
                            const double part = left[c].empty() || avail[c] <= 0 ? 1.0 : (held[c] + (double) left[c].back().second)/(double) avail[c];
                            if (part < least) {
                                best  = (int) c;
                                least = part;
                            }
                        }
                        if (best < 0 || kept_mib + (double) left[best].back().second/1048576.0 > cap_mib) {
                            break;
                        }
                        held[best] += (double) left[best].back().second;
                        keep_layer(left[best].back().first, left[best].back().second);
                        left[best].pop_back();
                    }
                }
                for (auto lt = b.exps_layer.rbegin(); !spread && want_mib > 0 && lt != b.exps_layer.rend(); ++lt) {
                    if (std::find(exps_on_card.begin(), exps_on_card.end(), lt->first) != exps_on_card.end()) {
                        continue;
                    }
                    const double lm = (double) lt->second / 1048576.0;
                    if (kept_mib + lm > cap_mib) {
                        break;
                    }
                    keep_layer(lt->first, lt->second);
                    if (kept_mib >= want_mib) {
                        break;
                    }
                }
                if (n_kept > 0) {
                    std::string which;
                    for (size_t k = exps_on_card.size() - n_kept; k < exps_on_card.size(); ++k) {
                        which += (which.empty() ? "" : ",") + std::to_string(exps_on_card[k]);
                    }
                    notes.push_back("the experts of " + std::to_string(n_kept) + " layer(s) (" + which + "; " + std::to_string((int64_t) kept_mib) +
                                    " MiB) stay on the card" + (spread ? "s, spread over all of them" : "") + ": free RAM (" + std::to_string((int64_t) ram_avail) + " MiB, " +
                                    std::to_string((int64_t) ram_keep) + " kept free) can't hold every expert" +
                                    (hand_host_mib > 0 ? " beside " + std::to_string((int64_t) std::ceil(hand_host_mib)) + " MiB sent to RAM by hand" : ""));
                }
            }
            if (!exps_on_card.empty()) {
                std::string alt;
                for (const int il : exps_on_card) {
                    alt += (alt.empty() ? "" : "|") + std::to_string(il);
                    if (const auto it = b.exps_again.find(il); it != b.exps_again.end()) { // 0670: the layers that read the same experts go with it
                        for (const int ir : it->second) {
                            alt += "|" + std::to_string(ir);
                        }
                    }
                }
                g_exps_cpu_regex = "^blk\\.(?!(?:" + alt + ")\\.)[0-9]+" + std::string(LLM_FFN_EXPS_REGEX);
                ov.pattern = g_exps_cpu_regex.c_str();
            }
            // behind any hand-set overrides (the first pattern that matches a tensor places it), keeping the end marker
            if (it == p.tensor_buft_overrides.end()) {
                p.tensor_buft_overrides.push_back(ov);
                p.tensor_buft_overrides.push_back({nullptr, nullptr});
            } else if (it + 1 == p.tensor_buft_overrides.end()) {
                *it = ov;
                p.tensor_buft_overrides.push_back({nullptr, nullptr});
            } else {
                *it = ov;
            }
            if (user_overrides) {
                notes.push_back("placement overrides were given and place no expert; GUPPI sends the experts home behind them");
            }
            mp = common_model_params_to_llama(p);
            measure_line();
            if (!have_line) {
                GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured with its experts in RAM\n");
                return;
            }
            // Lamplight 0537: no guesser from a file of its own while most of the brain's experts can't be on the card: every
            // guessed word the brain checks reads its experts from RAM too, and the guesser takes room from the expert cache
            // (0342's rule for the MTP head, with its share). DeepSeek V4.1 Flash with its DSpark helper on a 3090 held to 16 GB
            // (Models, Dec 25, expert cache off in those rows): 12.8/9.8/9.8 tok/s, without it (cache on) 18.6/19.2/17.0; Hy4.1
            // flash's DFly helper lost at 16 GB too. LLAMA_GUPPI_GUESSER_RAM_SHARE (default 0.5) sets the share; 0 keeps it
            if (p.speculative.has_dft() && !mtp_file_by_guppi && !split_tensor && b.exps_bytes > 0) { // 0629: 0342 judges that head
                double room = 0; // all of the free card, before the chat: the most the experts could get
                for (const int64_t v : avail) {
                    room += (double) v;
                }
                const double share     = std::min(1.0, room / (double) b.exps_bytes);
                const double share_min = env_num("LLAMA_GUPPI_GUESSER_RAM_SHARE", 0.5);
                if (share_min > 0 && share < share_min) {
                    p.speculative.types         = { COMMON_SPECULATIVE_TYPE_NONE };
                    p.speculative.draft.mparams = {};
                    char buf[64];
                    snprintf(buf, sizeof(buf), "%.0f%%", 100.0*share);
                    notes.push_back(std::string("the guesser is left out: at most ") + buf + " of the experts fit the card, each guessed word "
                                    "checked reads the rest from RAM, and its room goes to the expert cache (LLAMA_GUPPI_GUESSER_RAM_SHARE=0 keeps it)");
                    GUP_WRN("LLAMA_GUPPI: %s\n", notes.back().c_str());
                    measure_line();
                    if (!have_line) {
                        GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured without the guesser\n");
                        return;
                    }
                }
            }
            // Lamplight 0526: a mixture-of-experts guesser with a file of its own goes home too when it leaves the card no room for
            // the chat floor and the expert cache's floor (DeepSeek V4.1 Flash's DSpark helper, 8.1 GB of which 6.9 GB experts,
            // on a 12 or 16 GB card: 4096 tokens of chat, no expert cache, and --fit moved the brain's layers to RAM). The
            // processor runs its experts then. LLAMA_GUPPI_GUESSER_HOME=0: it stays on the card. Unproven on a card so far
            if (p.speculative.has_dft() && !mtp_file_by_guppi && p.speculative.draft.tensor_buft_overrides.empty() && !split_tensor &&
                env_str("LLAMA_GUPPI_GUESSER_HOME") != "0") {
                const guppi_brain d     = guppi_read_brain(p.speculative.draft.mparams.get_paths());
                const double      d_mib = (double) d.exps_bytes/1048576.0;
                const auto        homes = guppi_layouts_for(b, chat_floor, false, floor_f16, false);
                const double      room  = std::min<double>((double) b.exps_bytes, card_total/4.0);
                if (d.ok && d.exps_bytes > 0 && !homes.empty() &&
                    (ram_avail < 0 || ram_avail - env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072) > d_mib) &&
                    !guppi_fits(guppi_predict(line, homes.back(), chat_floor, b.n_kv_layers), avail, room)) {
                    p.speculative.draft.tensor_buft_overrides = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
                    if (ram_avail >= 0) {
                        ram_avail -= d_mib; // what is left for the main brain's experts
                    }
                    notes.push_back("the guesser's experts (" + std::to_string((int64_t) d_mib) + " MiB) go to RAM and the processor runs them: "
                                    "on the card they leave no room for the chat and the expert cache (LLAMA_GUPPI_GUESSER_HOME=0 keeps them there)");
                    measure_line();
                    if (!have_line) {
                        GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured with the guesser's experts in RAM\n");
                        return;
                    }
                }
            }
        }
    } else if (experts_by_hand) {
        notes.push_back("placement overrides were given; GUPPI kept them");
    }
    if (vk_whole_spare > 0 && !experts_home) { // 0476: the whole brain stays on the card
        margin += vk_whole_spare;
        avail   = minus_spare(avail);
        notes.push_back("Vulkan with the whole brain on the card: " + std::to_string(vk_whole_spare >> 20) +
                        " MiB more of the card free for the driver's share (LLAMA_GUPPI_VK_WHOLE_SPARE_MIB; 0 off)");
    }
    if (shelf && !experts_home) {
        shelf = false; // the whole brain and its native chat fit: nothing to lend
    }
    if (shelf) {
        tiers_ok = false; // the shelf lies in plain chat memory
    }
    // with the shelf the cache itself only needs the busy experts of a few words: the shelf holds the rest
    const bool hand_cache   = hand("--moe-cache-mib"); // 0631: its size stays; 0 is no cache
    const bool expert_cache = experts_home && !split_tensor && !(hand_cache && p.moe_cache_size == 0); // 0486
    if (experts_home && !expert_cache && !split_tensor) {
        notes.push_back("no expert cache, as set by hand: the processor runs the experts");
    }
    if (experts_home && split_tensor) {
        notes.push_back("the experts don't fit the split cards: they stay in RAM and the processor runs them (the expert cache "
                        "doesn't work with -sm tensor; -sm layer has it)");
    }
    double cache_floor = expert_cache ? std::min<double>((double) b.exps_bytes,
        hand_cache ? (double) p.moe_cache_size : shelf ? env_num("LLAMA_GUPPI_SHELF_CACHE_MIB", (double) (card_total >> 20)/8.0)*1048576.0 : card_total/4.0) : 0.0;

    // each layout's own measured line (its chat memory and its working memory at two sizes), so nothing about how
    // a backend reads a quantized or ring memory is guessed. Falls back to the f16 line's model when the layout
    // can't be measured at sizes it holds.
    std::map<std::string, guppi_line> lines;
    auto predict = [&](const guppi_layout & L, int64_t nn) -> std::vector<double> {
        if (L.main == GGML_TYPE_F16 && L.rings.empty()) {
            return guppi_predict(line, L, nn, b.n_kv_layers);
        }
        guppi_layout Lt = L; // measured with the windows it has at the native size (they only shrink below it)
        const std::string key = Lt.name();
        auto it = lines.find(key);
        if (it == lines.end()) {
            int64_t wmax = 0;
            for (const auto & r : Lt.rings) {
                wmax = std::max(wmax, r.second);
            }
            const int64_t slack = (int64_t) std::max(256.0, env_num("LLAMA_KV_TIERS_SLACK", 8192));
            const int64_t la = std::max<int64_t>(na, round_down(wmax + 2*slack, 256) + 256);
            const int64_t lb = std::max<int64_t>(nb, la + 16384);
            guppi_line ln;
            bool ok = false;
            if (lb < target) {
                const guppi_measure a = guppi_measure_at(p, mp, la, Lt, ub);
                const guppi_measure c = guppi_measure_at(p, mp, lb, Lt, ub);
                if (on_card) {
                    ok = guppi_fit_line(a, la, c, lb, ln);
                } else if (a.ok && c.ok) {
                    const double kv = std::max(0.0, (double) (c.host_need - a.host_need) / (lb - la));
                    ln.kv = { kv }; ln.cmp = { 0.0 }; ln.base = { (double) a.host_need - kv*la };
                    ok = true;
                }
            }
            if (!ok) {
                ln = {}; // marks the fallback
            }
            it = lines.emplace(key, ln).first;
        }
        const guppi_line & ln = it->second;
        if (ln.base.empty()) {
            return guppi_predict(line, L, nn, b.n_kv_layers);
        }
        std::vector<double> res;
        for (size_t i = 0; i < ln.base.size(); ++i) {
            res.push_back(ln.base[i] + (ln.kv[i] + ln.cmp[i])*nn); // kv and cmp measured for this layout as is
        }
        return res;
    };

    // Lamplight 0328: borrowing (0048) needs a backend that can lend a buffer from a pointer (CUDA; rpc for tests).
    // Elsewhere a borrowed step's working memory is the step's own (the desktop, Dec 14: Vulkan planned step 4096 to
    // borrow, couldn't, and its 3.6 GB read buffers didn't fit or spilled), so steps are measured like a whole brain's
    bool can_lend = !gpus.empty() && !split_tensor;
    for (ggml_backend_dev_t d : gpus) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        // Lamplight 0335: Vulkan can lend too, but GUPPI uses it only with LLAMA_GUPPI_VK_LEND=1 until a card run shows a gain
        const bool vk_lend = env_str("LLAMA_GUPPI_VK_LEND") == "1" &&
                             (reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_buffer_from_ptr") != nullptr);
        can_lend = can_lend && reg != nullptr && (ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_from_ptr") != nullptr ||
                                                 ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_buffer_from_ptr") != nullptr || vk_lend);
    }
    // 0425, 0422: brains that read with their own step on CUDA (LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS, see below)
    bool cuda_card = !gpus.empty();
    for (ggml_backend_dev_t d : gpus) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        cuda_card = cuda_card && reg != nullptr && (ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_from_ptr") != nullptr ||
                                                   env_str("LLAMA_GUPPI_TEST_BACKEND") == "CUDA"); // tests: rpc stands in
    }
    const std::string own_archs = env_str("LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS").empty() ? std::string("qwen4exp,nemochonk,hy_v4_flash")
                                                                                   : env_str("LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS");
    const bool own_arch = own_archs == "all" || ("," + own_archs + ",").find("," + b.arch + ",") != std::string::npos;
    bool vk_lend_card = !gpus.empty();
    for (ggml_backend_dev_t d : gpus) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        vk_lend_card = vk_lend_card && ((reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_buffer_from_ptr") != nullptr) ||
                                        env_str("LLAMA_GUPPI_TEST_BACKEND") == "Vulkan"); // tests: rpc stands in
    }

    // Lamplight 0635, 0614: the biggest chat, up to target, that a chat of n tokens in memory L could grow to while the expert
    // cache keeps `floor` bytes; 0: none past n. extra: what predict doesn't count
    const bool grow_on = env_str("LLAMA_GUPPI_GROW").empty() ? cuda_card || vk_lend_card : env_on("LLAMA_GUPPI_GROW");
    const double grow_floor = std::min((double) b.exps_bytes, env_num("LLAMA_GUPPI_GROW_CACHE_MIB", (double) (card_total >> 20)/8.0)*1048576.0);
    auto grow_reach = [&](const guppi_layout & L, int64_t from, double extra) -> int64_t {
        int64_t lo = from, hi = target;
        while (hi - lo > 1024) {
            const int64_t mid = round_down((lo + hi)/2, 1024);
            (guppi_fits(predict(L, mid), avail, grow_floor + extra) ? lo : hi) = mid;
        }
        if (guppi_fits(predict(L, target), avail, grow_floor + extra)) {
            lo = target;
        }
        for (int tries = 0; tries < 8 && lo > from; ++tries) {
            const guppi_measure m = guppi_measure_at(p, mp, lo, L, ub);
            if (m.ok && m.need.size() == 1 && guppi_fits({ (double) m.need[0] }, avail, grow_floor) && !host_over(m)) {
                return lo;
            }
            lo = round_down(lo - std::max<int64_t>(lo/8, 1024), 1024);
        }
        return 0;
    };
    // Lamplight 0614 guppi-grow-turbo, on by itself on CUDA and, since 0656, on Vulkan (LLAMA_GUPPI_GROW_TURBO=0 off), elsewhere with the key at 1: Turbo planned the most chat it can hold and took
    // the room for it from the expert cache at the first word (npc, Dec 30, Mistral 5 Nano WICK-2-R on a 5070 Ti 16 GB: a
    // 248832-token chat, working memory 5100 MiB for 1984, cache 4064 MiB for 7106). Now it starts at the chat
    // floor like plain does and grows (0634), but only where that reaches about as far as Turbo's own plan would
    const bool grow_turbo = env_str("LLAMA_GUPPI_GROW_TURBO").empty() ? cuda_card || vk_lend_card : env_on("LLAMA_GUPPI_GROW_TURBO"); // npc, Dec 31: CUDA 32 -> 46 tok/s, Vulkan 27 -> 34
    const bool will_borrow = env_str("LLAMA_MOE_CACHE_BORROW").empty() ? can_lend && !(cuda_card && own_arch && env_str("LLAMA_GUPPI_CUDA_BORROW") != "1") &&
                                 env_str("LLAMA_GUPPI_STEP_TUNE") != "0" && !step_by_hand : env_num("LLAMA_MOE_CACHE_BORROW", 0) > 0;
    const bool turbo_may_grow = turbo && grow_turbo && grow_on && on_card && expert_cache && !shelf && avail.size() == 1 && !b.mla && !will_borrow &&
                                (p.n_parallel <= 1 || p.kv_unified) && env_str("LLAMA_KV_GROW").empty() && env_str("LLAMA_KV_TIERS").empty() &&
                                env_num("LLAMA_KV_SPLIT", 0) <= 0 && env_num("LLAMA_MOE_CACHE_TAIL", 0) <= 0 && chat_floor < target;
    bool turbo_home = false; // the plan is for the chat floor, and grows

    // the sharpest memory that holds the native chat with the cache's floor. If none does, the memory that holds the
    // most chat (the sharper one on a tie). A family is a body type and a number of rings; its ring windows follow
    // the chat size. Turbo also has plain 4, 3 and 2-bit bodies for chats too small for rings.
    guppi_layout pick;
    int64_t n = 0;
    int64_t want = target; // the chat the search aims for
    // a whole brain that leaves no room for even 4096 tokens of chat takes a smaller reading step before the fit moves
    // layers off the card: a layer in RAM costs every word, a smaller step only long reads (desktop 5070 Ti, Dec 13: a 27B with its
    // MTP guesser kept step 2048, got a 4096 chat and lost 2 layers to RAM, 51 tok/s against 64 plain)
    bool squeezed = false;
    const double cache_floor0 = cache_floor;
    for (;;) {
    squeezed    = false;
    n           = 0;
    // Lamplight 0328: with the experts in RAM the chat stops at the chat floor (64K) and the card's rest is expert cache:
    // every MiB of cache is speed (the desktop, Dec 13: Qwen 4 35B plans of 168K-362K chat left the cache its 4 GB floor;
    // the owner: speed first, the least used experts go to RAM first). LLAMA_GUPPI_HOME_CHAT=native aims at the native chat
    want        = expert_cache && !turbo && !shelf && env_str("LLAMA_GUPPI_HOME_CHAT") != "native" ? chat_floor : target; // Turbo is for more chat
    pick        = guppi_layout();
    cache_floor = cache_floor0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            // the cache's floor squeezed the chat under the chat floor (Inkling-2-Mini, Dec 6: 4K): the chat comes
            // first, the cache fills whatever is left (0061) and shrinks as the chat grows
            if (!experts_home || cache_floor <= 0 || n >= chat_floor) {
                break;
            }
            notes.push_back("the expert cache's floor left too little chat; the cache only gets what the chat leaves");
            cache_floor = 0;
            want = chat_floor; // the chat gets its floor, no more: the cache keeps the rest (Avalon A/B, Dec 7: a
                               // bigger step let the chat grow to 314K and the cache to nothing, 114 -> 50 tok/s)
            n = 0;
            pick = guppi_layout();
        }
        auto family_at = [&](const guppi_layout & fam, int64_t nn, guppi_layout & out) {
            for (const auto & c : guppi_layouts_for(b, nn, turbo, floor_f16, tiers_ok)) {
                if (c.main == fam.main && c.rings.size() == fam.rings.size()) {
                    out = c;
                    return true;
                }
            }
            if (fam.rings.empty()) { // a plain body that is only in the list as a fallback
                out = fam;
                return true;
            }
            return false;
        };
        std::vector<guppi_layout> fams = guppi_layouts_for(b, want, turbo, floor_f16, tiers_ok);
        if (turbo && tiers_ok && g_kv_by_hand == GGML_TYPE_COUNT) {
            for (const ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q3_0, GGML_TYPE_Q2_KV }) {
                guppi_layout L;
                L.main  = t;
                L.turbo = true;
                if ((b.head_k <= 0 || b.head_k % ggml_blck_size(t) == 0) && (b.head_v <= 0 || b.head_v % ggml_blck_size(t) == 0)) {
                    fams.push_back(L);
                }
            }
        }
        // with the experts in RAM every MiB the chat doesn't take is expert cache, which is speed: 8-bit chat memory first
        // (the owner, Dec 6: q8_0 is fine without Turbo; Avalon A/B, Dec 8: Qwen 4 with its MTP head got 64K at f16)
        if (expert_cache) {
            std::stable_partition(fams.begin(), fams.end(), [](const guppi_layout & L) {
                return L.main == GGML_TYPE_Q8_0 && L.rings.empty(); });
        }
        // Lamplight 0654 guppi-vk-dory2-q8: Dory 2 whole on one Vulkan card takes the q8_0 chat first, off unless
        // LLAMA_GUPPI_VK_Q8_CHAT=1. Why: vkchk1 (Dec 30, 5070 Ti PC, Dory 2 at 2 loops, 262K chat): f16 filled the card
        // and the step tuner fell back under strain 8 times in a 28K read (2726-2889 tok/s); q8_0 by hand had no strain,
        // read it at 3391 and wrote 95-109 against 87-106. The words differ from f16's, so it waits for a test on real
        // jobs before it is on. LLAMA_GUPPI_VK_Q8_CHAT_ARCHS (comma list, "all") widens it; a hand-set chat type wins.
        // Lamplight 0655 guppi-vk-q8-chat-on: on by default now, LLAMA_GUPPI_VK_Q8_CHAT=0 turns it off. q8chat1 (Dec 31,
        // same PC, 32 Python jobs run against their tests + 12 facts recalled from 25K/100K chats, two runs each): q8_0
        // passed 22/32 code and 12/12 recall against f16's 21/32 and 12/12, both repeat word for word, long reads
        // 3389/2500 against 3300/2358 tok/s, writes 105 against 105.
        const std::string q8_archs = env_str("LLAMA_GUPPI_VK_Q8_CHAT_ARCHS").empty() ? std::string("dory2") : env_str("LLAMA_GUPPI_VK_Q8_CHAT_ARCHS");
        const bool q8_arch = q8_archs == "all" || ("," + q8_archs + ",").find("," + b.arch + ",") != std::string::npos;
        if (on_vk && on_card && !experts_home && q8_arch && !floor_f16 && g_kv_by_hand == GGML_TYPE_COUNT &&
            env_str("LLAMA_GUPPI_VK_Q8_CHAT") != "0") {
            std::stable_partition(fams.begin(), fams.end(), [](const guppi_layout & L) {
                return L.main == GGML_TYPE_Q8_0 && L.rings.empty(); });
            const std::string q8_note = "Vulkan, " + b.arch + " whole on the card: the q8_0 chat comes first (0654, LLAMA_GUPPI_VK_Q8_CHAT=0 turns it off)";
            if (std::find(notes.begin(), notes.end(), q8_note) == notes.end()) {
                notes.push_back(q8_note);
            }
        }
        for (const auto & L : fams) {
            if (guppi_fits(predict(L, want), avail, cache_floor)) {
                pick = L;
                n    = want;
                break;
            }
        }
        if (n == 0) {
            // each family's biggest chat; then the sharpest family within 10% of the most chat any family holds
            // (a slightly shorter chat keeps the newest words sharp)
            std::vector<std::pair<int64_t, guppi_layout>> best_of;
            int64_t most = 0;
            for (const auto & fam : fams) {
                int64_t lo = 0, hi = want;
                while (hi - lo > 256) {
                    const int64_t mid = std::max<int64_t>(256, round_down((lo + hi)/2, 256));
                    guppi_layout Lm;
                    if (family_at(fam, mid, Lm) && guppi_fits(predict(Lm, mid), avail, cache_floor)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo = round_down(lo, 1024);
                guppi_layout Lb;
                if (lo >= 4096 && family_at(fam, lo, Lb)) {
                    best_of.emplace_back(lo, Lb);
                    most = std::max(most, lo);
                }
            }
            for (const auto & c : best_of) {
                if (c.first*10 >= most*9) {
                    n    = c.first;
                    pick = c.second;
                    break;
                }
            }
        }
        if (n < least && pass == 0 && experts_home && cache_floor > 0) {
            continue; // try again without the floor first
        }
        if (n < least) {
            n = least;
            const auto deepest = guppi_layouts_for(b, want, turbo, floor_f16, tiers_ok); // the deepest, not the reordered list's last
            pick = deepest.empty() ? guppi_layout() : deepest.back();
            if (!pick.rings.empty()) {
                pick.rings.clear();
            }
            squeezed = true;
        }
    }
    // Lamplight 0567: beside a DFlash guesser a step also has to leave 64K of chat (or the native size). With 32K asked, the
    // desktop got 33792 tokens at step 2048 on CUDA; with 64K it takes step 1024 and 99328 tokens, and reads 1890 tok/s, not 1935 (Dec 26)
    const int64_t step_chat_min = guesser_lean ? std::min<int64_t>(target, (int64_t) env_num("LLAMA_GUPPI_STEP_CHAT_MIN", 65536)) : 0;
    if ((squeezed || n < step_chat_min) && on_card && !experts_home && ub > 512 && !step_by_hand && env_str("LLAMA_GUPPI_UBATCH").empty()) {
        notes.push_back("reading step " + std::to_string(ub) + " -> " + std::to_string(ub/2) + ": not even " +
                        std::to_string(squeezed ? 4096 : step_chat_min) + " tokens of chat fit beside the whole brain at " + std::to_string(ub));
        ub /= 2;
        lines.clear();
        measure_line();
        if (!have_line) {
            GUP_WRN("%s", "!!! LLAMA_GUPPI NOT USED: the brain couldn't be measured at a smaller reading step\n");
            return;
        }
        continue;
    }
    if (squeezed) {
        notes.push_back(split_tensor ? "even 4096 tokens of chat don't fit beside the brain on the split cards, and --fit can't move layers with "
                                       "-sm tensor: use -sm layer, a smaller file or fewer layers (-ngl)"
                                     : "even 4096 tokens of chat don't fit beside the brain; --fit moves layers off the card");
    }
    if (turbo_may_grow && !turbo_home && !squeezed) { // Lamplight 0614
        // how far it really gets: the check below, on a copy
        int64_t reach = n;
        guppi_layout L = pick;
        for (int tries = 0; tries < 24 && reach > chat_floor; ++tries) {
            const guppi_measure m = guppi_measure_at(p, mp, reach, L, ub);
            if (m.ok && m.need.size() == 1 && guppi_fits({ (double) m.need[0] }, avail, cache_floor) && !host_over(m)) {
                break;
            }
            reach = round_down(reach*3/4, 1024);
            for (const auto & c : guppi_layouts_for(b, reach, turbo, floor_f16, tiers_ok)) {
                if (!L.rings.empty() && c.main == L.main && c.rings.size() == L.rings.size()) { L = c; break; }
            }
        }
        if (reach > chat_floor) {
            // the sharpest plain memory (0634 has no tiers) that grows to nine tenths of it
            std::vector<guppi_layout> plain;
            for (const ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q3_0, GGML_TYPE_Q2_KV }) {
                guppi_layout c;
                c.main  = t;
                c.turbo = t != GGML_TYPE_Q8_0 && t != GGML_TYPE_F16;
                const bool whole = (b.head_k <= 0 || b.head_k % ggml_blck_size(t) == 0) && (b.head_v <= 0 || b.head_v % ggml_blck_size(t) == 0);
                if (whole && (g_kv_by_hand == GGML_TYPE_COUNT || g_kv_by_hand == t) && !(floor_f16 && t == GGML_TYPE_Q8_0)) {
                    plain.push_back(c);
                }
            }
            for (const auto & c : plain) {
                if (guppi_fits(predict(c, chat_floor), avail, cache_floor0) && grow_reach(c, chat_floor, 0.0)*10 >= reach*9) {
                    turbo_home = true;
                    pick        = c;
                    n           = chat_floor;
                    want        = chat_floor;
                    cache_floor = cache_floor0;
                    notes.push_back("Turbo's chat starts at " + std::to_string(n) + " tokens and grows, so the room for the rest of it (about " +
                                    std::to_string(reach) + ") is expert cache until then (0614, LLAMA_GUPPI_GROW_TURBO=0 off)");
                    break;
                }
            }
            if (!turbo_home) {
                notes.push_back("Turbo's chat doesn't start small (0614, LLAMA_GUPPI_GROW_TURBO): no chat memory without tiers grows as far as Turbo's own plan (about " + std::to_string(reach) + " tokens)");
            }
        }
    }
    break;
    }

    if (hand_ctx > 0 && n < target) { // 0631
        notes.push_back("the chat size set by hand (" + std::to_string(target) + ") is more than the memory holds (about " + std::to_string(n) +
                        " tokens fit); it stays, and " + (hand_fit ? "what doesn't fit the card spills" : "--fit moves layers off the card"));
        n = target;
    }

    // YaRN past the native size: only when asked (untested) and only where memory allows
    double stretch = 1.0;
    if (yarn && n == target && hand_ctx == 0) {
        for (const double f : { 4.0, 2.0 }) {
            const int64_t nf = (int64_t) (target*f);
            if (guppi_fits(predict(pick, nf), avail, cache_floor)) {
                stretch = f;
                n = nf;
                break;
            }
        }
        if (stretch == 1.0) {
            notes.push_back("YaRN asked for, but no room past the native chat size");
        }
    }

    // check the pick with the real measure (rings and their working memory included); smaller if it doesn't fit
    int64_t guesser_mib = 0;
    int64_t guesser_shared_mib = 0;
    // Lamplight 0530: until it fits, not three times at most. A Turbo plan whose working memory grows with the chat was
    // still over after three (npc, Dec 25, 5070 Ti 16 GB, Mistral 5 Nano WICK-2-R: 1M -> 442368 tokens, 18897 MiB for
    // 14013), and the load then moved 34 of 41 layers off the card: 3.1 tok/s, and free RAM ran out
    const int check_tries = env_str("LLAMA_GUPPI_CHECK_ALL") == "0" ? 3 : 24;
    const int test_over   = (int) env_num("LLAMA_GUPPI_TEST_CHECK_OVER", 0); // tests only: this many checks count as over
    for (int tries = 0; tries < check_tries; ++tries) {
        guppi_measure m = guppi_measure_at(p, mp, n, pick, ub);
        // Lamplight 0524: a chat the card has room for can still be past its limit for one buffer (Vulkan's
        // maxStorageBufferRange), and then no context can be made at it: the biggest halving that works
        if (!m.ok && on_card) {
            for (int64_t nn = round_down(n/2, 1024); nn >= 4096; nn = round_down(nn/2, 1024)) {
                guppi_layout Ln = pick;
                if (!pick.rings.empty()) {
                    for (const auto & c : guppi_layouts_for(b, nn, turbo, floor_f16, tiers_ok)) {
                        if (c.main == pick.main && c.rings.size() == pick.rings.size()) { Ln = c; break; }
                    }
                }
                const guppi_measure mm = guppi_measure_at(p, mp, nn, Ln, ub);
                if (mm.ok) {
                    notes.push_back("the card can't hold the chat memory of " + std::to_string(n) + " tokens in its buffers; chat made smaller");
                    m       = mm;
                    n       = nn;
                    pick    = Ln;
                    stretch = 1.0;
                    break;
                }
            }
        }
        guesser_mib = m.extra_mib;
        guesser_shared_mib = m.shared_mib;
        if (!m.ok || (on_card && m.need.size() != avail.size())) {
            break;
        }
        std::vector<double> need;
        if (on_card) {
            for (const int64_t v : m.need) {
                need.push_back((double) v);
            }
        } else {
            need = { (double) m.host_need };
        }
        if (tries >= test_over && guppi_fits(need, avail, cache_floor) && !host_over(m)) {
            break;
        }
        if (n <= 4096 || hand_ctx > 0) {
            break; // no smaller chat to try
        }
        stretch = 1.0;
        n = std::max<int64_t>(4096, round_down(n*3/4, 1024));
        notes.push_back("the check measure was over; chat made smaller");
        if (!pick.rings.empty()) {
            for (const auto & c : guppi_layouts_for(b, n, turbo, floor_f16, tiers_ok)) {
                if (c.main == pick.main && c.rings.size() == pick.rings.size()) { pick = c; break; }
            }
        }
    }

    // the biggest reading step memory allows (the owner, Dec 7: "the step size dance"; Avalon reads at 16K to 32K): the
    // context is made at it, and the step tuner (guppi_steps) reads prompts from 256 up to it, settling on the fastest.
    // With the experts in RAM, bigger steps borrow the expert cache's coldest slots for a read (0048, 0064) instead of
    // owning the memory, so the cache keeps its size for writing. Otherwise a step is taken only while its extra working
    // memory fits beside the chat and stays under LLAMA_GUPPI_STEP_SHARE (0.125; Vulkan 0.13,
    // because 0418's 32 MiB smaller step-2048 buffers alone tipped a 16 GB card from 4096 to 2048) of the card. On with GUPPI
    // (the owner, Dec 7: dance, settle, then keep the step); LLAMA_GUPPI_STEP_TUNE=0 turns it off.
    int32_t ub_max = ub;
    int64_t step_top = step_by_hand ? ub : (int64_t) env_num("LLAMA_GUPPI_STEP_MAX", 32768);
    {
        // with an MTP guesser, steps other than 2048 and 4096 read 4-6x slower (Avalon A/B, Dec 8, Qwen 4 35B: 256/1024
        // about 452 tok/s, 8192 630, 16384 489, against 2,954 and 4,870), until that is found: 4096 at most
        bool mtp_g = false;
        if (guppi_has_guesser(p, &mtp_g) && (mtp_g || mtp_file_by_guppi) && env_str("LLAMA_GUPPI_STEP_MAX").empty() && step_top > 4096) {
            step_top = 4096;
            notes.push_back("reading steps stop at 4096 with an MTP guesser (other steps read slowly with it; under study)");
        }
        // Lamplight 0328: borrowed reads past 4096 overfilled a 16 GB desktop card under Windows (Dec 13: every plan that
        // borrowed up to 16384 loaded 0.8-1.7 GB over the card or died loading); 4096 loaded and ran. 4096 until the big
        // borrowed steps are counted right there; LLAMA_GUPPI_STEP_MAX sets another top
        if (expert_cache && env_str("LLAMA_GUPPI_STEP_MAX").empty() && step_top > 4096) {
            step_top = 4096;
            notes.push_back("borrowed reading steps stop at 4096 (bigger ones overfilled a 16 GB card; under study)");
        }
    }
    // Lamplight 0486: with the brain split by tensor every attention step has to run on the cards. Vulkan leaves one whose mask
    // (step x chat x 2 bytes, whole on each card) is past the driver's buffer limit (4 GiB on NVIDIA) to the processor, and
    // a split can't take the result back (it stopped at the warm-up). Steps past 4096 are untested on two cards
    if (split_tensor) {
        if (on_vk) {
            step_top = std::min<int64_t>(step_top, std::max<int64_t>(256, round_down((2ll << 30)/(2*std::max<int64_t>(1, n)), 256)));
        }
        if (env_str("LLAMA_GUPPI_STEP_MAX").empty()) {
            step_top = std::min<int64_t>(step_top, 4096);
        }
        if (step_top < ub) {
            notes.push_back("reading step " + std::to_string(ub) + " -> " + std::to_string(step_top) + ": a bigger one's attention mask doesn't fit a Vulkan buffer at this chat size");
            ub = (int32_t) step_top;
        }
        ub_max = ub;
    }
    const int32_t step_cap = (int32_t) std::min<int64_t>(step_top, round_down(n, 256));
    if (on_card && expert_cache && !can_lend) {
        notes.push_back("this card's backend can't lend the expert cache to reads (0048: CUDA; Vulkan with LLAMA_GUPPI_VK_LEND=1): reading steps are measured instead");
    }
    // Lamplight 0425: on CUDA, Qwen 4 (qwen4exp) reads and writes faster with its own step than with borrowed steps up to
    // 4096 (npc 5070 Ti 16 GB, Qwen 4 35B GSQ-RCO + MTP, 64K chat, 3 runs Dec 22: reads +3-30%, writes +5-30%; the
    // borrowed big steps drop 300-550 cached experts a step and rewarm them before writing). The words follow the step
    // size (2048 instead of 4096), and repeat run to run. LLAMA_GUPPI_CUDA_BORROW=1 borrows again
    // Lamplight 0422: Mistral 5 Nano (nemochonk) too. Borrowing turns off 0069's in-place long reads, so a reading
    // step's working memory holds copies of a layer's experts again (Mistral 5 Nano 95B, rented 5090 held to 16 GB,
    // Dec 23: 1984 MiB at step 2048 against 1168 in place); the fill check took that from the cache (7548 -> 6292 MiB,
    // hits 76.1% -> 72.4%) and writing ran 55.7/60.2/54.9 tok/s against 60.3/65.8/59.1 without borrowing, same words.
    // Lamplight 0509: Hy4.1 flash (hy_v4_flash) too (rented L40S held to 16 GB, Dec 24, IQ2_M: the expert cache 3687 ->
    // 4196 MiB, writing 19.6/20.2/18.4 -> 20.2/21.6/19.2 tok/s, same words).
    // Only the brains card-tested so far; LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS (comma list, "all" for every brain) widens it
    if (on_card && experts_home && can_lend && cuda_card && own_arch && env_str("LLAMA_MOE_CACHE_BORROW").empty() &&
        env_str("LLAMA_GUPPI_CUDA_BORROW") != "1") {
        env_set("LLAMA_MOE_CACHE_BORROW", "0");
        notes.push_back("reading steps use their own memory, no borrowing from the expert cache (0425, 0422: faster writing on CUDA, card-tested; LLAMA_GUPPI_CUDA_BORROW=1 borrows)");
    }
    // Lamplight 0513: the working memory only big reading steps use holds experts while writing (0511), for brains that
    // read with their own step on CUDA (borrowed reading already shares that memory). npc, Mistral 5 Nano IQ2_XXS on a
    // 5070 Ti 16 GB, Dec 24, step 2048: writing 60.0/58.2/58.3 (long 63.0) -> 65.2/62.2/62.3 (67.7) tok/s, reading 1210
    // -> 1212, same words, same card peak. With it on 0503 keeps the reading step. Lamplight 0514: Hy4.1 flash
    // (hy_v4_flash) too, on CUDA and on Vulkan (rented L40S held to 16 GB, Dec 24, IQ2_M: writing 19.7/21.1/18.5 ->
    // 21.0/22.5/19.8 tok/s on CUDA, 12.9/13.4/12.7 -> 14.4/15.2/14.3 on Vulkan, same reading, same words). Lamplight
    // 0516: Mistral 5 Nano on Vulkan too (npc, Dec 24, means of 4 runs without and 3 with: 43.1/43.8/43.7 (long 45.9) ->
    // 44.9/45.1/45.7 (48.2) tok/s, reading 717 -> 720, same words). Only the brains card-tested so far;
    // LLAMA_GUPPI_SCRATCH_LEND_ARCHS (comma list, "all" for every brain) widens the list, LLAMA_GUPPI_SCRATCH_LEND=0 is off, =1 asks for it for every brain on any backend
    const std::string lend_key   = env_str("LLAMA_GUPPI_SCRATCH_LEND");
    const std::string lend_archs = !env_str("LLAMA_GUPPI_SCRATCH_LEND_ARCHS").empty() ? env_str("LLAMA_GUPPI_SCRATCH_LEND_ARCHS") :
                                   "nemochonk,hy_v4_flash";
    const bool lend_arch = lend_archs == "all" || ("," + lend_archs + ",").find("," + b.arch + ",") != std::string::npos;
    const bool borrows   = can_lend ? env_str("LLAMA_MOE_CACHE_BORROW") != "0" : env_num("LLAMA_MOE_CACHE_BORROW", 0) != 0;
    if (on_card && experts_home && expert_cache && !borrows && env_str("LLAMA_MOE_CACHE_SCRATCH").empty() && lend_key != "0" &&
        (lend_key == "1" || (lend_arch && (cuda_card || vk_lend_card)))) {
        env_set("LLAMA_MOE_CACHE_SCRATCH", "1");
        notes.push_back("the reading memory holds experts while writing (0513, 0511: faster writing, same reading, card-tested; LLAMA_GUPPI_SCRATCH_LEND=0 off)");
    }
    // Lamplight 0503: the reading step halves at load when its working memory would take more than half of the expert
    // cache (npc, Mistral 5 Nano IQ2_XXS, 5070 Ti 16 GB, Dec 24: writes +6-9%, reads 1215 -> 884 tok/s). CUDA only so
    // far (card-tested there); LLAMA_GUPPI_STEP_SQUEEZE=0 keeps the step, =1 asks for it on other backends too
    if (on_card && experts_home && expert_cache && env_str("LLAMA_MOE_CACHE_FILL_HALVE_STEP").empty() &&
        env_str("LLAMA_GUPPI_STEP_SQUEEZE") != "0" && !step_by_hand && (cuda_card || env_str("LLAMA_GUPPI_STEP_SQUEEZE") == "1")) {
        env_set("LLAMA_MOE_CACHE_FILL_HALVE_STEP", "1");
        notes.push_back("the reading step halves at load if its working memory would take more than half of the expert cache (0503: faster writing, slower long reads; LLAMA_GUPPI_STEP_SQUEEZE=0 keeps it)");
    }
    if (on_card && experts_home && can_lend && env_str("LLAMA_MOE_CACHE_BORROW").empty() && env_str("LLAMA_GUPPI_STEP_TUNE") != "0" && !step_by_hand) {
        ub_max = std::max<int32_t>(ub, std::min<int32_t>(16384, step_cap));
        env_set("LLAMA_MOE_CACHE_BORROW", "1");
        env_set("LLAMA_MOE_CACHE_BORROW_UB", std::to_string(ub_max));
        if (env_str("LLAMA_MOE_STEP_FIT").empty()) {
            env_set("LLAMA_MOE_STEP_FIT", "1");
        }
        notes.push_back("reading steps up to " + std::to_string(ub_max) + " borrow from the expert cache (0048)");
        // a smaller own step leaves its working memory to the expert cache, so writing is faster, while reads borrow up
        // to ub_max (Avalon A/B, L40S held to 16 GB, Dec 8, Qwen 4 35B: step 256 wrote 139.5 tok/s against 121 at
        // 2048-4096). Off until a card run shows borrowed reads keep their speed with it: LLAMA_GUPPI_OWN_STEP=512.
        if (const int32_t own = (int32_t) env_num("LLAMA_GUPPI_OWN_STEP", 0); own >= 64 && own < ub) {
            notes.push_back("own step " + std::to_string(ub) + " -> " + std::to_string(own) + " (LLAMA_GUPPI_OWN_STEP): reads borrow above it");
            ub = own;
        }
    } else if (on_card && env_str("LLAMA_GUPPI_STEP_TUNE") != "0" && !step_by_hand) {
        bool vk_card = !gpus.empty();
        for (ggml_backend_dev_t d : gpus) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
            vk_card = vk_card && reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_buffer_from_ptr") != nullptr;
        }
        const double share = env_num("LLAMA_GUPPI_STEP_SHARE", vk_card ? 0.13 : 0.125) * (double) card_total;
        const guppi_measure m0 = guppi_measure_at(p, mp, n, pick, ub);
        double need0 = 0;
        for (const int64_t v : m0.need) { need0 += (double) v; }
        for (int32_t u = std::max<int32_t>(4096, ub*2); m0.ok && u <= step_cap; u *= 2) {
            const guppi_measure m = guppi_measure_at(p, mp, n, pick, u);
            if (!m.ok || m.need.size() != avail.size()) {
                break;
            }
            std::vector<double> need;
            double sum = 0;
            for (const int64_t v : m.need) { need.push_back((double) v); sum += (double) v; }
            if (!guppi_fits(need, avail, cache_floor) || sum - need0 > share) {
                notes.push_back("reading step " + std::to_string(u) + " not taken: it needs " + std::to_string((int64_t) ((sum - need0)/1048576.0)) +
                                " MiB more working memory" + (sum - need0 > share ? " (over the step share)" : " (no room)"));
                break;
            }
            // Lamplight 0524: steps the card can't run (past its limit for one buffer) work in RAM; they must fit there
            if (host_over(m)) {
                notes.push_back("reading step " + std::to_string(u) + " not taken: it needs " + std::to_string((m.host_need - host_base) >> 20) +
                                " MiB of working memory in RAM (no room)");
                break;
            }
            ub_max = u;
        }
    }

    // what the plan expects the load to hold on the card(s), checked against the real buffers once loaded (guppi_card_check)
    int64_t plan_need_mib = -1;
    if (on_card && !experts_home) {
        const guppi_measure mf = guppi_measure_at(p, mp, n, pick, ub_max);
        if (mf.ok) {
            int64_t sum = 0;
            for (const int64_t v : mf.need) { sum += v; }
            plan_need_mib = sum >> 20;
        }
    }

    if (guppi_has_guesser(p)) {
        notes.push_back("the guesser (" + std::string(p.speculative.has_dft() ? "draft brain" : "MTP head") +
                        ") counted: " + std::to_string(guesser_mib) + " MiB on the card(s)" + (guesser_shared_mib > 0 ?
                        ", its other " + std::to_string(guesser_shared_mib) + " MiB inside the main brain's working memory (0466)" : ""));
    }

    // Lamplight 0651 guppi-vk-guesser-tight: a DFlash guesser that leaves a dense brain on Vulkan under LLAMA_GUPPI_VK_GUESSER_CHAT_MIN
    // (32768) tokens of chat stays out, and the plan is made again without it, with the same room for the driver. Glimmer 1.5 30B with
    // 1.2 GB of a 16 GB card held by another program had 4096 tokens of chat left beside its guesser (dense10); without the guesser it
    // kept 51-53 tok/s
    // with 1.2 and with 1.8 GB held, in all six runs (dense11), and its 2 GB went to the chat. LLAMA_GUPPI_VK_GUESSER=1 keeps the guesser.
    if (vk_dense_dflash && vk_guesser_room && env_str("LLAMA_GUPPI_VK_GUESSER") != "1" &&
        n < std::min<int64_t>(target, (int64_t) env_num("LLAMA_GUPPI_VK_GUESSER_CHAT_MIN", 32768) * n_seq)) {
        // the card is made by now and has read these two keys for good, so the second plan has to know them
        const bool exact = env_on("GGML_VK_EXACT_ROUNDS");
        const bool q8    = env_on("GGML_VK_ROUNDS_Q8");
        guppi_env_restore();
        if (exact) { env_set("GGML_VK_EXACT_ROUNDS", "1"); }
        if (q8)    { env_set("GGML_VK_ROUNDS_Q8", "1"); }
        p = p_asked;
        g_vk_guesser_left = true;
        guppi_plan_load(p);
        g_vk_guesser_left = false;
        return;
    }

    // ---- apply ----
    auto said = [&](const char * what, const std::string & was, const std::string & now) {
        if (was != now) {
            notes.push_back(std::string(what) + " " + was + " -> " + now);
        }
    };
    said("chat size", std::to_string(p.n_ctx), std::to_string(n));
    p.n_ctx = (int32_t) n;
    p.fit_params_min_ctx = (uint32_t) n; // the fit may move layers, never shrink the chat GUPPI picked
    if (!hand_kv) {
        said("chat memory", ggml_type_name(p.cache_type_k), ggml_type_name(pick.main));
        p.cache_type_k = pick.main;
        p.cache_type_v = pick.main;
    }
    if (ggml_is_quantized(p.cache_type_k) || ggml_is_quantized(p.cache_type_v) || !pick.rings.empty()) {
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (pick.rings.empty()) {
        if (!env_str("LLAMA_KV_TIERS").empty()) {
            notes.push_back("LLAMA_KV_TIERS cleared");
        }
        env_unset("LLAMA_KV_TIERS");
    } else {
        env_set("LLAMA_KV_TIERS", pick.tiers());
    }
    if (g_mask_pos_by_guppi) {
        if (pick.rings.empty()) {
            env_set("LLAMA_KQ_MASK_POS", "1");
        } else {
            env_unset("LLAMA_KQ_MASK_POS");
            notes.push_back("the position mask (0026) stays off: Progressive Memory's rings need the mask table");
        }
    }
    if (guppi_has_guesser(p)) {
        // the guesser's chat memory follows the main one (it was measured that way)
        if (!hand("--cache-type-k-draft") && !hand("--cache-type-v-draft")) {
            said("guesser chat memory", ggml_type_name(p.speculative.draft.cache_type_k), ggml_type_name(p.cache_type_k));
            p.speculative.draft.cache_type_k = p.cache_type_k;
            p.speculative.draft.cache_type_v = p.cache_type_v;
        }
    }
    // the fit stays on (0631: unless the user turned it off): if the brain itself doesn't fit beside the chat GUPPI
    // picked, the fit moves layers off the card rather than letting the card spill into shared RAM (Dec 6: --fit off
    // with every layer forced on put 18.9 GB of buffers on a 16 GB card, 2.2 tok/s). Same margin as GUPPI's.
    if (on_card && hand_fit) {
        notes.push_back("--fit off kept: what doesn't fit the card spills into shared RAM and runs many times slower");
    } else if (on_card) {
        if (!p.fit_params) {
            notes.push_back("--fit off overridden: the fit moves layers off the card instead of spilling");
        }
        p.fit_params = true;
        std::fill(p.fit_params_target.begin(), p.fit_params_target.end(), (size_t) margin);
    }
    said("reading step", std::to_string(p.n_ubatch), std::to_string(expert_cache ? ub : ub_max));
    p.n_ubatch = expert_cache ? ub : ub_max; // with borrowing, the own step stays small and reads borrow up to ub_max
    p.n_batch  = step_by_hand ? p.n_batch : std::max(p.n_batch, ub_max);
    if (env_str("LLAMA_LIVE_GUARD_CHAT_STEP").empty()) {
        env_set("LLAMA_LIVE_GUARD_CHAT_STEP", "256"); // the fallback when the card strains: a tiny step
    }
    if (stretch > 1.0) {
        p.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        p.yarn_orig_ctx     = (int32_t) native;
        p.rope_freq_scale   = (float) (1.0/stretch);
    }
    // 0191 (Avalon): Qwen 4's n-gram gate queued before its broadcast; same nodes, their order alone (lossless).
    // Card test (Dec 7): writing +6%, reading 43K +24%, same words. Only qwen4exp reads it.
    if (env_str("LLAMA_PLE_GATE_FIRST").empty()) {
        env_set("LLAMA_PLE_GATE_FIRST", "1");
    }
    // with the experts in RAM a shorter draft may win (Lightsmith, Dec 8, ~13 GB of experts in RAM, likely the old head:
    // n-max 3 at 0.97x plain, n-max 1 at 1.05x; but the new head measured ~2x plain at n-max 3 with experts in RAM).
    // Off until a card run shows it beats n-max 3 on the new head: LLAMA_GUPPI_MTP_RAM_NMAX=1 sets it.
    // Lamplight 0342: MTP drafting off when most of the experts live in RAM: every drafted word the brain checks reads
    // its experts from RAM too (Lightsmith, Dec 18, handoffs #77, UD-Q4_K_XL with 3.9 GB of experts on the card and a
    // ~4 GB cache of ~21 GB: MTP on wrote 39.9 tok/s, off 55.4). The share on the card = experts kept there plus the
    // cache the card has left. LLAMA_GUPPI_MTP_RAM_SHARE (default 0.5; 0 keeps MTP on, the old way)
    double mtp_share = -1;
    if (mtp_by_guppi && experts_home && on_card && b.exps_bytes > 0) {
        const std::vector<double> need = predict(pick, n);
        double cache_est = 0;
        for (size_t i = 0; i < need.size() && i < avail.size(); ++i) {
            cache_est += (double) avail[i] - need[i];
        }
        cache_est = std::max(0.0, cache_est);
        mtp_share = std::min(1.0, ((double) (b.exps_bytes - exps_home_bytes) + cache_est) / (double) b.exps_bytes);
        const double share_min = env_num("LLAMA_GUPPI_MTP_RAM_SHARE", 0.5);
        char buf[64];
        snprintf(buf, sizeof(buf), "%.0f%%", 100.0*mtp_share);
        if (share_min > 0 && mtp_share < share_min) {
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
            mtp_by_guppi = false;
            if (mtp_file_by_guppi) { // 0629: the head's own file goes with it
                p.speculative.draft.mparams.path.clear();
                mtp_file_by_guppi = false;
            }
            if (repeat_on) { // 0575: the repeat guesser goes with it, and its RAM comes back
                if (ram_avail >= 0) {
                    ram_avail += std::min(repeat_mib, ram_whole);
                }
                repeat_on = false;
            }
            notes.push_back(std::string("MTP drafting off: only ") + buf + " of the experts sit on the card (kept or cached), and "
                            "each drafted word checked reads the rest from RAM (LLAMA_GUPPI_MTP_RAM_SHARE=0 keeps it on)");
        } else {
            notes.push_back(std::string("MTP drafting stays on: ") + buf + " of the experts sit on the card (kept or cached)");
        }
    }
    if (repeat_on) {
        notes.push_back("the repeat guesser is on beside MTP" +
                        (repeat_mib > 0 ? ", " + std::to_string((int64_t) repeat_mib) + " MiB of RAM kept for it" : std::string()) +
                        " (card-tested; LLAMA_GUPPI_REPEAT=0 turns it off)");
    }
    if (qsa_rows_by_guppi) { // Lamplight 0444: without the guesser the words stay those of plain decoding; rings (0039) need the mask
        if (guppi_has_guesser(p) && pick.rings.empty()) {
            notes.push_back("Qwen 4's attention reads lists of the picked cells (LLAMA_QSA_ROWS=1, card-tested; LLAMA_GUPPI_QSA_ROWS=0 off)");
        } else {
            env_unset("LLAMA_QSA_ROWS");
        }
    }
    if (const int nm = (int) env_num("LLAMA_GUPPI_MTP_RAM_NMAX", 0); mtp_by_guppi && experts_home && nm > 0 &&
        nm != p.speculative.draft.n_max) {
        said("MTP draft n-max (experts in RAM)", std::to_string(p.speculative.draft.n_max), std::to_string(nm));
        p.speculative.draft.n_max = nm;
    }
    if (expert_cache) {
        // the fill (0061) grows it to what the card has left; a start of 256 MiB when the chat took the floor
        if (!hand_cache) {
            p.moe_cache_size = (size_t) std::max(cache_floor, std::min<double>((double) b.exps_bytes, 256.0*1048576.0));
            env_set("LLAMA_MOE_CACHE_FILL", "1");
        }
        if (shelf && env_str("LLAMA_MOE_CACHE_TAIL").empty()) {
            const int64_t keep = std::max<int64_t>(4096, (int64_t) env_num("LLAMA_GUPPI_SHELF_KEEP", 65536));
            if (n > keep) {
                double lent_mib = 0;
                const std::vector<double> need = predict(pick, n), at_keep = predict(pick, keep);
                for (size_t i = 0; i < need.size(); ++i) {
                    lent_mib += (need[i] - at_keep[i]) / 1048576.0;
                }
                env_set("LLAMA_MOE_CACHE_TAIL", "1");
                env_set("LLAMA_MOE_CACHE_TAIL_KEEP", std::to_string(keep));
                notes.push_back("the shelf: the chat past " + std::to_string(keep) + " tokens is lent to the expert cache (" +
                                std::to_string((int64_t) lent_mib) + " MiB) until the chat needs it; "
                                "it takes it back 8192 tokens at a time, the least routed experts leaving first");
            } else {
                shelf = false;
            }
        }
        // the guesser is made after the brain, so the fill leaves its room too (Avalon A/B, Dec 7: a 35B's MTP file died
        // on a 1388 MiB cudaMalloc after the fill took the card)
        // and the card scratch a borrowed read needs (0048/0057: (step - own step) x n_embd x experts used x 2 bytes, checked
        // at load against what the fill left; Avalon A/B, Dec 8: the fill left only the margin, so borrowing turned itself
        // off: step 4096 read 5,453 tok/s and 16384 8,806 against 3,103 at 2048)
        int64_t borrow_mib = 0;
        if (ub_max > ub && env_str("LLAMA_MOE_CACHE_BORROW") == "1") {
            // plus 0057's own spare, kept small here since GUPPI's margin is already free (Avalon A/B, Dec 8: with only
            // the scratch left, 0057 still asked for its 1024 MiB spare on top and turned borrowing off again)
            const int64_t bspare = 256;
            if (env_str("LLAMA_MOE_CACHE_BORROW_SPARE_MIB").empty()) {
                env_set("LLAMA_MOE_CACHE_BORROW_SPARE_MIB", std::to_string(bspare));
            }
            borrow_mib = (int64_t) (((double) (ub_max - ub) * (double) b.n_embd * (double) std::max<int64_t>(1, b.n_expert_used) * 2.0) / 1048576.0) + bspare + 64;
            notes.push_back("the cache fill leaves " + std::to_string(borrow_mib) + " MiB for borrowed reads up to step " + std::to_string(ub_max));
        }
        // Lamplight 0328: a quantized chat is read as f16 one layer at a time (flash attention's conversion, from the
        // card's pool at the first long read, outside every measured buffer): the fill leaves it too (the desktop,
        // Dec 13: 362K and 168K q8_0 chats with the cache filled to the margin died with a CUDA error at the first prompt)
        int64_t conv_mib = 0;
        if (pick.main != GGML_TYPE_F16 || !pick.rings.empty()) {
            for (size_t i = 0; i < line.kv.size(); ++i) {
                conv_mib = std::max<int64_t>(conv_mib, (int64_t) (line.kv[i]*(double) n/std::max(1, b.n_kv_layers)/1048576.0) + 64);
            }
            notes.push_back("the cache fill leaves " + std::to_string(conv_mib) + " MiB for reading the " + ggml_type_name(pick.main) +
                            " chat as f16 a layer at a time");
        }
        env_set("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string((margin >> 20) + guesser_mib + borrow_mib + conv_mib + mm_mib)); // 0353: + the picture reader
        env_set("LLAMA_MOE_CACHE_FILL_STEP", std::to_string(ub));
        // card-tested winners for experts in RAM (5090 held to 16 GB, Dec 7, Qwen 4 35B, same words as without):
        // 0109 registers the experts' RAM with the card (writing +15%, reading 43K +62%), 0057 uploads long reads
        // through pinned slots (+10% / +33%). A key the owner set by hand stays as set.
        // Lamplight 0325: only while free RAM holds every expert with RAM_FREE to spare. Registering locks pages, and
        // when the experts don't fit RAM the rest come from the drive while locked pages can't make room (desktop 5070 Ti, Dec 13:
        // a 29 GB brain with 17.5 GB free, 8.6 GB locked, reads at 2-3 tok/s, writing 9-12 tok/s)
        const double exps_mib = (double) exps_home_bytes / 1048576.0 + hand_host_mib;
        const double ram_keep = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
        const bool   ram_fits = ram_avail < 0 || ram_avail - ram_keep >= exps_mib;
        // Lamplight 0328: 0109 registers half of free RAM at most (and leaves 4096 MiB); only when that holds every
        // expert, so none is left half registered
        const bool   reg_fits = ram_avail >= 0 && std::min(ram_avail/2.0, ram_avail - 4096.0) >= exps_mib + 64.0;
        if (ram_fits && !reg_fits && env_str("LLAMA_MOE_REGISTER_RAM").empty()) {
            notes.push_back("LLAMA_MOE_REGISTER_RAM stays off: registering every expert (" + std::to_string((int64_t) exps_mib) +
                            " MiB) needs half of free RAM (" + std::to_string((int64_t) ram_avail) + " MiB free)");
        }
        // Lamplight 0342: the warning counts the experts alone. Tensors sent to RAM by hand are mostly row tables (Qwen 4's
        // per_layer_token_embd) read a few rows a word straight from the file, so they rarely all sit in RAM (Lightsmith,
        // Dec 18: GSQ with ~16 GB of table by hand warned "read from the drive" with 5.2 GB of RAM still free)
        const double exps_only_mib = (double) exps_home_bytes / 1048576.0;
        if (!ram_fits && hand_host_mib > 0 && ram_avail - ram_keep >= exps_only_mib) {
            notes.push_back("the experts in RAM (" + std::to_string((int64_t) exps_only_mib) + " MiB) fit free RAM; with the " +
                            std::to_string((int64_t) std::ceil(hand_host_mib)) + " MiB sent to RAM by hand they would not, "
                            "but those are read a few rows a word from the file");
        } else if (!ram_fits) {
            GUP_WRN("!!! the experts in RAM (%.0f MiB) don't fit free RAM (%.0f MiB, %.0f kept free): the rest is read from the drive, "
                    "many times slower; a smaller file of this brain, or closing programs, fixes it\n", exps_only_mib, ram_avail, ram_keep);
            if (env_str("LLAMA_MOE_REGISTER_RAM").empty()) {
                notes.push_back("LLAMA_MOE_REGISTER_RAM stays off: the experts don't fit free RAM, locked pages would push the rest to the drive");
            }
            // Lamplight 0547: no expert misses computed on the processor beside the drive tier. The processor reads them through the
            // memory map, past the drive tier and its RAM cache, and those file pages fill RAM (Lightsmith, Dec 26, handoffs #145,
            // DeepSeek V4.1 Flash on a 32 GB desktop with a share of 1: the RAM cache gave all of its 7957 MiB back and free RAM
            // still fell to 443 MiB). LLAMA_GUPPI_DRIVE_CPU_SHARE=1 keeps a hand-set share
            if (on_card && p.moe_cache_cpu_share > 0.0f && env_num("LLAMA_GUPPI_DRIVE_CPU_SHARE", 0) == 0 &&
                (env_str("LLAMA_MOE_DRIVE").empty() ? env_str("LLAMA_GUPPI_DRIVE") != "0" && ram_avail >= 0 : env_num("LLAMA_MOE_DRIVE", 0) > 0)) {
                char buf[32];
                snprintf(buf, sizeof(buf), "%.2f", (double) p.moe_cache_cpu_share);
                notes.push_back(std::string("--moe-cache-cpu-share ") + buf + " -> 0: with the drive tier the processor would read the missed experts "
                                "through the file map, and their pages fill the RAM (LLAMA_GUPPI_DRIVE_CPU_SHARE=1 keeps the share)");
                GUP_WRN("LLAMA_GUPPI: %s\n", notes.back().c_str());
                p.moe_cache_cpu_share = 0.0f;
            }
            // Lamplight 0350: a brain bigger than RAM plus card (Mistral Nano 5, 53 GB, on a 16 GB card with 32 GB of RAM).
            // With LLAMA_GUPPI_DRIVE=1 (off until a card run shows it beats the memory map's own paging) GUPPI turns on the
            // drive tier (0050: misses read unbuffered from the file, several at once) with a RAM cache of its own (0060)
            // as big as free RAM allows above RAM_FREE. A hand-set LLAMA_MOE_DRIVE stays as set.
            // Lamplight 0363: on by default (LLAMA_GUPPI_DRIVE=0 turns it off). Through the memory map, the pages read on a
            // 32 GB desktop filled RAM to under 700 MB free with Mistral Nano 5 (53 GB) on Vulkan (npc run 1, Dec 20), which
            // the drive tier's bounded RAM cache never does. Stock llama.cpp makes the same switch (direct I/O over 1.2x RAM).
            if (env_str("LLAMA_GUPPI_DRIVE") != "0" && on_card && env_str("LLAMA_MOE_DRIVE").empty() && ram_avail >= 0) {
                const int64_t ram_cache_mib = (int64_t) std::max(0.0, ram_avail - ram_keep - 2048.0);
                env_set("LLAMA_MOE_DRIVE", "1");
                if (env_str("LLAMA_MOE_RAM_CACHE_MIB").empty() && ram_cache_mib >= 1024) {
                    env_set("LLAMA_MOE_RAM_CACHE_MIB", std::to_string(ram_cache_mib));
                }
                notes.push_back("LLAMA_MOE_DRIVE=1: the experts in RAM (" + std::to_string((int64_t) exps_only_mib) +
                                " MiB) don't fit free RAM; misses are read from the drive into a " +
                                std::to_string(ram_cache_mib) + " MiB RAM cache (LLAMA_GUPPI_DRIVE=0 leaves it to the memory map)");
                // Lamplight 0372: and the card's weights are read past the mapped view (0200). On Windows a view can't let
                // go of part of itself, so every card weight read through it stayed in the process (npc run 1e, Dec 20,
                // 5070 Ti 16 GB, 32 GB RAM, Mistral Nano 5 53 GB: every Lamplight row loaded for 70-100 s, reading the
                // whole file, and then free RAM fell under 700 MB; stock llama.cpp, which reads past the file cache
                // there, loaded in 16 s with 2.8 GB free). LLAMA_GUPPI_LOAD_STREAM=0 keeps the old way.
                if (env_str("LLAMA_LOAD_STREAM").empty() && env_str("LLAMA_GUPPI_LOAD_STREAM") != "0") {
                    env_set("LLAMA_LOAD_STREAM", "1");
                    notes.push_back("LLAMA_LOAD_STREAM=1: the card's weights are read past the mapped view, so they don't stay in RAM "
                                    "(LLAMA_GUPPI_LOAD_STREAM=0 off)");
                }
                // Lamplight 0578: experts read through the memory map don't stay in RAM twice (0574), a prompt isn't cut for a few
                // tokens (that small step ran on the processor, through the map), and the RAM cache takes free RAM back sooner.
                // Lamplight 0594: on by itself on CUDA cards (npc trim3, Dec 27, DeepSeek V4.1 Flash on a 32 GB desktop, off/on
                // twice: writes 1.3 -> 1.9 and 1.7 -> 2.0 tok/s, the RAM cache ends at 11 to 13 GB instead of under 1);
                // LLAMA_GUPPI_DRIVE_TRIM=0 off, =1 on other cards too. GGML_MOE_OFFLOAD_MIN_BATCH is not set here: that run was
                // without it, and the card reads the key once, during GUPPI's own measuring, before it could be set
                bool drive_trim = env_on("LLAMA_GUPPI_DRIVE_TRIM");
                if (env_str("LLAMA_GUPPI_DRIVE_TRIM").empty()) {
                    drive_trim = env_str("LLAMA_GUPPI_TEST_BACKEND") == "CUDA";
                    for (ggml_backend_dev_t dev : gpus) {
                        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                        drive_trim = drive_trim || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "CUDA");
                    }
                }
                if (drive_trim) {
                    const std::pair<const char *, const char *> keys[] = {
                        { "LLAMA_MOE_DRIVE_TRIM",               "1"    },
                        { "LLAMA_CKPT_MIN_PIECE",               "64"   },
                        { "LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB", "2048" },
                    };
                    for (const auto & [key, value] : keys) {
                        if (env_str(key).empty()) {
                            env_set(key, value);
                        }
                    }
                    notes.push_back("LLAMA_MOE_DRIVE_TRIM=1, LLAMA_CKPT_MIN_PIECE=64: experts don't stay in RAM twice and a prompt isn't cut for "
                                    "a few tokens, so the RAM cache keeps its size (LLAMA_GUPPI_DRIVE_TRIM=0 off)");
                }
            }
        }
        // Lamplight 0528: learn which experts carry the answers, give them the card and RAM, then stop reading the least
        // important ones from the drive (0527). It changes the words, so Turbo only. Lamplight 0532: on with Turbo on CUDA
        // and (0541) Vulkan cards (npc focus3 and focus4, Mistral Nano 5: writes 15-62% and 12-64% faster, eight jobs
        // still right); elsewhere it needs
        // LLAMA_GUPPI_FOCUS=1 until a card run there. A hand-set LLAMA_MOE_FOCUS stays as set.
        bool focus = env_on("LLAMA_GUPPI_FOCUS");
        if (turbo && env_str("LLAMA_GUPPI_FOCUS").empty()) {
            const std::string test = env_str("LLAMA_GUPPI_TEST_BACKEND");
            focus = test == "CUDA" || test == "Vulkan";
            for (ggml_backend_dev_t dev : gpus) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                const std::string name = reg != nullptr ? ggml_backend_reg_name(reg) : "";
                focus = focus || name == "CUDA" || name == "Vulkan"; // Lamplight 0541: Vulkan too
            }
        }
        if (focus && env_str("LLAMA_MOE_FOCUS").empty() && on_card && env_str("LLAMA_MOE_DRIVE") == "1") {
            if (turbo) {
                env_set("LLAMA_MOE_FOCUS", "1");
                notes.push_back("LLAMA_MOE_FOCUS=1: the experts that carry the answers get the card and RAM once it has learned which, and the "
                                "least important ones are no longer read from the drive (Turbo; LLAMA_GUPPI_FOCUS=0 off)");
            } else {
                notes.push_back("LLAMA_GUPPI_FOCUS=1 does nothing without Turbo (LLAMA_GUPPI_TURBO=1): it changes the words");
            }
        }
        // Lamplight 0610: with expert focus on, an expert that can't be loaded in time is played by a loaded one where little
        // is lost (0608). It takes no room of the plan's: about n_expert^2 x 16 bytes of RAM a layer. LLAMA_GUPPI_STANDIN=1
        // because it writes slower than focus's stops, for smaller changes. A hand-set LLAMA_MOE_STANDIN stays as set.
        if (env_on("LLAMA_GUPPI_STANDIN") && env_str("LLAMA_MOE_STANDIN").empty()) {
            if (turbo && on_card && env_str("LLAMA_MOE_FOCUS") == "1" && env_str("LLAMA_MOE_DRIVE") == "1") {
                env_set("LLAMA_MOE_STANDIN", "score");
                notes.push_back("LLAMA_MOE_STANDIN=score: while writing, an expert that is not loaded is waited for only if it is worth it; else a "
                                "loaded one plays it (Turbo, LLAMA_GUPPI_STANDIN=1)");
                // Lamplight 0612: in place of expert focus's stops, not on top of them: on top they gained nothing, and alone at
                // a 0.5% limit they changed the answers less than focus did at the same speed (npc, 5070 Ti, Mistral Nano 5,
                // Dec 28-29). Focus still picks what stays loaded. A hand-set LLAMA_MOE_FOCUS_LOSS stays
                if (env_str("LLAMA_MOE_FOCUS_LOSS").empty()) {
                    env_set("LLAMA_MOE_FOCUS_LOSS", "0");
                    notes.push_back("LLAMA_MOE_FOCUS_LOSS=0: expert focus picks what stays loaded, and stops nothing beside the stand-ins");
                }
            } else {
                notes.push_back("LLAMA_GUPPI_STANDIN=1 does nothing without Turbo and expert focus (LLAMA_MOE_FOCUS): it changes the words");
            }
        }
        // Lamplight 0393: the RAM cache (0060, planned above or set by hand) gives RAM back by itself mid-step under
        // GUPPI's free line. The live tick (0386) runs only between decode steps, and one long prompt step can last
        // 100 s: npc run 1m (Dec 21, 5070 Ti 16 GB, 32 GB RAM, Mistral Nano 5) let a 6 GB program in mid-read and free
        // RAM fell under 700 MB 29 s later with no tick in between. LLAMA_GUPPI_RAM_CACHE_LIVE=0 leaves it off too.
        if (env_num("LLAMA_MOE_RAM_CACHE_MIB", 0) > 0 && env_str("LLAMA_GUPPI_RAM_CACHE_LIVE") != "0" &&
            env_str("LLAMA_MOE_RAM_CACHE_FREE_MIB").empty()) {
            env_set("LLAMA_MOE_RAM_CACHE_FREE_MIB", std::to_string((int64_t) ram_keep));
            notes.push_back("LLAMA_MOE_RAM_CACHE_FREE_MIB=" + std::to_string((int64_t) ram_keep) +
                            ": the RAM cache gives RAM back mid-step too when free RAM runs short (LLAMA_GUPPI_RAM_CACHE_LIVE=0 off)");
        }
        for (const char * k : { "LLAMA_MOE_REGISTER_RAM", "LLAMA_MOE_PINNED_UPLOAD" }) {
            if ((!ram_fits || !reg_fits) && std::string(k) == "LLAMA_MOE_REGISTER_RAM") {
                continue;
            }
            // Lamplight 0421: only when the driver registers the map; refused, the experts go to pinned RAM (0371)
            if (on_card && env_str(k).empty() && std::string(k) == "LLAMA_MOE_REGISTER_RAM" && env_str("LLAMA_GUPPI_REGISTER_PROBE") != "0" &&
                guppi_probe_register(p.model.get_paths().empty() ? std::string() : p.model.get_paths()[0], gpus.empty() ? nullptr : gpus[0]) < 0) {
                notes.push_back("LLAMA_MOE_REGISTER_RAM stays off: the card's driver refuses to register the brain's memory map here "
                                "(LLAMA_GUPPI_REGISTER_PROBE=0 skips the check)");
                continue;
            }
            if (on_card && env_str(k).empty()) {
                env_set(k, "1");
                notes.push_back(std::string(k) + "=1 (card-tested winner with the experts in RAM)");
            }
        }
        // Lamplight 0371: the experts in pinned RAM (-lm none) when free RAM holds them all and 0109 doesn't register them
        // (Vulkan can't register; on CUDA registering is the card-tested winner where it fits), and then the expert cache
        // plans and copies its misses inside the graph (0366). Rented L40S held to 16 GB, Mistral Nano 5, Dec 20 (0356 runs
        // 3-6, same words): Vulkan GUPPI with the memory map 19 tok/s, pinned 37, pinned + in-graph 43.7 (run 6); CUDA
        // GUPPI mapped 39, pinned 44.8; CUDA by hand pinned 48.4, + in-graph 49.4. A load mode or key set by hand stays.
        // LLAMA_GUPPI_PINNED=0 keeps the memory map, LLAMA_GUPPI_IN_GRAPH=0 the host's plan.
        // Lamplight 0374: pinned is off again unless LLAMA_GUPPI_PINNED=1. The desktop (Dec 20, 5070 Ti, Qwen 4 35B GSQ,
        // main at 7c52e0f against 437c5d8): CUDA reads 2547 -> 1562 tok/s and writes 86-88 -> 46 with the card 0-31% busy,
        // Vulkan reads 1582 (PINNED=0) -> 1092 pinned. Which default costs it (pinned, in-graph, 0362's threads) is being
        // measured; until then the old load stays. With -lm none set by hand the in-graph lookup still comes on.
        {
            bool vk_dev = env_str("LLAMA_GUPPI_TEST_BACKEND") == "Vulkan";
            for (ggml_backend_dev_t d : gpus) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                vk_dev = vk_dev || (reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "Vulkan");
            }
            const bool registered = !vk_dev && env_str("LLAMA_MOE_REGISTER_RAM") == "1";
            // Lamplight 0378: with 0377's streamed load, pinned is on again for CUDA. Desktop (Dec 20, 5070 Ti, Qwen 4 35B
            // GSQ, vk-ra6): CUDA mapped read 2584, writes 85/89/88; pinned + in-graph 2599 / 2583, writes 119/125/121 and
            // 101/99/90, the same words (md5). Vulkan stays opt-in: its best row read 1876 and wrote 85/107/120, but one of
            // two pinned rows lost the device mid-read (address fault at 0x0), under study. LLAMA_GUPPI_PINNED=0 keeps the
            // memory map, =1 turns pinned on for Vulkan too.
            // Lamplight 0383: and on Vulkan too, with more of the card left free. The desktop (Dec 20-21, vk-ra7/vk-ra8):
            // pinned + in-graph on Vulkan holds 1.2-3.5 GB more of the card during a long read than after load, and the
            // warm-up shows it only some of the time; with the default fill (2139 MiB spare) three of three rows lost the
            // device mid-read, with a 3675 MiB spare one row reached 0 MiB free (steps capped at 256, read 664), and the row
            // that kept 4582 MiB free read 1628 tok/s and wrote 79/100/109 against the memory map's 1538-1550 and
            // 65/81/83-88, the same words (md5). So GUPPI's fill leaves LLAMA_GUPPI_VK_PINNED_SPARE_MIB (default 2560) more
            // with pinned experts on Vulkan. LLAMA_GUPPI_PINNED=0 keeps the memory map; a hand-set LLAMA_GUPPI_MARGIN_MIB
            // leaves the spare as set.
            const std::string pin_key = env_str("LLAMA_GUPPI_PINNED");
            const bool pin_want = pin_key == "1" || (pin_key.empty() && (!vk_dev || env_str("LLAMA_GUPPI_VK_PINNED_DEFAULT") != "0"));
            if (on_card && ram_fits && ram_avail >= 0 && !registered && p.load_mode == LLAMA_LOAD_MODE_AUTO && pin_want) {
                p.load_mode = LLAMA_LOAD_MODE_NONE;
                notes.push_back(pin_key == "1" ? "the experts in pinned RAM (load mode none, LLAMA_GUPPI_PINNED=1): free RAM holds them all"
                                               : "the experts in pinned RAM (load mode none): free RAM holds them all (card-tested on CUDA; "
                                                 "LLAMA_GUPPI_PINNED=0 keeps the memory map)");
            }
            // Lamplight 0392: 3072, not 2560. That spare is the Vulkan driver's share of the card (1-3.5 GB outside our
            // buffers, early in the first long read; npc vk-ra11 to vk-ra14, 0385 trace), mostly 2.4 GB; with 2560 the card
            // dipped to 229-510 MiB free, under the live guard's 512, which then read the rest at step 256, and those rows
            // gave other words than the rows that kept step 2048 (u1, u2, h2, z1, g3). 0392's live give-back returns what
            // the driver didn't take.
            if (vk_dev && on_card && p.load_mode == LLAMA_LOAD_MODE_NONE && env_str("LLAMA_GUPPI_MARGIN_MIB").empty()) {
                const int64_t extra = (int64_t) env_num("LLAMA_GUPPI_VK_PINNED_SPARE_MIB", 3072);
                const int64_t spare = (int64_t) env_num("LLAMA_MOE_CACHE_FILL_SPARE_MIB", -1);
                if (extra > 0 && spare >= 0) {
                    env_set("LLAMA_MOE_CACHE_FILL_SPARE_MIB", std::to_string(spare + extra));
                    notes.push_back("Vulkan with pinned experts: the cache fill leaves " + std::to_string(extra) +
                                    " MiB more of the card free for the pinned reads (LLAMA_GUPPI_VK_PINNED_SPARE_MIB)");
                }
            }
            // Lamplight 0496: the in-graph lookup needs every expert in RAM pinned. npc (Dec 24, 5070 Ti, 32 GB, Mistral 5
            // Nano WICK-2-R IQ2_XXS): 17160 MiB of experts in RAM, the driver pinned about half of the RAM, the rest went to
            // plain RAM, and the lookup refused at blk.19 after the load. Other pinned memory (the upload ring, the
            // host-side step buffer, ~1 GiB) counts against the cap too.
            const double pin_cap = guppi_pin_cap_mib(!vk_dev);
            const double pin_need = (double) exps_home_bytes/1048576.0 + 1024.0;
            const bool pin_short = p.load_mode == LLAMA_LOAD_MODE_NONE && pin_cap >= 0 && pin_need > pin_cap;
            if (pin_short && env_str("LLAMA_MOE_CACHE_IN_GRAPH").empty() && env_str("LLAMA_GUPPI_IN_GRAPH") != "0") {
                notes.push_back("the in-graph lookup stays off: the driver pins at most " + std::to_string((int64_t) pin_cap) +
                                " MiB of RAM (half of it on Windows) and the experts in RAM need " + std::to_string((int64_t) pin_need) +
                                "; the pinned part still uploads at full speed (0496)");
            }
            if (on_card && p.load_mode == LLAMA_LOAD_MODE_NONE && p.moe_cache_cpu_share <= 0.0f && !pin_short &&
                    env_str("LLAMA_MOE_CACHE_IN_GRAPH").empty() && env_str("LLAMA_GUPPI_IN_GRAPH") != "0") { // with PINNED=1 or -lm none
                env_set("LLAMA_MOE_CACHE_IN_GRAPH", "1");
                notes.push_back("LLAMA_MOE_CACHE_IN_GRAPH=1: the card plans the expert cache and copies its misses inside the graph "
                                "(LLAMA_GUPPI_IN_GRAPH=0 off)");
                // Lamplight 0535: on Vulkan those copies run next to the kernels that don't need them (0534). Desktop 5070 Ti,
                // Dec 25 (Qwen 4 35B GSQ-RCO IQ3_XXS, one token a round): code 91.8 -> 99.0 tok/s, other writes 90.1 -> 90.9,
                // the same words. LLAMA_GUPPI_VK_FILL_ASYNC=0 off; a hand-set key wins.
                if (vk_dev && env_str("GGML_VK_MOE_FILL_ASYNC").empty() && env_str("LLAMA_GUPPI_VK_FILL_ASYNC") != "0") {
                    env_set("GGML_VK_MOE_FILL_ASYNC", "1");
                    notes.push_back("Vulkan: missing experts are copied while the card computes (GGML_VK_MOE_FILL_ASYNC=1, card-tested; "
                                    "LLAMA_GUPPI_VK_FILL_ASYNC=0 off)");
                }
            }
            // Lamplight 0377: a pinned load (load mode none) read the experts through the file cache, so on a 32 GB desktop
            // that second copy pushed the word table's pages (Qwen 4's 20 GB per-layer table, read lazily) out of RAM, and
            // a 48K read then waited 24-29 s for its 177328 rows from the drive (vk-ra4/vk-ra5: 0.1 s with the memory map).
            // That was the whole "pinned halves the read" cost on CUDA and Vulkan. 0200's load stream reads RAM tensors of
            // 8 MiB or more with unbuffered I/O when mmap is off, so the experts no longer fill the file cache. Same bytes in
            // the same buffers. LLAMA_GUPPI_PINNED_STREAM=0 off; a hand-set LLAMA_LOAD_STREAM wins.
            if (on_card && p.load_mode == LLAMA_LOAD_MODE_NONE && env_str("LLAMA_LOAD_STREAM").empty() &&
                    env_str("LLAMA_GUPPI_PINNED_STREAM") != "0") {
                env_set("LLAMA_LOAD_STREAM", "1");
                notes.push_back("LLAMA_LOAD_STREAM=1: the pinned experts are read past the file cache, so the word table's pages stay in RAM "
                                "(LLAMA_GUPPI_PINNED_STREAM=0 off)");
            }
            // Lamplight 0623: when RAM is tight, the word table reads from the file's map rather than sitting in the
            // process's own RAM (0622). The plan above counts only the experts it pins, but the word table (token_embd
            // stays in RAM), the host side of the reading step and the driver's share live there too. npc look1/look2
            // and nmem1 (Dec 27-28, 5070 Ti, 32 GB, Mistral 5 Nano WICK-2-R): 17160 MiB of experts pinned from about
            // 20.4 GB free left 0.7-1.1 GB, not the 3072 GUPPI keeps. A step reads only its words' rows, so the word
            // table's 0.8 GB mostly stays out of RAM, with the same words (the same bytes). Moving expert
            // tables onto the map instead (0423 live, PR 295) cost CUDA writes 69 -> 35-60 tok/s and was dropped; the
            // owner chose speed (Dec 28). Tight: free RAM less the pinned experts, the word table and
            // LLAMA_GUPPI_RAM_RUN_MIB (2048) is under the free line. OFF unless LLAMA_GUPPI_EMBD_MAP=1: npc nmem2/nmem3
            // (Dec 29) gave 0.7-0.9 GB more free RAM with the same words, but writes 6-8% slower on CUDA and about 10%
            // on Vulkan, even with the table read through the file cache at load; the owner chose speed
            if (on_card && p.load_mode == LLAMA_LOAD_MODE_NONE && env_str("LLAMA_EMBD_MAP").empty() &&
                    env_str("LLAMA_GUPPI_EMBD_MAP") == "1") {
                double embd_mib = 0;
                for (const auto & t : b.tensors) {
                    if (t.first == "token_embd.weight") {
                        embd_mib += (double) t.second/1048576.0;
                    }
                }
                const double keep_mib = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
                const double left_mib = ram_avail - ((double) exps_home_bytes/1048576.0 + hand_host_mib + embd_mib +
                                                     env_num("LLAMA_GUPPI_RAM_RUN_MIB", 2048));
                if (embd_mib > 0 && ram_avail >= 0 && left_mib < keep_mib) {
                    env_set("LLAMA_EMBD_MAP", "1");
                    notes.push_back("RAM is tight (" + std::to_string((int64_t) left_mib) + " MiB left after the pinned experts, the word table and " +
                                    std::to_string((int64_t) env_num("LLAMA_GUPPI_RAM_RUN_MIB", 2048)) + " for the rest, " +
                                    std::to_string((int64_t) keep_mib) + " kept free): the word table (" + std::to_string((int64_t) embd_mib) +
                                    " MiB) reads from the file's map (LLAMA_EMBD_MAP=1, 0623, LLAMA_GUPPI_EMBD_MAP=1; writes run slower)");
                }
            }
            // Lamplight 0423: the pinned experts in a buffer per table, so their RAM can go back table by table when
            // another program needs it, and come back after (LLAMA_GUPPI_PIN_LIVE=1, off until a card run shows it)
            if (on_card && p.load_mode == LLAMA_LOAD_MODE_NONE && env_str("LLAMA_PINNED_PIECES").empty() &&
                    env_str("LLAMA_GUPPI_PIN_LIVE") == "1") {
                env_set("LLAMA_PINNED_PIECES", "1");
                notes.push_back("LLAMA_PINNED_PIECES=1: the pinned experts sit in a buffer per table; under the free line they move onto "
                                "the brain's file map and their RAM goes back, then come home (0423, LLAMA_GUPPI_PIN_LIVE=1)");
            }
        }
        // Lamplight 0362: with every layer on the card and no expert misses computed on the processor, the processor
        // threads only wait on the card, and many of them cost time in every step's sync (rented L40S, 128 cores, Mistral
        // Nano 5 held to 16 GB, Dec 20: 64 threads wrote 34 tok/s and read 294, 8 threads 39 and 551, same words).
        // Threads the owner set by hand (any count but the default) stay as set. LLAMA_GUPPI_THREADS (default 8; 0 = off).
        if (on_card && p.moe_cache_cpu_share <= 0.0f) {
            const int cap  = (int) env_num("LLAMA_GUPPI_THREADS", 8);
            const int dflt = common_cpu_get_num_math();
            for (common_cpu_params * cp : { &p.cpuparams, &p.cpuparams_batch, &p.speculative.draft.cpuparams, &p.speculative.draft.cpuparams_batch }) {
                if (cap > 0 && cp->n_threads == dflt && dflt > cap) {
                    cp->n_threads = cap;
                }
            }
            if (cap > 0 && dflt > cap && p.cpuparams.n_threads == cap) {
                notes.push_back("processor threads " + std::to_string(dflt) + " -> " + std::to_string(cap) +
                                ": the experts run on the card, the threads only wait on it (LLAMA_GUPPI_THREADS=0 keeps them)");
            }
        }
        // Lamplight 0603: the part of a LoRA on experts in RAM stays on the card (0602) instead of going up with every step, for
        // LoRAs named at start and loaded live. npc (5070 Ti, Dec 29, Qwen 4 35B WICK-3-R, a rank-2 LoRA on every weight, one
        // run): Vulkan 51.9 -> 115.0 tok/s, CUDA 88.3 -> 165.9 (its guesses differ from run to run).
        if (expert_cache && on_card && p.moe_cache_cpu_share <= 0.0f && (!p.lora_adapters.empty() || p.live_lora) &&
                env_str("LLAMA_LORA_EXPERTS_CARD").empty() && env_str("LLAMA_GUPPI_LORA_CARD") != "0") {
            env_set("LLAMA_LORA_EXPERTS_CARD", "1");
            notes.push_back("LLAMA_LORA_EXPERTS_CARD=1: a LoRA's part on experts in RAM stays on the card (card-tested; LLAMA_GUPPI_LORA_CARD=0 off)");
        }
        // Lamplight 0351: a brain that picks its experts before the mixer (Mistral Nano 5's shortcut MoE) uploads the
        // misses while the mixer runs. Off until a card run shows a gain: LLAMA_GUPPI_ROUTE_AHEAD=1 turns it on here.
        if (b.arch == "nemochonk" && on_card && env_str("LLAMA_GUPPI_ROUTE_AHEAD") == "1" && env_str("LLAMA_MOE_ROUTE_AHEAD").empty()) {
            env_set("LLAMA_MOE_ROUTE_AHEAD", "1");
            notes.push_back("LLAMA_MOE_ROUTE_AHEAD=1: Mistral Nano 5 picks its experts before the mixer; the misses go up while it runs");
        }
        // Lamplight 0606: the look-ahead (0041, 0605) for brains whose misses are many and guessed well: the next layer's
        // likely experts go up while this layer computes. npc (5070 Ti 16 GB, Dec 27,
        // Mistral 5 Nano WICK-2-R IQ2_XXS, means of 3 rows off and 4 at M=5): writing 59.3/57.9/60.3 -> 63.5/61.2/63.5 tok/s,
        // reading level, hits 63 -> 77%, the same words; M=4 +7-9% in single rows, M=8 no gain.
        // Not with the in-graph lookup (it stands down for the look-ahead and is worth more where few experts miss), the
        // drive tier, a guesser or several chats asked for by hand, none of them card-tested with it, nor on Vulkan (npc: 6%
        // slower). The server's own four slots are fine: one chat that writes makes the same steps there as with -np 1. Without
        // that a plain start wrote 60.9/59.1/61.8 tok/s against 66.9/63.3/66.4 with -np 1 (npc, Dec 28).
        // LLAMA_GUPPI_LOOKAHEAD=0 is off, =M sends up to M a layer; LLAMA_GUPPI_LOOKAHEAD_ARCHS (comma list, "all") widens the list.
        {
            const std::string la_archs = env_str("LLAMA_GUPPI_LOOKAHEAD_ARCHS").empty() ? "nemochonk" : env_str("LLAMA_GUPPI_LOOKAHEAD_ARCHS");
            const int  la_m    = (int) env_num("LLAMA_GUPPI_LOOKAHEAD", 5);
            const bool la_arch = la_archs == "all" || ("," + la_archs + ",").find("," + b.arch + ",") != std::string::npos;
            if (la_m > 0 && la_arch && on_card && cuda_card && experts_home && expert_cache && (p.n_parallel == 1 || p.n_parallel_auto) && p.moe_cache_cpu_share <= 0.0f &&
                    !guppi_has_guesser(p) && env_num("LLAMA_MOE_DRIVE", 0) <= 0 && env_num("LLAMA_MOE_CACHE_IN_GRAPH", 0) <= 0 &&
                    env_num("LLAMA_MOE_ROUTE_AHEAD", 0) <= 0 && env_str("LLAMA_MOE_LOOKAHEAD").empty()) {
                env_set("LLAMA_MOE_LOOKAHEAD", std::to_string(la_m));
                notes.push_back("LLAMA_MOE_LOOKAHEAD=" + std::to_string(la_m) + ": the next layer's likely experts go to the card while this "
                                "layer computes (card-tested; LLAMA_GUPPI_LOOKAHEAD=0 off)");
            }
        }
        // Lamplight 0339: on Vulkan 0057's ring takes Vulkan's pinned memory. Desktop 5070 Ti, Dec 18 (Qwen 4 35B GSQ-RCO
        // IQ3_XXS + MTP, 64K chat, 48K read, three 256-token writes, two runs): read 651 -> 1127 / 1143 tok/s, writes
        // 47.7 / 65.8 / 75.4 -> 55.6-57.5 / 70.7-71.4 / 79.7-81.1, the same words. LLAMA_GUPPI_VK_PINNED=0 turns it off.
        if (on_card && on_vk && env_str("LLAMA_MOE_PINNED_UPLOAD") == "1" && env_str("LLAMA_MOE_PINNED_UPLOAD_VK").empty() &&
            env_str("LLAMA_GUPPI_VK_PINNED") != "0") {
            env_set("LLAMA_MOE_PINNED_UPLOAD_VK", "1");
            notes.push_back("Vulkan: long reads upload through pinned memory too (LLAMA_MOE_PINNED_UPLOAD_VK=1, card-tested; LLAMA_GUPPI_VK_PINNED=0 off)");
        }
        // Lamplight 0373: on Vulkan a long read's misses and the next layer's read-ahead went up from the memory map one
        // piece at a time, each waiting for the card (staging + synchronize): 39.5% of a warm read was spent there and
        // 17.8% with the card waiting on the host (vk-lend4). Now they go through 0339's host ring without waiting, and
        // the read-ahead (0071) runs on its own thread as on CUDA. Desktop 5070 Ti, Dec 20 (Qwen 4 35B GSQ-RCO IQ3_XXS +
        // MTP, 64K chat, 48K read, three 256-token writes): read 1141 -> 1498 tok/s, writes 47.6 / 65.7 / 75.6 ->
        // 64.8 / 82.0 / 87.5, the same words. LLAMA_GUPPI_VK_RING=0 turns it off; a hand-set key wins.
        if (on_card && on_vk && env_str("LLAMA_GUPPI_VK_RING") != "0") {
            const bool ring = env_str("GGML_VK_UPLOAD_RING_MIB").empty();
            const bool th   = env_str("LLAMA_MOE_CACHE_READ_AHEAD_THREAD").empty();
            if (ring) {
                env_set("GGML_VK_UPLOAD_RING_MIB", "256");
            }
            if (th) {
                env_set("LLAMA_MOE_CACHE_READ_AHEAD_THREAD", "1");
            }
            if (ring || th) {
                notes.push_back("Vulkan: uploads from RAM go through a 256 MiB host ring without waiting, and the read-ahead runs on its own thread "
                                "(GGML_VK_UPLOAD_RING_MIB=256, LLAMA_MOE_CACHE_READ_AHEAD_THREAD=1, card-tested; LLAMA_GUPPI_VK_RING=0 off)");
            }
        }
        if (env_on("LLAMA_GUPPI_RAM") && env_str("LLAMA_EXPERT_WARM_MIB").empty()) {
            // 0286: pin as much of the busy experts as RAM allows, less the RAM kept free; GUPPI gives it back live
            env_set("LLAMA_EXPERT_WARM_MIB", std::to_string(b.exps_bytes >> 20));
            env_set("LLAMA_EXPERT_WARM_HEADROOM_MIB", std::to_string((int64_t) env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072)));
        }
    } else if (p.moe_cache_size > 0 && on_card) {
        notes.push_back(experts_home ? "no expert cache with -sm tensor" : "the whole brain fits the card: no expert cache");
        p.moe_cache_size = 0;
    }
    // Lamplight 0344: a whole prompt's word-table rows (qwen4exp, read lazily from the map) are read in the background
    // when the prompt arrives; nothing for other brains. Desktop 5070 Ti, Dec 19 (Qwen 4 35B GSQ-RCO IQ3_XXS + MTP, 64K
    // chat, 48K read, cold brain): Vulkan 718 -> 869 / 832 tok/s, CUDA 1195 -> 1402, the same words.
    // LLAMA_GUPPI_PROMPT_PREFETCH=0 turns it off.
    // Lamplight 0490: Hy4 flash's word table (64 rows a word, read lazily too) the same way, but only with
    // LLAMA_GUPPI_PROMPT_PREFETCH=1 until a card run shows the gain.
    const std::string pf_key = env_str("LLAMA_GUPPI_PROMPT_PREFETCH");
    if (((b.arch == "qwen4exp" && pf_key != "0") || (b.arch == "hy_v4_flash" && pf_key == "1")) && env_str("LLAMA_PROMPT_PREFETCH").empty()) {
        env_set("LLAMA_PROMPT_PREFETCH", "1");
        notes.push_back(std::string("a prompt's word-table rows are read ahead in the background (LLAMA_PROMPT_PREFETCH=1") +
                        (b.arch == "qwen4exp" ? ", card-tested" : "") + "; LLAMA_GUPPI_PROMPT_PREFETCH=0 off)");
    }
    // Lamplight 0416: small graphs of the last sizes stay ready. Card runs (16 GB card, Qwen 4 GSQ-RCO, MTP chain of 3, 4 runs
    // each way in a balanced order), write tok/s: CUDA one chat 153.2 -> 158.1 and four chats together 112 -> 130, Vulkan one
    // chat 100.3 -> 102.3, the same words. LLAMA_GUPPI_GRAPH_SLOTS=0 turns it off; a hand-set key wins.
    if (b.arch == "qwen4exp" && !split_tensor && env_str("LLAMA_GRAPH_SLOTS").empty() && env_str("LLAMA_GUPPI_GRAPH_SLOTS") != "0") {
        const char * n = p.n_parallel == 1 ? "8" : "16";
        env_set("LLAMA_GRAPH_SLOTS", n);
        notes.push_back(std::string("small compute graphs stay ready when round sizes change (LLAMA_GRAPH_SLOTS=") + n + ", card-tested; LLAMA_GUPPI_GRAPH_SLOTS=0 off)");
    }
    // Lamplight 0433: on Vulkan, an expert layer in two kernels for guess-ahead rounds of up to 4 tokens. Desktop 5070 Ti, Dec 23
    // (Qwen 4 35B GSQ-RCO IQ3_XXS, MTP n-max 3), 30 replies a run, 4 runs each way: 79-85 -> 85-95 tok/s together, a round 32.2 ->
    // 29.9 ms. The words change with it (another rounding order) and repeat. LLAMA_GUPPI_VK_MOE_FUSE=0 off; a hand-set key wins.
    if (b.arch == "qwen4exp" && on_card && on_vk && !split_tensor && env_str("LLAMA_GUPPI_VK_MOE_FUSE") != "0" && env_str("GGML_VK_MOE_FUSE").empty()) {
        bool mtp = false;
        if (guppi_has_guesser(p, &mtp) && (mtp || mtp_file_by_guppi) && p.speculative.draft.n_max <= 3) {
            env_set("GGML_VK_MOE_FUSE", "1");
            if (env_str("GGML_VK_MOE_GATE_UP_TOKENS").empty()) {
                env_set("GGML_VK_MOE_GATE_UP_TOKENS", "4");
            }
            notes.push_back("Vulkan: an expert layer runs in two kernels in guess-ahead rounds (GGML_VK_MOE_FUSE=1, GGML_VK_MOE_GATE_UP_TOKENS=4, "
                            "card-tested; LLAMA_GUPPI_VK_MOE_FUSE=0 off)");
        }
    }
    // Lamplight 0424: with several slots, qwen4exp's indexer scores each slot's tokens against its own pools (0420)
    // instead of every slot's. Desktop 5070 Ti, Dec 22 (Qwen 4 35B GSQ-RCO IQ3_XXS, 8 slots, ~6K-token reads each):
    // reads CUDA 2398 -> 2777, Vulkan 3574 -> 4163 tok/s; card op checks pass (TOP_K_MASK, LIGHTNING_INDEXER); the words
    // equal each prompt alone (test). One slot builds the old graph. LLAMA_GUPPI_IDX_SLOT_POOLS=0 turns it off.
    if (b.arch == "qwen4exp" && p.n_parallel != 1 && !split_tensor && env_str("LLAMA_IDX_SLOT_POOLS").empty() &&
        env_str("LLAMA_GUPPI_IDX_SLOT_POOLS") != "0") {
        env_set("LLAMA_IDX_SLOT_POOLS", "1");
        notes.push_back("several slots: each slot's tokens are scored against its own indexer pools (LLAMA_IDX_SLOT_POOLS=1, card-tested; LLAMA_GUPPI_IDX_SLOT_POOLS=0 off)");
    }
    if (on_card && env_str("LLAMA_LIVE_GUARD").empty()) {
        env_set("LLAMA_LIVE_GUARD", "1");
    }

    // Lamplight 0635 guppi-grow: the plan above is the best one for a short chat, but it stops the chat at its floor. With the
    // chat memory that grows (0634) the same plan gets the biggest chat the card can hold: it is loaded for the floor, and
    // what the chat takes as it grows comes out of the expert cache, which goes no lower than LLAMA_GUPPI_GROW_CACHE_MIB
    // (default an eighth of the card). This is what the shelf (0049, 0328) was for; it made the chat memory whole and lent it back,
    // which left the cache less room from the start.
    // Lamplight 0638: on by itself on CUDA. Desktop 5070 Ti 16 GB, Dec 29, Qwen 4 35B GSQ-RCO with its MTP head: a short chat
    // wrote 185-199 tok/s and read 3540-3590 as with the fixed 64K plan (186-200, the same), the same words; 64K -> 128K took
    // 0.65 s and nothing was read again. LLAMA_GUPPI_GROW=0 turns it off
    // Lamplight 0640: and on Vulkan. Same desktop and brain, Dec 30, with 0636-0639: a short chat wrote 150-151 tok/s and read
    // 2011-2037 (fixed 64K plan 149-150, 2017-2046), grown to 128K it read 92K at 1578-1584 (a plain 128K chat 1572), small again
    // it read 25K at 2170-2188 (2154), each the same words where the chats were the same. In 1 row of 4 the card's use rose
    // 1.5 GB outside our buffers and the live guard cut the step, as it would for a fixed plan
    int64_t n_grow = 0;
    if (grow_on && env_str("LLAMA_KV_GROW").empty() && expert_cache && !shelf && n < target) {
        const auto on = [](const char * key) { return env_num(key, 0) > 0; };
        const char * why = turbo && !turbo_home ? "Turbo plans the whole chat already" : !pick.rings.empty() ? "it can't be used with KV tiers" :
            avail.size() != 1 ? "it works with one card" : b.mla ? "this brain keeps another kind of chat memory" :
            p.n_parallel > 1 && !p.kv_unified ? "the slots need one shared chat memory" :
            on("LLAMA_MOE_CACHE_BORROW") ? "not together with borrowed reading" :
            !turbo_home && (on("LLAMA_MOE_DRIVE") || on("LLAMA_MOE_RAM_CACHE_MIB")) ? "the experts don't all sit in RAM" :
            on("LLAMA_MOE_CACHE_TAIL") || on("LLAMA_KV_SPLIT") || !env_str("LLAMA_KV_TIERS").empty() ? "a chat memory key set by hand" : nullptr;
        if (why == nullptr) {
            n_grow = grow_reach(pick, n, guesser_mib*1048576.0); // the line doesn't count the guesser; the check in there does, at its real size
            if (n_grow < n + 8192) {
                n_grow = 0;
                why = "the card has no room for a longer chat";
            }
        }
        if (n_grow > 0) {
            env_set("LLAMA_KV_GROW", "1");
            env_set("LLAMA_KV_GROW_FROM", std::to_string(n));
            // the plan is an estimate: the engine may go a little lower before it stops the chat
            env_set("LLAMA_KV_GROW_CACHE_MIN_MIB", std::to_string((int64_t) (grow_floor*0.75/1048576.0)));
            p.n_ctx              = (int32_t) n_grow;
            p.fit_params_min_ctx = (uint32_t) n_grow;
            notes.push_back("the chat starts with room for " + std::to_string(n) + " tokens and grows up to " + std::to_string(n_grow) +
                            " when it needs them; the expert cache gives the room, its least used experts first (LLAMA_KV_GROW=1; LLAMA_GUPPI_GROW=0 off)");
        } else if (why != nullptr) {
            notes.push_back(std::string("a chat memory that grows (LLAMA_GUPPI_GROW, 0635) not used: ") + why);
        }
    }

    double kv_mib = 0, card_free = 0;
    {
        const std::vector<double> need = predict(pick, n);
        const std::vector<double> base = predict(pick, 0);
        for (size_t i = 0; i < need.size(); ++i) {
            kv_mib += (need[i] - base[i]) / 1048576.0;
        }
        for (const int64_t a : avail) {
            card_free += a / 1048576.0;
        }
    }
    plan["brain"]          = b.arch;
    plan["native_ctx"]     = native;
    plan["n_ctx"]          = n_grow > 0 ? n_grow : n;
    plan["chat_start"]     = n; // 0635: the chat memory made at load, which grows up to n_ctx
    plan["yarn"]           = stretch;
    plan["chat_memory"]    = pick.name();
    plan["cache_type"]     = ggml_type_name(pick.main);
    plan["kv_tiers"]       = pick.tiers();
    plan["chat_mib"]       = (int64_t) kv_mib;
    plan["n_ubatch"]       = p.n_ubatch;
    plan["step_max"]       = ub_max;
    plan["step_start"]     = ub;
    plan["experts_in_ram"] = experts_home;
    plan["shelf"]          = shelf;
    plan["shelf_keep"]     = shelf ? (int64_t) env_num("LLAMA_MOE_CACHE_TAIL_KEEP", 0) : (int64_t) 0;
    plan["moe_cache_floor_mib"] = (int64_t) (cache_floor / 1048576.0);
    if (mtp_share >= 0) {
        plan["mtp_experts_on_card_share"] = mtp_share;
    }
    plan["moe_cache_fill"] = expert_cache;
    plan["split_tensor"]   = split_tensor;
    plan["card_room_mib"]  = (int64_t) card_free;
    plan["margin_mib"]     = (int64_t) (margin >> 20);
    plan["mmproj_mib"]     = mm_mib; // 0353
    plan["lora_mib"]       = lora_bytes >> 20; // 0596
    plan["mmproj_ram"]     = (!p.mmproj.path.empty() && !p.mmproj_use_gpu) || mm_moved; // 0361: the picture reader reads from RAM
    plan["turbo"]          = turbo;
    if (slot_unified) {
        notes.push_back("the " + std::to_string(p.n_parallel) + " chats share one chat memory of " + std::to_string(p.n_ctx) +
                        " tokens (-kvu): a chat grows into what the others don't use; the expert cache keeps the rest (0427; "
                        "LLAMA_GUPPI_SLOT_UNIFIED=0 gives each chat its own part)");
    }
    if (slot_floor && expert_cache) {
        notes.push_back("several slots share one chat floor of " + std::to_string(chat_floor) + " tokens (at least " +
                        std::to_string((int64_t) env_num("LLAMA_GUPPI_SLOT_CHAT_FLOOR", 8192)) +
                        " a slot), the expert cache keeps the rest (0427; LLAMA_GUPPI_SLOT_CHAT_FLOOR=0 gives each slot 65536)");
    }
    plan["chat_floor"]     = chat_floor;
    plan["kv_layers"]      = b.n_kv_layers;
    plan["guesser"]        = guppi_has_guesser(p);
    plan["guesser_mib"]    = guesser_mib;
    plan["mtp"]            = std::find(p.speculative.types.begin(), p.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
    plan["guess_max"]      = guppi_has_guesser(p) ? p.speculative.draft.n_max : 0; // 0632 finds the limit under it: live.guess
    plan["plan_need_mib"]  = plan_need_mib;
    plan["fill_spare_mib"] = expert_cache ? (int64_t) env_num("LLAMA_MOE_CACHE_FILL_SPARE_MIB", 0) : (int64_t) 0;
    plan["notes"]          = notes;
    plan["plan_ms"]        = (ggml_time_us() - t0) / 1000;
    g_plan = plan;

    GUP_INF("%s: chat %lld tokens (native %lld%s) at %s, about %.0f MiB; reading step %d; %s; %.0f MiB room %s; planned in %lld ms\n",
        b.arch.c_str(), (long long) n, (long long) native, stretch > 1.0 ? ", YaRN" : "", pick.name().c_str(), kv_mib, ub,
        experts_home && !expert_cache ? "experts in RAM on the processor" :
        expert_cache ? ("experts in RAM, the expert cache fills the rest of the card (at least " + std::to_string((int64_t) (cache_floor/1048576.0)) + " MiB)").c_str()
                     : (on_card ? "the whole brain on the card" : "no card"),
        card_free, on_card ? ("on the card(s) after a " + std::to_string(margin >> 20) + " MiB margin").c_str() : "in RAM (RAM_FREE kept free)",
        (long long) ((ggml_time_us() - t0)/1000));
    for (const auto & s : notes) {
        GUP_INF("  %s\n", s.c_str());
    }
}

// ---- Lamplight 0632: how many words to guess a round ----

void guppi_guess::init(int n_top) {
    *this = guppi_guess();
    top   = std::max(0, std::min(n_top, MOST));
    on    = top > 0;
    if (!on) {
        return;
    }
    size[0] = top;
    size[1] = top >= 7 ? 3 : 1;
    size[2] = 0;
    for (int n = 0; n <= top; ++n) {
        cost[n] = 1.0 + 0.25*n; // until it is timed: 0556's costs
    }
}

void guppi_guess::round_start(int64_t now_us, bool alone) {
    if (!on || settled) {
        return;
    }
    const double ms = (now_us - t_prev)/1000.0;
    if (alone && alone_prev && n_prev >= 0 && ms > 0 && ms < 2000 && n_prev == size[turn % 3]) {
        if (turn >= 3*WARM) {
            took[turn % 3].push_back(ms);
        }
        if (++turn >= 3*(WARM + ROUNDS)) {
            settle();
        }
    }
    if (alone && ++tried > 12*(WARM + ROUNDS)) {
        settled = true; // rounds of the asked sizes don't come: the given costs stay
    }
    t_prev     = now_us;
    alone_prev = alone;
    n_prev     = -1;
}

void guppi_guess::settle() {
    double mid[3];
    for (int i = 0; i < 3; ++i) {
        std::nth_element(took[i].begin(), took[i].begin() + took[i].size()/2, took[i].end());
        mid[i] = took[i][took[i].size()/2];
    }
    // in rounds of one word, to the nearest twentieth, so that two starts on one computer mostly agree
    auto round20 = [](double v) { return std::max(1.0, std::round(v*20)/20); };
    const double hi = round20(mid[0]/mid[2]), lo = std::min(hi, round20(mid[1]/mid[2]));
    const double slope = top > size[1] ? (hi - lo)/(top - size[1]) : hi - 1.0;
    cost[0] = 1.0;
    for (int n = 1; n <= top; ++n) {
        cost[n] = std::max(1.0, hi - slope*(top - n));
    }
    plain_ms = mid[2];
    settled  = true;
    timed    = true;
}

int guppi_guess::limit(seat & s, int chats) {
    if (!on) {
        return MOST;
    }
    if (!settled) {
        return alone_prev ? size[turn % 3] : std::min(3, top);
    }
    if (s.skip > 0) {
        s.skip--;
        if (s.skip == 0) {
            s.probe = 4;
            for (float & q : s.q) { q = std::max(q, 0.5f); }
        }
        return 0;
    }
    if (s.probe > 0) {
        return s.now = size[1];
    }
    // several chats writing together share a round's fixed part
    const double row    = std::min(0.9, top > 0 ? (cost[top] - cost[1 < top ? 1 : 0])/std::max(1, top - (1 < top ? 1 : 0)) : 0.0);
    const double shared = (1.0 - 1.0/std::max(1, chats))*(1.0 - row);
    double worth[MOST + 1], p = 1, e = 1;
    int best = 0;
    for (int n = 0; n <= top; ++n) {
        if (n > 0) {
            p *= s.q[n - 1];
            e += p;
        }
        worth[n] = e/std::max(0.05, cost[n] - shared);
        if (worth[n] > worth[best]) {
            best = n;
        }
    }
    if (s.now >= 0 && s.now <= top && worth[best] < 1.03*worth[s.now]) {
        best = s.now;
    }
    s.now = best;
    if (best == 0) {
        s.skip = s.back;
        s.back = std::min(256, s.back*2);
    }
    return best;
}

void guppi_guess::kept(seat & s, int n_drafted, int n_kept) {
    if (!on || n_drafted <= 0) {
        return;
    }
    n_drafted = std::min(n_drafted, MOST);
    for (int i = 0; i < n_drafted && i <= n_kept; ++i) {
        s.q[i] += 0.1f*((i < n_kept ? 1.0f : 0.0f) - s.q[i]);
    }
    for (int i = n_drafted; i < MOST; ++i) { // places not tried lately drift to the last one tried
        s.q[i] += 0.05f*(s.q[n_drafted - 1] - s.q[i]);
    }
    if (s.probe > 0 && --s.probe == 0) {
        s.now = -1;
    }
    if (s.now > 0 && s.probe == 0 && ++s.good >= 32) {
        s.good = 0;
        s.back = 16;
    }
}

common_json guppi_guess::to_json() const {
    common_json j = common_json::object();
    j["on"]       = on;
    j["most"]     = top;
    j["settled"]  = settled;
    j["timed"]    = timed;
    j["plain_ms"] = plain_ms;
    j["cost"]     = std::vector<double>(cost, cost + top + 1);
    return j;
}

// ---- live ----

void guppi_live::init_from_env() {
    ram           = env_on("LLAMA_GUPPI_RAM");
    game          = env_on("LLAMA_GUPPI_GAME");
    rc_live       = env_str("LLAMA_GUPPI_RAM_CACHE_LIVE") != "0" && env_num("LLAMA_MOE_RAM_CACHE_MIB", 0) > 0;
    rc_grow_gap_mib = env_num("LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB", 4096);
    trim_live     = env_str("LLAMA_GUPPI_RAM_TRIM") != "0";
    // Lamplight 0423: pinned tables in pieces, or (with the key) experts registered in RAM by 0109
    pin_live      = env_str("LLAMA_GUPPI_PIN_LIVE") == "1" || (env_str("LLAMA_PINNED_PIECES") == "1" && env_str("LLAMA_GUPPI_PIN_LIVE") != "0");
    trim_live_ms  = (int64_t) env_num("LLAMA_GUPPI_RAM_TRIM_EVERY_MS", 10000);
    rc_hold_ms    = (int64_t) env_num("LLAMA_GUPPI_RAM_CACHE_HOLD_MS", 60000);
    rc_step_mib   = (int64_t) env_num("LLAMA_GUPPI_RAM_CACHE_STEP_MIB", 1024);
    ram_free_mib  = env_num("LLAMA_GUPPI_RAM_FREE_MIB", 3072);
    game_mib      = (int64_t) env_num("LLAMA_GUPPI_GAME_MIB", 1024);
    game_clear_ms = (int64_t) env_num("LLAMA_GUPPI_GAME_CLEAR_MS", 30000);
    trim_every_ms = (int64_t) env_num("LLAMA_GUPPI_TRIM_EVERY_MS", 60000);
    heat          = env_str("LLAMA_GUPPI_HEAT") != "0";
    heat_hot_c    = env_num("LLAMA_GUPPI_HEAT_C", 88);
    heat_stop_c   = env_num("LLAMA_GUPPI_HEAT_STOP_C", 94);
    heat_slow     = env_num("LLAMA_GUPPI_HEAT_SLOW", 0.6);
    heat_slow_c   = env_num("LLAMA_GUPPI_HEAT_SLOW_C", heat_hot_c - 15);
    heat_cool_ms  = (int64_t) env_num("LLAMA_GUPPI_HEAT_COOL_MS", 60000);
}

// ---- heat readings ----

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <pdh.h>
#  include <pdhmsg.h>
#else
#  include <dirent.h>
#  include <dlfcn.h>
#endif

// NVIDIA's own library (it comes with the driver), loaded only if there: the hottest card
static double guppi_heat_nvml() {
    typedef int (*init_t)();
    typedef int (*count_t)(unsigned int *);
    typedef int (*handle_t)(unsigned int, void **);
    typedef int (*temp_t)(void *, int, unsigned int *);
    static bool tried = false;
    static init_t init = nullptr; static count_t count = nullptr; static handle_t handle = nullptr; static temp_t temp = nullptr;
    if (!tried) {
        tried = true;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvml.dll");
        if (!h) { h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"); }
        auto sym = [&](const char * n) { return h ? (void *) GetProcAddress(h, n) : nullptr; };
#else
        void * h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        auto sym = [&](const char * n) { return h ? dlsym(h, n) : nullptr; };
#endif
        init   = (init_t)   sym("nvmlInit_v2");
        count  = (count_t)  sym("nvmlDeviceGetCount_v2");
        handle = (handle_t) sym("nvmlDeviceGetHandleByIndex_v2");
        temp   = (temp_t)   sym("nvmlDeviceGetTemperature");
        if (!init || !count || !handle || !temp || init() != 0) {
            init = nullptr;
        }
    }
    if (!init) {
        return -1;
    }
    unsigned int n = 0;
    double hot = -1;
    if (count(&n) == 0) {
        for (unsigned int i = 0; i < n; ++i) {
            void * d = nullptr; unsigned int t = 0;
            if (handle(i, &d) == 0 && temp(d, 0 /* NVML_TEMPERATURE_GPU */, &t) == 0) {
                hot = std::max(hot, (double) t);
            }
        }
    }
    return hot;
}

// Windows: the thermal zones' performance counters (no admin needed; the AMD bench thread read the Legion Go this way,
// Dec 7): "\Thermal Zone Information(*)\Temperature" in Kelvin, and "% Passive Limit" under 100 when the firmware is
// already slowing the chip down. pdh.dll is loaded only when asked for, so nothing new is linked.
static double guppi_heat_pdh(bool * passive) {
    *passive = false;
#if defined(_WIN32)
    typedef PDH_STATUS (WINAPI *open_t)(LPCSTR, DWORD_PTR, PDH_HQUERY *);
    typedef PDH_STATUS (WINAPI *add_t)(PDH_HQUERY, LPCSTR, DWORD_PTR, PDH_HCOUNTER *);
    typedef PDH_STATUS (WINAPI *collect_t)(PDH_HQUERY);
    typedef PDH_STATUS (WINAPI *array_t)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_A);
    static bool tried = false, ok = false;
    static collect_t collect = nullptr; static array_t arr = nullptr;
    static PDH_HQUERY q = nullptr; static PDH_HCOUNTER c_temp = nullptr, c_pass = nullptr;
    if (!tried) {
        tried = true;
        HMODULE h = LoadLibraryA("pdh.dll");
        if (h) {
            auto open = (open_t) GetProcAddress(h, "PdhOpenQueryA");
            auto add  = (add_t)  GetProcAddress(h, "PdhAddEnglishCounterA");
            collect   = (collect_t) GetProcAddress(h, "PdhCollectQueryData");
            arr       = (array_t)   GetProcAddress(h, "PdhGetFormattedCounterArrayA");
            if (open && add && collect && arr && open(nullptr, 0, &q) == ERROR_SUCCESS &&
                add(q, "\\Thermal Zone Information(*)\\Temperature", 0, &c_temp) == ERROR_SUCCESS) {
                add(q, "\\Thermal Zone Information(*)\\% Passive Limit", 0, &c_pass);
                ok = collect(q) == ERROR_SUCCESS;
            }
        }
    }
    if (!ok || collect(q) != ERROR_SUCCESS) {
        return -1;
    }
    auto read = [&](PDH_HCOUNTER c, bool want_max) -> double {
        if (!c) { return -1; }
        DWORD size = 0, n = 0;
        if (arr(c, PDH_FMT_DOUBLE, &size, &n, nullptr) != (PDH_STATUS) PDH_MORE_DATA || size == 0) { return -1; }
        std::vector<char> buf(size);
        auto * items = (PPDH_FMT_COUNTERVALUE_ITEM_A) buf.data();
        if (arr(c, PDH_FMT_DOUBLE, &size, &n, items) != ERROR_SUCCESS) { return -1; }
        double v = want_max ? -1 : 1e9;
        for (DWORD i = 0; i < n; ++i) {
            if (items[i].FmtValue.CStatus == ERROR_SUCCESS) {
                v = want_max ? std::max(v, items[i].FmtValue.doubleValue) : std::min(v, items[i].FmtValue.doubleValue);
            }
        }
        return v >= 1e9 ? -1 : v;
    };
    const double k = read(c_temp, true);
    const double p = read(c_pass, false);
    *passive = p >= 0 && p < 100;
    return k > 200 ? k - 273.15 : -1;
#else
    return -1;
#endif
}

// Linux: the kernel's sensors for the card (amdgpu, nouveau) and the processor (k10temp, zenpower, coretemp)
static double guppi_heat_hwmon() {
#if defined(_WIN32)
    return -1;
#else
    double hot = -1;
    DIR * dir = opendir("/sys/class/hwmon");
    if (!dir) {
        return -1;
    }
    while (dirent * e = readdir(dir)) {
        if (e->d_name[0] == '.') {
            continue;
        }
        const std::string base = std::string("/sys/class/hwmon/") + e->d_name + "/";
        std::string name;
        if (FILE * f = fopen((base + "name").c_str(), "r")) {
            char buf[64] = {};
            if (fgets(buf, sizeof(buf), f)) { name = buf; }
            fclose(f);
        }
        while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) { name.pop_back(); }
        if (name != "amdgpu" && name != "nouveau" && name != "k10temp" && name != "zenpower" && name != "coretemp") {
            continue;
        }
        for (int i = 1; i <= 16; ++i) {
            if (FILE * f = fopen((base + "temp" + std::to_string(i) + "_input").c_str(), "r")) {
                long v = 0;
                if (fscanf(f, "%ld", &v) == 1 && v > 0 && v < 150000) {
                    hot = std::max(hot, v / 1000.0);
                }
                fclose(f);
            }
        }
    }
    closedir(dir);
    return hot;
#endif
}

double guppi_heat_c() {
    double hot = -1;
    // a file kept up to date by anything that can read the sensors (Windows on AMD has no sensor here); tests use it
    for (const char * k : { "LLAMA_GUPPI_TEST_TEMP", "LLAMA_GUPPI_HEAT_FILE" }) {
        const std::string path = env_str(k);
        if (!path.empty()) {
            if (FILE * f = fopen(path.c_str(), "r")) {
                double v = -1;
                if (fscanf(f, "%lf", &v) == 1) { hot = std::max(hot, v); }
                fclose(f);
            }
            if (std::string(k) == "LLAMA_GUPPI_TEST_TEMP") {
                return hot;
            }
        }
    }
    hot = std::max(hot, guppi_heat_nvml());
    hot = std::max(hot, guppi_heat_hwmon());
    bool passive = false;
    hot = std::max(hot, guppi_heat_pdh(&passive));
    if (passive) {
        // the firmware is already holding the chip back: as hot as the guard's first line, at least
        hot = std::max(hot, env_num("LLAMA_GUPPI_HEAT_C", 88));
    }
    return hot;
}

guppi_live_out guppi_live::tick(const guppi_live_in & in) {
    guppi_live_out out;

    // RAM: keep ram_free_mib free. Give back the coldest pinned experts first; with nothing pinned, drop the brain's
    // mapped pages while no job runs (they come back from the file). Pin more when there is plenty free again.
    // Lamplight 0386: the RAM cache gives RAM back first (another program needs it: a game, a browser), and takes it
    // again once there has been room for a while. Nothing else is touched while it acts.
    bool rc_acted = false;
    // Lamplight 0393: a cut the engine made by itself mid-step counts as a cut: the hold before taking RAM again starts
    if (rc_live && rc_seen_mib >= 0 && in.rc_now_mib < rc_seen_mib) {
        rc_cut_at = in.now_ms;
        rc_room_since = -1;
    }
    rc_seen_mib = in.rc_now_mib;
    if (rc_live && in.rc_max_mib > 0 && in.ram_avail_mib >= 0) {
        if (in.ram_avail_mib < ram_free_mib - 256 && in.rc_now_mib > 0) {
            out.rc_mib = -std::min<int64_t>(in.rc_now_mib, (int64_t) (ram_free_mib - in.ram_avail_mib) + 512);
            out.why = "RAM under the free line: the RAM cache gives RAM back";
            rc_cut_at = in.now_ms;
            rc_room_since = -1;
            rc_acted = true;
        } else if (in.ram_avail_mib > ram_free_mib + rc_grow_gap_mib && in.rc_now_mib < in.rc_max_mib) {
            if (rc_room_since < 0) {
                rc_room_since = in.now_ms;
            }
            if (in.now_ms - rc_room_since >= rc_hold_ms && (rc_cut_at < 0 || in.now_ms - rc_cut_at >= rc_hold_ms)) {
                out.rc_mib = std::min<int64_t>({ rc_step_mib, in.rc_max_mib - in.rc_now_mib,
                                                 (int64_t) (in.ram_avail_mib - ram_free_mib - rc_grow_gap_mib) + rc_step_mib });
                out.why = "RAM to spare for a while: the RAM cache takes RAM again";
                rc_acted = out.rc_mib > 0;
            }
        } else {
            rc_room_since = -1;
        }
    }
    // Lamplight 0423: pinned expert tables move onto the file's map under the free line (their own RAM goes back at
    // once), and come home one a tick after rc_hold_ms with rc_grow_gap_mib more than the line free. Same bytes: the
    // same words
    if (pin_live && !rc_acted && in.pin_home_mib >= 0 && in.ram_avail_mib >= 0) {
        if (in.ram_avail_mib < ram_free_mib - 256 && in.pin_home_mib > 0) {
            out.pin_live_mib = -std::min<int64_t>(in.pin_home_mib, (int64_t) (ram_free_mib - in.ram_avail_mib) + 512);
            out.why = "RAM under the free line: pinned expert tables move onto the file's map";
            pin_cut_at = in.now_ms;
            pin_room_since = -1;
            rc_acted = true;
        } else if (in.pin_ready) {
            // Lamplight 0501: the read-back's buffers already hold their RAM, so the room rule below no longer sees the
            // room it saw (pin3c on npc: 4202 MiB read back in 2.6 s, then never put in place); putting them in place
            // costs nothing more and lets the map's pages go
            out.pin_live_mib = 1;
            out.why = "expert tables read back: they go in place";
            rc_acted = true;
        } else if (in.pin_mapped_mib > 0 && in.ram_avail_mib > ram_free_mib + rc_grow_gap_mib) {
            if (pin_room_since < 0) {
                pin_room_since = in.now_ms;
            }
            if (in.now_ms - pin_room_since >= rc_hold_ms && (pin_cut_at < 0 || in.now_ms - pin_cut_at >= rc_hold_ms)) {
                out.pin_live_mib = (int64_t) (in.ram_avail_mib - ram_free_mib - rc_grow_gap_mib) + 1;
                out.why = "RAM to spare for a while: expert tables come home to their own RAM";
                rc_acted = true;
            }
        } else {
            pin_room_since = -1;
        }
    }
    // Lamplight 0387: the brain's mapped expert pages go back to the system under the free line, mid-reply too
    if (trim_live && !ram && !rc_acted && in.ram_avail_mib >= 0 && in.ram_avail_mib < ram_free_mib - 256 &&
        (trim_at < 0 || in.now_ms - trim_at >= trim_live_ms)) {
        out.trim = true;
        trim_at  = in.now_ms;
        out.why  = "RAM under the free line: the brain's mapped pages go back to the system";
    }
    if (ram && !rc_acted && in.ram_avail_mib >= 0) {
        if (in.ram_avail_mib < ram_free_mib - 256) {
            const double short_by = ram_free_mib - in.ram_avail_mib;
            if (in.warm_pinned_mib > 0) {
                out.unpin_mib = std::min<int64_t>(in.warm_pinned_mib, (int64_t) short_by + 256);
                out.why = "RAM under the free line: unpin";
            } else if (!in.busy && (trim_at < 0 || in.now_ms - trim_at >= trim_every_ms)) {
                out.trim = true;
                trim_at  = in.now_ms;
                out.why  = "RAM under the free line: trim";
            }
        } else if (in.ram_avail_mib > ram_free_mib + 2048 && in.warm_more) {
            out.pin_mib = std::min<int64_t>(1024, (int64_t) (in.ram_avail_mib - ram_free_mib - 1024));
            out.why = "RAM to spare: pin more";
        }
    }

    // a game: someone else took game_mib of the card since our own memory was in place
    if (game && in.manual_game == 1 && !in_game) {
        out.game_start = true;
        out.why = "asked: game";
    } else if (game && in.manual_game == 0 && in_game) {
        out.game_end = true;
        out.why = "asked: game over";
    } else if (game && in.manual_game < 0 && in.card_free_mib >= 0) {
        if (!in_game) {
            if (base_free < 0) {
                base_free = in.card_free_mib;
            } else if (in.card_free_mib < base_free - game_mib) {
                if (++n_low >= 2) {
                    out.game_start = true;
                    out.why = "the card's free memory fell by " + std::to_string(base_free - in.card_free_mib) + " MiB";
                }
            } else {
                n_low = 0;
                base_free = std::max(base_free, in.card_free_mib);
            }
        } else {
            if (in.card_free_mib >= released_mib + game_mib/2) {
                if (room_since < 0) {
                    room_since = in.now_ms;
                } else if (in.now_ms - room_since >= game_clear_ms) {
                    out.game_end = true;
                    out.why = "the card has room again";
                }
            } else {
                room_since = -1;
            }
        }
    }

    // in a game, nothing running: give the RAM back too
    if (in_game && !in.busy && !trimmed && !out.game_end) {
        out.trim = true;
        trimmed  = true;
        if (out.why.empty()) {
            out.why = "game, idle: trim";
        }
    }
    if (in.busy) {
        trimmed = false;
    }

    // heat: a hot reading, or writing that got much slower than its best (the Legion Go, Dec 7: 13 -> 4 tok/s, then a
    // hardware memory error and a reset; with full fans 19.5 tok/s at 74 C, 13.4 at 96 C). Rest between steps first,
    // more if it stays hot; step down one level after heat_cool_ms once it is cool again. Waits only: same words.
    if (heat) {
        if (in.write_steps >= 4) {
            last_step_ms = in.write_ms / in.write_steps;
            if (best_step_ms < 0 || last_step_ms < best_step_ms) {
                best_step_ms = last_step_ms;
            } else {
                best_step_ms *= 1.0005; // a longer chat is a little slower; the best ages slowly with it
            }
            n_slow = last_step_ms * heat_slow > best_step_ms ? n_slow + 1 : 0;
        } else {
            n_slow = 0; // idle: nothing to judge (a cool-down while idle is judged by the temperature alone)
        }
        const bool hot  = in.heat_c >= heat_hot_c;
        const bool burn = in.heat_c >= heat_stop_c;
        // Lamplight 0335: slow writing is heat only when the chip is warm or can't be read. On the desktop (Dec 15,
        // Vulkan, 43 C) writing slowed after a 48K read for a memory reason, and the guard added rests on top of it.
        const bool slow = n_slow >= 3 && (in.heat_c < 0 || in.heat_c >= heat_slow_c);
        int want = heat_level;
        std::string why;
        if (burn) {
            want = 2; why = "hot: " + std::to_string((int) in.heat_c) + " C";
        } else if (hot || slow) {
            // at level 1 the step's own time is measured without the waits, so still slow there means throttling
            want = std::max(heat_level, heat_level >= 1 && slow && in.now_ms - heat_since >= heat_cool_ms/2 ? 2 : 1);
            why = hot ? "warm: " + std::to_string((int) in.heat_c) + " C"
                      : "writing at " + std::to_string((int) (100*best_step_ms/std::max(1e-9, last_step_ms))) + "% of its best speed";
        } else if (heat_level > 0 && in.now_ms - heat_since >= heat_cool_ms &&
                   (in.heat_c < 0 || in.heat_c < heat_hot_c - 5)) {
            want = heat_level - 1; why = "cool again";
            n_slow = 0;
        }
        if (want != heat_level) {
            heat_level = want;
            heat_since = in.now_ms;
            heat_why   = why;
            if (out.why.empty()) {
                out.why = "heat level " + std::to_string(want) + ": " + why;
            }
        }
        out.heat_level = heat_level;
    }
    return out;
}

common_json guppi_live::to_json() const {
    return common_json {
        {"ram",          ram},
        {"game",         game},
        {"ram_cache_live", rc_live},
        {"ram_trim_live", trim_live},
        {"pin_live", pin_live},
        {"ram_free_mib", ram_free_mib},
        {"in_game",      in_game},
        {"base_free_mib", base_free},
        {"released_mib", released_mib},
        {"heat",         heat},
        {"heat_level",   heat_level},
        {"heat_why",     heat_why},
        {"step_ms",      last_step_ms},
        {"best_step_ms", best_step_ms},
    };
}

// ---- the over-the-card check (every load) ----

bool guppi_card_check(const llama_context * ctx_tgt, const llama_context * ctx_dft, bool guesser_shares_model) {
    if (ctx_tgt == nullptr) {
        return true;
    }
    struct card { int64_t need = 0, total = 0; };
    std::map<std::string, card> cards;
    auto add = [&](const llama_context * c, bool skip_model) {
        for (const auto & r : common_memory_breakdown_rows(c)) {
            if (r.kind != common_memory_breakdown_row::DEVICE) {
                continue;
            }
            if (env_str("LLAMA_GUPPI_DEBUG") == "1") {
                GUP_INF("loaded %s %s: model %lld, ctx %lld, cmp %lld MiB\n", c == ctx_tgt ? "brain" : "guesser", r.name.c_str(),
                        (long long) (r.model >> 20), (long long) (r.context >> 20), (long long) (r.compute >> 20));
            }
            auto & k = cards[r.name];
            k.need  += (skip_model ? 0 : (int64_t) r.model) + (int64_t) (r.context + r.compute);
            k.total  = r.total;
        }
    };
    add(ctx_tgt, false);
    if (ctx_dft != nullptr) {
        add(ctx_dft, guesser_shares_model);
    }
    // the plan's measure against the real buffers: a gap here is chat GUPPI left on the table (or a spill it missed)
    if (g_plan.is_object() && g_plan.value("plan_need_mib", (int64_t) -1) >= 0) {
        int64_t held = 0;
        for (const auto & [name, k] : cards) { held += k.need; }
        held >>= 20;
        const int64_t planned = g_plan["plan_need_mib"].get<int64_t>();
        g_plan["load_need_mib"] = held;
        GUP_INF("the plan measured %lld MiB for the card(s); the load holds %lld MiB (%+lld)\n",
                (long long) planned, (long long) held, (long long) (held - planned));
    }
    const double test_kib = env_num("LLAMA_GUPPI_TEST_CARD_KIB", -1);
    // a little over is the spill watch's to fix live (LLAMA_GUPPI_SPILL_MIB); more is refused
    const int64_t tol = (int64_t) (env_num("LLAMA_GUPPI_SPILL_MIB", 256) * 1048576.0);
    bool over = false;
    g_card_over_mib = 0;
    for (auto & [name, k] : cards) {
        const int64_t total = test_kib >= 0 ? (int64_t) (test_kib*1024) : k.total;
        if (total <= 0) {
            continue;
        }
        if (k.need > total + (32ll << 20)) { // rounding of the buffers' sizes aside
            over = over || k.need > total + tol;
            g_card_over_mib = std::max<int64_t>(g_card_over_mib, (k.need - total) >> 20);
            LOG_WRN("!!! %s holds %lld MiB of buffers but has only %lld MiB: the rest spills into shared RAM (very slow) "
                    "or fails later. Turn the fit on (--fit on, the default), use fewer layers (-ngl), a smaller chat (-c), "
                    "or LLAMA_GUPPI=1\n", name.c_str(), (long long) (k.need >> 20), (long long) (total >> 20));
        } else if (k.need > total - (512ll << 20)) {
            LOG_WRN("! %s holds %lld MiB of buffers of %lld MiB: less than 512 MiB left for the display and other "
                    "programs, so it may spill\n", name.c_str(), (long long) (k.need >> 20), (long long) (total >> 20));
        }
    }
    if (const double t = env_num("LLAMA_GUPPI_TEST_OVER_MIB", 0); t > 0 && guppi_enabled()) {
        over = true; // tests only: the first load pretends to be this far over the card, once
        g_card_over_mib = (int64_t) t;
        env_unset("LLAMA_GUPPI_TEST_OVER_MIB");
        g_env_orig.erase("LLAMA_GUPPI_TEST_OVER_MIB"); // stays gone after the second plan
    }
    if (over && (guppi_enabled() || env_str("LLAMA_CARD_OVER") == "refuse")) {
        LOG_ERR("%s", "!!! load refused: the buffers are bigger than the card (LLAMA_GUPPI or LLAMA_CARD_OVER=refuse)\n");
        return false;
    }
    return true;
}

// ---- the step tuner ----

void guppi_steps::init(uint32_t max_step, uint32_t start_step) {
    lo     = (uint32_t) std::max(32.0, env_num("LLAMA_GUPPI_STEP_MIN", 256));
    max    = std::max(lo, max_step);
    // the plan's step first, so the first long prompt reads at full speed (5090, Dec 8: starting at 256 read a fresh
    // server's first 32K prompt at 299 tok/s against 1,637 at the plan's 2048); the tuner climbs from there, and only
    // strain takes it down to the small failsafe step
    start  = std::min(max, std::max(lo, start_step));
    on     = env_str("LLAMA_GUPPI_STEP_TUNE") != "0" && max > start;
    cur    = start;
    prev   = -1;
    settled = false;
    rate.clear();
    seen.clear();
}

uint32_t guppi_steps::step(int64_t now_ms) const {
    if (!on) {
        return 0;
    }
    return now_ms < strain_until ? lo : cur;
}

bool guppi_steps::feed(uint32_t s, int32_t n_tokens, double ms) {
    if (!on || settled || s != cur || ms <= 0 || n_tokens < (int32_t) s) {
        return false;
    }
    // the best of LLAMA_GUPPI_STEP_READS (3) reads at each step: a read is only ever slowed (other work, a first
    // read warming up), never sped up, so the best is the step's own speed (5090, Dec 7: two averaged reads with an
    // MTP guesser put step 512 under 256 and settled at 256, reading 687 tok/s where hand-set flags read 915)
    const double r = n_tokens / ms;
    rate[s] = seen[s] == 0 ? r : std::max(rate[s], r);
    if (++seen[s] < (int) std::max(1.0, env_num("LLAMA_GUPPI_STEP_READS", 3))) {
        return false;
    }
    // up while a step isn't clearly slower (3%) than the one before: a level step goes on, since noise alone stopped
    // the ramp early (5090, Dec 7: with the experts in RAM the tuner read 744 tok/s where step 2048 read 1,190)
    if (cur*2 <= max && (prev < 0 || rate[cur] >= prev*0.97)) {
        prev = rate[cur];
        cur *= 2;
        return true;
    }
    uint32_t best = cur;
    for (const auto & [k, v] : rate) {
        if (v > rate[best]) { best = k; }
    }
    cur = best;
    settled = true;
    return true;
}

void guppi_steps::strain(int64_t now_ms, int64_t hold_ms) {
    if (!on) {
        return;
    }
    strain_until = now_ms + hold_ms;
    cur = start; // held at lo until strain_until, then from the plan's step again
    prev = -1;
    settled = false;
    rate.clear();
    seen.clear();
}

common_json guppi_steps::to_json(int64_t now_ms) const {
    common_json r = common_json::object();
    for (const auto & [k, v] : rate) {
        r[std::to_string(k)] = v * 1000.0; // tokens per second
    }
    return common_json { {"on", on}, {"step", step(now_ms)}, {"min", lo}, {"start", start}, {"max", max}, {"settled", settled}, {"read_tok_s", r} };
}
