#include "llama-one-copy.h"

#include "llama-ext.h"
#include "llama-grow.h"
#include "llama-impl.h"
#include "llama-mmap.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>

bool llama_one_copy_on() {
    const char * e = getenv("LLAMA_ONE_COPY");
    return e != nullptr && atoi(e) > 0;
}

namespace {

struct oc_tensor {
    size_t    file = 0;
    size_t    offs = 0;
    size_t    size = 0;
    ggml_type type = GGML_TYPE_COUNT;
    int64_t   ne[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
};

using oc_layer = std::map<std::string, oc_tensor>; // by the name after "blk.N."

struct oc_reader {
    std::vector<std::unique_ptr<llama_file>> files;
    std::vector<uint8_t> a, b;
    size_t n_read = 0;

    void read(const oc_tensor & t, size_t offs, size_t n, std::vector<uint8_t> & buf) {
        if (buf.size() < n) {
            buf.resize(n);
        }
        files[t.file]->seek(t.offs + offs, SEEK_SET);
        files[t.file]->read_raw(buf.data(), n);
        n_read += n;
    }

    bool same(const oc_tensor & x, const oc_tensor & y) {
        if (x.type != y.type || x.size != y.size || memcmp(x.ne, y.ne, sizeof(x.ne)) != 0) {
            return false;
        }
        // the first step is small: layers that aren't copies differ in their first bytes
        size_t step = 4096;
        for (size_t offs = 0; offs < x.size; ) {
            const size_t n = std::min(step, x.size - offs);
            read(x, offs, n, a);
            read(y, offs, n, b);
            if (memcmp(a.data(), b.data(), n) != 0) {
                return false;
            }
            offs += n;
            step = 4u << 20;
        }
        return true;
    }
};

bool is_experts(const std::string & rest) {
    return rest.find("_exps") != std::string::npos;
}

std::map<std::string, std::string> oc_compare(const std::vector<std::string> & paths, std::string & said) {
    std::map<std::string, std::string> res;
    std::map<int, oc_layer> layers;
    oc_reader rd;

    for (size_t f = 0; f < paths.size(); ++f) {
        ggml_context * ctx = nullptr;
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx };
        gguf_context_ptr g { gguf_init_from_file(paths[f].c_str(), ip) };
        ggml_context_ptr ctx_ptr { ctx };
        if (!g) {
            return res; // the loader says what is wrong with it
        }
        if (f == 0) {
            // other kinds of brain aren't checked: some look their weights up by name or run loops of their own
            const int64_t id = gguf_find_key(g.get(), "general.architecture");
            if (id < 0 || gguf_get_kv_type(g.get(), id) != GGUF_TYPE_STRING || strcmp(gguf_get_val_str(g.get(), id), "qwen4exp") != 0) {
                return res;
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            int il = -1, n = 0;
            if (sscanf(t->name, "blk.%d.%n", &il, &n) != 1 || n == 0 || il < 0) {
                continue;
            }
            oc_tensor x;
            x.file = f;
            x.offs = gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), gguf_find_tensor(g.get(), t->name));
            x.size = ggml_nbytes(t);
            x.type = t->type;
            std::copy(t->ne, t->ne + GGML_MAX_DIMS, x.ne);
            layers[il][t->name + n] = x;
        }
        rd.files.push_back(std::make_unique<llama_file>(paths[f].c_str(), "rb"));
    }

    const int64_t t0 = ggml_time_us();
    std::map<int, int> first_of;
    size_t n_shared = 0, n_apart = 0;
    std::string list;
    for (const auto & [il, l] : layers) {
        // the router tells the layer: what else the layer holds may have been rounded on its own in each copy
        const auto router = l.find("ffn_gate_inp.weight");
        if (router == l.end()) {
            continue;
        }
        int src = -1;
        for (const auto & [ip, p] : layers) {
            if (ip >= il) {
                break;
            }
            if (first_of.count(ip)) {
                continue;
            }
            const auto r = p.find("ffn_gate_inp.weight");
            if (r != p.end() && rd.same(r->second, router->second)) {
                src = ip;
                break;
            }
        }
        if (src < 0) {
            continue;
        }
        first_of[il] = src;
        const oc_layer & p = layers[src];
        const auto repeats = [&](const std::string & rest, const oc_tensor & t) {
            const auto it = p.find(rest);
            return it != p.end() && rd.same(it->second, t);
        };
        size_t shared = 0, apart = 0;
        bool   experts = true;
        for (const auto & [rest, t] : l) {
            experts = experts && (!is_experts(rest) || repeats(rest, t));
        }
        for (const auto & [rest, t] : l) {
            if (is_experts(rest) ? experts : repeats(rest, t)) {
                res["blk." + std::to_string(il) + "." + rest] = "blk." + std::to_string(src) + "." + rest;
                shared += t.size;
            } else {
                apart += t.size;
            }
        }
        list += (list.empty() ? "" : ", ") + std::to_string(il) + " is " + std::to_string(src) + (experts ? "" : " but for its experts");
        n_shared += shared;
        n_apart  += apart;
    }
    said = first_of.empty() ? "no layer of this brain repeats an earlier one (LLAMA_ONE_COPY=1)" :
        format("layers that repeat an earlier one: %s. %.1f MiB are the same bytes again, %.1f MiB differ and stay apart (%.1f MiB compared in %.1f s)",
                list.c_str(), n_shared/1048576.0, n_apart/1048576.0, rd.n_read/1048576.0, (ggml_time_us() - t0)/1e6);
    return res;
}

} // namespace

std::map<std::string, std::string> llama_one_copy_find(const std::vector<std::string> & paths) {
    if (!llama_one_copy_on() || paths.empty()) {
        return {};
    }
    std::string key;
    for (const auto & path : paths) {
        if (path.empty() || llama_grow_is(path)) { // opened without a name, or still downloading: its bytes can't be compared yet
            return {};
        }
        std::error_code ec;
        const auto fp   = std::filesystem::u8path(path);
        const auto size = std::filesystem::file_size(fp, ec);
        const auto time = std::filesystem::last_write_time(fp, ec);
        if (ec) {
            return {};
        }
        key += path + "\n" + std::to_string(size) + "\n" + std::to_string(time.time_since_epoch().count()) + "\n";
    }
    static std::mutex mutex;
    struct found {
        std::map<std::string, std::string> repeats;
        std::string said;
    };
    static std::map<std::string, found> known;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = known.find(key);
    if (it == known.end()) {
        found res;
        try {
            res.repeats = oc_compare(paths, res.said);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_ONE_COPY NOT USED: %s\n", __func__, e.what());
            res = {};
        }
        it = known.emplace(key, std::move(res)).first;
    }
    if (!it->second.said.empty()) { // each time: the first load may be a measuring pass with the log off
        LLAMA_LOG_INFO("%s: %s\n", __func__, it->second.said.c_str());
    }
    return it->second.repeats;
}

std::map<std::string, std::string> llama_model_file_repeats(const std::vector<std::string> & paths) {
    return llama_one_copy_find(paths);
}
