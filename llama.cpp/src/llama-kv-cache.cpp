#include "llama-kv-cache.h"

#include "sj_kvarn.h" // Lamplight 0123

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

// Lamplight 0122: LLAMA_ATTN_ROT_K_NROT / LLAMA_ATTN_ROT_V_NROT pick the rotation's block size for the drift runs
// (a power of 2 from 64 that divides the head; 0 = the whole head's largest). Unset keeps upstream's choice.
static uint32_t rot_size_env(const char * key, uint32_t dflt, int64_t head) {
    const char * e = getenv(key);
    if (e == nullptr || *e == '\0' || head <= 0) {
        return dflt;
    }
    long long want = atoll(e);
    if (want == 0) {
        want = 64;
        while (head % (2*want) == 0) {
            want *= 2;
        }
    }
    if (want < 64 || (want & (want - 1)) != 0 || head % want != 0) {
        LLAMA_LOG_WARN("%s: !!! %s=%s NOT USED: a power of 2 from 64 that divides the head (%lld), or 0; keeping %u\n", __func__, key, e, (long long) head, dflt);
        return dflt;
    }
    if ((uint32_t) want != dflt) {
        LLAMA_LOG_INFO("%s: %s=%lld: rotation in blocks of %lld (upstream picks %u)\n", __func__, key, want, want, dflt);
    }
    return (uint32_t) want;
}

// Lamplight 0524: whether the device behind buft can write rows into t, as cpy_k and cpy_v do. Host memory always can
// (the processor writes it)
static bool kv_can_store(const ggml_tensor * t, ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_buft_is_host(buft)) {
        return true;
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for the kv cache probe");
    }
    ggml_tensor * dst  = ggml_new_tensor_2d(ctx.get(), t->type, t->ne[0], t->ne[1]*t->ne[2]);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, t->ne[0], 1);
    ggml_tensor * idxs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
    return ggml_backend_dev_supports_op(dev, ggml_set_rows(ctx.get(), dst, rows, idxs));
}

llama_kv_cache::llama_kv_cache(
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
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    tail_share = other != nullptr || (bool) reuse || (bool) share; // Lamplight 0049

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream + 5)*n_layer*ggml_tensor_overhead()), // Lamplight 0036, 0039, 0123: room for the card copy, up to 4 tier rings and the sealed records
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // Lamplight 0036: LLAMA_KV_SPLIT=N keeps the first N cells of each card layer's K and V on the card and the
    // whole of them in RAM; the graph reads the card's copy while the chat fits in it, and past it reads the rest from
    // RAM (see build_attn). Plain caches only: one chat, flash attention, no shared cells.
    uint32_t split_req = 0;
    if (const char * ks = getenv("LLAMA_KV_SPLIT"); ks != nullptr && *ks != '\0' && atoll(ks) > 0) {
        const uint32_t r = GGML_PAD((uint32_t) std::min<long long>(atoll(ks), UINT32_MAX - 512), 256u);
        const char * why = !offload ? "the KV cache is in RAM already (-nkvo)" : v_trans ? "it needs flash attention" :
            n_stream > 1 || n_seq_max > 1 ? "it works with one chat at a time (-np 1)" : is_mla ? "MLA brains keep a different cache" :
            other != nullptr || share ? "this cache shares cells with another" : is_indexer ? "indexer caches stay as they are" :
            swa_type != LLAMA_SWA_TYPE_NONE ? "sliding-window caches are small already" : r >= kv_size ? "the context is not bigger than the split" : nullptr;
        if (why != nullptr) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_KV_SPLIT=%s NOT USED%s%s: %s\n", __func__, ks, *name_tag ? " for the " : "", name_tag, why);
        } else {
            split_req = r;
        }
    }

    // Lamplight 0252: LLAMA_KV_STRATA=q2_kv (the copy's type) is StrataFlux (Hyun et al., 2026), after FLYX
    // (enwove/flyx, Apache-2.0): with the split, every cell's K and V also get a low-bit, Hadamard-turned copy on the
    // card. Writing past the split scans the whole copy on the card, picks each row's most attended cells per KV head
    // and reads only those exactly from RAM, correcting the copy's attention with them (StrataFlux's equation 8).
    // Lossy (the cells it doesn't pick are read at the copy's bits): Turbo only, off unless set.
    if (const char * ss = getenv("LLAMA_KV_STRATA"); ss != nullptr && *ss != '\0') {
        ggml_type type = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm != nullptr && strcmp(nm, ss) == 0 && ggml_get_type_traits((ggml_type) i)->from_float_ref != nullptr) {
                type = (ggml_type) i;
            }
        }
        auto knob = [](const char * name, uint32_t def, uint32_t lo, uint32_t hi) {
            const char * e = getenv(name);
            return e != nullptr && *e != '\0' ? (uint32_t) std::min<long long>(std::max<long long>(atoll(e), lo), hi) : def;
        };
        const char * why = type == GGML_TYPE_COUNT ? "not a type the cache can hold (for example q2_kv, q3_0, q4_0 or q8_0)" :
            split_req == 0 ? "it needs LLAMA_KV_SPLIT (the cells kept exactly on the card; the rest are read from RAM)" : nullptr;
        if (why != nullptr) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_KV_STRATA=%s NOT USED%s%s: %s\n", __func__, ss, *name_tag ? " for the " : "", name_tag, why);
        } else {
            strata.type   = type;
            strata.denom  = knob("LLAMA_KV_STRATA_DENOM",  16, 1, 1 << 20);
            strata.kmin   = knob("LLAMA_KV_STRATA_MIN",    32, 1, 1 << 16);
            strata.kmax   = knob("LLAMA_KV_STRATA_MAX",   256, strata.kmin, 1 << 16);
            strata.recent = knob("LLAMA_KV_STRATA_RECENT", 64, 0, 1 << 16);
            strata.rows   = knob("LLAMA_KV_STRATA_ROWS",   16, 1, 64);
        }
    }

    // Lamplight 0039: LLAMA_KV_TIERS="q8_0:8192,q4_0:65536" (type:words, sharpest first) keeps the newest words
    // again at sharper types, in rings beside the cache; attention reads each word from the sharpest copy that has
    // it. LLAMA_KV_TIERS_SLACK (default 8192, rounded up to 256) is the biggest batch the windows hold through.
    // Lamplight 0122: LLAMA_KV_SINK="f16:128" (type:tokens) keeps the chat's first tokens again at a sharp type,
    // read like a Progressive ring (it works with or without LLAMA_KV_TIERS)
    const char * ks = getenv("LLAMA_KV_SINK");
    if (ks != nullptr && *ks == '\0') {
        ks = nullptr;
    }
    const char * ts_env = getenv("LLAMA_KV_TIERS");
    if (ts_env != nullptr && *ts_env == '\0') {
        ts_env = nullptr;
    }
    if (ts_env != nullptr || ks != nullptr) {
        const char * ts = ts_env != nullptr ? ts_env : "";
        std::vector<kv_tier> want;
        std::string spec = ts, bad;
        uint32_t slack = 8192;
        if (const char * sl = getenv("LLAMA_KV_TIERS_SLACK"); sl != nullptr && atoll(sl) > 0) {
            slack = GGML_PAD((uint32_t) std::min<long long>(atoll(sl), 1 << 20), 256u);
        }
        for (size_t at = 0; !spec.empty() && at <= spec.size() && bad.empty(); ) {
            const size_t end = std::min(spec.find(',', at), spec.size());
            const std::string item = spec.substr(at, end - at);
            const size_t colon = item.find(':');
            ggml_type type = GGML_TYPE_COUNT;
            for (int i = 0; colon != std::string::npos && i < GGML_TYPE_COUNT; ++i) {
                const char * nm = ggml_type_name((ggml_type) i);
                if (nm != nullptr && item.compare(0, colon, nm) == 0 && ggml_get_type_traits((ggml_type) i)->from_float_ref != nullptr) {
                    type = (ggml_type) i;
                }
            }
            const long long w = colon == std::string::npos ? 0 : atoll(item.c_str() + colon + 1);
            if (type == GGML_TYPE_COUNT || w <= 0 || w > (1 << 22)) {
                bad = "can't read \"" + item + "\" (type:words, for example q8_0:8192)";
            } else if (want.size() == 4) {
                bad = "at most 4 tiers";
            } else if (!want.empty() && (uint32_t) w <= want.back().window) {
                bad = "each window must be bigger than the one before it (sharpest first)";
            } else {
                want.push_back({ type, (uint32_t) w, GGML_PAD((uint32_t) w + slack, 256u), {} });
            }
            at = end + 1;
        }
        // Lamplight 0122: the sharp start, type:tokens (16 to 4096), first in the list so it is the sharpest
        std::string bad_sink;
        uint32_t sink_n = 0;
        if (ks != nullptr) {
            const std::string item = ks;
            const size_t colon = item.find(':');
            ggml_type type = GGML_TYPE_COUNT;
            for (int i = 0; colon != std::string::npos && i < GGML_TYPE_COUNT; ++i) {
                const char * nm = ggml_type_name((ggml_type) i);
                if (nm != nullptr && item.compare(0, colon, nm) == 0 && ggml_get_type_traits((ggml_type) i)->from_float_ref != nullptr) {
                    type = (ggml_type) i;
                }
            }
            const long long n = colon == std::string::npos ? 0 : atoll(item.c_str() + colon + 1);
            if (type == GGML_TYPE_COUNT || n < 16 || n > 4096) {
                bad_sink = "can't read \"" + item + "\" (type:tokens, 16 to 4096, for example f16:128)";
            } else if (want.size() == 4) {
                bad_sink = "at most 4 tiers, the sharp start counted";
            } else {
                sink_n = (uint32_t) n;
                want.insert(want.begin(), kv_tier { type, sink_n, GGML_PAD(sink_n + 2, 256u), {}, true });
            }
        }
        if (bad.empty() && !bad_sink.empty()) {
            bad = bad_sink;
        }
        // Lamplight 0543: a ring duller than the cache itself (e.g. an MTP draft memory kept at f16) only costs memory
        if (bad.empty()) {
            auto bpw = [](ggml_type t) { return 8.0*ggml_type_size(t)/ggml_blck_size(t); };
            const double main_bpw = std::min(bpw(type_k), bpw(type_v));
            for (size_t i = 0; i < want.size(); ) {
                if (!want[i].sink && bpw(want[i].type) < main_bpw) {
                    LLAMA_LOG_INFO("%s: Progressive Memory: the %s ring%s%s skipped: duller than the cache (%s/%s)\n", __func__,
                        ggml_type_name(want[i].type), *name_tag ? " for the " : "", name_tag, ggml_type_name(type_k), ggml_type_name(type_v));
                    want.erase(want.begin() + i);
                } else {
                    ++i;
                }
            }
        }
        uint32_t widest = 0;
        for (const auto & t : want) {
            widest = std::max(widest, t.window);
        }
        const char * why = !bad.empty() ? bad.c_str() : want.empty() ? "no tiers given" : v_trans ? "it needs flash attention" :
            n_stream > 1 || n_seq_max > 1 ? "it works with one chat at a time (-np 1)" : is_mla ? "MLA brains keep a different cache" :
            other != nullptr || share ? "this cache shares cells with another" : is_indexer ? "indexer caches stay as they are" :
            swa_type != LLAMA_SWA_TYPE_NONE ? "sliding-window caches are small already" : split_req > 0 ? "it can't be used with LLAMA_KV_SPLIT" :
            getenv("LLAMA_KQ_MASK_BUILD") || getenv("LLAMA_KQ_MASK_POS") ? "it needs the attention mask table (unset LLAMA_KQ_MASK_BUILD / _POS)" :
            widest >= kv_size ? "the context is not bigger than the biggest window" : nullptr;
        if (why != nullptr) {
            if (ts_env != nullptr) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_KV_TIERS=%s NOT USED%s%s: %s\n", __func__, ts, *name_tag ? " for the " : "", name_tag, why);
            }
            if (ks != nullptr) {
                LLAMA_LOG_WARN("%s: !!! LLAMA_KV_SINK=%s NOT USED%s%s: %s\n", __func__, ks, *name_tag ? " for the " : "", name_tag, why);
            }
        } else {
            for (auto & t : want) {
                t.tag.assign(t.ring, -1);
            }
            tiers = std::move(want);
            tier_slack = slack;
        }
    }

    // Lamplight 0123: LLAMA_KV_BODY="4/4" (or "3/3", "3/2": K bits / V bits) seals the words older than the rings into
    // SJ-KVaRN records (JakeATX's codec, sj_kvarn.h, MIT; the method is Huawei's KVarN): 128 words of one KV head per
    // record, Hadamard-turned, balanced and rounded to 4.28 (4/4), 3.28 (3/3) or 2.78 (3/2) bits a value, with trellis
    // codes at 3 bits and under. It needs a ring to seal from (LLAMA_KV_TIERS); the sharp start (LLAMA_KV_SINK) stays
    // out of the records. Word-changing: Turbo only. LLAMA_KV_BODY_ITERS (default 16) sets the balancing steps.
    if (const char * kb = getenv("LLAMA_KV_BODY"); kb != nullptr && *kb != '\0') {
        int bk = 0, bv = 0;
        const bool read_ok = sscanf(kb, "%d/%d", &bk, &bv) == 2;
        int src = -1;
        uint32_t start = 0;
        for (size_t t = 0; t < tiers.size(); ++t) {
            if (tiers[t].sink) {
                start = tiers[t].window;
            } else {
                src = (int) t; // the widest ring keeps each word longest
            }
        }
        uint32_t D = 0, H = 0;
        bool same = true;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) {
                continue;
            }
            const uint32_t dk = hparams.n_embd_head_k(il), dv = hparams.n_embd_head_v(il), h = hparams.n_head_kv(il);
            same = same && dk == dv && (D == 0 || (dk == D && h == H));
            D = dk;
            H = h;
        }
        sj_kvarn_layout lay = {};
        const int kind = read_ok ? sj_kvarn_body_resolve(SJKVARN_BODY_AUTO, bk, bv) : 0;
        const bool lay_ok = read_ok && D > 0 && sj_kvarn_layout_init(&lay, (int) D, 128, bk, bv, kind) == 0;
        const char * why = !read_ok ? "can't read it (K bits/V bits, for example 4/4, 3/3 or 3/2)" :
            tiers.empty() || src < 0 ? "it needs a ring to seal from (LLAMA_KV_TIERS, for example f16:1024)" :
            !same ? "K and V heads differ in size, or the layers do" :
            D % 128 != 0 || (D & (D - 1)) != 0 ? "the head size must be 128, 256 or 512" :
            !lay_ok ? "the codec has no such pair (4/4, 4/3, 4/2, 3/3, 3/2, 2/2 work)" :
            kv_size <= start + 128 ? "the context is too short" : nullptr;
        if (why != nullptr) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_KV_BODY=%s NOT USED%s%s: %s\n", __func__, kb, *name_tag ? " for the " : "", name_tag, why);
        } else {
            body.bits_k   = bk;
            body.bits_v   = bv;
            body.kind     = kind;
            body.start    = start;
            body.src      = (uint32_t) src;
            body.D        = D;
            body.n_head_kv = H;
            body.rec      = lay.bytes;
            body.n_groups = (kv_size - start + 127) / 128;
            if (const char * it = getenv("LLAMA_KV_BODY_ITERS"); it != nullptr && atoi(it) > 0) {
                body.iters = std::min(atoi(it), 64);
            }
        }
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        ggml_backend_buffer_type_t buft_hot = nullptr; // Lamplight 0036

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);

            const auto dev_type = ggml_backend_dev_type(dev);
            if (split_req > 0 && (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                // the full copy goes in the card's pinned RAM when it has some, so the uploads past the split are quick
                ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
                buft_hot = buft;
                buft     = host != nullptr ? host : ggml_backend_cpu_buffer_type();
            }
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        // Lamplight 0524: a layer's memory past the card's limit for one buffer (Vulkan's maxStorageBufferRange) can't be
        // written there, and the scheduler stopped the whole program at the first graph
        for (const ggml_tensor * t : { k, v_trans ? nullptr : v }) {
            if (t != nullptr && !kv_can_store(t, buft)) {
                throw std::runtime_error(format("%s: %s can't store %s of chat memory in one tensor (%s, %u tokens, %.0f MiB): use a smaller chat (-c) or another cache type",
                    __func__, ggml_backend_buft_name(buft), ggml_type_name(t->type), t->name, kv_size, ggml_nbytes(t)/1048576.0));
            }
        }

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });

        if (buft_hot != nullptr) {
            ggml_context * ctx_hot = ctx_for_buft(buft_hot);
            if (!ctx_hot) {
                throw std::runtime_error("failed to create ggml context for kv cache");
            }
            auto & l = layers.back();
            l.k_hot = has_k ? ggml_new_tensor_2d(ctx_hot, type_k, n_embd_k_gqa, split_req + 1) : nullptr;
            l.v_hot = has_v ? ggml_new_tensor_2d(ctx_hot, type_v, n_embd_v_gqa, split_req + 1) : nullptr;
            has_k && ggml_format_name(l.k_hot, "cache_%sk_hot_l%d", name_tag, il);
            has_v && ggml_format_name(l.v_hot, "cache_%sv_hot_l%d", name_tag, il);
            split_hot = split_req;
            // Lamplight 0252: StrataFlux's copy of every cell, beside the hot cells on the card
            if (strata_on()) {
                // head-major, [D, cells, KV heads]: each head's cells in one run, as the card's products want them
                const int64_t hk = hparams.n_head_kv(il);
                l.k_strata = has_k ? ggml_new_tensor_3d(ctx_hot, strata.type, n_embd_k_gqa / hk, kv_size, hk) : nullptr;
                l.v_strata = has_v ? ggml_new_tensor_3d(ctx_hot, strata.type, n_embd_v_gqa / hk, kv_size, hk) : nullptr;
                has_k && ggml_format_name(l.k_strata, "cache_%sk_strata_l%d", name_tag, il);
                has_v && ggml_format_name(l.v_strata, "cache_%sv_strata_l%d", name_tag, il);
            }
        }

        // Lamplight 0039: the tiers' rings live beside the layer's K and V, on the same device
        for (const auto & t : tiers) {
            auto & l = layers.back();
            l.k_tier.push_back(has_k ? ggml_new_tensor_2d(ctx, t.type, n_embd_k_gqa, t.ring) : nullptr);
            l.v_tier.push_back(has_v ? ggml_new_tensor_2d(ctx, t.type, n_embd_v_gqa, t.ring) : nullptr);
            has_k && ggml_format_name(l.k_tier.back(), "cache_%sk_tier%zu_l%d", name_tag, l.k_tier.size() - 1, il);
            has_v && ggml_format_name(l.v_tier.back(), "cache_%sv_tier%zu_l%d", name_tag, l.v_tier.size() - 1, il);
        }
        // Lamplight 0123: the sealed records, beside the layer's K and V
        if (body_on() && has_k && has_v) {
            auto & l = layers.back();
            l.body = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) body.rec * body.n_head_kv * body.n_groups);
            ggml_format_name(l.body, "cache_%sbody_l%d", name_tag, il);
        }
    }
    if (!tiers.empty()) {
        std::string list;
        for (const auto & t : tiers) {
            list += format(t.sink ? "%s%s for the first %u (the sharp start, LLAMA_KV_SINK)" : "%s%s for the newest %u", list.empty() ? "" : ", ", ggml_type_name(t.type), t.window);
        }
        LLAMA_LOG_INFO("%s: Progressive Memory: every word at %s/%s, again at %s words (batches up to %u keep it; LLAMA_KV_TIERS)\n",
            __func__, ggml_type_name(type_k), ggml_type_name(type_v), list.c_str(), tier_slack);
    }
    if (body_on()) {
        body_args.resize(layers.size()*2);
        size_t n = 0;
        for (const auto & l : layers) {
            n += l.body ? ggml_nbytes(l.body) : 0;
        }
        LLAMA_LOG_INFO("%s: sealed blocks: words from %u on, older than the %s ring's %u, sealed 128 at a time at %d/%d bits (%s, %.2f bits a value), %.2f MiB (LLAMA_KV_BODY, SJ-KVaRN)\n",
            __func__, body.start, ggml_type_name(tiers[body.src].type), tiers[body.src].window, body.bits_k, body.bits_v,
            body.kind == SJKVARN_BODY_TRELLIS ? "trellis" : "scalar", 8.0 * body.rec / (2.0 * body.D * 128), n / (1024.0 * 1024.0));
    }
    if (split_req > 0 && split_hot == 0) {
        LLAMA_LOG_WARN("%s: !!! LLAMA_KV_SPLIT NOT USED%s%s: no layer of this cache is on a card\n", __func__, *name_tag ? " for the " : "", name_tag);
    }
    if (split_hot > 0) {
        LLAMA_LOG_INFO("%s: KV split: the first %u of %u cells of each card layer on the card, all of them in RAM (LLAMA_KV_SPLIT)\n",
            __func__, split_hot, kv_size);
    }
    if (strata_on()) {
        size_t n = 0;
        for (const auto & l : layers) {
            n += (l.k_strata ? ggml_nbytes(l.k_strata) : 0) + (l.v_strata ? ggml_nbytes(l.v_strata) : 0);
        }
        if (n == 0) {
            LLAMA_LOG_WARN("%s: !!! LLAMA_KV_STRATA NOT USED%s%s: no layer of this cache is split onto a card\n", __func__, *name_tag ? " for the " : "", name_tag);
            strata.type = GGML_TYPE_COUNT;
        } else {
            LLAMA_LOG_INFO("%s: StrataFlux: every cell again at %s on the card (%.2f MiB); writing past cell %u refines %u..%u cells "
                "per row and KV head (1/%u), the newest %u always, batches up to %u rows (LLAMA_KV_STRATA)\n", __func__,
                ggml_type_name(strata.type), n / (1024.0 * 1024.0), split_hot, strata.kmin, strata.kmax, strata.denom, strata.recent, strata.rows);
        }
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        // Lamplight 0045: with Progressive Memory (0039) the line also says the rings' room, by type
        std::string rings;
        for (size_t t = 0; t < tiers.size(); ++t) {
            size_t n = 0;
            for (const auto & l : layers) {
                n += t < l.k_tier.size() && l.k_tier[t] ? ggml_nbytes(l.k_tier[t]) : 0;
                n += t < l.v_tier.size() && l.v_tier[t] ? ggml_nbytes(l.v_tier[t]) : 0;
            }
            rings += format(tiers[t].sink ? ", sharp start (%s): %7.2f MiB" : ", sharp rings (%s): %7.2f MiB", ggml_type_name(tiers[t].type), n / (1024.0f * 1024.0f));
        }

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB%s\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f), rings.c_str());
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            (ggml_is_quantized(type_k) || body_on() || strata_on()) && // Lamplight 0123: the records want Hadamard-turned words; 0252: so does the copy
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for DeepSeek lightning indexers
        if ((model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_DEEPSEEK4 ||
                model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_DOTS3NOTE ||
                model.arch == LLM_ARCH_MISTRAL_LARGE4) &&
                hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            (ggml_is_quantized(type_v) || body_on() || strata_on()) && // Lamplight 0252
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
            n_rot_k = rot_size_env("LLAMA_ATTN_ROT_K_NROT", n_rot_k, n_embd_head_k_all); // Lamplight 0122
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
            if (body_on()) {
                n_rot_v = (uint32_t) body.D; // Lamplight 0123: the codec's balancing assumes the whole head turned (as K)
            }
            n_rot_v = rot_size_env("LLAMA_ATTN_ROT_V_NROT", n_rot_v, n_embd_head_v_all); // Lamplight 0122
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            const auto buft = ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    tiers_forget(0, -1); // Lamplight 0039
    tree_rounds.clear(); // Lamplight 0412
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        // Lamplight 0049: the lent tail is wiped too, so the lender forgets it and gets it back past the kept cells
        if (tail_lim > 0 && tail_cb.lost) {
            tail_cb.lost();
            tail_lim = std::min(get_size(), tail_keep);
        }
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    tiers_forget(p0 < 0 ? 0 : p0, p1); // Lamplight 0039: one chat only, so its positions are the tiers'

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // Lamplight 0412: a tree round that loses its root or its guesses is over (a drafter dropping its own tree)
    for (auto it = tree_rounds.begin(); it != tree_rounds.end(); ) {
        const auto & round = it->second;
        const bool   gone  = (seq_id < 0 || it->first == seq_id) && p1 > v_cells[round.strm].pos_get(round.cells[0]);
        it = gone ? tree_rounds.erase(it) : std::next(it);
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    // Lamplight 0412: the other sequences' tree rounds go with their cells
    for (auto it = tree_rounds.begin(); it != tree_rounds.end(); ) {
        it = it->first != seq_id ? tree_rounds.erase(it) : std::next(it);
    }

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if (shift != 0) { tiers_forget_moved(p0 < 0 ? 0 : p0, shift); } // Lamplight 0039, 0122: moved words are read from the main cache until written again

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if (d != 1) { tiers_forget(0, -1); } // Lamplight 0039

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    // Lamplight 0412: apply_ubatch below also opens and grows tree rounds
    const auto tree_rounds_saved = tree_rounds;

    // Lamplight 0039: apply_ubatch below also moves the tiers' tags; they come back with the cells
    std::vector<std::vector<llama_pos>> tags_saved;
    for (const auto & t : tiers) {
        tags_saved.push_back(t.tag);
    }

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        auto sinfo_new = find_slot(ubatch, false);
        // Lamplight 0049: no room before the lent tail, so take a step of it back and look again
        while (sinfo_new.empty() && tail_grow(tail_lim + std::max(ubatch.n_tokens, tail_step))) {
            sinfo_new = find_slot(ubatch, false);
        }
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }
    for (size_t t = 0; t < tiers.size(); ++t) {
        tiers[t].tag = std::move(tags_saved[t]);
    }
    tree_rounds = tree_rounds_saved;

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {
    // the last position a sequence is sure to keep. Lamplight 0412: while a tree round is open that is its root, as later
    // rows may still branch off it and need the whole window before it
    const auto last_pos = [&](const llama_kv_cells & cells, llama_seq_id seq_id) {
        const auto * round = tree_round_get(seq_id);
        return round ? cells.pos_get(round->cells[0]) : cells.seq_pos_max(seq_id);
    };


    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // Lamplight 0049: the cells past tail_lim are lent, the search wraps there
        const uint32_t n_cells = tail_lim > 0 ? std::min(tail_lim, cells.size()) : cells.size();
        if (head_cur >= n_cells) {
            head_cur = 0;
        }

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }
        if (n_tokens > n_cells) {
            return { }; // the caller takes back more of the lent tail
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > n_cells) {
                n_tested += n_cells - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, last_pos(cells, seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, last_pos(cells, seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= n_cells) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // Lamplight 0260: remember where each tree round's rows go, for llama_tree_commit
    if (ubatch.tree_up || !tree_rounds.empty()) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
                const uint32_t i   = s*sinfo.size() + ii;
                const int32_t  up  = ubatch.tree_up ? ubatch.tree_up[i] : 0;
                const auto     seq = ubatch.seq_id[i][0];
                if (up == 0) {
                    for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                        tree_rounds.erase(ubatch.seq_id[i][k]);
                    }
                    continue;
                }
                auto & round = tree_rounds[seq];
                if (up == -1) {
                    round = { (uint32_t) sinfo.strm[s], {}, {} };
                }
                // Lamplight 0412: up <= -2 continues row -2 - up of the open round
                const int32_t k      = (int32_t) round.cells.size();
                const int32_t parent = up == -1 ? -1 : up > 0 ? k - up : -2 - up;
                GGML_ASSERT((up == -1 || (parent >= 0 && parent < k)) && "tree row without its parent (a round cut across ubatches, or none open)");
                round.cells .push_back(sinfo.idxs[s][ii]);
                round.parent.push_back(parent);
            }
        }
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            // Lamplight 0039: the graph writes this word into every tier's ring at pos % ring
            for (auto & t : tiers) {
                if (!t.sink) {
                    t.tag[ubatch.pos[i] % t.ring] = ubatch.pos[i];
                } else if (ubatch.pos[i] >= 0 && ubatch.pos[i] < (llama_pos) t.window) {
                    t.tag[ubatch.pos[i]] = ubatch.pos[i]; // Lamplight 0122: the sharp start keeps only the first words
                }
            }

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Lamplight 0036: a shift would rope the RAM copy and leave the card's copy behind
    if (split_hot > 0) {
        return false;
    }
    // Dory uses physical-layer RoPE profiles and post-RoPE normalization.
    if (model.arch == LLM_ARCH_DORY) {
        return false;
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

static bool is_type_scaled(ggml_type type) {
    return type == GGML_TYPE_F8_E4M3;
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!is_type_scaled(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!is_type_scaled(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

// Lamplight 0036: the KV split

bool llama_kv_cache::has_split(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return split_hot > 0 && it != map_layer_ids.end() && layers[it->second].k_hot != nullptr && !layers[it->second].hot_stale;
}

// Lamplight 0416
static std::atomic<uint64_t> kv_copies_gen { 0 };

uint64_t llama_kv_cache_copies_gen() {
    return kv_copies_gen.load();
}

// the card's copy is only kept right by the split-aware attention; a layer stored some other way reads RAM from then on
static void split_mark_write(const bool split_writing, const llama_kv_cache * kv, bool & stale, bool has_hot, int32_t il) {
    if (has_hot && !split_writing && !stale) {
        stale = true;
        kv_copies_gen++;
        LLAMA_LOG_WARN("%s: layer %d is stored outside the split-aware attention; it reads its whole K and V %s now\n", __func__, il,
            kv->n_tiers() > 0 ? "from the main cache (no Progressive Memory)" : "from RAM");
    }
    GGML_UNUSED(kv);
}

ggml_tensor * llama_kv_cache::get_k_hot(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    const auto & l = layers[map_layer_ids.at(il)];
    ggml_tensor * k = l.k_hot;
    GGML_ASSERT(k != nullptr && n_kv <= split_hot);
    return ggml_view_4d(ctx, k, hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)), k->nb[1], k->nb[1]*k->ne[1], 0);
}

ggml_tensor * llama_kv_cache::get_v_hot(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    const auto & l = layers[map_layer_ids.at(il)];
    ggml_tensor * v = l.v_hot;
    GGML_ASSERT(v != nullptr && n_kv <= split_hot && !v_trans);
    return ggml_view_4d(ctx, v, hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(v->type, hparams.n_embd_head_v(il)), v->nb[1], v->nb[1]*v->ne[1], 0);
}

ggml_tensor * llama_kv_cache::cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs_hot, int32_t il) const {
    ggml_tensor * k = layers[map_layer_ids.at(il)].k_hot;
    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);
    k_cur = ggml_view_2d(ctx, k_cur, k_cur->ne[0]*k_cur->ne[1], k_cur->ne[2], k_cur->nb[2], 0);
    return ggml_set_rows(ctx, k, k_cur, idxs_hot);
}

ggml_tensor * llama_kv_cache::cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs_hot, int32_t il) const {
    ggml_tensor * v = layers[map_layer_ids.at(il)].v_hot;
    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);
    v_cur = ggml_view_2d(ctx, v_cur, v_cur->ne[0]*v_cur->ne[1], v_cur->ne[2], v_cur->nb[2], 0);
    return ggml_set_rows(ctx, v, v_cur, idxs_hot);
}

void llama_kv_cache::set_input_idxs_hot(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    GGML_ASSERT(ubatch->n_tokens == (int64_t) sinfo.size() && sinfo.n_stream() == 1);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;
    for (uint32_t i = 0; i < sinfo.size(); ++i) {
        // a cell after the card's part goes to the spare cell at its end
        data[i] = std::min<int64_t>(sinfo.idxs[0][i], split_hot);
    }
}

bool llama_kv_cache::split_hot_used(const slot_info & sinfo) const {
    const auto & cells = v_cells[sinfo.s0];
    const uint32_t n = std::min(split_hot, cells.size());
    for (uint32_t i = 0; i < n; ++i) {
        if (!cells.is_empty(i)) {
            return true;
        }
    }
    return false;
}

// ---------- Lamplight 0252 (LLAMA_KV_STRATA): StrataFlux ----------

bool llama_kv_cache::has_strata(int32_t il) const {
    if (!strata_on() || !has_split(il)) {
        return false;
    }
    const auto & l = layers[map_layer_ids.at(il)];
    return l.k_strata != nullptr && l.v_strata != nullptr && !l.strata_stale;
}

void llama_kv_cache::strata_mark_stale() const {
    for (const auto & l : layers) {
        if (l.k_strata != nullptr && !l.strata_stale) {
            l.strata_stale = true;
            kv_copies_gen++;
            LLAMA_LOG_WARN("%s: layer %d: StrataFlux's copy no longer matches the cache; the layer reads as LLAMA_KV_SPLIT does "
                "until the chat is loaded again\n", __func__, l.il);
        }
    }
}

ggml_tensor * llama_kv_cache::get_kv_heads(ggml_context * ctx, int32_t il, uint32_t c0, uint32_t n, bool is_v, bool copy) const {
    const auto & l = layers[map_layer_ids.at(il)];
    ggml_tensor * t = copy ? (is_v ? l.v_strata : l.k_strata) : (is_v ? l.v : l.k);
    GGML_ASSERT(t != nullptr && c0 + n <= t->ne[1] && (!is_v || !v_trans));
    if (copy) {
        return ggml_view_3d(ctx, t, t->ne[0], n, t->ne[2], t->nb[1], t->nb[2], t->nb[1]*c0);
    }
    const int64_t D = is_v ? hparams.n_embd_head_v(il) : hparams.n_embd_head_k(il);
    return ggml_view_3d(ctx, t, D, n, hparams.n_head_kv(il), t->nb[1], ggml_row_size(t->type, D), t->nb[1]*c0);
}

ggml_tensor * llama_kv_cache::cpy_kv_strata(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il, bool is_v) const {
    const auto & l = layers[map_layer_ids.at(il)];
    ggml_tensor * t = is_v ? l.v_strata : l.k_strata;
    GGML_ASSERT(t != nullptr && cur->ne[0] == t->ne[0] && cur->ne[1] == t->ne[2]);
    // [D, H, T] -> [D, T, H]: each head's rows to its own run of cells, the cell list shared by the heads
    return ggml_set_rows(ctx, t, ggml_permute(ctx, cur, 0, 2, 1, 3), idxs);
}

void llama_kv_cache::set_input_strata_prio(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer) && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[0] == (int64_t) n_kv && dst->ne[1] == (int64_t) ubatch->n_tokens);
    const auto & cells = v_cells[sinfo.s0];
    float * data = (float *) dst->data;
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const llama_pos    p1     = ubatch->pos[i];
        float * row = data + (size_t) i*n_kv;
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (j >= cells.size() || cells.is_empty(j) || !cells.seq_has(j, seq_id) || cells.pos_get(j) > p1) {
                row[j] = -1.0f;
            } else {
                row[j] = p1 - cells.pos_get(j) < (llama_pos) strata.recent ? 1e4f : 0.0f;
            }
        }
    }
}

// the copy made again from the cache in RAM, which holds the same Hadamard-turned words the graph writes
void llama_kv_cache::strata_refresh() {
    if (!strata_on()) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    std::vector<uint8_t> src;
    std::vector<float>   f32;
    std::vector<uint8_t> dst;
    for (auto & l : layers) {
        for (auto [from, to] : { std::make_pair(l.k, l.k_strata), std::make_pair(l.v, l.v_strata) }) {
            if (from == nullptr || to == nullptr) {
                continue;
            }
            const auto * tf = ggml_get_type_traits(from->type);
            const int64_t n_per_row = from->ne[0];    // a cell: every KV head
            const int64_t D  = to->ne[0];
            const int64_t Hk = to->ne[2];
            GGML_ASSERT(D*Hk == n_per_row);
            const int64_t chunk = std::max<int64_t>(1, (64 << 20) / std::max<size_t>(1, from->nb[1]));
            for (int64_t r0 = 0; r0 < to->ne[1]; r0 += chunk) {
                const int64_t nr = std::min<int64_t>(chunk, to->ne[1] - r0);
                src.resize(from->nb[1]*nr);
                ggml_backend_tensor_get(from, src.data(), from->nb[1]*r0, src.size());
                f32.resize(n_per_row*nr);
                if (from->type == GGML_TYPE_F32) {
                    memcpy(f32.data(), src.data(), f32.size()*sizeof(float));
                } else {
                    GGML_ASSERT(tf->to_float != nullptr);
                    for (int64_t r = 0; r < nr; ++r) {
                        tf->to_float(src.data() + from->nb[1]*r, f32.data() + n_per_row*r, n_per_row);
                    }
                }
                // head-major: head h's run of cells [r0, r0 + nr)
                std::vector<float> head(D*nr);
                dst.resize(to->nb[1]*nr);
                for (int64_t h = 0; h < Hk; ++h) {
                    for (int64_t r = 0; r < nr; ++r) {
                        memcpy(head.data() + D*r, f32.data() + n_per_row*r + D*h, D*sizeof(float));
                    }
                    ggml_quantize_chunk(to->type, head.data(), dst.data(), 0, nr, D, nullptr);
                    ggml_backend_tensor_set(to, dst.data(), to->nb[2]*h + to->nb[1]*r0, dst.size());
                }
            }
        }
        l.strata_stale = false;
        kv_copies_gen++;
    }
    LLAMA_LOG_INFO("%s: StrataFlux: the copy made again from RAM in %.1f ms\n", __func__, (ggml_time_us() - t0) / 1000.0);
}

// ---------- Lamplight 0039 (LLAMA_KV_TIERS): Progressive Memory ----------

bool llama_kv_cache::has_tiers(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return !tiers.empty() && it != map_layer_ids.end() && !layers[it->second].k_tier.empty() && !layers[it->second].hot_stale;
}

ggml_tensor * llama_kv_cache::get_k_tier(ggml_context * ctx, int32_t il, uint32_t t) const {
    ggml_tensor * k = layers[map_layer_ids.at(il)].k_tier.at(t);
    return ggml_view_4d(ctx, k, hparams.n_embd_head_k(il), hparams.n_head_kv(il), k->ne[1], 1,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)), k->nb[1], k->nb[1]*k->ne[1], 0);
}

ggml_tensor * llama_kv_cache::get_v_tier(ggml_context * ctx, int32_t il, uint32_t t) const {
    ggml_tensor * v = layers[map_layer_ids.at(il)].v_tier.at(t);
    GGML_ASSERT(!v_trans);
    return ggml_view_4d(ctx, v, hparams.n_embd_head_v(il), hparams.n_head_kv(il), v->ne[1], 1,
            ggml_row_size(v->type, hparams.n_embd_head_v(il)), v->nb[1], v->nb[1]*v->ne[1], 0);
}

ggml_tensor * llama_kv_cache::cpy_k_tier(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs, int32_t il, uint32_t t) const {
    ggml_tensor * k = layers[map_layer_ids.at(il)].k_tier.at(t);
    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);
    k_cur = ggml_view_2d(ctx, k_cur, k_cur->ne[0]*k_cur->ne[1], k_cur->ne[2], k_cur->nb[2], 0);
    return ggml_set_rows(ctx, k, k_cur, idxs);
}

ggml_tensor * llama_kv_cache::cpy_v_tier(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs, int32_t il, uint32_t t) const {
    ggml_tensor * v = layers[map_layer_ids.at(il)].v_tier.at(t);
    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);
    v_cur = ggml_view_2d(ctx, v_cur, v_cur->ne[0]*v_cur->ne[1], v_cur->ne[2], v_cur->nb[2], 0);
    return ggml_set_rows(ctx, v, v_cur, idxs);
}

void llama_kv_cache::set_input_tier_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t t) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;
    const auto & x = tiers[t];
    if (!x.sink) {
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            data[i] = ubatch->pos[i] % x.ring;
        }
        return;
    }
    // Lamplight 0122: the sharp start. The first words at slot = position; the batch's newest later word alone in
    // spare slot window + 1 (so it holds exactly that word), every other later word in spare slot window
    uint32_t i_new = 0;
    for (uint32_t i = 1; i < ubatch->n_tokens; ++i) {
        if (ubatch->pos[i] > ubatch->pos[i_new]) {
            i_new = i;
        }
    }
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_pos p = ubatch->pos[i];
        data[i] = p >= 0 && p < (llama_pos) x.window ? p : i == i_new ? x.window + 1 : x.window;
    }
}

// the tier that holds position p for a word at position p_cur, or -1 when only the main cache has it
static int tier_of(const std::vector<llama_kv_cache_tier_view> & tv, llama_pos p, llama_pos p_cur) {
    for (size_t t = 0; t < tv.size(); ++t) {
        if (tv[t].sink) { // Lamplight 0122: the sharp start holds the first words, at slot = position
            if (p >= 0 && p <= p_cur && p < (llama_pos) tv[t].window && (*tv[t].tag)[p] == p) {
                return (int) t;
            }
            continue;
        }
        if (p <= p_cur && p_cur - p < (llama_pos) tv[t].window && (*tv[t].tag)[p % tv[t].ring] == p) {
            return (int) t;
        }
    }
    return -1;
}

void llama_kv_cache::set_input_tier_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t t) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer) && dst->type == GGML_TYPE_F16 && ubatch->n_tokens == 1);
    std::vector<llama_kv_cache_tier_view> tv;
    for (const auto & x : tiers) {
        tv.push_back({ x.window, x.ring, &x.tag, x.sink });
    }
    const llama_pos p_cur = ubatch->pos[0];
    ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
    const int64_t n = dst->ne[0];
    for (int64_t r = 0; r < dst->ne[1]; ++r) {
        for (int64_t s = 0; s < n; ++s) {
            const llama_pos q = s < (int64_t) tiers[t].ring ? tiers[t].tag[s] : -1;
            data[r*n + s] = r == 0 && q >= 0 && tier_of(tv, q, p_cur) == (int) t ? keep : drop;
        }
    }
}

void llama_kv_cache::tiers_cut_main_mask(ggml_tensor * mask, const llama_ubatch * ubatch, uint32_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(mask->buffer) && mask->type == GGML_TYPE_F16 && ubatch->n_tokens == 1);
    std::vector<llama_kv_cache_tier_view> tv;
    for (const auto & x : tiers) {
        tv.push_back({ x.window, x.ring, &x.tag, x.sink });
    }
    const auto & cells = v_cells[0];
    const llama_pos p_cur = ubatch->pos[0];
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
    ggml_fp16_t * data = (ggml_fp16_t *) mask->data;
    for (uint32_t c = 0; c < std::min<uint32_t>(n_kv, mask->ne[0]); ++c) {
        if (!cells.is_empty(c) && tier_of(tv, cells.pos_get(c), p_cur) >= 0) {
            data[c] = drop;
        }
    }
}

void llama_kv_cache::set_input_tier_fill(ggml_tensor * slots, ggml_tensor * cells_dst, const llama_ubatch * ubatch, uint32_t t, uint32_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(slots->buffer) && ggml_backend_buffer_is_host(cells_dst->buffer));
    GGML_ASSERT(slots->ne[0] == cells_dst->ne[0]);
    const auto & cells = v_cells[0];
    const auto & x = tiers[t];
    llama_pos p_new = -1;
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        p_new = std::max(p_new, ubatch->pos[i]);
    }
    if (x.sink) {
        // Lamplight 0122: the sharp start's first words, each with the cell that holds it
        std::vector<int32_t> cell_of(x.window, -1);
        int32_t c_new = -1;
        for (uint32_t c = 0; c < n_kv && c < cells.size(); ++c) {
            if (cells.is_empty(c)) {
                continue;
            }
            const llama_pos p = cells.pos_get(c);
            if (p >= 0 && p < (llama_pos) x.window) {
                cell_of[p] = (int32_t) c;
            }
            if (p == p_new) {
                c_new = (int32_t) c;
            }
        }
        int32_t * sd = (int32_t *) slots->data;
        int64_t * cd = (int64_t *) cells_dst->data;
        const int64_t n = slots->ne[0];
        int64_t k = 0;
        for (uint32_t p = 0; p < x.window && k < n; ++p) {
            if (cell_of[p] >= 0 && x.tag[p] == (llama_pos) p) {
                sd[k] = (int32_t) p;
                cd[k] = cell_of[p];
                ++k;
            }
        }
        if (k == 0) {
            // nothing sharp to lay (a loaded chat): the batch's newest word, from the spare slot that holds only it
            GGML_ASSERT(c_new >= 0);
            sd[k] = (int32_t) (p_new < (llama_pos) x.window ? p_new : (llama_pos) x.window + 1);
            cd[k] = c_new;
            ++k;
        }
        for (int64_t j = k; j < n; ++j) {
            sd[j] = sd[0];
            cd[j] = cd[0];
        }
        return;
    }
    // the newest `window` positions, each with the cell that holds it (the cells are in this batch's view, < n_kv).
    // Lamplight 0543: QSA reads these for every word too, so the scan runs from the newest cells down and stops once
    // every position the window can hold is found (one chat: each position in one cell), not over all n_kv cells
    static thread_local std::vector<int32_t> cell_of;
    cell_of.assign(x.window, -1);
    const llama_pos p_min = cells.seq_pos_min(0);
    const uint32_t n_want = p_min < 0 || p_new < p_min ? x.window : (uint32_t) std::min<int64_t>(x.window, (int64_t) p_new - p_min + 1);
    uint32_t n_found = 0;
    for (uint32_t c = std::min<uint32_t>(n_kv, cells.size()); c-- > 0 && n_found < n_want; ) {
        if (cells.is_empty(c)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p <= p_new && p_new - p < (llama_pos) x.window && cell_of[p_new - p] < 0) {
            cell_of[p_new - p] = (int32_t) c;
            ++n_found;
        }
    }
    int32_t * sd = (int32_t *) slots->data;
    int64_t * cd = (int64_t *) cells_dst->data;
    const int64_t n = slots->ne[0];
    int64_t k = 0;
    for (uint32_t d = 0; d < x.window && k < n; ++d) {
        const llama_pos p = p_new - (llama_pos) d;
        if (p < 0) {
            break;
        }
        if (cell_of[d] >= 0 && x.tag[p % x.ring] == p) {
            sd[k] = (int32_t) (p % x.ring);
            cd[k] = cell_of[d];
            ++k;
        }
    }
    // a fixed size, so the graph can be reused: the rest repeats the newest word (the batch always has one)
    GGML_ASSERT(k > 0);
    for (int64_t j = k; j < n; ++j) {
        sd[j] = sd[0];
        cd[j] = cd[0];
    }
}

// Lamplight 0122: words from p0 on moved by shift. The rings forget everything (their slots follow positions);
// the sharp start keeps the words before both the moved range and where it lands (Bob's cut of old tool results)
void llama_kv_cache::tiers_forget_moved(llama_pos p0, llama_pos shift) {
    const llama_pos from = std::max<llama_pos>(0, std::min(p0, p0 + shift));
    body_forget(from); // Lamplight 0123
    for (auto & t : tiers) {
        for (auto & q : t.tag) {
            if (q >= 0 && (!t.sink || q >= from)) {
                q = -1;
            }
        }
    }
}

void llama_kv_cache::tiers_forget(llama_pos p0, llama_pos p1) {
    body_forget(p0); // Lamplight 0123: a group with a word gone (or about to change) is read from the main cache again
    for (auto & t : tiers) {
        for (auto & q : t.tag) {
            if (q >= 0 && q >= p0 && (p1 < 0 || q < p1)) {
                q = -1;
            }
        }
    }
}

// ---------- Lamplight 0123 (LLAMA_KV_BODY): sealed blocks ----------

void llama_kv_cache::body_forget(llama_pos p0) {
    if (!body_on()) {
        return;
    }
    const uint32_t keep = p0 <= (llama_pos) body.start ? 0 : ((uint32_t) p0 - body.start) / body.G;
    body.sealed = std::min(body.sealed, keep);
}

bool llama_kv_cache::has_body(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return body_on() && it != map_layer_ids.end() && layers[it->second].body != nullptr;
}

namespace {
struct kv_body_read_args {
    sj_kvarn_layout lay;
    uint32_t start, G, H;
    const uint32_t * sealed; // read when the graph runs: the seal before each batch moves it
    bool is_v;
};

// dst f16 [d*h, n_kv] = src[0] (the main cache as f16), with every sealed word's rows decoded from its records (src[1])
void kv_body_read_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * a = (const kv_body_read_args *) userdata;
    const ggml_tensor * main = dst->src[0];
    const ggml_tensor * pool = dst->src[1];
    const ggml_tensor * pos  = dst->src[2];
    const int64_t n_kv = dst->ne[1];
    const int D = a->lay.D;
    const uint32_t sealed = *a->sealed;
    std::vector<float> row(D);
    for (int64_t c = ith; c < n_kv; c += nth) {
        ggml_fp16_t * out = (ggml_fp16_t *) ((char *) dst->data + c*dst->nb[1]);
        const int32_t p = ((const int32_t *) pos->data)[c];
        const bool in = p >= (int32_t) a->start && ((uint32_t) p - a->start) / a->G < sealed;
        if (!in) {
            memcpy(out, (const char *) main->data + c*main->nb[1], dst->nb[1]);
            continue;
        }
        const uint32_t g = ((uint32_t) p - a->start) / a->G, t = ((uint32_t) p - a->start) % a->G;
        for (uint32_t h = 0; h < a->H; ++h) {
            const uint8_t * rec = (const uint8_t *) pool->data + ((size_t) g*a->H + h)*a->lay.bytes;
            if (a->is_v) {
                sj_kvarn_decode_v_row(&a->lay, rec, (int) t, row.data());
            } else {
                sj_kvarn_decode_k_row(&a->lay, rec, (int) t, row.data());
            }
            ggml_fp32_to_fp16_row(row.data(), out + (size_t) h*D, D);
        }
    }
}
} // namespace

ggml_tensor * llama_kv_cache::body_read(ggml_context * ctx, ggml_tensor * main_f16, ggml_tensor * cell_pos, int32_t il, bool is_v) const {
    const auto & l = layers[map_layer_ids.at(il)];
    GGML_ASSERT(l.body != nullptr && main_f16->type == GGML_TYPE_F16 && ggml_is_contiguous(main_f16));
    // the op's settings live as long as the cache (the graph keeps only the pointer); one per layer and side
    static_assert(sizeof(kv_body_read_args) < 256, "kv_body_read_args");
    auto & slot = body_args[(size_t) map_layer_ids.at(il)*2 + (is_v ? 1 : 0)];
    if (!slot) {
        auto * a = new kv_body_read_args;
        sj_kvarn_layout_init(&a->lay, (int) body.D, (int) body.G, body.bits_k, body.bits_v, body.kind);
        a->start  = body.start;
        a->G      = body.G;
        a->H      = body.n_head_kv;
        a->sealed = &body.sealed;
        a->is_v   = is_v;
        slot = std::shared_ptr<void>(a, [](void * p) { delete (kv_body_read_args *) p; });
    }
    ggml_tensor * args[3] = { main_f16, l.body, cell_pos };
    return ggml_custom_4d(ctx, GGML_TYPE_F16, main_f16->ne[0], main_f16->ne[1], 1, 1, args, 3, kv_body_read_op, GGML_N_TASKS_MAX, slot.get());
}

void llama_kv_cache::set_input_body_pos(ggml_tensor * dst, uint32_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer) && dst->type == GGML_TYPE_I32);
    const auto & cells = v_cells[0];
    int32_t * data = (int32_t *) dst->data;
    for (int64_t c = 0; c < dst->ne[0]; ++c) {
        data[c] = c < (int64_t) n_kv && c < (int64_t) cells.size() && !cells.is_empty((uint32_t) c) ? cells.pos_get((uint32_t) c) : -1;
    }
}

// the groups that can be sealed before a batch starting at p0: whole groups below p0 whose words the ring still has
struct kv_body_span { uint32_t start, G, n_groups, sealed; };
static uint32_t body_target(const kv_body_span & b, const std::vector<llama_pos> & tag, uint32_t ring, llama_pos p0) {
    if (p0 <= (llama_pos) b.start) {
        return b.sealed;
    }
    uint32_t want = std::min(b.n_groups, ((uint32_t) p0 - b.start) / b.G);
    uint32_t g = b.sealed;
    for (; g < want; ++g) {
        const llama_pos first = (llama_pos) (b.start + g*b.G);
        if (tag[first % ring] != first || tag[(first + b.G - 1) % ring] != first + (llama_pos) b.G - 1) {
            break; // gone from the ring: those words stay read from the main cache
        }
    }
    return g;
}

bool llama_kv_cache::body_due(const llama_ubatch & ubatch) const {
    if (!body_on() || ubatch.n_tokens == 0) {
        return false;
    }
    llama_pos p0 = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        p0 = std::min(p0, ubatch.pos[i]);
    }
    const auto & r = tiers[body.src];
    return body_target({ body.start, body.G, body.n_groups, body.sealed }, r.tag, r.ring, p0) > body.sealed;
}

void llama_kv_cache::body_seal(const llama_ubatch & ubatch, int n_threads) {
    if (!body_due(ubatch)) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    llama_pos p0 = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        p0 = std::min(p0, ubatch.pos[i]);
    }
    const auto & r = tiers[body.src];
    const uint32_t g0 = body.sealed, g1 = body_target({ body.start, body.G, body.n_groups, body.sealed }, r.tag, r.ring, p0);
    const uint32_t G = body.G, H = body.n_head_kv, D = body.D, ng = g1 - g0;
    sj_kvarn_layout lay;
    sj_kvarn_layout_init(&lay, (int) D, (int) G, body.bits_k, body.bits_v, body.kind);
    const size_t ws = sj_kvarn_seal_workspace_bytes(&lay);
    n_threads = std::max(1, std::min<int>(n_threads, (int) (ng*H)));
    std::vector<std::vector<uint64_t>> work(n_threads, std::vector<uint64_t>((ws + 7) / 8));
    std::vector<uint8_t> raw;
    std::vector<float> f32;
    std::vector<ggml_fp16_t> kh, vh; // [ng*G][H*D]
    std::vector<uint8_t> recs;       // [ng][H][rec]
    for (auto & l : layers) {
        if (l.body == nullptr) {
            continue;
        }
        // the group's rows from the ring, as f16 (they wrap around the ring's end at most once a group)
        for (int side = 0; side < 2; ++side) {
            ggml_tensor * ring = side == 0 ? l.k_tier[body.src] : l.v_tier[body.src];
            auto & out = side == 0 ? kh : vh;
            const size_t rb = ring->nb[1];
            const int64_t n_el = ring->ne[0];
            GGML_ASSERT(n_el == (int64_t) H*D);
            out.resize((size_t) ng*G*n_el);
            raw.resize(rb);
            f32.resize(n_el);
            const auto * tt = ggml_get_type_traits(ring->type);
            for (uint32_t j = 0; j < ng*G; ++j) {
                const llama_pos p = (llama_pos) (body.start + g0*G + j);
                ggml_backend_tensor_get(ring, raw.data(), (size_t) (p % r.ring)*rb, rb);
                if (ring->type == GGML_TYPE_F16) {
                    memcpy(out.data() + (size_t) j*n_el, raw.data(), rb);
                } else {
                    GGML_ASSERT(tt->to_float != nullptr);
                    tt->to_float(raw.data(), f32.data(), n_el);
                    ggml_fp32_to_fp16_row(f32.data(), out.data() + (size_t) j*n_el, n_el);
                }
            }
        }
        recs.resize((size_t) ng*H*lay.bytes);
        std::atomic<uint32_t> next { 0 };
        auto run = [&](int ti) {
            for (uint32_t job; (job = next.fetch_add(1)) < ng*H; ) {
                const uint32_t g = job / H, h = job % H;
                const size_t off = (size_t) g*G*H*D + (size_t) h*D;
                sj_kvarn_seal_group(&lay, (const uint16_t *) kh.data() + off, (const uint16_t *) vh.data() + off, (size_t) H*D,
                        body.iters, recs.data() + (size_t) job*lay.bytes, work[ti].data());
            }
        };
        std::vector<std::thread> th;
        for (int ti = 1; ti < n_threads; ++ti) {
            th.emplace_back(run, ti);
        }
        run(0);
        for (auto & x : th) {
            x.join();
        }
        ggml_backend_tensor_set(l.body, recs.data(), (size_t) g0*H*lay.bytes, recs.size());
    }
    body.sealed = g1;
    body.n_sealed += ng;
    body.seal_ms += (ggml_time_us() - t0) / 1000.0;
    if (body.n_sealed == ng || (body.n_sealed / 64) != ((body.n_sealed - ng) / 64)) {
        LLAMA_LOG_INFO("%s: sealed blocks: %u groups sealed (words %u to %u), %.1f ms a group so far\n", __func__,
            body.sealed, body.start, body.start + body.sealed*G - 1, body.seal_ms / body.n_sealed);
    }
}

void llama_kv_cache::split_refresh() {
    if (split_hot == 0) {
        return;
    }
    std::vector<uint8_t> buf;
    for (const auto & l : layers) {
        for (auto [src, dst] : { std::make_pair(l.k, l.k_hot), std::make_pair(l.v, l.v_hot) }) {
            if (src == nullptr || dst == nullptr) {
                continue;
            }
            const size_t n = src->nb[1]*split_hot;
            buf.resize(n);
            ggml_backend_tensor_get(src, buf.data(), 0, n);
            ggml_backend_tensor_set(dst, buf.data(), 0, n);
        }
    }
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    split_mark_write(split_writing, this, layers[ikv].hot_stale, layers[ikv].k_hot != nullptr || !layers[ikv].k_tier.empty(), il); // Lamplight 0036, 0039

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    split_mark_write(split_writing, this, layers[ikv].hot_stale, layers[ikv].v_hot != nullptr || !layers[ikv].v_tier.empty(), il); // Lamplight 0036, 0039

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // Lamplight 0026: a position mask: per stream the query rows' positions, then the cells' positions, INT32_MAX
    // for a cell hidden from the stream (padding, empty, another chat), with the same rules as 0025 below
    if (attn_mask.raw && attn_mask.raw->type == GGML_TYPE_I32) {
        if (attn_mask.raw->buffer == nullptr) {
            return;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.raw->buffer));
        GGML_ASSERT(causal_attn);

        const int64_t n_kv_m = ((const int32_t *) attn_mask.raw->op_params)[0];
        const int64_t n_tps  = ((const int32_t *) attn_mask.raw->op_params)[1];
        const int64_t ns     = attn_mask.raw->ne[3];
        GGML_ASSERT(ns*n_tps == (int64_t) ubatch->n_tokens);

        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        int32_t * data = (int32_t *) attn_mask.raw->data;

        uint32_t seq_first[LLAMA_MAX_SEQ];
        std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            seq_first[ubatch->seq_id[i][0]] = std::min(seq_first[ubatch->seq_id[i][0]], i);
        }

        for (int64_t s = 0; s < ns; ++s) {
            int32_t * qp = data + s*(n_tps + n_kv_m);
            int32_t * kp = qp + n_tps;

            const llama_seq_id seq_id = ubatch->seq_id[s*n_tps][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const uint32_t i  = s*n_tps + ii;
                GGML_ASSERT(ubatch->n_seq_id[i] == 1 && ubatch->seq_id[i][0] == seq_id);
                const uint32_t iq = attn_mask.block_uniform ? seq_first[seq_id] : i;
                qp[ii] = ubatch->pos[iq];
            }
            for (int64_t c = 0; c < n_kv_m; ++c) {
                const int32_t j = rows ? rows[s*n_kv_m + c] : (int32_t) c;
                const bool hide = j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id);
                kp[c] = hide ? INT32_MAX : cells.pos_get(j);
            }
        }
        return;
    }

    // Lamplight 0025: the mask is made in the graph, only its small inputs are filled here, with the same rules as
    // set_input_attn_mask_impl: a cell is hidden from a stream when it is padding, empty or not of the stream's chat
    // (its position becomes 1e9, later than any word), every other cell gives its position; the graph then hides later
    // cells (causal) and cells outside the window (standard SWA). Only built for one chat per stream, causal, no ALiBi,
    // no 2-D positions, so those branches aren't needed (see kq_mask_can_build in llama-graph.cpp).
    if (attn_mask.kv_pos) {
        if (attn_mask.kv_pos->buffer == nullptr || attn_mask.raw == nullptr || attn_mask.raw->buffer == nullptr) {
            return;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.kv_pos->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.q_pos->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.q_rows->buffer));
        GGML_ASSERT(causal_attn);

        const int64_t n_kv_m = attn_mask.kv_pos->ne[0];
        const int64_t ns     = attn_mask.kv_pos->ne[3];
        const int64_t n_tps  = attn_mask.q_pos->ne[1];
        GGML_ASSERT(ns*n_tps == (int64_t) ubatch->n_tokens);

        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        float   * kp = (float   *) attn_mask.kv_pos->data;
        float   * qp = (float   *) attn_mask.q_pos->data;
        int64_t * qr = (int64_t *) attn_mask.q_rows->data;

        uint32_t seq_first[LLAMA_MAX_SEQ];
        std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            seq_first[ubatch->seq_id[i][0]] = std::min(seq_first[ubatch->seq_id[i][0]], i);
        }

        for (int64_t s = 0; s < ns; ++s) {
            const llama_seq_id seq_id = ubatch->seq_id[s*n_tps][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            for (int64_t c = 0; c < n_kv_m; ++c) {
                const int32_t j = rows ? rows[s*n_kv_m + c] : (int32_t) c;
                const bool hide = j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id);
                kp[s*n_kv_m + c] = hide ? 1e9f : (float) cells.pos_get(j);
            }
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const uint32_t i  = s*n_tps + ii;
                GGML_ASSERT(ubatch->n_seq_id[i] == 1 && ubatch->seq_id[i][0] == seq_id);
                const uint32_t iq = attn_mask.block_uniform ? seq_first[seq_id] : i;
                qp[s*n_tps + ii] = (float) ubatch->pos[iq];
            }
        }
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            qr[ii] = ii;
        }
        return;
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

// Lamplight 0260: tree rounds, after FLYX's tree verification (enwove/flyx, Apache-2.0, docs/design/tree-verification.md):
// row i of a round attends to the committed context, its ancestors and itself. The plain pass already hid deeper rows
// (later positions); this hides the round's rows at the same or a shallower depth that aren't ancestors.
void llama_kv_cache::set_input_tree_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    if (!ubatch->tree_up) {
        return;
    }
    if (attn_mask.kv_pos || (attn_mask.raw && attn_mask.raw->type == GGML_TYPE_I32)) {
        GGML_ABORT("tree round with a position-made mask, see kq_mask_can_build in llama-graph.cpp");
    }
    if (!attn_mask.raw || !attn_mask.raw->buffer) {
        return;
    }
    ggml_tensor * dst = attn_mask.raw;
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!attn_mask.block_uniform);

    const int64_t n_kv = dst->ne[0];
    const int32_t * rows_all = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;
    // the mask's groups of queries, each with its own columns: one a stream, or (compact rows) one a sequence
    const uint32_t n_group = attn_mask.rows ? attn_mask.rows->ne[1] : sinfo.n_stream();
    const uint32_t n_tpg   = ubatch->n_tokens/n_group;

    const auto cell_of = [&](uint32_t i) { return sinfo.idxs[i/sinfo.size()][i%sinfo.size()]; };

    for (uint32_t g = 0; g < n_group; ++g) {
        const int32_t * rows = rows_all ? rows_all + g*n_kv : nullptr;

        // the mask column of each cell of an open tree round, -1 if none (Lamplight 0412: rows of earlier batches too)
        std::unordered_map<uint32_t, int64_t> col_of;
        std::map<llama_seq_id, const tree_round *> open;
        for (uint32_t i = g*n_tpg; i < (g + 1)*n_tpg; ++i) {
            if (ubatch->tree_up[i] == 0) {
                continue;
            }
            const auto * round = tree_round_get(ubatch->seq_id[i][0]);
            GGML_ASSERT(round);
            if (open.emplace(ubatch->seq_id[i][0], round).second) {
                for (const uint32_t c : round->cells) {
                    col_of[c] = -1;
                }
            }
        }
        if (col_of.empty()) {
            continue;
        }
        if (rows) {
            for (int64_t c = 0; c < n_kv; ++c) {
                auto it = rows[c] >= 0 ? col_of.find((uint32_t) rows[c]) : col_of.end();
                if (it != col_of.end()) {
                    it->second = c;
                }
            }
        } else {
            for (auto & [idx, c] : col_of) {
                c = idx < n_kv ? (int64_t) idx : -1;
            }
        }

        std::vector<uint8_t> anc;
        for (uint32_t i = g*n_tpg; i < (g + 1)*n_tpg; ++i) {
            if (ubatch->tree_up[i] == 0 || ubatch->tree_up[i] == -1) {
                continue; // the root reads what any row at its position reads
            }
            const tree_round & round = *open[ubatch->seq_id[i][0]];
            anc.assign(round.cells.size(), 0);
            const int32_t self = round.find(cell_of(i));
            GGML_ASSERT(self > 0);
            for (int32_t a = self; a >= 0; a = round.parent[a]) {
                anc[a] = 1;
            }
            const uint64_t idst = (uint64_t) n_kv*i;
            for (size_t m = 1; m < round.cells.size(); ++m) {
                const int64_t c = anc[m] ? -1 : col_of[round.cells[m]];
                if (c < 0) {
                    continue;
                }
                if (dst->type == GGML_TYPE_F16) {
                    ((ggml_fp16_t *) dst->data)[idst + c] = ggml_fp32_to_fp16(-INFINITY);
                } else {
                    ((float *) dst->data)[idst + c] = -INFINITY;
                }
            }
        }
    }
}

const char * llama_kv_cache::tree_unsupported() const {
    if (other) {
        return "a chat memory that shares its cells";
    }
    if (!tiers.empty()) {
        return "chat memory tiers (LLAMA_KV_TIERS)";
    }
    if (hparams.use_alibi) {
        return "ALiBi";
    }
    return nullptr;
}

bool llama_kv_cache::tree_commit(llama_seq_id seq_id, const int32_t * keep, int32_t n_keep) {
    auto it = tree_rounds.find(seq_id);
    if (it == tree_rounds.end()) {
        return other != nullptr; // a sharing cache follows its owner
    }
    const auto & tc = it->second.cells;
    std::vector<uint8_t> kept(tc.size(), 0);
    for (int32_t k = 0; k < n_keep; ++k) {
        if (keep[k] < 0 || (size_t) keep[k] >= tc.size() || (k > 0 && keep[k] <= keep[k - 1])) {
            LLAMA_LOG_ERROR("%s: bad kept row %d\n", __func__, keep[k]);
            return false;
        }
        kept[keep[k]] = 1;
    }
    // the dropped rows' cells are freed, but the head stays after the round: words written next go after the kept
    // path, so the cells keep the positions' order (an attention sum adds its cells in cell order), until the cache
    // wraps around and fills the holes
    auto & cells = v_cells[it->second.strm];
    for (size_t k = 0; k < tc.size(); ++k) {
        const uint32_t idx = tc[k];
        if (kept[k] || cells.is_empty(idx) || !cells.seq_has(idx, seq_id)) {
            continue;
        }
        cells.seq_rm(idx, seq_id);
    }
    tree_rounds.erase(it);
    return true;
}

const llama_kv_cache::tree_round * llama_kv_cache::tree_round_get(llama_seq_id seq_id) const {
    auto it = tree_rounds.find(seq_id);
    return it == tree_rounds.end() ? nullptr : &it->second;
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        // Lamplight 0412: a guess of a tree round reads its ancestors, then the words before the round's root. Its
        // siblings share its position, so the cells cannot tell them apart
        if (ubatch.tree_up && ubatch.tree_up[i] != 0 && ubatch.tree_up[i] != -1) {
            const auto * round = tree_round_get(seq_id);
            GGML_ASSERT(round && "a tree row without its round");
            const auto & cells = v_cells[round->strm];
            // this ubatch's rows are the round's last ones: count back from the sequence's last row
            uint32_t later = 0;
            for (uint32_t j = i + 1; j < n_tokens && ubatch.seq_id[j][0] == seq_id; ++j) {
                ++later;
            }
            int32_t a = (int32_t) round->cells.size() - 1 - (int32_t) later;
            GGML_ASSERT(a > 0);
            for (uint32_t back = 1; back <= n; ++back) {
                llama_token & dst = res[i*n + (n - back)];
                if (a > 0) {
                    a   = round->parent[a];
                    dst = cells.ext_get(round->cells[a]).tok;
                    continue;
                }
                // a is the root: every cell before it is on every branch
                const llama_pos p = ubatch.pos[i] - (llama_pos) back;
                if (p >= 0) {
                    dst = cells.seq_pos_tok_le(seq_id, p);
                }
            }
            continue;
        }

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && k->type != GGML_TYPE_F8_E4M3 && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    strata_mark_stale(); // Lamplight 0252: the shift turns K in RAM only

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        // Lamplight 0049: only the chat's cells turn; the lent tail holds experts
        ggml_tensor * k     = layer.k;
        ggml_tensor * shift = inp->k_shift;
        if (tail_lim > 0 && tail_lim < get_size()) {
            k     = ggml_view_2d(ctx, layer.k, layer.k->ne[0], tail_lim, layer.k->nb[1], 0);
            shift = ggml_view_1d(ctx, inp->k_shift, tail_lim, 0);
        }
        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        if (grow_cb) { // Lamplight 0634: room for the saved chat beside the others, before it asks for cells
            uint32_t n_others = 0;
            for (uint32_t i = 0; seq_id != -1 && i < v_cells[strm].size(); ++i) {
                n_others += !v_cells[strm].is_empty(i) && !(v_cells[strm].seq_has(i, seq_id) && v_cells[strm].seq_count(i) == 1);
            }
            if (n_others + cell_count > get_size()) {
                grow_cb(n_others + cell_count);
            }
        }

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }

    split_refresh(); // Lamplight 0036
    strata_refresh(); // Lamplight 0252
    tiers_forget(0, -1); // Lamplight 0039: a loaded chat is read from the main cache until new words are written
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            while (sinfo.empty() && tail_grow(tail_lim + std::max(cell_count, tail_step))) { // Lamplight 0049
                sinfo = find_slot(ubatch, false);
            }
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        tail_grow(cell_count); // Lamplight 0049: the cells go in from 0

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            llama_clear_tensor_data(k, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_clear_tensor_data(k, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                llama_clear_tensor_data(v, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    llama_clear_tensor_data(v, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    llama_clear_tensor_data(v, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        llama_clear_tensor_data(v, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

// Lamplight 0049 (LLAMA_MOE_CACHE_TAIL)

const char * llama_kv_cache::tail_refuse() const {
    bool v_rows = true;
    for (const auto & l : layers) {
        if (l.k == nullptr || l.k_hot != nullptr || !l.k_tier.empty()) {
            v_rows = false;
        }
    }
    return n_stream > 1 || n_seq_max > 1 ? "it works with one chat at a time (-np 1)" :
        tail_share ? "this cache shares cells or tensors with another" : is_indexer ? "indexer caches stay as they are" :
        swa_type != LLAMA_SWA_TYPE_NONE ? "sliding-window caches are small already" : hparams.is_mla() ? "MLA brains keep a different cache" :
        split_hot > 0 || !tiers.empty() || !v_rows ? "not together with LLAMA_KV_SPLIT or LLAMA_KV_TIERS" :
        layers.empty() ? "no layer keeps chat memory" : nullptr;
}

std::vector<ggml_tensor *> llama_kv_cache::tail_tensors() const {
    std::vector<ggml_tensor *> res;
    for (const auto & l : layers) {
        res.push_back(l.k);
        if (l.v != nullptr && !v_trans) {
            res.push_back(l.v); // a transposed V keeps a cell's values apart, one per row of the tensor
        }
    }
    return res;
}

void llama_kv_cache::tail_lend(uint32_t keep, uint32_t step, tail_hooks hooks) {
    tail_keep = std::min(get_size(), GGML_PAD(std::max<uint32_t>(keep, 256), 256u));
    tail_step = GGML_PAD(std::max<uint32_t>(step, 256), 256u);
    tail_cb   = std::move(hooks);
    uint32_t used = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        used = std::max(used, v_cells[s].used_max_p1());
    }
    tail_lim = std::max(tail_keep, std::min(get_size(), GGML_PAD(used, 256u)));
}

bool llama_kv_cache::tail_grow(uint32_t need) {
    if (tail_lim == 0 || tail_lim >= get_size() || need <= tail_lim) {
        return false;
    }
    const uint32_t to = std::min(get_size(), GGML_PAD(need, 256u));
    LLAMA_LOG_INFO("%s: chat memory takes back cells %u to %u from the MoE cache (%u of %u now the chat's)\n", __func__,
            tail_lim, to, to, get_size());
    if (tail_cb.take) {
        tail_cb.take(tail_lim, to);
    }
    tail_lim = to;
    return true;
}

// Lamplight 0634 chat-grow (LLAMA_KV_GROW=1)

const char * llama_kv_cache::grow_refuse(uint32_t n_max) const {
    if (n_stream > 1) {
        return "each chat has a part of its own (it needs one shared chat memory, -kvu)";
    }
    if (v_trans) {
        return "it needs flash attention";
    }
    if (tail_share) {
        return "its cells or tensors are shared with another chat memory";
    }
    if (split_hot > 0 || !tiers.empty() || body_on() || strata_on() || tail_lim > 0) {
        return "not together with LLAMA_KV_SPLIT, LLAMA_KV_TIERS, LLAMA_KV_SINK, LLAMA_KV_BODY, LLAMA_KV_STRATA or LLAMA_MOE_CACHE_TAIL";
    }
    for (const auto & l : layers) {
        for (const ggml_tensor * t : { l.k, l.v }) {
            if (t == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft); dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
                return "not with split mode tensor";
            }
            ggml_tensor big = *t; // 0524's check, at the biggest size
            big.ne[1] = n_max;
            big.nb[2] = big.nb[1]*n_max;
            big.nb[3] = big.nb[2];
            if (!kv_can_store(&big, buft)) {
                return "the card can't hold a layer of the biggest chat in one tensor";
            }
        }
    }
    return nullptr;
}

uint32_t llama_kv_cache::grow_used() const {
    return v_cells[0].get_used();
}

uint32_t llama_kv_cache::grow_last() const {
    return v_cells[0].used_max_p1();
}

size_t llama_kv_cache::grow_bytes(uint32_t n) const {
    size_t res  = 0;
    size_t read = 0;
    for (const auto & l : layers) {
        size_t as_f16 = 0;
        for (const ggml_tensor * t : { l.k, l.v }) {
            if (t == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            res += t->nb[1]*(size_t) n;
            if (ggml_is_quantized(t->type)) {
                as_f16 += (size_t) t->ne[0]*n*sizeof(ggml_fp16_t);
            }
        }
        read = std::max(read, as_f16);
    }
    return res + read;
}

bool llama_kv_cache::grow_to(uint32_t n) {
    const uint32_t n_old = get_size();
    if (n == n_old) {
        return true;
    }
    auto & cells = v_cells[0];
    const uint32_t n_keep = cells.used_max_p1();
    if (n < n_keep || ctxs_bufs.no_alloc) {
        return false;
    }

    // one buffer per layer, so the card holds the old and the new rows of one layer at a time, not of all of them. The
    // first time they come out of the one buffer they were made in, which goes at the end
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> made(layers.size());
    const bool own = grow_own;
    GGML_ASSERT(!own || ctxs_bufs.bufs.size() == layers.size());

    auto move_layer = [&](size_t i, uint32_t to) -> bool {
        kv_layer & l = layers[i];
        ggml_init_params params = {
            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx { ggml_init(params) };
        ggml_context_ptr tmp { ggml_init(params) };
        if (!ctx || !tmp) {
            return false;
        }
        ggml_tensor * now[2] = { l.k, l.v };
        ggml_tensor * big[2] = { nullptr, nullptr };
        for (int j = 0; j < 2; ++j) {
            if (now[j] != nullptr) {
                big[j] = ggml_new_tensor_3d(ctx.get(), now[j]->type, now[j]->ne[0], to, 1);
                ggml_set_name(big[j], now[j]->name);
            }
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(l.k->buffer)) };
        if (!buf) {
            return false;
        }
        ggml_backend_buffer_clear(buf.get(), 0); // no NaNs in the padding
        ggml_tensor * view[2] = { nullptr, nullptr };
        for (int j = 0; j < 2; ++j) {
            if (now[j] == nullptr) {
                continue;
            }
            view[j] = ggml_view_2d(ctx.get(), big[j], big[j]->ne[0], to, big[j]->nb[1], 0);
            GGML_ASSERT(ggml_backend_view_init(view[j]) == GGML_STATUS_SUCCESS);
            if (n_keep > 0) {
                ggml_tensor * a = ggml_view_2d(tmp.get(), now[j], now[j]->ne[0], n_keep, now[j]->nb[1], 0);
                ggml_tensor * b = ggml_view_2d(tmp.get(), big[j], big[j]->ne[0], n_keep, big[j]->nb[1], 0);
                GGML_ASSERT(ggml_backend_view_init(a) == GGML_STATUS_SUCCESS);
                GGML_ASSERT(ggml_backend_view_init(b) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_copy(a, b);
            }
        }
        l.k = big[0];
        l.v = big[1];
        l.k_stream[0] = view[0];
        l.v_stream[0] = view[1];
        auto & at = own ? ctxs_bufs.bufs[i] : made[i];
        at = { std::move(ctx), std::move(buf) }; // the layer's old rows go here
        return true;
    };

    const std::vector<kv_layer> before = own ? std::vector<kv_layer>() : layers;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (move_layer(i, n)) {
            continue;
        }
        LLAMA_LOG_WARN("%s: no room for %u cells (layer %zu of %zu); back to %u\n", __func__, n, i, layers.size(), n_old);
        if (!own) {
            layers = before; // still in the buffer they were made in
            return false;
        }
        for (size_t j = i; j-- > 0; ) {
            if (!move_layer(j, n_old)) {
                throw std::runtime_error("the chat memory couldn't go back to its size");
            }
        }
        return false;
    }
    if (!own) {
        ctxs_bufs.bufs = std::move(made);
        grow_own = true;
    }

    cells.resize_keep(n);
    if (v_heads[0] >= n) {
        v_heads[0] = 0;
    }
    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

uint32_t llama_kv_cache_context::get_n_swa() const {
    return kv->get_n_swa();
}

llama_swa_type llama_kv_cache_context::get_swa_type() const {
    return kv->get_swa_type();
}

bool llama_kv_cache_context::get_has_ext_2d() const {
    return kv->get_has_ext_2d();
}

bool llama_kv_cache::get_has_ext_2d() const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->get_has_ext_2d();
    }
    for (const auto & cells : v_cells) {
        if (cells.get_has_ext_2d()) {
            return true;
        }
    }
    return false;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

// Lamplight 0036
uint32_t llama_kv_cache_context::get_split_hot() const { return kv->get_split_hot(); }
bool llama_kv_cache_context::has_split(int32_t il) const { return kv->has_split(il); }
bool llama_kv_cache_context::split_hot_used() const { return kv->split_hot_used(sinfos[i_cur]); }
void llama_kv_cache_context::split_write_begin() const { kv->split_write_begin(); }
bool llama_kv_cache_context::split_first(int mode) const { return kv->split_first(mode); }
void llama_kv_cache_context::split_write_end() const { kv->split_write_end(); }
ggml_tensor * llama_kv_cache_context::get_k_hot(ggml_context * ctx, int32_t il, uint32_t n) const { return kv->get_k_hot(ctx, il, n); }
ggml_tensor * llama_kv_cache_context::get_v_hot(ggml_context * ctx, int32_t il, uint32_t n) const { return kv->get_v_hot(ctx, il, n); }
ggml_tensor * llama_kv_cache_context::cpy_k_hot(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * idxs_hot, int32_t il) const {
    return kv->cpy_k_hot(ctx, k_cur, idxs_hot, il);
}
ggml_tensor * llama_kv_cache_context::cpy_v_hot(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * idxs_hot, int32_t il) const {
    return kv->cpy_v_hot(ctx, v_cur, idxs_hot, il);
}
ggml_tensor * llama_kv_cache_context::build_input_idxs_hot(ggml_context * ctx, const llama_ubatch & ubatch) const {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ubatch.n_tokens);
    ggml_set_input(t);
    ggml_set_name(t, "attn_inp_kv_idxs_hot");
    return t;
}
void llama_kv_cache_context::set_input_idxs_hot(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_idxs_hot(dst, ubatch, sinfos[i_cur]);
}
void llama_kv_cache_context::set_input_strata_prio(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_strata_prio(dst, ubatch, sinfos[i_cur], n_kv);
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
    if (ubatch->tree_up) {
        kv->set_input_tree_mask(attn_mask, ubatch, sinfos[i_cur]); // Lamplight 0260
    }
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
