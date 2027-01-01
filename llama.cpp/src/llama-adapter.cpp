#include "llama-adapter.h"
#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <map>
#include <cassert>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

bool llama_adapter_cvec::active(int il) const {
    const int p = il + 1;
    return tensor_for(il) != nullptr || (gate_on && p >= 0 && (size_t) p < gate_scale.size() && gate_scale[p] != 0.0f);
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il, ggml_tensor ** c_out,
                                          ggml_tensor * latch, int32_t per, int32_t lstate) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return gate_apply(ctx, cur, il, c_out, latch, per, lstate); // Lamplight 0329
}

// Lamplight 0329 refusal-dial: c = x.r for every row x of cur (each token, and each copy of a wide residual);
// where c > 0 (or always, ungated) x -= scale * c * r. Nothing is added to the graph where the place is off,
// so with the dial off the graph and the words are exactly as before.
// Lamplight 0440 refusal-gate-threshold: with a threshold t at the place, x -= scale * (c - t) * r where c > t, or
// with whole, x -= scale * c * r where c > t. A row whose c stays at or below t gets x - 0 = x, so it is exactly what it
// was without the gate.
ggml_tensor * llama_adapter_cvec::gate_apply(ggml_context * ctx, ggml_tensor * cur, int il, ggml_tensor ** c_out,
                                            ggml_tensor * latch, int32_t per, int32_t lstate) const {
    if (c_out) {
        *c_out = nullptr;
    }
    const int p = il + 1;
    if (!gate_on || p < 0 || (size_t) p >= gate_scale.size() || gate_scale[p] == 0.0f || cur->type != GGML_TYPE_F32) {
        return cur;
    }
    const int64_t ne[4] = { cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3] };
    if (ne[0] != gate_dir[p]->ne[0]) {
        return cur;
    }

    // Lamplight 0580 refusal-latch-lean: with the latch cut and no latched token in this ubatch (lstate 0), a place that
    // never decides (threshold 1e30) adds nothing at all, and a deciding place only works out the lean to count it;
    // x is returned untouched, so the graph is the stock graph plus a few dot products. With every token latched
    // (lstate 2) the gate is 0329's, with no mask, and the lean is not read back (nothing left to decide).
    if (gate_latch && lstate == 0 && gate_never((size_t) p)) {
        return cur;
    }

    ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur);
    x = ggml_reshape_2d(ctx, x, ne[0], ggml_nelements(x) / ne[0]);

    ggml_tensor * c = ggml_mul_mat(ctx, gate_dir[p], x); // [1, rows]
    ggml_prec_set_acc(c, GGML_PREC_F32);
    if (c_out && !(gate_latch && (lstate == 2 || gate_never((size_t) p)))) {
        *c_out = c;
    }
    ggml_tensor * m = c;
    if (gate_latch && lstate == 0) {
        return cur; // Lamplight 0580: counted only
    } else if (gate_latch && lstate == 2) {
        m = ggml_relu(ctx, c); // Lamplight 0580: every row latched
    } else if (gate_latch) {
        // Lamplight 0449 refusal-gate-latch: only latched sequences' rows (mask 1) get the 0329 gate; the rest get
        // x - 0 = x. Without a mask (rows that do not map to tokens) nothing is changed here.
        if (latch == nullptr || per <= 0 || c->ne[1] % per != 0 || latch->ne[1] * per != c->ne[1]) {
            return cur;
        }
        m = ggml_reshape_2d(ctx, ggml_relu(ctx, c), per, c->ne[1] / per);
        m = ggml_reshape_2d(ctx, ggml_mul(ctx, m, latch), 1, c->ne[1]);
    } else if (gate_gated) {
        const float t = gate_threshold((size_t) p);
        if (gate_whole && t != 0.0f) {
            m = ggml_mul(ctx, c, ggml_step(ctx, ggml_scale_bias(ctx, c, 1.0f, -t))); // c where c > t, else 0
        } else {
            if (t != 0.0f) {
                m = ggml_scale_bias(ctx, m, 1.0f, -t); // c - t
            }
            m = ggml_relu(ctx, m); // (t = 0: whole and above are the same)
        }
    }
    ggml_tensor * d = ggml_mul(ctx, ggml_repeat(ctx, gate_dir_s[p], x), m);
    x = ggml_sub(ctx, x, d);

    return ggml_reshape_4d(ctx, x, ne[0], ne[1], ne[2], ne[3]);
}

void llama_adapter_cvec::gate_set_seq_latched(llama_seq_id seq, bool latched) {
    if (seq < 0) {
        gate_latched.clear();
    } else if (latched) {
        gate_latched.insert(seq);
    } else {
        gate_latched.erase(seq);
    }
}

bool llama_adapter_cvec::gate_set_thresholds(const float * thr, size_t n_place, bool whole) {
    if (!gate_on) {
        return thr == nullptr;
    }
    std::vector<float> t(gate_scale.size(), 0.0f);
    if (thr != nullptr) {
        if (n_place != gate_scale.size()) {
            LLAMA_LOG_ERROR("%s: %zu thresholds for %zu places\n", __func__, n_place, gate_scale.size());
            return false;
        }
        for (size_t p = 0; p < n_place; p++) {
            if (!std::isfinite(thr[p])) {
                LLAMA_LOG_ERROR("%s: threshold %zu is not a number\n", __func__, p);
                return false;
            }
            t[p] = thr[p];
        }
    }
    gate_thr   = std::move(t);
    gate_whole = whole;
    return true;
}

bool llama_adapter_cvec::gate_init(const llama_model & model, size_t n_place) {
    const auto & hparams = model.hparams;
    const int n_layer = (int) hparams.n_layer();

    gate_dir.clear();
    gate_dir_s.clear();
    gate_ctxs.clear();
    gate_bufs.clear();

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    for (size_t p = 0; p < n_place; p++) {
        // the word lookup goes with layer 0, the MTP layer with the last main layer
        const int il = std::max(0, std::min((int) p - 1, n_layer - 1));
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*n_place*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                LLAMA_LOG_ERROR("%s: failed to allocate context for the refusal dial\n", __func__);
                return false;
            }
            it = ctx_map.emplace(buft, ctx).first;
            gate_ctxs.emplace_back(ctx);
        }
        gate_dir  .push_back(ggml_new_tensor_1d(it->second, GGML_TYPE_F32, hparams.n_embd));
        gate_dir_s.push_back(ggml_new_tensor_1d(it->second, GGML_TYPE_F32, hparams.n_embd));
    }

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for the refusal dial\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        gate_bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::gate_set(
        const llama_model & model,
        const float * dirs,
        const float * scales,
        size_t n_place,
        int32_t n_embd,
        bool gated) {
    const auto & hparams = model.hparams;

    if (dirs == nullptr) {
        gate_on = false;
        gate_scale.clear();
        return true;
    }
    if (n_embd != (int) hparams.n_embd || scales == nullptr || n_place == 0 || n_place > hparams.n_layer() + 2) {
        LLAMA_LOG_ERROR("%s: refusal dial does not fit the model (n_embd %d, places %zu)\n", __func__, n_embd, n_place);
        return false;
    }

    if (gate_dir.size() != n_place) {
        if (!gate_init(model, n_place)) {
            gate_on = false;
            gate_scale.clear();
            return false;
        }
    }

    std::vector<float> scale(n_place, 0.0f);
    std::vector<float> r(n_embd), rs(n_embd);
    for (size_t p = 0; p < n_place; p++) {
        const float * src = dirs + (size_t) n_embd * p;
        double nn = 0.0;
        for (int j = 0; j < n_embd; j++) {
            nn += (double) src[j] * src[j];
        }
        const float s = scales[p];
        if (!(nn > 0.0) || !std::isfinite(nn) || !std::isfinite(s) || s == 0.0f) {
            continue; // nothing at this place
        }
        const double inv = 1.0 / std::sqrt(nn);
        for (int j = 0; j < n_embd; j++) {
            r[j]  = (float) (src[j] * inv);
            rs[j] = r[j] * s;
        }
        ggml_backend_tensor_set(gate_dir[p],   r.data(),  0, n_embd * sizeof(float));
        ggml_backend_tensor_set(gate_dir_s[p], rs.data(), 0, n_embd * sizeof(float));
        scale[p] = s;
    }

    gate_scale = std::move(scale);
    gate_thr.assign(gate_scale.size(), 0.0f); // Lamplight 0440
    gate_whole = false;
    gate_latch = false; // Lamplight 0449
    gate_latched.clear();
    gate_gated = gated;
    gate_on    = true;

    return true;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// emask

ggml_tensor * llama_adapter_emask::tensor_for(int il) const {
    if (!active || il < 0 || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

bool llama_adapter_emask::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }

        ggml_init_params params = {
            /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };

        ggml_context * ctx = ggml_init(params);
        if (ctx) {
            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
        }

        return ctx;
    };

    tensors.reserve(hparams.n_layer());
    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for expert mask\n", __func__);
            return false;
        }
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_expert));
    }

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for expert mask\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_emask::apply(const llama_model & model, const uint8_t * keep, size_t len) {
    const auto & hparams = model.hparams;

    if (keep == nullptr) {
        active = false;
        return true;
    }

    const size_t n_expert = hparams.n_expert;
    const size_t n_layer  = hparams.n_layer();

    if (n_expert == 0) {
        LLAMA_LOG_ERROR("%s: the model has no experts\n", __func__);
        return false;
    }

    if (hparams.n_expert_varies()) {
        // Lamplight 0312: the mask is n_layer x n_expert, one count for every layer
        LLAMA_LOG_ERROR("%s: this brain's layers have different expert counts (a cut brain); not supported yet\n", __func__);
        return false;
    }

    if (len != n_layer*n_expert) {
        LLAMA_LOG_ERROR("%s: expert mask has %zu values, expected %zu (n_layer x n_expert)\n", __func__, len, n_layer*n_expert);
        return false;
    }

    for (size_t il = 0; il < n_layer; il++) {
        size_t n_keep = 0;
        for (size_t e = 0; e < n_expert; e++) {
            n_keep += keep[il*n_expert + e] != 0;
        }
        if (n_keep < hparams.n_expert_used(il)) {
            LLAMA_LOG_ERROR("%s: layer %zu keeps %zu experts, it needs at least %u\n", __func__, il, n_keep, hparams.n_expert_used(il));
            return false;
        }
    }

    if (tensors.empty() && !init(model)) {
        return false;
    }

    std::vector<float> row(n_expert);
    for (size_t il = 0; il < n_layer; il++) {
        for (size_t e = 0; e < n_expert; e++) {
            row[e] = keep[il*n_expert + e] ? 0.0f : -INFINITY;
        }
        ggml_backend_tensor_set(tensors[il], row.data(), 0, n_expert*sizeof(float));
    }

    active = true;

    return true;
}

// dials

bool llama_adapter_dials::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(attn.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }

        ggml_init_params params = {
            /*.mem_size   =*/ 4*hparams.n_layer()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };

        ggml_context * ctx = ggml_init(params);
        if (ctx) {
            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
        }

        return ctx;
    };

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for the dials\n", __func__);
            return false;
        }
        expert.push_back(hparams.n_expert > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, hparams.n_expert, 1) : nullptr);
        head  .push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, std::max<uint32_t>(1, hparams.n_head(il)), 1));
        attn  .push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
        ffn   .push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    }

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for the dials\n", __func__);
            return false;
        }
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_dials::apply(const llama_model & model, const struct llama_dial * dials, size_t n) {
    const auto & hparams = model.hparams;

    const size_t n_layer  = hparams.n_layer();
    const size_t n_expert = hparams.n_expert;

    if (dials != nullptr && n > 0 && hparams.n_expert_varies()) {
        // Lamplight 0312: expert dials are sized by one expert count for every layer
        LLAMA_LOG_ERROR("%s: this brain's layers have different expert counts (a cut brain); not supported yet\n", __func__);
        return false;
    }

    if (dials == nullptr || n == 0) {
        on_expert.assign(n_layer, 0);
        on_head  .assign(n_layer, 0);
        on_attn  .assign(n_layer, 0);
        on_ffn   .assign(n_layer, 0);
        return true;
    }

    for (size_t i = 0; i < n; i++) {
        const auto & d = dials[i];
        if (d.layer < 0 || (size_t) d.layer >= n_layer || !std::isfinite(d.scale)) {
            LLAMA_LOG_ERROR("%s: dial %zu: bad layer or scale\n", __func__, i);
            return false;
        }
        if (d.kind == LLAMA_DIAL_EXPERT && (d.index < 0 || (size_t) d.index >= n_expert)) {
            LLAMA_LOG_ERROR("%s: dial %zu: the model has no expert %d\n", __func__, i, d.index);
            return false;
        }
        if (d.kind == LLAMA_DIAL_HEAD && (d.index < 0 || (uint32_t) d.index >= hparams.n_head(d.layer))) {
            LLAMA_LOG_ERROR("%s: dial %zu: layer %d has no head %d\n", __func__, i, d.layer, d.index);
            return false;
        }
        if (d.kind < LLAMA_DIAL_EXPERT || d.kind > LLAMA_DIAL_FFN) {
            LLAMA_LOG_ERROR("%s: dial %zu: unknown kind %d\n", __func__, i, d.kind);
            return false;
        }
    }

    if (attn.empty() && !init(model)) {
        return false;
    }

    std::vector<std::vector<float>> v_expert(n_layer), v_head(n_layer);
    std::vector<float> v_attn(n_layer, 1.0f), v_ffn(n_layer, 1.0f);
    for (size_t il = 0; il < n_layer; il++) {
        v_expert[il].assign(n_expert, 1.0f);
        v_head[il].assign(std::max<uint32_t>(1, hparams.n_head(il)), 1.0f);
    }
    for (size_t i = 0; i < n; i++) {
        const auto & d = dials[i];
        switch (d.kind) {
            case LLAMA_DIAL_EXPERT: v_expert[d.layer][d.index] = d.scale; break;
            case LLAMA_DIAL_HEAD:   v_head  [d.layer][d.index] = d.scale; break;
            case LLAMA_DIAL_ATTN:   v_attn  [d.layer]          = d.scale; break;
            case LLAMA_DIAL_FFN:    v_ffn   [d.layer]          = d.scale; break;
        }
    }

    auto any = [](const std::vector<float> & v) {
        for (float x : v) {
            if (x != 1.0f) {
                return true;
            }
        }
        return false;
    };

    on_expert.assign(n_layer, 0);
    on_head  .assign(n_layer, 0);
    on_attn  .assign(n_layer, 0);
    on_ffn   .assign(n_layer, 0);
    for (size_t il = 0; il < n_layer; il++) {
        if (expert[il] && any(v_expert[il])) {
            ggml_backend_tensor_set(expert[il], v_expert[il].data(), 0, v_expert[il].size()*sizeof(float));
            on_expert[il] = 1;
        }
        if (any(v_head[il])) {
            ggml_backend_tensor_set(head[il], v_head[il].data(), 0, v_head[il].size()*sizeof(float));
            on_head[il] = 1;
        }
        if (v_attn[il] != 1.0f) {
            ggml_backend_tensor_set(attn[il], &v_attn[il], 0, sizeof(float));
            on_attn[il] = 1;
        }
        if (v_ffn[il] != 1.0f) {
            ggml_backend_tensor_set(ffn[il], &v_ffn[il], 0, sizeof(float));
            on_ffn[il] = 1;
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

// Lamplight 0602 lora-expert-card (LLAMA_LORA_EXPERTS_CARD=1, off unless set): the part of a LoRA on experts kept in RAM goes to
// the card of their layer. With the expert cache those experts run on the card, and the scheduler copied the LoRA's six tensors a
// layer from RAM to the card for every step. nullptr = leave the pair where its weight is
static ggml_backend_buffer_type_t llama_lora_expert_card_buft(const llama_model & model, const std::string & name, const ggml_tensor * w) {
    int il = -1;
    if (name.find("_exps.") == std::string::npos || sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0 || il >= (int) model.layers.size() ||
            !ggml_backend_buffer_is_host(w->buffer)) {
        return nullptr;
    }
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return nullptr;
    }
    return ggml_backend_dev_buffer_type(dev);
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    if (!model.trellis.weights.empty() || !model.trellis.bands.empty() || !model.trellis.embed_bands.empty()) {
        throw std::runtime_error("trellis: LoRA adapters are not supported for trellis-coded models");
    }
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // Lamplight 0326: a heal adapter for expert stand-ins
        {
            const int hid = gguf_find_key(gguf_ctx, llm_kv(LLM_KV_ADAPTER_LORA_MOE_HEAL).c_str());
            if (hid >= 0) {
                if (gguf_get_kv_type(gguf_ctx, hid) != GGUF_TYPE_BOOL) {
                    throw std::runtime_error("invalid gguf type for " + llm_kv(LLM_KV_ADAPTER_LORA_MOE_HEAL));
                }
                adapter.moe_heal = gguf_get_val_bool(gguf_ctx, hid);
            }
            if (adapter.moe_heal) {
                if (llama_moe_standin_heal_mode() == 0) {
                    LLAMA_LOG_WARN("%s: !!! heal adapter (adapter.lora.moe_heal): its expert part adds nothing unless LLAMA_MOE_STANDIN_HEAL=1 "
                                   "and LLAMA_MOE_STANDIN are set (Turbo only)\n", __func__);
                } else {
                    LLAMA_LOG_INFO("%s: heal adapter: its expert part adds only where an expert stand-in plays\n", __func__);
                }
            }
        }

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // Lamplight 0602: all of the experts' part or none of it on a card, and only with 512 MiB left there (Vulkan on Windows
    // would put what doesn't fit in the PC's RAM without a word)
    std::map<ggml_backend_buffer_type_t, size_t> card_bytes;
    if (const char * ec = getenv("LLAMA_LORA_EXPERTS_CARD"); ec != nullptr && atoi(ec) > 0) {
        for (const auto & [name, w] : ab_map) {
            const auto * mt = model.get_tensor(name.c_str());
            if (w.a && w.b && mt != nullptr && mt->buffer != nullptr) {
                if (auto * card = llama_lora_expert_card_buft(model, name, mt)) {
                    card_bytes[card] += ggml_nbytes(w.a) + ggml_nbytes(w.b);
                }
            }
        }
        for (auto it = card_bytes.begin(); it != card_bytes.end();) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_buft_get_device(it->first), &free, &total);
            const bool fits = free >= it->second + ((size_t) 512 << 20);
            if (fits) {
                LLAMA_LOG_INFO("%s: the LoRA's part on experts in RAM goes to the card: %.0f MiB on %s\n", __func__, it->second/1048576.0, ggml_backend_buft_name(it->first));
            } else {
                LLAMA_LOG_WARN("%s: !!! LLAMA_LORA_EXPERTS_CARD NOT USED on %s: the LoRA's part on experts needs %.0f MiB and 512 MiB to spare, %.0f MiB are free\n",
                        __func__, ggml_backend_buft_name(it->first), it->second/1048576.0, free/1048576.0);
            }
            it = fits ? std::next(it) : card_bytes.erase(it);
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // Lamplight 0669: an adapter has its own change for each of the layers; on shared weights they would all act at once
        for (const auto & [again, first] : model.one_copy) {
            if (name == again || name == first) {
                throw std::runtime_error("LoRA tensor '" + name + "' changes a layer this brain shares between passes: start without LLAMA_ONE_COPY=1");
            }
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        if (!card_bytes.empty()) {
            if (auto * card = llama_lora_expert_card_buft(model, name, model_tensor); card != nullptr && card_bytes.count(card)) {
                buft = card;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
