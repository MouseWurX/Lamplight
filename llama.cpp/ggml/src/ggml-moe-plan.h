#pragma once

// Lamplight 0366: the MoE cache's lookup inside the graph (after upstream llama.cpp's in-graph cache lookup, MIT).
//
// Two internal ops (ggml_custom_4d with fun == NULL, see GGML_INTERNAL_OP_PARAMS):
//
// "lamplight_moe_plan": give a cache slot to each selected expert of one layer, as the host's plan() does
//   (src/llama-moe-cache.cpp, moe_cache_lru::plan, with no processor share, learning, LFRU, loops or look-ahead)
//   src[0] ids   I32 [n_ids], the selected experts of n_tokens tokens
//   src[1] state I32, changed in place (layout below)
//   src[2] optional: the plan of the layer before, only so that the plans run in order
//   params (from GGML_INTERNAL_OP_PARAMS): layer, n_slots, n_expert, n_layer, n_decay, n_tokens
//   dst   I32 [n_ids, 2]: the slot of each selected expert, then the expert to copy into that slot (at the first use of
//         a miss), -1 for the others
//
// "lamplight_moe_fill": copy the experts that the plan found missing from host memory into the cache, in place on the plan
//   src[0] the plan (or the fill before it), src[1] the cached experts (the bank, experts are the slices of dim 2)
//   params: address of the host experts (int64), their size in bytes (int64), the size of one host expert (int64; the
//   bank's own stride, nb[2], is bigger when borrowed reading lays the banks out slot by slot, 0051: Lamplight 0375)
//   dst   the plan, in place: a matmul that takes its slots from it follows the copy
//
// The state is one I32 tensor (n = n_layer*n_expert, the CRF and the decay table are floats stored as their bits):
//   map [n] slot of each expert of each layer, -1 if not cached | crf [n] | last_use [n] layer clock at the last use,
//   -1 if never | clock [n_layer] | key_of, prev, next, list_of [n_slots each] | head, tail [n_class] | n_filled | hits |
//   misses | decay [n_decay]: 2^(-d/128) as the host computes it
// The host's CRF update is crf*decay + 1 (two roundings, as the host does it): the device must not fuse it into an fma.
// The plans of the device and of the host make the same choices, so the cache totals match.

#include <stdint.h>
#include <string.h>

#define GGML_MOE_PLAN_N_CLASS 8

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_MP_FN static __host__ __device__ __forceinline__
#else
#define GGML_MP_FN static inline
#endif

struct ggml_moe_plan_layout {
    int32_t n_layer, n_expert, n_slots, n_decay;
    int64_t off_map, off_crf, off_last, off_clock, off_key, off_prev, off_next, off_list, off_head, off_tail, off_filled,
            off_hits, off_misses, off_decay, size;
};

GGML_MP_FN ggml_moe_plan_layout ggml_moe_plan_make_layout(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_decay) {
    ggml_moe_plan_layout l;
    const int64_t n = (int64_t) n_layer*n_expert;
    l.n_layer    = n_layer;
    l.n_expert   = n_expert;
    l.n_slots    = n_slots;
    l.n_decay    = n_decay;
    l.off_map    = 0;
    l.off_crf    = l.off_map   + n;
    l.off_last   = l.off_crf   + n;
    l.off_clock  = l.off_last  + n;
    l.off_key    = l.off_clock + n_layer;
    l.off_prev   = l.off_key   + n_slots;
    l.off_next   = l.off_prev  + n_slots;
    l.off_list   = l.off_next  + n_slots;
    l.off_head   = l.off_list  + n_slots;
    l.off_tail   = l.off_head  + GGML_MOE_PLAN_N_CLASS;
    l.off_filled = l.off_tail  + GGML_MOE_PLAN_N_CLASS;
    l.off_hits   = l.off_filled + 1;
    l.off_misses = l.off_hits   + 1;
    l.off_decay  = l.off_misses + 1;
    l.size       = l.off_decay  + n_decay;
    return l;
}

GGML_MP_FN float ggml_moe_plan_f(int32_t i) {
#if defined(__CUDA_ARCH__)
    return __int_as_float(i);
#else
    float f; memcpy(&f, &i, sizeof(f)); return f;
#endif
}

GGML_MP_FN int32_t ggml_moe_plan_i(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_int(f);
#else
    int32_t i; memcpy(&i, &f, sizeof(i)); return i;
#endif
}

// floor(log2(crf)) for crf >= 1, at most n_class - 1; 0 below 1
GGML_MP_FN int ggml_moe_plan_class(float crf) {
    if (!(crf >= 1.0f)) {
        return 0;
    }
    const int e = (int) ((((uint32_t) ggml_moe_plan_i(crf)) >> 23) & 255) - 127;
    return e < GGML_MOE_PLAN_N_CLASS - 1 ? e : GGML_MOE_PLAN_N_CLASS - 1;
}

GGML_MP_FN void ggml_moe_plan_move(int32_t * st, const ggml_moe_plan_layout & l, int32_t s, int c) {
    int32_t * prev = st + l.off_prev, * next = st + l.off_next, * list = st + l.off_list, * head = st + l.off_head, * tail = st + l.off_tail;
    const int from = list[s];
    if (from == c && s == tail[from]) {
        return;
    }
    if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[from] = next[s]; }
    if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[from] = prev[s]; }
    prev[s] = tail[c];
    next[s] = -1;
    if (tail[c] >= 0) { next[tail[c]] = s; } else { head[c] = s; }
    tail[c] = s;
    list[s] = c;
}

GGML_MP_FN float ggml_moe_plan_decayed(const int32_t * st, const ggml_moe_plan_layout & l, int32_t il, int32_t key) {
    const int64_t d = (int64_t) st[l.off_clock + il] - st[l.off_last + key];
    const float   f = d >= 0 && d < l.n_decay ? ggml_moe_plan_f(st[l.off_decay + d]) : 0.0f;
#if defined(__CUDA_ARCH__)
    return __fmul_rn(ggml_moe_plan_f(st[l.off_crf + key]), f);
#else
    return ggml_moe_plan_f(st[l.off_crf + key])*f;
#endif
}

// seen: bit e set if expert e is selected by this plan (n_expert bits)
GGML_MP_FN bool ggml_moe_plan_selected(const ggml_moe_plan_layout & l, const uint32_t * seen, int32_t il, int32_t key) {
    if (key < 0 || key / l.n_expert != il) {
        return false;
    }
    const int32_t e = key % l.n_expert;
    return (seen[e >> 5] >> (e & 31)) & 1;
}

// an empty slot, else the least recently used slot of each class list that this plan does not select with the max age/2^class
GGML_MP_FN int32_t ggml_moe_plan_victim(const int32_t * st, const ggml_moe_plan_layout & l, const uint32_t * seen, int32_t il) {
    int32_t res = -1;
    float   res_score = -1.0f;
    for (int c = 0; c < GGML_MOE_PLAN_N_CLASS; ++c) {
        int32_t s = st[l.off_head + c];
        while (s >= 0 && ggml_moe_plan_selected(l, seen, il, st[l.off_key + s])) {
            s = st[l.off_next + s];
        }
        if (s < 0) {
            continue;
        }
        const int32_t key = st[l.off_key + s];
        if (key < 0) {
            return s;
        }
        const int32_t age   = st[l.off_clock + key / l.n_expert] - st[l.off_last + key];
        const float   score = (float) age * (1.0f / (float) (1 << c)); // exact for ages below 2^24
        if (score > res_score) {
            res       = s;
            res_score = score;
        }
    }
    return res;
}

// the plan of one layer, serial; seen: n_expert bits, uniq/misses: n_ids each (scratch)
GGML_MP_FN void ggml_moe_plan_run(int32_t * st, const ggml_moe_plan_layout & l, int32_t il, const int32_t * ids, int32_t n_ids,
        int32_t n_tokens, int32_t * dst, uint32_t * seen, int32_t * uniq, int32_t * misses) {
    for (int32_t i = 0; i < (l.n_expert + 31)/32; ++i) {
        seen[i] = 0;
    }
    int32_t n_uniq = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        dst[n_ids + i] = -1;
        if (e < 0 || e >= l.n_expert) {
            continue;
        }
        if (!((seen[e >> 5] >> (e & 31)) & 1)) {
            seen[e >> 5] |= 1u << (e & 31);
            uniq[n_uniq++] = e;
        }
    }
    int32_t * map = st + l.off_map + (int64_t) il*l.n_expert;
    int32_t n_miss = 0, n_hit = 0;
    for (int32_t k = 0; k < n_uniq; ++k) {
        const int32_t e   = uniq[k];
        const int32_t key = il*l.n_expert + e;
        const float   crf = ggml_moe_plan_decayed(st, l, il, key) + 1.0f;
        st[l.off_crf  + key] = ggml_moe_plan_i(crf);
        st[l.off_last + key] = st[l.off_clock + il];
        if (map[e] >= 0) {
            ggml_moe_plan_move(st, l, map[e], ggml_moe_plan_class(crf));
            n_hit++;
        } else {
            misses[n_miss++] = e;
        }
    }
    // in expert order, as the host does it
    for (int32_t i = 1; i < n_miss; ++i) {
        const int32_t e = misses[i];
        int32_t j = i;
        for (; j > 0 && misses[j - 1] > e; --j) {
            misses[j] = misses[j - 1];
        }
        misses[j] = e;
    }
    for (int32_t i = 0; i < n_miss; ++i) {
        const int32_t e = misses[i];
        const int32_t s = ggml_moe_plan_victim(st, l, seen, il);
        if (s < 0) {
            n_miss = i; // cannot happen with at most n_slots distinct experts (checked when the graph is built)
            break;
        }
        const int32_t old = st[l.off_key + s];
        if (old >= 0) {
            st[l.off_map + old] = -1;
        } else {
            st[l.off_filled]++;
        }
        const int32_t key = il*l.n_expert + e;
        st[l.off_key + s] = key;
        map[e] = s;
        ggml_moe_plan_move(st, l, s, ggml_moe_plan_class(ggml_moe_plan_f(st[l.off_crf + key])));
    }
    st[l.off_clock + il] += n_tokens;
    st[l.off_hits]   += n_hit;
    st[l.off_misses] += n_miss;

    // the slots, and the expert to copy at the first use of each miss
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        dst[i] = e >= 0 && e < l.n_expert && map[e] >= 0 ? map[e] : 0;
    }
    for (int32_t i = 0; i < n_miss; ++i) {
        const int32_t e = misses[i];
        for (int32_t k = 0; k < n_ids; ++k) {
            if (ids[k] == e) {
                dst[n_ids + k] = e;
                break;
            }
        }
    }
}
