#include "models.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_arr[il]      = hparams.n_expert_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        // Lamplight 0111: made in this order so each group lies side by side in its buffer (post_load_data reads
        // it as one): the downs (q, k, v, ffn), then the gain and forget of each controller
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
        }
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

// Lamplight 0111: fused loop controllers. Where weights of one kind lie side by side in one buffer (same type, the
// next one starting where the last one ends), one tensor reads them all: no copy, no extra memory, the same numbers.
// Anything else (another device, a file order that differs under mmap, an adapter) keeps the separate weights.
static bool loop_side_by_side(const std::vector<ggml_tensor *> & ts) {
    for (size_t i = 0; i < ts.size(); ++i) {
        const ggml_tensor * t = ts[i];
        // (a tensor with extra data, a split over several cards or a repacked one, is left alone)
        if (!t || !t->buffer || !t->data || t->view_src || t->extra || !ggml_is_contiguous(t) || t->type != ts[0]->type ||
            t->buffer != ts[0]->buffer || !ggml_are_same_shape(t, ts[0])) {
            return false;
        }
        if (i > 0 && (const char *) t->data != (const char *) ts[i - 1]->data + ggml_nbytes(ts[i - 1])) {
            return false;
        }
    }
    return !ts.empty();
}

void llama_model_inkling2_loop::post_load_data() {
    fuse_loop = llama_inkling_fuse_bits();
    if ((fuse_loop & 7) == 0) {
        LLAMA_LOG_INFO("%s: inkling2_loop: fused loop controllers off (LLAMA_INKLING_FUSE=%d)\n", __func__, fuse_loop);
        return;
    }
    const size_t n_core = core_end - core_start;
    ggml_init_params params = {
        /*.mem_size   =*/ n_core*(2 + LOOP_CTRL_COUNT)*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ctx_fused.reset(ggml_init(params));
    if (!ctx_fused) {
        return;
    }
    // one tensor of shape ne over the memory of ts (side by side, checked first)
    auto over = [&](const std::vector<ggml_tensor *> & ts, std::initializer_list<int64_t> ne, const std::string & name) -> ggml_tensor * {
        if (!loop_side_by_side(ts)) {
            return nullptr;
        }
        const int64_t * d = ne.begin();
        ggml_tensor * t = ne.size() == 2 ? ggml_new_tensor_2d(ctx_fused.get(), ts[0]->type, d[0], d[1])
                                         : ggml_new_tensor_3d(ctx_fused.get(), ts[0]->type, d[0], d[1], d[2]);
        GGML_ASSERT(ggml_nbytes(t) == ts.size()*ggml_nbytes(ts[0]));
        ggml_set_name(t, name.c_str());
        // the memory is the weights' own: point at it, as a view would
        t->buffer = ts[0]->buffer;
        t->data   = ts[0]->data;
        return t;
    };
    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    int n_gf = 0, n_qkv = 0;
    for (size_t i = 0; i < n_core; ++i) {
        auto & l = loop_layers[i];
        const std::string pre = "blk." + std::to_string(core_start + i) + ".";
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_gf[c] = !(fuse_loop & 4) ? nullptr : over({ l.ctrl_gain[c], l.ctrl_forget[c] }, { rank, 2*n_embd }, pre + "loop_ctrl_gf_" + std::to_string(c));
            n_gf += l.ctrl_gf[c] != nullptr;
        }
        l.ctrl_down_qkv = over({ l.ctrl_down[LOOP_CTRL_Q], l.ctrl_down[LOOP_CTRL_K], l.ctrl_down[LOOP_CTRL_V] },
                { 2*n_embd, rank, 3 }, pre + "loop_ctrl_down_qkv");
        l.ctrl_gf_qkv = over({ l.ctrl_gain[LOOP_CTRL_Q], l.ctrl_forget[LOOP_CTRL_Q], l.ctrl_gain[LOOP_CTRL_K],
                l.ctrl_forget[LOOP_CTRL_K], l.ctrl_gain[LOOP_CTRL_V], l.ctrl_forget[LOOP_CTRL_V] },
                { rank, 2*n_embd, 3 }, pre + "loop_ctrl_gf_qkv");
        if (!l.ctrl_down_qkv || !l.ctrl_gf_qkv || !(fuse_loop & 2)) {
            l.ctrl_down_qkv = l.ctrl_gf_qkv = nullptr;
        }
        n_qkv += l.ctrl_down_qkv != nullptr;
    }
    LLAMA_LOG_INFO("%s: inkling2_loop: fused loop controllers: q, k, v together in %d of %zu layers, gain and forget together in %d of %zu\n",
            __func__, n_qkv, n_core, n_gf, n_core*LOOP_CTRL_COUNT);
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;
    int visit = 0;
    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    // Lamplight 0111: the controllers fuse unless an adapter could touch their weights
    // (not with 0208's upstream shapes, which build the 0090 graph)
    const bool fuse     = !cuda_shapes && (m.fuse_loop & 7) && !(loras && !loras->empty());
    const bool fuse_msg = fuse && (m.fuse_loop & 1);

    // the bank's messages for every core layer: the bank is the same for the whole pass, only the queries differ, so
    // its states are put together, normalized and turned once per pass instead of once per layer. Each layer's scores
    // stay their own product, as in mix() (one product over every layer's queries rounds some scores differently)
    auto pass_messages = [&](const std::vector<ggml_tensor *> & bank, ggml_tensor * bank_out) {
        ggml_tensor * states = ggml_reshape_3d(ctx0, bank_out, n_embd, 1, n_tokens);
        if (fuse_mix && !bank.empty()) {
            states = ggml_concat(ctx0, blocks_normed(bank, bank.size()), ggml_rms_norm(ctx0, states, 1e-6f), 1);
        } else {
            for (ggml_tensor * block : bank) {
                states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
            }
            states = ggml_rms_norm(ctx0, states, 1e-6f);
        }
        ggml_tensor * states_t = ggml_cont(ctx0, ggml_transpose(ctx0, states));

        std::vector<ggml_tensor *> res;
        for (int ip = start; ip < end; ++ip) {
            ggml_tensor * query   = m.loop_layers[ip - start].msg_query;
            ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));
            ggml_tensor * scores  = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, states, queries), nullptr, 1.0f/sqrtf(n_embd), 0.0f);
            res.push_back(ggml_mul_mat(ctx0, states_t, scores));
        }
        return res;
    };

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        std::vector<ggml_tensor *> messages;
        if (pass > 0 && fuse_msg) {
            messages = pass_messages(bank, bank_out);
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            ggml_tensor * msg = fuse_msg ? messages[ip - start] : mix(bank, bank_out, loop.msg_query);
            cur = build_layer(il, ip, cur, blocks, msg, &loop, fuse);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    build_output(cur, blocks);
}

// Lamplight 0091: the prelude, each pass over the core (pass 0 in the physical layers, then the cache slots), the coda
std::vector<int32_t> llama_model_inkling2_loop::layer_run_order() const {
    std::vector<int32_t> res;
    for (int il = 0; il < (int) core_start; ++il) {
        res.push_back(il);
    }
    for (uint32_t pass = 0; pass < n_passes; ++pass) {
        for (int ip = core_start; ip < (int) core_end; ++ip) {
            res.push_back(pass == 0 ? ip : n_phys + (pass - 1)*(core_end - core_start) + (ip - core_start));
        }
    }
    for (int il = core_end; il < n_phys; ++il) {
        res.push_back(il);
    }
    return res;
}
