// Lamplight 0482 test driver: blocks of a DFlash-family drafter, target and draft each on one card or split by tensor.
//   dflash-split <target.gguf> <draft.gguf> <out.bin> <n_seq> <rows> <target devs> <draft devs>
// devs: "cpu", or card numbers such as 0 (one card, split mode layer) or 0,1 (split mode tensor)
// out.bin: n_seq, rows, n_embd, n_vocab (int32), then the h_nextn rows [n_seq*rows, n_embd] and the logits
// [n_seq*rows, n_vocab] of the second of two equal blocks (the second reuses the graph)
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN || getenv("VERBOSE")) fputs(text, stderr);
}

static llama_model * load(const char * path, const char * where, std::vector<ggml_backend_dev_t> & devs) {
    llama_model_params mp = llama_model_default_params();
    if (strcmp(where, "cpu") == 0) {
        devs = { nullptr };
        mp.n_gpu_layers = 0;
    } else {
        std::vector<ggml_backend_dev_t> gpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) gpus.push_back(dev);
        }
        for (const char * p = where; *p; ++p) {
            if (*p == ',') continue;
            const size_t n = *p - '0';
            if (n >= gpus.size()) { fprintf(stderr, "no card %zu\n", n); exit(3); }
            devs.push_back(gpus[n]);
        }
        mp.split_mode   = devs.size() > 1 ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_LAYER;
        mp.n_gpu_layers = 999;
        devs.push_back(nullptr);
    }
    mp.devices = devs.data();
    return llama_model_load_from_file(path, mp);
}

int main(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s <target.gguf> <draft.gguf> <out.bin> <n_seq> <rows> <target devs> <draft devs>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    std::vector<ggml_backend_dev_t> dev_tgt, dev_dft;
    llama_model * tgt = load(argv[1], argv[6], dev_tgt);
    llama_model * dft = load(argv[2], argv[7], dev_dft);
    if (!tgt || !dft) return 1;

    const int n_seq = atoi(argv[4]);
    const int rows  = atoi(argv[5]);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512*n_seq; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 2; cp.n_threads_batch = 2; cp.n_seq_max = n_seq;
    cp.n_outputs_max = 256;
    llama_context * ctx_tgt = llama_init_from_model(tgt, cp);
    if (!ctx_tgt) return 1;
    llama_context_params cd = cp;
    cd.ctx_other = ctx_tgt;
    llama_context * ctx = llama_init_from_model(dft, cd);
    if (!ctx) return 1;
    llama_set_causal_attn(ctx, false);
    llama_set_embeddings_nextn(ctx, true, false);

    const int n_embd  = llama_model_n_embd(dft);
    const int n_enc   = llama_model_n_embd_inp_enc(dft);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tgt));
    const int n_ctx   = 4;

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> feat((size_t) n_seq * n_ctx * n_enc);
    for (auto & v : feat) v = nd(rng);

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (int s = 0; s < n_seq; ++s) {
        for (int i = 0; i < n_ctx; ++i) {
            const int idx = llama_batch_ext_add_embd(b, s, { feat.data() + (size_t) (s*n_ctx + i) * n_enc, 1, (size_t) n_enc });
            llama_pos p = i;
            llama_batch_ext_set_pos(b, idx, &p);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "context failed\n"); return 1; }

    for (int round = 0; round < 2; ++round) {
        for (int s = 0; s < n_seq; ++s) {
            llama_memory_seq_rm(llama_get_memory(ctx), s, n_ctx, -1);
        }
        llama_batch_ext_clear(b);
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < rows; ++i) {
                const int idx = llama_batch_ext_add_token(b, s, i == 0 ? 5 + 7*s : n_vocab - 1);
                llama_pos p = n_ctx + i;
                llama_batch_ext_set_pos(b, idx, &p);
                llama_batch_ext_set_output_logits(b, idx, true);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "block failed\n"); return 1; }
    }
    const float * hid = llama_get_embeddings_nextn(ctx);
    const float * lgt = llama_get_logits(ctx);
    if (!hid || !lgt) { fprintf(stderr, "no output\n"); return 1; }

    FILE * f = fopen(argv[3], "wb");
    const int hdr[4] = { n_seq, rows, n_embd, n_vocab };
    fwrite(hdr, sizeof(int), 4, f);
    fwrite(hid, sizeof(float), (size_t) n_seq * rows * n_embd, f);
    fwrite(lgt, sizeof(float), (size_t) n_seq * rows * n_vocab, f);
    fclose(f);
    llama_batch_ext_free(b);
    llama_free(ctx); llama_free(ctx_tgt);
    llama_model_free(dft); llama_model_free(tgt);
    return 0;
}
