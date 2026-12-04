// Lamplight 0263 test driver: one EAGLE-4 encoder pass and one decoder pass of 3 rows, written out for eagle4.py's
// reference (after FLYX's python/reference/flyx_ref/eagle4.py, enwove/flyx, Apache-2.0).
//   eagle4-step <target.gguf> <draft.gguf> <out.bin>
// out.bin: n_enc, n_embd, n_vocab (int32), then features [3, n_enc], h [3, n_embd], g [3, n_embd], logits [3, n_vocab]
#include "llama.h"

#include <cstdio>
#include <random>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <target.gguf> <draft.gguf> <out.bin>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * tgt = llama_model_load_from_file(argv[1], mp);
    llama_model * dft = llama_model_load_from_file(argv[2], mp);
    if (!tgt || !dft) return 1;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context * ctx_tgt = llama_init_from_model(tgt, cp);
    llama_context_params cd = cp;
    cd.ctx_other = ctx_tgt;
    llama_context * ctx = llama_init_from_model(dft, cd);
    if (!ctx_tgt || !ctx) return 1;
    llama_set_embeddings_nextn(ctx, true, true);

    const int n_embd  = llama_model_n_embd(dft);
    const int n_enc   = llama_model_n_embd_inp_enc(dft);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tgt));
    const int R = 3;

    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> feat((size_t) R * n_enc);
    for (auto & v : feat) v = nd(rng);

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (int i = 0; i < R; ++i) {
        const int idx = llama_batch_ext_add_embd(b, 0, { feat.data() + (size_t) i * n_enc, 1, (size_t) n_enc });
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, b) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
    std::vector<float> h(llama_get_embeddings_nextn(ctx), llama_get_embeddings_nextn(ctx) + (size_t) R * n_embd);

    const llama_token toks[R] = { 5, 17, 33 };
    llama_batch_ext_clear(b);
    for (int i = 0; i < R; ++i) {
        const int idx = llama_batch_ext_add_token(b, 0, toks[i]);
        llama_batch_ext_set_embd_token(b, idx, { h.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<float> g(llama_get_embeddings_nextn(ctx), llama_get_embeddings_nextn(ctx) + (size_t) R * n_embd);
    std::vector<float> lg((size_t) R * n_vocab);
    for (int i = 0; i < R; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        std::copy(l, l + n_vocab, lg.begin() + (size_t) i * n_vocab);
    }

    FILE * f = fopen(argv[3], "wb");
    const int hdr[3] = { n_enc, n_embd, n_vocab };
    fwrite(hdr, sizeof(int), 3, f);
    fwrite(feat.data(), sizeof(float), feat.size(), f);
    fwrite(h.data(), sizeof(float), h.size(), f);
    fwrite(g.data(), sizeof(float), g.size(), f);
    fwrite(lg.data(), sizeof(float), lg.size(), f);
    fclose(f);
    llama_batch_ext_free(b);
    llama_free(ctx); llama_free(ctx_tgt);
    llama_model_free(dft); llama_model_free(tgt);
    return 0;
}
