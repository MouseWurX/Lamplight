// Lamplight 0265 test driver: a DSpine drafter's context (random target features) and one block, written out for
// dspine.py's reference (after FLYX's python/reference/flyx_ref/dspine.py, enwove/flyx, Apache-2.0).
//   dspine-step <target.gguf> <draft.gguf> <out.bin> <anchor> <rows>
// out.bin: n_ctx, n_enc, n_embd, rows (int32), then features [n_ctx, n_enc], lattice [rows, n_embd]
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <target.gguf> <draft.gguf> <out.bin> <anchor> <rows>\n", argv[0]);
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
    cd.type_k = GGML_TYPE_F32; // an exact cache, so the check is against float rounding only
    cd.type_v = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(dft, cd);
    if (!ctx_tgt || !ctx) return 1;
    llama_set_causal_attn(ctx, true);
    llama_set_embeddings_nextn(ctx, true, false);

    const int n_embd = llama_model_n_embd(dft);
    const int n_enc  = llama_model_n_embd_inp_enc(dft);
    const int n_ctx  = 4;
    const llama_token anchor = atoi(argv[4]);
    const int rows = atoi(argv[5]);
    const llama_token mask = llama_vocab_n_tokens(llama_model_get_vocab(tgt)) - 1;

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> feat((size_t) n_ctx * n_enc);
    for (auto & v : feat) v = nd(rng);

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (int i = 0; i < n_ctx; ++i) {
        const int idx = llama_batch_ext_add_embd(b, 0, { feat.data() + (size_t) i * n_enc, 1, (size_t) n_enc });
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "context failed\n"); return 1; }

    llama_batch_ext_clear(b);
    for (int i = 0; i < rows; ++i) {
        const int idx = llama_batch_ext_add_token(b, 0, i == 0 ? anchor : mask);
        llama_pos p = n_ctx + i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "block failed\n"); return 1; }
    const float * lat = llama_get_embeddings_nextn(ctx);
    if (!lat) { fprintf(stderr, "no lattice\n"); return 1; }

    FILE * f = fopen(argv[3], "wb");
    const int hdr[4] = { n_ctx, n_enc, n_embd, rows };
    fwrite(hdr, sizeof(int), 4, f);
    fwrite(feat.data(), sizeof(float), feat.size(), f);
    fwrite(lat, sizeof(float), (size_t) rows * n_embd, f);
    fclose(f);
    llama_batch_ext_free(b);
    llama_free(ctx); llama_free(ctx_tgt);
    llama_model_free(dft); llama_model_free(tgt);
    return 0;
}
