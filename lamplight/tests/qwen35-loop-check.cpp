// Lamplight 0176 test helper (qwen35-loop.py): read words with a brain and write every word's odds.
//   qwen35-loop-check <brain.gguf> <words file: ids separated by spaces> <batch|single|split:N> <out.f32>
// batch: all words in one call; single: one word a call; split:N: the first N in one call, then one at a time.
// The out file holds n_words x n_vocab floats (raw logits), in word order.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s brain.gguf words.txt batch|single|split:N out.f32\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> toks;
    {
        std::ifstream f(argv[2]);
        long v;
        while (f >> v) {
            toks.push_back((llama_token) v);
        }
    }
    const std::string mode = argv[3];
    int first = (int) toks.size();
    if (mode == "single") {
        first = 1;
    } else if (mode.rfind("split:", 0) == 0) {
        first = atoi(mode.c_str() + 6);
    } else if (mode != "batch") {
        fprintf(stderr, "bad mode %s\n", mode.c_str());
        return 2;
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "FAIL load\n");
        return 1;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    if (getenv("LOOP_CHECK_KV_F32")) { // Lamplight 0177: the keys and values in F32, to compare with a float32 reference
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "FAIL context\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    out.reserve((size_t) toks.size() * n_vocab);

    int pos = 0;
    while (pos < (int) toks.size()) {
        const int n = pos == 0 ? std::min(first, (int) toks.size()) : 1;
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = toks[pos + i];
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "FAIL decode at %d\n", pos);
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            out.insert(out.end(), l, l + n_vocab);
        }
        llama_batch_free(b);
        pos += n;
    }
    FILE * f = fopen(argv[4], "wb");
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    printf("ok %zu words x %d\n", toks.size(), n_vocab);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
