// Lamplight 0417/0418 test driver (built and run by gdn-fuse.py and hc-gate-mask.py): reads a prompt in two parts and then runs short rounds of
// 1 to 5 tokens on every sequence, with a rollback after a round as a missed guess gives one, and writes every row's odds to
// a file, so that two runs can be compared byte for byte.
//   gdn-fuse-step <brain.gguf> <device> <rollback slots> <sequences> <out file>
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN || strstr(text, "gdn-fuse") || strstr(text, "hc-gate-fuse") || strstr(text, "top-k-mask") || strstr(text, "vk-graph-replay") || strstr(text, "vk-moe-fuse")) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <brain.gguf> <device> <rollback slots> <sequences> <out file>\n", argv[0]);
        return 2;
    }
    const int n_rs   = atoi(argv[3]);
    const int n_seqs = atoi(argv[4]);

    ggml_backend_load_all();
    llama_log_set(log_cb, nullptr);

    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_name(argv[2]), nullptr };
    if (devs[0] == nullptr) {
        fprintf(stderr, "no device %s\n", argv[2]);
        return 2;
    }
    llama_model_params mp = llama_model_default_params();
    mp.devices      = devs;
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        return 2;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024*n_seqs;
    cp.n_batch         = 1024;
    cp.n_ubatch        = 1024;
    cp.n_seq_max       = n_seqs;
    cp.n_rs_seq        = n_rs;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        return 2;
    }

    FILE * f = fopen(argv[5], "wb");
    if (f == nullptr) {
        return 2;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 rng(7);
    std::vector<llama_pos> pos(n_seqs, 0);
    llama_batch batch = llama_batch_init(1024, 0, 1);

    // n tokens on every sequence, then the last n_back of them taken back
    const auto step = [&](int n, int n_back) {
        batch.n_tokens = 0;
        for (int s = 0; s < n_seqs; ++s) {
            for (int i = 0; i < n; ++i) {
                const int j = batch.n_tokens++;
                batch.token   [j]    = (llama_token) (rng() % n_vocab);
                batch.pos     [j]    = pos[s] + i;
                batch.n_seq_id[j]    = 1;
                batch.seq_id  [j][0] = s;
                batch.logits  [j]    = n <= 8 || i == n - 1;
            }
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            exit(2);
        }
        for (int j = 0; j < batch.n_tokens; ++j) {
            if (batch.logits[j]) {
                fwrite(llama_get_logits_ith(ctx, j), sizeof(float), n_vocab, f);
            }
        }
        for (int s = 0; s < n_seqs; ++s) {
            pos[s] += n - n_back;
            if (n_back > 0 && !llama_memory_seq_rm(llama_get_memory(ctx), s, pos[s], -1)) {
                fprintf(stderr, "rollback of %d failed\n", n_back);
                exit(2);
            }
        }
    };

    step(150, 0);
    step(61, 0);
    for (int r = 0; r < 24; ++r) {
        const int n = 1 + r % 5;
        step(n, n_rs > 0 ? (int) (rng() % n) : 0);
    }

    fclose(f);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
