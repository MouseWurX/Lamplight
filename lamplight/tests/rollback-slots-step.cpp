// Lamplight 0477 test driver (built and run by rollback-slots.py): several chats share batches, some with a short guess round, some
// reading a prompt, and the guess rounds take tokens back afterwards. A second context runs the same tokens one chat at a time.
//   rollback-slots-step <brain.gguf> <device> <one chat memory for all: 0|1> <random rounds>
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int N_SEQ = 4;
static const int N_RS  = 3;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <brain.gguf> <device> <one chat memory: 0|1> <random rounds>\n", argv[0]);
        return 2;
    }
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
    cp.n_ctx           = 4096*N_SEQ;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = N_SEQ;
    cp.n_rs_seq        = N_RS;
    cp.kv_unified      = atoi(argv[3]) != 0;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context * together = llama_init_from_model(model, cp);
    llama_context * alone    = llama_init_from_model(model, cp);
    if (together == nullptr || alone == nullptr) {
        return 2;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 rng(11);
    std::vector<llama_pos> pos(N_SEQ, 0);
    llama_batch batch = llama_batch_init(512, 0, 1);
    double err = 0, sum = 0;
    int n_back_all = 0;

    const auto decode = [&](llama_context * ctx) {
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            exit(2);
        }
    };
    const auto add = [&](int s, int i, llama_token t) {
        const int j = batch.n_tokens++;
        batch.token   [j]    = t;
        batch.pos     [j]    = pos[s] + i;
        batch.n_seq_id[j]    = 1;
        batch.seq_id  [j][0] = s;
        batch.logits  [j]    = 1;
    };

    // n[s] tokens on every chat, then back[s] of them taken back; returns false when a chat can't take them back
    const auto round = [&](const std::vector<int> & n, const std::vector<int> & back) {
        std::vector<std::vector<llama_token>> toks(N_SEQ);
        std::vector<std::vector<float>> want(N_SEQ);
        for (int s = 0; s < N_SEQ; ++s) {
            for (int i = 0; i < n[s]; ++i) {
                toks[s].push_back((llama_token) (rng() % n_vocab));
            }
            if (n[s] == 0) {
                continue;
            }
            batch.n_tokens = 0;
            for (int i = 0; i < n[s]; ++i) {
                add(s, i, toks[s][i]);
            }
            decode(alone);
            const float * l = llama_get_logits_ith(alone, n[s] - 1);
            want[s].assign(l, l + n_vocab);
        }
        batch.n_tokens = 0;
        std::vector<int> last(N_SEQ, -1);
        for (int s = 0; s < N_SEQ; ++s) {
            for (int i = 0; i < n[s]; ++i) {
                add(s, i, toks[s][i]);
            }
            last[s] = batch.n_tokens - 1;
        }
        decode(together);
        for (int s = 0; s < N_SEQ; ++s) {
            if (n[s] == 0) {
                continue;
            }
            const float * l = llama_get_logits_ith(together, last[s]);
            for (int v = 0; v < n_vocab; ++v) {
                err += (l[v] - want[s][v])*(l[v] - want[s][v]);
                sum += want[s][v]*want[s][v];
            }
        }
        for (int s = 0; s < N_SEQ; ++s) {
            pos[s] += n[s] - back[s];
            if (back[s] == 0) {
                continue;
            }
            n_back_all++;
            if (!llama_memory_seq_rm(llama_get_memory(alone), s, pos[s], -1)) {
                fprintf(stderr, "chat %d alone could not take back %d of %d tokens\n", s, back[s], n[s]);
                exit(2);
            }
            if (!llama_memory_seq_rm(llama_get_memory(together), s, pos[s], -1)) {
                printf("chat %d could not take back %d of %d tokens, the chats had %d %d %d %d\n", s, back[s], n[s], n[0], n[1], n[2], n[3]);
                return false;
            }
        }
        return true;
    };

    for (int s = 0; s < N_SEQ; ++s) { // one cell after the other
        std::vector<int> n(N_SEQ, 0);
        n[s] = 40 + s;
        round(n, { 0, 0, 0, 0 });
    }
    // chat 1 ends a guess round in the first part of the batch; the second part holds its neighbors, which used to move its cell
    bool ok = round({ 8, 4, 8, 8 }, { 0, 3, 0, 0 }) && round({ 1, 1, 1, 1 }, { 0, 0, 0, 0 });
    for (int r = 0; ok && r < atoi(argv[4]); ++r) {
        std::vector<int> n(N_SEQ), back(N_SEQ, 0);
        for (int s = 0; s < N_SEQ; ++s) {
            switch (rng() % 4) {
                case 0:  n[s] = 0; break;
                case 1:  n[s] = 5 + (int) (rng() % 60); break;
                default: n[s] = 1 + (int) (rng() % (N_RS + 1)); back[s] = (int) (rng() % n[s]); break;
            }
        }
        if (n == std::vector<int>(N_SEQ, 0)) {
            continue;
        }
        ok = round(n, back);
        if (pos[0] > 3500 || pos[1] > 3500 || pos[2] > 3500 || pos[3] > 3500) {
            break;
        }
    }
    printf("taken back %d times, error %.1e\n", n_back_all, err / sum);
    llama_batch_free(batch);
    llama_free(together);
    llama_free(alone);
    llama_model_free(model);
    return !ok ? 1 : err / sum < 1e-6 ? 0 : 3;
}
