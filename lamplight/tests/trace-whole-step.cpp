// Lamplight 0551: driver of trace-whole-archs.py: the logits of a brain with each kind of llama_set_keep_trace against those
// without. One long step, then one-word steps.
//   trace-whole-step <model.gguf> <ngl>
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<float> run(llama_context * ctx, int32_t n_vocab, bool traced, int64_t & n_kept, double & total) {
    std::vector<float> out;
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_pos pos = 0;
    for (const int n : { 40, 1, 1, 3, 1 }) {
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            batch.token[i]     = (llama_token) ((7*(pos + i) + 3) % n_vocab);
            batch.pos[i]       = pos + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = i == n - 1;
        }
        batch.n_tokens = n;
        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) {
            printf("decode failed\n");
            exit(2);
        }
        const float * l = llama_get_logits_ith(ctx, -1);
        out.insert(out.end(), l, l + n_vocab);
        for (int il = 0; traced && il < llama_model_n_layer(llama_get_model(ctx)); il++) {
            const int32_t * ids = nullptr;
            const float   * val = nullptr;
            int32_t k = 0, kv = 0;
            const int32_t n_ids = llama_get_kept_expert_ids(ctx, il, &ids, &k);
            const int32_t n_val = llama_get_kept_trace_values(ctx, il, &val, &kv);
            if (n_ids < 0 || n_val < 0 || (n_val > 0 && n_val != n_ids)) {
                printf("layer %d: %d picks, %d values\n", il, n_ids, n_val);
                exit(3);
            }
            n_kept += n_val;
            for (int64_t i = 0; i < (int64_t) n_val*kv; i++) {
                total += val[i];
            }
        }
        if (traced) {
            llama_clear_kept_expert_ids(ctx);
        }
        pos += n;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        return 1;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[2]);
    ggml_backend_dev_t none[] = { nullptr };
    if (mp.n_gpu_layers == 0) {
        mp.devices = none;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        printf("skip: does not load\n");
        return 4;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx || !llama_get_memory(ctx) || llama_model_has_encoder(model)) {
        printf("skip: no plain chat context\n");
        return 4;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int64_t n = 0;
    double  t = 0;
    int bad = 0;
    const auto plain = run(ctx, n_vocab, false, n, t);
    const char * const names[] = { "", "experts", "mass", "neurons", "heads" };
    for (int what = 1; what <= 4; what++) {
        n = 0;
        t = 0;
        if (!llama_set_keep_trace(ctx, (enum llama_keep_trace) what)) {
            printf("%s=refused ", names[what]);
            bad = 1;
            continue;
        }
        const auto traced = run(ctx, n_vocab, true, n, t);
        const bool same = memcmp(plain.data(), traced.data(), plain.size()*sizeof(float)) == 0;
        printf("%s=%s:%lld:%.4g ", names[what], same ? "same" : "DIFFERS", (long long) n, t);
        bad |= !same || !std::isfinite(t);
    }
    llama_set_keep_trace(ctx, LLAMA_KEEP_TRACE_NONE);
    const auto after = run(ctx, n_vocab, false, n, t);
    const bool same = memcmp(plain.data(), after.data(), plain.size()*sizeof(float)) == 0;
    printf("after=%s\n", same ? "same" : "DIFFERS");
    llama_free(ctx);
    llama_model_free(model);
    return bad || !same;
}
