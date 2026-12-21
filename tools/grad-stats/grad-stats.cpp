// Lamplight 0398 grad-stats: llama-grad-stats, the output-side partner of llama-imatrix.
//
// Runs each chunk of the text forward and backward through the GGUF (weights frozen, any quant type) and writes, for
// every weight of a matrix product, the sum over tokens of the squared loss gradient at each output row (per expert for
// expert weights). imatrix's in_sum2 times this out_sum2 is the Kronecker-factored diagonal of the empirical Fisher.
//
//   llama-grad-stats -m model.gguf -f calib.txt -c 512 --chunks 64 -o grads.gguf [-ngl 99]
//
// Output GGUF: <weight>.out_sum2 [n_rows, n_expert] and <weight>.counts [1, n_expert] (token rows seen), the same layout
// as imatrix's in_sum2/counts, plus general.type = "grad-stats" and the chunk count and size.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "gguf.h"

#include <clocale>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {
struct entry {
    int64_t              n_rows   = 0;
    int64_t              n_expert = 1;
    std::vector<double>  sum2;
    std::vector<int64_t> counts;
};

std::map<std::string, entry> g_stats;

void collect(const char * name, const float * sum2, int64_t n_rows, int64_t n_expert, const int64_t * counts, void *) {
    auto & e = g_stats[name];
    if (e.sum2.empty()) {
        e.n_rows = n_rows;
        e.n_expert = n_expert;
        e.sum2.assign(n_rows*n_expert, 0.0);
        e.counts.assign(n_expert, 0);
    }
    GGML_ASSERT(e.n_rows == n_rows && e.n_expert == n_expert);
    for (int64_t i = 0; i < n_rows*n_expert; ++i) {
        e.sum2[i] += sum2[i];
    }
    for (int64_t x = 0; x < n_expert; ++x) {
        e.counts[x] += counts[x];
    }
}

bool save(const std::string & fname, int32_t n_chunk, int32_t n_ctx) {
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_str(gg, "general.type", "grad-stats");
    gguf_set_val_u32(gg, "grad_stats.chunk_count", n_chunk);
    gguf_set_val_u32(gg, "grad_stats.chunk_size", n_ctx);

    size_t meta = 0;
    for (const auto & kv : g_stats) {
        meta += 2*ggml_tensor_overhead() + (kv.second.sum2.size() + kv.second.counts.size())*sizeof(float);
    }
    ggml_init_params ip = { meta + 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    for (const auto & kv : g_stats) {
        const auto & e = kv.second;
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e.n_rows, e.n_expert);
        ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, e.n_expert);
        ggml_format_name(s, "%s.out_sum2", kv.first.c_str());
        ggml_format_name(c, "%s.counts", kv.first.c_str());
        for (size_t i = 0; i < e.sum2.size(); ++i) {
            ((float *) s->data)[i] = (float) e.sum2[i];
        }
        for (size_t i = 0; i < e.counts.size(); ++i) {
            ((float *) c->data)[i] = (float) e.counts[i];
        }
        gguf_add_tensor(gg, s);
        gguf_add_tensor(gg, c);
    }
    const bool ok = gguf_write_to_file(gg, fname.c_str(), false);
    gguf_free(gg);
    ggml_free(ctx);
    return ok;
}
}

static void print_usage(int, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n    %s -m model.gguf -f calib.txt -c 512 --chunks 64 -o grads.gguf [-ngl 99]\n\n", argv[0]);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.out_file = "grad-stats.gguf";
    params.n_ctx    = 512;
    params.escape   = false;

    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX, print_usage)) {
        return 1;
    }
    if (params.prompt.empty()) {
        LOG_ERR("%s: give the calibration text with -f\n", __func__);
        return 1;
    }
    // one chunk is one ubatch: gradients cannot flow through the KV cache
    params.n_batch    = params.n_ctx;
    params.n_ubatch   = params.n_ctx;
    params.n_parallel = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.warmup     = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        LOG_ERR("%s: unable to load the model\n", __func__);
        return 1;
    }
    if (llama_grad_init(ctx) != 0) {
        return 1;
    }

    const int32_t n_ctx = llama_n_ctx(ctx);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
    int32_t n_chunk = (int32_t) tokens.size() / n_ctx;
    if (params.n_chunks > 0) {
        n_chunk = std::min(n_chunk, params.n_chunks);
    }
    if (n_chunk == 0) {
        LOG_ERR("%s: need at least %d tokens, the text has %zu\n", __func__, n_ctx, tokens.size());
        return 1;
    }
    LOG_INF("%s: %d chunks of %d tokens\n", __func__, n_chunk, n_ctx);

    const llama_token bos = llama_vocab_bos(llama_model_get_vocab(model));
    const bool add_bos = llama_vocab_get_add_bos(llama_model_get_vocab(model));
    double loss_sum = 0.0;
    for (int32_t c = 0; c < n_chunk; ++c) {
        std::vector<llama_token> chunk(tokens.begin() + c*n_ctx, tokens.begin() + (c + 1)*n_ctx);
        if (add_bos && bos != LLAMA_TOKEN_NULL) {
            chunk[0] = bos;
        }
        const int64_t t0 = ggml_time_us();
        float loss = 0.0f;
        if (llama_grad_stats(ctx, chunk.data(), nullptr, n_ctx, &loss, collect, nullptr) != 0) {
            LOG_ERR("%s: chunk %d failed\n", __func__, c);
            return 1;
        }
        loss_sum += loss;
        LOG_INF("chunk %d/%d: loss %.4f (ppl %.3f), %.2f s\n", c + 1, n_chunk, loss, std::exp(loss_sum/(c + 1)),
                (ggml_time_us() - t0)/1e6);
    }
    if (!save(params.out_file, n_chunk, n_ctx)) {
        LOG_ERR("%s: could not write %s\n", __func__, params.out_file.c_str());
        return 1;
    }
    LOG_INF("%s: %zu weights written to %s\n", __func__, g_stats.size(), params.out_file.c_str());

    llama_backend_free();
    return 0;
}
