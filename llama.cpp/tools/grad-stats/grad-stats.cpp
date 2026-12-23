// Lamplight 0398 grad-stats: llama-grad-stats, the output-side partner of llama-imatrix.
//
// Runs each chunk of the text forward and backward through the GGUF (weights frozen, any quant type) and writes, for
// every weight of a matrix product, the sum over tokens of the squared loss gradient at each output row (per expert for
// expert weights). imatrix's in_sum2 times this out_sum2 is the Kronecker-factored diagonal of the empirical Fisher.
//
//   llama-grad-stats -m model.gguf -f calib.txt -c 512 --chunks 64 -o grads.gguf [-ngl 99]
//       [--grad-sample SEED]   true Fisher: score a word drawn from the model's own prediction at each position
//       [--grad-span OPEN CLOSE] only words between the two markers in the text count (e.g. a job's answer part);
//                              the markers are cut out before tokenizing; text with no markers counts everywhere
//
// Output GGUF: <weight>.out_sum2 [n_rows, n_expert] and <weight>.counts [1, n_expert] (token rows seen), the same layout
// as imatrix's in_sum2/counts, plus general.type = "grad-stats" and the chunk count and size.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "gguf.h"

#include <algorithm>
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
std::string g_labels = "data"; // data (empirical Fisher) or sampled (true Fisher), plus "+spans"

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
    gguf_set_val_str(gg, "grad_stats.labels", g_labels.c_str());

    size_t meta = 0;
    for (const auto & kv : g_stats) {
        // each tensor's data is padded to GGML_MEM_ALIGN inside the context (a 1-expert counts tensor takes 16 bytes,
        // not 4), so a brain with many weights overran the pool (Lamplight 0429)
        meta += 2*ggml_tensor_overhead() + GGML_PAD(kv.second.sum2.size()*sizeof(float), GGML_MEM_ALIGN) +
                GGML_PAD(kv.second.counts.size()*sizeof(float), GGML_MEM_ALIGN);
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
    LOG("\n    %s -m model.gguf -f calib.txt -c 512 --chunks 64 -o grads.gguf [-ngl 99] [--grad-sample SEED] [--grad-span OPEN CLOSE]\n\n", argv[0]);
}

// the text cut at the span markers: each piece tokenized on its own, its words weighted 1 inside a span and 0 outside
static void tokenize_spans(llama_context * ctx, const std::string & text, const std::string & open, const std::string & close,
        std::vector<llama_token> & tokens, std::vector<float> & weight) {
    size_t pos = 0;
    bool inside = false, first = true;
    while (pos <= text.size()) {
        const std::string & mark = inside ? close : open;
        size_t next = text.find(mark, pos);
        const size_t end = next == std::string::npos ? text.size() : next;
        std::vector<llama_token> part = common_tokenize(ctx, text.substr(pos, end - pos), first, false);
        tokens.insert(tokens.end(), part.begin(), part.end());
        weight.insert(weight.end(), part.size(), inside ? 1.0f : 0.0f);
        first = false;
        if (next == std::string::npos) {
            break;
        }
        pos = next + mark.size();
        inside = !inside;
    }
}

// LLAMA_GRAD_DUMP=file: one line per computed F32 node of the forward and backward graph (op, name, elements, sum of
// |x|, sum), to find where two backends part ways (diff two dumps by op, name and count)
static FILE * g_dump = nullptr;
static bool dump_cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return true;
    }
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    double a = 0.0, s = 0.0;
    for (float x : v) {
        a += std::fabs(x);
        s += x;
    }
    fprintf(g_dump, "%s\t%s\t%lld\t%.9g\t%.9g\n", ggml_op_desc(t), t->name, (long long) v.size(), a, s);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // our own options, taken out before the common parser sees them
    uint64_t sample_seed = 0;
    std::string span_open, span_close;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--grad-sample" && i + 1 < argc) {
            sample_seed = std::stoull(argv[++i]);
            if (sample_seed == 0) {
                sample_seed = 1;
            }
        } else if (a == "--grad-span" && i + 2 < argc) {
            span_open  = argv[++i];
            span_close = argv[++i];
        } else {
            args.push_back(argv[i]);
        }
    }
    argc = (int) args.size();
    argv = args.data();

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
    params.no_extra_bufts = true; // repacked CPU weights only run plain matrix products, not the backward's OUT_PROD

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
    if (const char * dump = getenv("LLAMA_GRAD_DUMP")) {
        g_dump = fopen(dump, "w");
        if (g_dump) {
            llama_set_eval_callback(ctx, dump_cb, nullptr); // after grad_init, which remakes the scheduler
        }
    }

    const int32_t n_ctx = llama_n_ctx(ctx);
    std::vector<llama_token> tokens;
    std::vector<float> weight; // per word: does predicting it count (a span's words); empty = all count
    const bool spans = !span_open.empty() && params.prompt.find(span_open) != std::string::npos;
    if (spans) {
        tokenize_spans(ctx, params.prompt, span_open, span_close, tokens, weight);
        LOG_INF("%s: spans between '%s' and '%s': %.0f of %zu words count\n", __func__, span_open.c_str(), span_close.c_str(),
                (double) std::count(weight.begin(), weight.end(), 1.0f), weight.size());
    } else {
        tokens = common_tokenize(ctx, params.prompt, true);
    }
    g_labels = std::string(sample_seed ? "sampled" : "data") + (spans ? "+spans" : "");
    if (sample_seed) {
        LOG_INF("%s: true Fisher: each position scores a word drawn from the model (seed %llu)\n", __func__, (unsigned long long) sample_seed);
    }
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
        // position i predicts word i + 1, so it counts when word i + 1 does
        std::vector<float> w;
        if (spans) {
            w.assign(n_ctx, 0.0f);
            for (int32_t i = 0; i + 1 < n_ctx; ++i) {
                w[i] = weight[c*n_ctx + i + 1];
            }
        }
        const int64_t t0 = ggml_time_us();
        float loss = 0.0f;
        if (llama_grad_stats(ctx, chunk.data(), nullptr, spans ? w.data() : nullptr, n_ctx,
                sample_seed ? sample_seed + (uint64_t) c : 0, &loss, collect, nullptr) != 0) {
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
    if (g_dump) {
        fclose(g_dump);
    }
    return 0;
}
