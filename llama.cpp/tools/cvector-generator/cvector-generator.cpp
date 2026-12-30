#include "ggml.h"
#include "gguf.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "pca.hpp"
#include "mean.hpp"

#include <clocale>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>


//////////////////////////////////////////////////
// utils

template <class Iter>
static std::string tokens_to_str(llama_context * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += common_token_to_piece(ctx, *begin);
    }

    return ret;
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    CPU only:   %s -m ./llama-3.Q4_K_M.gguf\n", argv[0]);
    printf("\n    with GPU:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99\n", argv[0]);
    printf("\n    advanced:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100\n", argv[0]);
    printf("\n    using mean: %s -m ./llama-3.Q4_K_M.gguf --method mean\n", argv[0]);
    printf("\n");
}

//////////////////////////////////////////////////


// cb_eval is reused for each pair of positive - negative prompt
struct callback_data {
    ggml_context * ctx_ggml = nullptr;   // holds v_pos, v_neg, v_diff_filtered

    int n_layers = 0;
    int n_tokens = 0;
    bool is_eval_pos = true;

    // each element of the vector correspond to one layer
    std::vector<struct ggml_tensor *> v_pos; // vector of matrices of size [n_embd, n_tokens]
    std::vector<struct ggml_tensor *> v_neg; // vector of matrices of size [n_embd, n_tokens]
    std::vector<struct ggml_tensor *> v_diff_filtered;   // vector of matrices of size [n_embd, n_nonzero_rows]. NOTE: n_nonzero_rows maybe different for each layer

    // Lamplight 0347: the layer stream is kept by the layer number in the tensor's name, not by the order the outputs
    // come in. Upstream counted on getting exactly n_layer - 1 outputs with n_tokens rows (the last layer cropped to
    // its output rows), which breaks as soon as a brain or the engine does anything else: on the real Qwen 4 35B-A3B
    // the GGML_ASSERT at concat_diff_tmp fired on the first pair. Now: layers 0 .. n_layer - 2 are kept (the last one
    // is left out as before), each by its number; a layer read twice in one pass keeps the later read; a prompt read
    // in several steps (ubatches) is put together row by row; anything else (another graph's tensors, cropped rows,
    // MTP head, layers past n_layer - 1) is left alone. A layer that is still short is named in a clear error.
    int n_embd = 0;
    bool stream_first = false; // Lamplight 0615: Mistral 5 Nano (nemochonk) keeps l_out as [n_stream, n_embd*rows]
    struct layer_rows {
        std::vector<float> data;
        int64_t rows = 0;
    };
    std::vector<layer_rows> pos_rows, neg_rows;
    int n_seen = 0, n_dup = 0, n_split = 0;

    // the layer number in "<prefix>-<il>", or -1
    static int layer_of(const char * name, const char * prefix) {
        const size_t n = strlen(prefix);
        if (strncmp(name, prefix, n) != 0 || name[n] != '-') {
            return -1;
        }
        const char * p = name + n + 1;
        if (*p < '0' || *p > '9') {
            return -1;
        }
        char * end = nullptr;
        const long il = strtol(p, &end, 10);
        return *end == '\0' ? (int) il : -1;
    }

    void begin(int n_layers_, int n_embd_, int n_tokens_) {
        n_layers = n_layers_;
        n_embd   = n_embd_;
        n_tokens = n_tokens_;
        const int n_keep = std::max(0, n_layers - 1);
        pos_rows.assign(n_keep, {});
        neg_rows.assign(n_keep, {});
    }

    // save the rows of layer il's output into pos_rows or neg_rows (decided by is_eval_pos)
    // a wide residual (Qwen 4's l_last, [n_embd, hc, rows]) is kept as the mean over its hc streams (0336)
    // wide: the tensor is hc-wide [n_embd, hc, rows] (named l_last), told by its name and not by ggml_n_dims, which
    // calls a one-row step [n_embd, hc, 1] two-dimensional (0336 read such a step as hc rows)
    void save_layer(struct ggml_tensor * t, int il, bool wide) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        const bool sf = stream_first && !wide;
        if (il < 0 || il >= (int) pos_rows.size() || t->ne[3] != 1 ||
            (sf ? t->ne[1] % n_embd != 0 || t->ne[2] != 1 || !ggml_is_contiguous(t) : t->ne[0] != n_embd)) {
            return;
        }
        const int64_t rows = sf ? t->ne[1] / n_embd : wide ? t->ne[2] : t->ne[1];
        if (rows <= 0) {
            return;
        }
        layer_rows & L = (is_eval_pos ? pos_rows : neg_rows)[il];
        n_seen++;
        if (rows == n_tokens) {
            // the whole prompt in one step; a second read of the same layer replaces the first
            if (L.rows > 0) {
                n_dup++;
            }
            L.data.clear();
            L.rows = 0;
        } else if (L.rows + rows > n_tokens) {
            // more rows than the prompt has: a step read again; start over from this step
            n_dup++;
            L.data.clear();
            L.rows = 0;
        } else {
            n_split++;
        }
        const size_t off = L.data.size();
        L.data.resize(off + (size_t) rows * n_embd);
        float * dst = L.data.data() + off;
        if (sf) {
            const int64_t hc = t->ne[0];
            std::vector<float> w(ggml_nelements(t));
            ggml_backend_tensor_get(t, w.data(), 0, ggml_nbytes(t));
            for (int64_t i = 0; i < rows*n_embd; i++) {
                double sum = 0.0;
                for (int64_t h = 0; h < hc; h++) {
                    sum += w[i*hc + h];
                }
                dst[i] = (float) (sum / hc);
            }
        } else if (wide) {
            const int64_t hc = t->ne[1];
            std::vector<float> w(ggml_nelements(t));
            if (ggml_is_contiguous(t)) {
                ggml_backend_tensor_get(t, w.data(), 0, ggml_nbytes(t));
            } else {
                for (int64_t r = 0; r < rows; r++) {
                    for (int64_t h = 0; h < hc; h++) {
                        ggml_backend_tensor_get(t, w.data() + (r*hc + h)*n_embd, h*t->nb[1] + r*t->nb[2], n_embd*sizeof(float));
                    }
                }
            }
            for (int64_t r = 0; r < rows; r++) {
                for (int64_t i = 0; i < n_embd; i++) {
                    double sum = 0.0;
                    for (int64_t h = 0; h < hc; h++) {
                        sum += w[(r*hc + h)*n_embd + i];
                    }
                    dst[r*n_embd + i] = (float) (sum / hc);
                }
            }
        } else if (ggml_is_contiguous(t) || rows == 1) {
            ggml_backend_tensor_get(t, dst, 0, ggml_nbytes(t));
        } else {
            // a strided view: read it row by row
            for (int64_t r = 0; r < rows; r++) {
                ggml_backend_tensor_get(t, dst + r*n_embd, r*t->nb[1], n_embd*sizeof(float));
            }
        }
        L.rows += rows;
    }

    // true when every kept layer has all n_tokens rows for both prompts; otherwise says which are short
    bool complete(std::string & why) const {
        std::string shortl;
        int n_short = 0;
        for (size_t il = 0; il < pos_rows.size(); il++) {
            if (pos_rows[il].rows != n_tokens || neg_rows[il].rows != n_tokens) {
                if (n_short < 12) {
                    shortl += string_format("%s%zu (%lld/%lld rows)", n_short ? ", " : "", il,
                        (long long) pos_rows[il].rows, (long long) neg_rows[il].rows);
                }
                n_short++;
            }
        }
        if (n_short == 0) {
            return true;
        }
        why = string_format("%d of %zu layers were not read whole (%d tokens): %s%s", n_short, pos_rows.size(), n_tokens,
            shortl.c_str(), n_short > 12 ? ", ..." : "");
        return false;
    }

    // calculate diff (v_pos - v_neg) and place the result back to v_pos
    // all zero rows in the diff tensor will also be removed
    // NOTE: final layer is ignored. we only have (n_layers - 1) to process
    std::vector<struct ggml_tensor *> calc_diff() {
        if (ctx_ggml == nullptr) {
            struct ggml_init_params params_ggml = {
                /*.mem_size   =*/ ggml_tensor_overhead() * (pos_rows.size() + 1) * 3u,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ctx_ggml = ggml_init(params_ggml);
        }
        for (size_t il = 0; il < pos_rows.size(); il++) {
            struct ggml_tensor * a = ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_format_name(a, "l_out-%zu", il);
            a->data = malloc(ggml_nbytes(a));
            float * d = (float *) a->data;
            const float * p = pos_rows[il].data.data();
            const float * n = neg_rows[il].data.data();
            const size_t n_elem = ggml_nelements(a);
            for (size_t j = 0; j < n_elem; j++) {
                d[j] = p[j] - n[j];
            }
            v_pos.push_back(a);
            auto diff_filtered = filter_nonzero_rows(a);
            v_diff_filtered.push_back(diff_filtered);
        }
        return v_diff_filtered; // for convenient, we return the result std::vector
    }

    // delete zero rows from a given 2D tensor
    struct ggml_tensor * filter_nonzero_rows(struct ggml_tensor * a) {
        //printf("filter_nonzero_rows\n");
        auto is_row_all_zeros = [](struct ggml_tensor * t, int row, float eps) -> bool {
            // check if given row containing all zero elements
            int n_cols = t->ne[0]; // hint: should be equal to n_embd
            for (int col = 0; col < n_cols; ++col) {
                if (ggml_get_f32_nd(t, col, row, 0, 0) > eps) {
                    return false;
                }
            }
            return true;
        };
        std::vector<int> rows_to_copy; // the idx of non-zero cols (to be copied to row of diff_filtered)
        for (int i_row = 0; i_row < a->ne[1]; i_row++) {
            if (!is_row_all_zeros(a, i_row, 1e-6)) {
                rows_to_copy.push_back(i_row);
            }
        }

        // get "n_nonzero_rows" for the output "diff_filtered"
        int n_nonzero_rows = rows_to_copy.size();
        //printf("n_nonzero_rows: %d\n", n_nonzero_rows);
        int n_embd = a->ne[0];
        GGML_ASSERT(n_nonzero_rows > 0);

        // diff_filtered: [n_embd, n_nonzero_rows]
        struct ggml_tensor * diff_filtered = ggml_new_tensor_2d(
            ctx_ggml, GGML_TYPE_F32, n_embd, n_nonzero_rows);
        ggml_format_name(diff_filtered, "diff_filtered_%s", a->name);
        diff_filtered->data = malloc(ggml_nbytes(diff_filtered));

        // copy non-zero rows
        for (int dest_row = 0; dest_row < n_nonzero_rows; dest_row++) {
            int src_row = rows_to_copy[dest_row];
            for (int i = 0; i < n_embd; i++) {
                float src_elem = ggml_get_f32_nd(a, i, src_row, 0, 0);
                ggml_set_f32_nd(diff_filtered, i, dest_row, 0, 0, src_elem);
            }
        }

        //print_debug_tensor(diff_filtered);

        return diff_filtered;
    }

    // we don't implement destructor, because we want to reuse callback_data. we just want to free the tensors
    void reset() {
        for (auto ptr : v_pos) free(ptr->data);
        for (auto ptr : v_neg) free(ptr->data);
        for (auto ptr : v_diff_filtered) free(ptr->data);
        v_pos.clear();
        v_neg.clear();
        v_diff_filtered.clear();
        for (auto & L : pos_rows) { L.data.clear(); L.rows = 0; }
        for (auto & L : neg_rows) { L.data.clear(); L.rows = 0; }
        if (ctx_ggml) {
            ggml_free(ctx_ggml);
        }
        ctx_ggml = nullptr;
    }
};

/**
 * process_ctx is used to store the ggml context for pre-post processing the diff vectors
 * in short, input => v_diff and output => v_final
 */
struct train_context {
    ggml_context * ctx_ggml;
    int n_embd;
    int n_layers;

    /* pair of prompts to be used for generating final vector */
    std::vector<std::string> positive_entries;
    std::vector<std::string> negative_entries;

    // each element of the vector correspond to one layer
    // NOTE: the last layer is discard. therefore, we will have (n_layers - 1) elements here
    // NOTE (2): v_diff is transposed from v_diff_tmp
    std::vector<struct ggml_tensor *> v_diff;  // vector of matrices of size [m, n_embd] where m ~ n_tokens * n_completions (v_diff contains no zero-rows)
    std::vector<struct ggml_tensor *> v_final; // vector of vectors of size [n_embd] to be written to file

    // to easily re-alloc when concat v_diff, we temporary store v_diff in a vector instead of a tensor
    // v_diff_tmp will get converted unto v_diff later on
    std::vector<std::vector<uint8_t>> v_diff_tmp;

    train_context(int n_embd_, int n_layers_) {
        n_embd = n_embd_;
        n_layers = n_layers_;
        struct ggml_init_params params_ggml = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_layers - 1) * 2u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_ggml = ggml_init(params_ggml);
        for (int il = 0; il < n_layers - 1; il++) {
            std::vector<uint8_t> empty;
            v_diff_tmp.push_back(empty);
            auto t = ggml_new_tensor_1d(ctx_ggml, GGML_TYPE_F32, n_embd);
            t->data = malloc(ggml_nbytes(t)); // TODO: get rid of malloc if possible
            v_final.push_back(t);
        }
    }

    // add new rows into existing tensor in v_diff_tmp
    void concat_diff_tmp(const std::vector<struct ggml_tensor *> & diff_filtered) {
        GGML_ASSERT((int) diff_filtered.size() == n_layers - 1);
        for (int il = 0; il < n_layers - 1; il++) {
            auto t = diff_filtered[il];
            auto & diff_tmp = v_diff_tmp[il];
            size_t curr_size = diff_tmp.size();
            diff_tmp.resize(curr_size + ggml_nbytes(t));
            memcpy(diff_tmp.data() + curr_size, t->data, ggml_nbytes(t));
        }
    }

    // build the v_diff tensors from v_diff_tmp (v_diff need to be transposed)
    // TODO @ngxson : maybe add option NOT to transpose v_diff; will be useful for "mean" method
    void build_v_diff(bool transpose) {
        printf("build_v_diff\n");
        for (int il = 0; il < n_layers - 1; il++) {
            auto & diff_tmp = v_diff_tmp[il];
            int n_elem = diff_tmp.size() / sizeof(float);
            GGML_ASSERT(n_elem % n_embd == 0);
            int n_rows = n_elem / n_embd;
            struct ggml_tensor * diff = transpose
                ? ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_rows, n_embd)
                : ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, n_rows);
            ggml_set_name(diff, (std::string("diff_") + std::to_string(il)).c_str());
            diff->data = malloc(ggml_nbytes(diff)); // TODO: get rid of this malloc if possible
            if (transpose) {
                // copy data & transpose
                float * arr = (float *) diff_tmp.data();
                for (int ir = 0; ir < n_rows; ++ir) {
                    for (int ic = 0; ic < n_embd; ++ic) {
                        float f = arr[ir*n_embd + ic];
                        ggml_set_f32_nd(diff, ir, ic, 0, 0, f);
                    }
                }
            } else {
                // only copy
                memcpy(diff->data, diff_tmp.data(), ggml_nbytes(diff));
            }
            v_diff.push_back(diff);
            print_debug_tensor(diff);
            // free memory of diff_tmp
            diff_tmp.resize(0);
        }
    }

    ~train_context() {
        for (auto ptr : v_final) free(ptr->data);
        for (auto ptr : v_diff) free(ptr->data);
        // no need to free v_diff_tmp, since we didn't use malloc
        ggml_free(ctx_ggml);
    }
};

struct tokenized_prompt {
    std::vector<llama_token> tokens_pos;
    std::vector<llama_token> tokens_neg;
    size_t max_seq_len;

    tokenized_prompt(llama_context * ctx, std::string pos, std::string neg) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        tokens_pos = common_tokenize(ctx, pos, add_bos, true);
        tokens_neg = common_tokenize(ctx, neg, add_bos, true);
        max_seq_len = std::max(tokens_pos.size(), tokens_neg.size());
        padding_seq(ctx, tokens_pos, max_seq_len);
        padding_seq(ctx, tokens_neg, max_seq_len);
    }

    void padding_seq(llama_context * ctx, std::vector<llama_token> & tokens, size_t len) {
        // TODO: customize padding token
        std::vector<llama_token> pad_tokens = common_tokenize(ctx, " ", false);
        llama_token pad_tok = pad_tokens.back();
        while (tokens.size() < len) {
            tokens.push_back(pad_tok);
        }
    }
};

//////////////////////////////////////////////////

template <typename T>
static std::string to_string(const T & val) {
    std::stringstream ss;
    ss << val;
    return ss.str();
}

static std::vector<std::string> ctrlvec_load_prompt_file(std::string path, bool skip_empty_lines) {
    std::vector<std::string> output;
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "error: unable to open file: %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    while (std::getline(file, line)) {
        bool is_skip = skip_empty_lines && line.empty();
        if (!is_skip) {
            string_process_escapes(line);
            output.push_back(line);
        }
    }
    file.close();
    return output;
}

//////////////////////////////////////////////////

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = (callback_data *) user_data;
    // the layer output: "l_out-<il>" [n_embd, rows], or on Qwen 4 (qwen4exp, 0336) "l_last-<il>" hc-wide [n_embd, hc, rows]
    // Lamplight 0347: kept by the layer number in the name (see callback_data)
    int il = callback_data::layer_of(t->name, "l_out");
    const bool wide = il < 0;
    if (wide) {
        il = callback_data::layer_of(t->name, "l_last");
    }
    if (ask) {
        return il >= 0 && il < (int) cb_data->pos_rows.size();
    }
    if (il >= 0 && t->buffer == nullptr) { // Lamplight 0549
        fprintf(stderr, "%s: %s exists only inside a merged kernel; collect with LLAMA_COLLECT=stop\n", __func__, t->name);
        exit(1);
    }
    if (il >= 0) {
        cb_data->save_layer(t, il, wide);
    }
    return true;
}

static bool get_hidden_layers(llama_context * ctx, std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        fprintf(stderr, "%s : failed to eval\n", __func__);
        return false;
    }
    return true;
}

static void export_gguf(const std::vector<struct ggml_tensor *> & v_ctrl, const std::string fname, const std::string model_hint) {
    struct gguf_context * ctx = gguf_init_empty();

    const std::string arch = "controlvector";
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    gguf_set_val_str(ctx, (arch + ".model_hint").c_str(), model_hint.c_str());
    gguf_set_val_i32(ctx, (arch + ".layer_count").c_str(), v_ctrl.size());

    for (size_t i = 0; i < v_ctrl.size(); ++i) {
        gguf_add_tensor(ctx, v_ctrl[i]);
        print_debug_tensor(v_ctrl[i]);
        printf("Added tensor: %s\n", v_ctrl[i]->name);
    }

    printf("%s: writing file...\n", __func__);
    gguf_write_to_file(ctx, fname.c_str(), false);
    printf("%s: wrote file '%s'\n", __func__, fname.c_str());
    gguf_free(ctx);
}

/**
 * Load prompt files and completion file.
 * Then format each pair of prompt + completion to make an entry.
 */
static int prepare_entries(common_params & params, train_context & ctx_train) {
    // load prompts
    std::vector<std::string> positive_prompts = ctrlvec_load_prompt_file(params.cvector_positive_file, true);
    std::vector<std::string> negative_prompts = ctrlvec_load_prompt_file(params.cvector_negative_file, true);
    if (positive_prompts.size() != negative_prompts.size()) {
        fprintf(stderr, "error: number of positive and negative prompts must be equal: %s has %zu lines, %s has %zu (empty lines don't count)\n",
            params.cvector_positive_file.c_str(), positive_prompts.size(), params.cvector_negative_file.c_str(), negative_prompts.size());
        return 1;
    }
    if (positive_prompts.empty()) {
        fprintf(stderr, "error: must provide at least one prompt pair\n");
        return 1;
    }
    ctx_train.positive_entries = positive_prompts;
    ctx_train.negative_entries = negative_prompts;
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    params.out_file = "control_vector.gguf";

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CVECTOR_GENERATOR, print_usage)) {
        return 1;
    }

    if (params.n_pca_iterations % params.n_pca_batch != 0) {
        fprintf(stderr, "PCA iterations must by multiply of PCA batch size\n");
        return 1;
    }


    callback_data cb_data;

    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    llama_print_build_info(llama_version());
    llama_backend_init();
    llama_numa_init(params.numa);

    // load the model to get hparams
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    common_collect_tap(ctx, GGML_EVAL_TAP_NODE, __func__); // Lamplight 0549

    // int n_ctx = llama_n_ctx(ctx);
    int n_layers = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);

    // get model hint param (a.k.a model arch name)
    char model_hint[128];
    llama_model_meta_val_str(model, "general.architecture", model_hint, 128);
    cb_data.stream_first = strcmp(model_hint, "nemochonk") == 0; // Lamplight 0615

    // init train_context
    train_context ctx_train(n_embd, n_layers);

    // load and prepare entries for training
    // Lamplight 0617 cvector-pairs: the result was ignored, so lists of different lengths wrote a file full of nan
    if (prepare_entries(params, ctx_train) != 0) {
        llama_backend_free();
        return 1;
    }

    // we have to pretokenize everything because otherwise we don't know how much overhead to allocate ctx_diffs_wrapped
    std::vector<tokenized_prompt> tokenized_prompts;
    size_t n_total_tokens = 0;
    for (size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        tokenized_prompt t(ctx, ctx_train.positive_entries[i], ctx_train.negative_entries[i]);
        n_total_tokens += 2 * t.max_seq_len;
        tokenized_prompts.push_back(std::move(t));
    }

    std::cout << "n_total_tokens: " << n_total_tokens << std::endl;

    for(size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        bool success = false;
        tokenized_prompt t = tokenized_prompts[i];
        cb_data.begin(n_layers, n_embd, t.max_seq_len);

        printf("Evaluating prompt[%d/%d]: \"%s\" - \"%s\" (%d tokens)\n",
            (int) i+1, (int) ctx_train.positive_entries.size(),
            tokens_to_str(ctx, t.tokens_pos.cbegin(), t.tokens_pos.cend()).c_str(),
            tokens_to_str(ctx, t.tokens_neg.cbegin(), t.tokens_neg.cend()).c_str(),
            (int) t.max_seq_len);

        cb_data.is_eval_pos = true;
        success = get_hidden_layers(ctx, t.tokens_pos);
        if (!success) break;

        cb_data.is_eval_pos = false;
        success = get_hidden_layers(ctx, t.tokens_neg);
        if (!success) break;

        // Lamplight 0347: every kept layer must be read whole, or the pair can't be used
        if (std::string why; !cb_data.complete(why)) {
            fprintf(stderr, "%s: prompt pair %zu: %s (%d layer outputs seen, %d read again, %d in pieces)\n",
                __func__, i + 1, why.c_str(), cb_data.n_seen, cb_data.n_dup, cb_data.n_split);
            llama_backend_free();
            return 1;
        }
        if (i == 0) {
            printf("%s: reading layers 0 .. %d (%d layer outputs seen, %d read again, %d in pieces)\n",
                __func__, n_layers - 2, cb_data.n_seen, cb_data.n_dup, cb_data.n_split);
        }

        // calculate diff and remove all zero rows
        auto v_diff_filtered = cb_data.calc_diff();

        // save & concat the filtered v_diff to ctx_train
        ctx_train.concat_diff_tmp(v_diff_filtered);

        // reset for next iteration
        cb_data.reset();
        cb_data.n_seen = cb_data.n_dup = cb_data.n_split = 0;
    }

    // done with the model, we can now free it to make gain some memory
    printf("Done evaluate prompts, unload model...\n");

    bool use_pca = params.cvector_dimre_method == DIMRE_METHOD_PCA;

    // prepare ctx_train for PCA
    ctx_train.build_v_diff(use_pca);

    if (use_pca) {
        // run PCA
        PCA::pca_params pca_params;
        pca_params.n_threads    = params.cpuparams.n_threads;
        pca_params.n_batch      = params.n_pca_batch;
        pca_params.n_iterations = params.n_pca_iterations;
        PCA::run_pca(pca_params, ctx_train.v_diff, ctx_train.v_final);
    } else {
        // run mean
        mean::run(ctx_train.v_diff, ctx_train.v_final);
    }

    // write output vectors to gguf
    export_gguf(ctx_train.v_final, params.out_file, model_hint);

    llama_backend_free();

    return 0;
}
