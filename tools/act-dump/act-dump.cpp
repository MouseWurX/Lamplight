// Lamplight 0315 act-dump (lab only): write a model's hidden state (the residual stream) after every asked layer, for
// every token of every prompt in a list. Read only: the model is not changed, nothing is sampled, nothing is sent anywhere.
//
//   llama-act-dump -m model.gguf --act-prompts prompts.txt --act-out DIR [--act-layers 10,20,30 | all]
//                  [--act-max 512] [--act-dtype f16|f32] [any llama args, e.g. -ngl 99, --control-vector-scaled f:s]
//
// prompts.txt: one prompt per line (a literal \n inside a line is a new line, a literal \\ a backslash; empty lines
// are skipped). Each prompt starts from an empty memory and is cut to --act-max tokens.
// The state read is the graph's "l_out-<il>" tensor: the stream after layer il, after a control vector if one is set
// (the place --control-vector and llama-server's POST /control-vector add theirs).
// Output in DIR, the same layout as the old Forge pod patch 0015, so its readers (interp.py) work unchanged:
//   layer-<il>.<dtype>  all prompts' tokens one after another, rows of n_embd values (n_tokens x n_embd, row major)
//   index.jsonl         one line per prompt: {"p": number, "n": tokens, "tokens": [token text, ...], "ids": [token id, ...]}
//                       (a token that is part of a character shows as U+FFFD in "tokens"; its id is exact)
//   info.json           {"n_embd", "n_layer", "layers", "prompts", "tokens", "dtype"}
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

struct act_state {
    std::map<int, FILE *>  files;   // layer -> output file
    std::map<int, size_t>  rows;    // layer -> rows written for the prompt being run
    int64_t                n_embd = 0;
    bool                   f16    = true;
    bool                   bad    = false;
    std::string            why;
    std::vector<float>     f32;
    std::vector<ggml_fp16_t> half;
};

int layer_of(const char * name) {
    if (strncmp(name, "l_out-", 6) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long il = strtol(name + 6, &end, 10);
    return (end && *end == '\0' && end != name + 6) ? (int) il : -1;
}

// the scheduler asks first (ask = true) whether we want a tensor, then hands it over once computed
bool on_tensor(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (act_state *) user_data;
    const int il = layer_of(t->name);
    if (il < 0 || st->files.count(il) == 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_embd || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
        st->bad = true;
        st->why = std::string("layer ") + std::to_string(il) + " gave an unexpected tensor (" + ggml_type_name(t->type) +
                  ", " + std::to_string(t->ne[0]) + " x " + std::to_string(t->ne[1]) + ")";
        return false;
    }
    const size_t n = (size_t) ggml_nelements(t);
    st->f32.resize(n);
    ggml_backend_tensor_get(t, st->f32.data(), 0, n * sizeof(float));
    size_t wrote;
    if (st->f16) {
        st->half.resize(n);
        ggml_fp32_to_fp16_row(st->f32.data(), st->half.data(), (int64_t) n);
        wrote = fwrite(st->half.data(), sizeof(ggml_fp16_t), n, st->files[il]);
    } else {
        wrote = fwrite(st->f32.data(), sizeof(float), n, st->files[il]);
    }
    if (wrote != n) {
        st->bad = true;
        st->why = "could not write layer " + std::to_string(il) + " (disk full?)";
        return false;
    }
    st->rows[il] += (size_t) t->ne[1];
    return true;
}

// length of the valid UTF-8 sequence at s[i], 0 if it is not one (a token can be half of a character)
size_t utf8_len(const std::string & s, size_t i) {
    const unsigned char c = s[i];
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 0;
    if (n == 0 || i + n > s.size()) {
        return 0;
    }
    for (size_t k = 1; k < n; k++) {
        if (((unsigned char) s[i + k] >> 6) != 0x2) {
            return 0;
        }
    }
    return n;
}

// a JSON string; bytes that are not valid UTF-8 become U+FFFD (the token ids are in "ids")
std::string json_str(const std::string & in) {
    std::string s;
    for (size_t i = 0; i < in.size();) {
        const size_t n = utf8_len(in, i);
        if (n == 0) {
            s += "\xEF\xBF\xBD";
            i++;
        } else {
            s.append(in, i, n);
            i += n;
        }
    }
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += (char) c;
                }
        }
    }
    return o + "\"";
}

std::string unescape(const std::string & line) {
    std::string out;
    for (size_t i = 0; i < line.size(); i++) {
        if (line[i] == '\\' && i + 1 < line.size() && (line[i + 1] == 'n' || line[i + 1] == '\\')) {
            out += line[i + 1] == 'n' ? '\n' : '\\';
            i++;
        } else {
            out += line[i];
        }
    }
    return out;
}

void print_act_usage(const char * argv0) {
    fprintf(stderr,
        "\nLamplight act-dump (lab only): the hidden state after every asked layer, for every token of a prompt list\n\n"
        "  %s -m model.gguf --act-prompts FILE --act-out DIR [--act-layers 10,20,30|all] [--act-max 512]\n"
        "        [--act-dtype f16|f32] [llama args]\n\n"
        "  --act-prompts FILE  one prompt per line (\\n in a line = new line)\n"
        "  --act-out DIR       writes layer-<il>.<dtype>, index.jsonl and info.json (DIR must exist)\n"
        "  --act-layers LIST   layers to read, 0 to n_layer - 1, comma-separated, or all (default all)\n"
        "  --act-max N         tokens per prompt at most (default 512)\n"
        "  --act-dtype T       f16 (default) or f32\n\n", argv0);
}

} // namespace

int main(int argc, char ** argv) {
    std::string prompts_file, layers_s = "all", out_dir, dtype = "f16";
    int max_tokens = 512;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "--act-prompts" && has) { prompts_file = argv[++i]; }
        else if (a == "--act-layers"  && has) { layers_s     = argv[++i]; }
        else if (a == "--act-out"     && has) { out_dir      = argv[++i]; }
        else if (a == "--act-max"     && has) { max_tokens   = atoi(argv[++i]); }
        else if (a == "--act-dtype"   && has) { dtype        = argv[++i]; }
        else {
            if (a == "-h" || a == "--help") {
                print_act_usage(argv[0]);
            }
            rest.push_back(argv[i]);
        }
    }
    if (prompts_file.empty() || out_dir.empty() || max_tokens < 1 || (dtype != "f16" && dtype != "f32")) {
        print_act_usage(argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    act_state st;
    st.f16 = dtype == "f16";
    params.cb_eval           = on_tensor;
    params.cb_eval_user_data = &st;
    params.warmup            = false;
    // one prompt = one step, so each layer's rows come in order and in one piece
    params.n_batch  = std::max(params.n_batch,  max_tokens);
    params.n_ubatch = std::max(params.n_ubatch, max_tokens);
    params.n_ctx    = std::max(params.n_ctx,    max_tokens);

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        fprintf(stderr, "act-dump: could not load the model\n");
        return 1;
    }
    const int n_layer = llama_model_n_layer(model);
    st.n_embd = llama_model_n_embd(model);

    std::vector<int> layers;
    if (layers_s == "all") {
        for (int l = 0; l < n_layer; l++) {
            layers.push_back(l);
        }
    } else {
        for (const auto & x : string_split<std::string>(layers_s, ',')) {
            char * end = nullptr;
            const long l = strtol(x.c_str(), &end, 10);
            if (x.empty() || *end != '\0' || l < 0 || l >= n_layer) {
                fprintf(stderr, "act-dump: \"%s\" is not a layer of this model (0 to %d)\n", x.c_str(), n_layer - 1);
                return 1;
            }
            if (st.files.count((int) l) == 0) {
                layers.push_back((int) l);
                st.files[(int) l] = nullptr;
            }
        }
    }
    const bool want_last = std::find(layers.begin(), layers.end(), n_layer - 1) != layers.end();

    for (int l : layers) {
        const std::string f = out_dir + "/layer-" + std::to_string(l) + "." + dtype;
        FILE * fp = fopen(f.c_str(), "wb");
        if (!fp) {
            fprintf(stderr, "act-dump: could not write %s\n", f.c_str());
            return 1;
        }
        st.files[l] = fp;
    }
    FILE * idx = fopen((out_dir + "/index.jsonl").c_str(), "wb");
    std::ifstream in(prompts_file);
    if (!idx || !in) {
        fprintf(stderr, "act-dump: could not %s\n", !idx ? "write the index" : ("read " + prompts_file).c_str());
        return 1;
    }

    // the last layer only keeps the rows that give an output, so ask for every token's output when it is read
    llama_batch batch = llama_batch_init(max_tokens, 0, 1);
    std::string line;
    int    p     = 0;
    size_t total = 0;
    int    rc    = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::vector<llama_token> toks = common_tokenize(ctx, unescape(line), true, true);
        if ((int) toks.size() > max_tokens) {
            toks.resize(max_tokens);
        }
        if (toks.empty()) {
            continue;
        }
        batch.n_tokens = (int32_t) toks.size();
        for (size_t i = 0; i < toks.size(); i++) {
            batch.token[i]     = toks[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = want_last || i + 1 == toks.size();
        }
        for (auto & r : st.rows) {
            r.second = 0;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, batch) != 0 || st.bad) {
            fprintf(stderr, "act-dump: prompt %d failed%s%s\n", p, st.bad ? ": " : "", st.why.c_str());
            rc = 1;
            break;
        }
        llama_synchronize(ctx);
        for (int l : layers) {
            if (st.rows[l] != toks.size()) {
                fprintf(stderr, "act-dump: prompt %d: layer %d gave %zu rows for %zu tokens (a looped or pruned layer?)\n",
                        p, l, st.rows[l], toks.size());
                rc = 1;
            }
        }
        if (rc != 0) {
            break;
        }
        fprintf(idx, "{\"p\":%d,\"n\":%d,\"tokens\":[", p, (int) toks.size());
        for (size_t i = 0; i < toks.size(); i++) {
            fprintf(idx, "%s%s", i ? "," : "", json_str(common_token_to_piece(ctx, toks[i])).c_str());
        }
        fprintf(idx, "],\"ids\":[");
        for (size_t i = 0; i < toks.size(); i++) {
            fprintf(idx, "%s%d", i ? "," : "", toks[i]);
        }
        fprintf(idx, "]}\n");
        total += toks.size();
        p++;
        if (p % 100 == 0) {
            fprintf(stderr, "act-dump: %d prompts, %zu tokens\n", p, total);
        }
    }
    llama_batch_free(batch);
    fclose(idx);
    for (auto & kv : st.files) {
        if (kv.second && fclose(kv.second) != 0) {
            rc = 1;
        }
    }
    if (rc != 0) {
        return rc;
    }

    FILE * info = fopen((out_dir + "/info.json").c_str(), "wb");
    if (!info) {
        fprintf(stderr, "act-dump: could not write info.json\n");
        return 1;
    }
    fprintf(info, "{\"n_embd\":%lld,\"n_layer\":%d,\"layers\":[", (long long) st.n_embd, n_layer);
    for (size_t i = 0; i < layers.size(); i++) {
        fprintf(info, "%s%d", i ? "," : "", layers[i]);
    }
    fprintf(info, "],\"prompts\":%d,\"tokens\":%zu,\"dtype\":\"%s\"}\n", p, total, dtype.c_str());
    fclose(info);

    printf("act-dump: %d prompts, %zu tokens, %zu layers -> %s\n", p, total, layers.size(), out_dir.c_str());
    return 0;
}
