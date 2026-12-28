// Lamplight 0626: what llama-input-sums should give, worked out the plain way for lamplight/tests/input-sums.py: the brain is
// stopped at every matrix product, the rows that it reads are copied out, and x x^T is added up one number at a time.
// input-sums-step <brain.gguf> <text> <out dir> <n_ctx> <pieces> <ngl> [device]
// input-sums-step compare <dir a> <dir b>: two runs of llama-input-sums, how far b's sums are from a's
// Writes <weight>.f64 (n x n doubles for each expert) and counts.tsv (weight, n, experts, rows of each expert).
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct sums {
    int64_t n = 0;
    std::vector<double>  xx;
    std::vector<int64_t> rows;
};

static std::map<std::string, sums> all;

static std::vector<char> bytes_of(const ggml_tensor * t) {
    std::vector<char> res(ggml_nbytes(t));
    ggml_backend_tensor_get(t, res.data(), 0, res.size());
    return res;
}

static bool on_node(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) {
        return !ask;
    }
    const ggml_tensor * w = t->src[0], * x = t->src[1];
    std::string name = w->name;
    if (name.find('#') != std::string::npos) {
        name = name.substr(name.find('#') + 1);
        name = name.substr(0, name.rfind('#'));
    }
    if (name.rfind("blk.", 0) != 0 || x->type != GGML_TYPE_F32) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    const bool moe = t->op == GGML_OP_MUL_MAT_ID;
    if (!moe && w->ne[2]*w->ne[3] != 1) {
        return true;
    }
    sums & s = all[name];
    const int64_t n = x->ne[0], n_exp = moe ? w->ne[2] : 1;
    if (s.n == 0) {
        s.n = n;
        s.xx.resize(n*n*n_exp);
        s.rows.resize(n_exp);
    }
    const std::vector<char> data = bytes_of(x);
    const std::vector<char> ids  = moe ? bytes_of(t->src[2]) : std::vector<char>();
    const int64_t n2 = moe ? t->src[2]->ne[0] : x->ne[1];
    for (int64_t i3 = 0; i3 < x->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < x->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < n2; i1++) {
                int32_t e = 0;
                if (moe) {
                    memcpy(&e, ids.data() + i1*t->src[2]->nb[0] + i2*t->src[2]->nb[1], sizeof(e));
                }
                const float * v = (const float *) (data.data() + (i1 % x->ne[1])*x->nb[1] + i2*x->nb[2] + i3*x->nb[3]);
                double * out = s.xx.data() + e*n*n;
                for (int64_t i = 0; i < n; i++) {
                    for (int64_t j = 0; j < n; j++) {
                        out[i*n + j] += (double) v[i]*v[j];
                    }
                }
                s.rows[e]++;
            }
        }
    }
    return true;
}

static int compare(const std::string & a, const std::string & b) {
    const auto text_of = [](const std::string & path) {
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::string ia = text_of(a + "/index.json"), ib = text_of(b + "/index.json");
    if (ia.empty() || ib.empty()) {
        printf("no index.json\n");
        return 1;
    }
    double worst = 0.0, sum = 0.0;
    int n_files = 0, n_bad = 0;
    const std::string key = "{\"file\":\"";
    for (size_t at = ia.find(key); at != std::string::npos; at = ia.find(key, at + 1)) {
        const size_t from = at + key.size();
        const std::string name = ia.substr(from, ia.find('"', from) - from);
        std::ifstream fa(a + "/" + name, std::ios::binary), fb(b + "/" + name, std::ios::binary);
        std::vector<float> va(1 << 20), vb(1 << 20);
        double dd = 0.0, aa = 0.0;
        bool same_size = fa.good() && fb.good();
        while (same_size) {
            fa.read((char *) va.data(), va.size()*sizeof(float));
            fb.read((char *) vb.data(), vb.size()*sizeof(float));
            same_size = fa.gcount() == fb.gcount();
            const size_t n = fa.gcount()/sizeof(float);
            for (size_t i = 0; i < n && same_size; i++) {
                dd += ((double) va[i] - vb[i])*((double) va[i] - vb[i]);
                aa += (double) va[i]*va[i];
            }
            if (n < va.size()) {
                break;
            }
        }
        n_files++;
        if (!same_size || aa == 0.0) {
            printf("%s: missing, empty or another size\n", name.c_str());
            n_bad++;
            continue;
        }
        const double off = sqrt(dd/aa);
        sum += off;
        worst = std::max(worst, off);
    }
    printf("COMPARE files %d bad %d mean %.2e worst %.2e rows %s\n", n_files, n_bad, sum/std::max(1, n_files - n_bad), worst, ia == ib ? "same" : "differ");
    return n_files > 0 && n_bad == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 4 && std::string(argv[1]) == "compare") {
        return compare(argv[2], argv[3]);
    }
    if (argc < 7) {
        return 2;
    }
    const std::string out = argv[3];
    const int n_ctx = atoi(argv[4]), n_piece = atoi(argv[5]);
    std::ifstream in(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); } }, nullptr);
    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[6]);
    ggml_backend_dev_t devs[2] = { argc > 7 ? ggml_backend_dev_by_name(argv[7]) : nullptr, nullptr };
    mp.devices = devs;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = n_ctx;
    cp.cb_eval = on_node;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 8);
    tokens.resize(std::max(0, llama_tokenize(vocab, text.data(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), true, false)));
    if ((int) tokens.size() < n_ctx*n_piece) {
        fprintf(stderr, "the text has only %zu tokens\n", tokens.size());
        return 1;
    }
    llama_batch batch = llama_batch_init(n_ctx, 0, 1);
    for (int c = 0; c < n_piece; c++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = n_ctx;
        for (int i = 0; i < n_ctx; i++) {
            batch.token[i]     = i == 0 && llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : tokens[c*n_ctx + i];
            batch.pos[i]       = i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            return 1;
        }
    }
    FILE * counts = fopen((out + "/counts.tsv").c_str(), "wb");
    if (!counts) {
        return 1;
    }
    for (const auto & [name, s] : all) {
        FILE * f = fopen((out + "/" + name + ".f64").c_str(), "wb");
        fwrite(s.xx.data(), sizeof(double), s.xx.size(), f);
        fclose(f);
        fprintf(counts, "%s\t%lld", name.c_str(), (long long) s.n);
        for (const int64_t r : s.rows) {
            fprintf(counts, "\t%lld", (long long) r);
        }
        fprintf(counts, "\n");
    }
    fclose(counts);
    return 0;
}
