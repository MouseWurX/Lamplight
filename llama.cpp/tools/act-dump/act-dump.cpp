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
// Lamplight 0332: qwen4exp (Qwen 4) names that tensor "l_last-<il>" and keeps hc streams [n_embd, hc, T]: its rows are
// the mean over the hc streams, n_embd wide. --act-at in reads "layer_inp-<il>" instead: the stream entering layer il,
// before its PLE / ple2 add (layer 0: right after the word lookup), hc-averaged by the graph (the model 1b fit target).
// Output in DIR, the same layout as the old Forge pod patch 0015, so its readers (interp.py) work unchanged:
//   layer-<il>.<dtype>  all prompts' tokens one after another, rows of n_embd values (n_tokens x n_embd, row major)
//   index.jsonl         one line per prompt: {"p": number, "n": tokens, "tokens": [token text, ...], "ids": [token id, ...]}
//                       (a token that is part of a character shows as U+FFFD in "tokens"; its id is exact)
//   info.json           {"n_embd", "n_layer", "layers", "prompts", "tokens", "dtype"}
//
// Lamplight 0327: what each expert of a mixture-of-experts layer really sees, per layer and per expert
// (--act-tensors in,act,out or experts; stream is the hidden state above and the default):
//   experts/layer-<il>/expert-<e>.in.<dtype>   the expert's input (the normed stream the router reads, "ffn_moe_in"), n_embd a row
//   experts/layer-<il>/expert-<e>.act.<dtype>  the input of its down projection (after gate, up and the activation), n_ff a row
//   experts/layer-<il>/expert-<e>.out.<dtype>  its own down output for that token, before the router weight, n_embd a row
//   experts/layer-<il>/expert-<e>.tok.i32      the token of each row: its number over all prompts, in index.jsonl's order
//   experts/layer-<il>/expert-<e>.w.f32        the router weight it got for that token (the one the layer multiplies by)
//   experts/counts.tsv                          layer, expert, rows; experts/info.json: sizes, kinds, layers
// A row per (token, picked expert). Files are keyed by the router's pick: with expert stand-ins on (LLAMA_MOE_STANDIN,
// one-word steps: --act-step 1, a MoE cache) a stood-in pick's act and out are the stand-in's, filed under the missed
// expert, which is what a heal adapter trains on (pair them with a plain run by token number). Not with a processor
// share (--moe-cache-cpu-share above 0): the layer then has two parts, and the tool stops with a message.
// --act-step N decodes each prompt N tokens at a time (default: the whole prompt in one step).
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
#include <set>
#include <filesystem>
#include <cmath>
#include <string>
#include <vector>

namespace {

// Lamplight 0327: one layer's expert tensors in the step being run
struct ex_layer {
    std::vector<int32_t> ids;  // [n_tok][n_used]
    std::vector<float>   w;    // [n_tok][n_used], the last weights tensor seen (the one the layer uses)
    std::vector<float>   in;   // [n_tok][n_embd]
    std::vector<float>   act;  // [n_tok][n_used][n_ff]
    int64_t n_used = 0, n_tok = 0, n_ff = 0;
    bool w_inner = false; // Lamplight 0549: the last weights tensor seen was never written
    bool has_ids = false, has_w = false, has_in = false, has_act = false;
};
// rows waiting to be appended to one expert's files
struct ex_buf {
    std::vector<uint8_t> data[3]; // in, act, out
    std::vector<int32_t> tok;
    std::vector<float>   w;
    size_t rows = 0, bytes = 0;
};
enum { EX_IN, EX_ACT, EX_OUT };
static const char * ex_kind[3] = { "in", "act", "out" };

struct act_state {
    std::map<int, FILE *>  files;   // layer -> output file
    std::map<int, size_t>  rows;    // layer -> rows written for the prompt being run
    int64_t                n_embd = 0;
    bool                   f16    = true;
    std::string            prefix = "l_out-"; // Lamplight 0332: "layer_inp-" (--act-at in) or "l_last-" (qwen4exp)
    bool                   hc_mean = false;   // Lamplight 0332: the tensor is hc-wide [n_embd, hc, T]: write the hc mean
    bool                   stream_first = false; // Lamplight 0615: nemochonk, l_out is [n_stream, n_embd*T]: write the stream mean
    bool                   bad    = false;
    std::string            why;
    std::vector<float>     f32;
    std::vector<ggml_fp16_t> half;
    // Lamplight 0327
    bool                   ex_on = false;
    bool                   ex_kinds[3] = { false, false, false };
    std::set<int>          ex_layers;
    std::string            ex_dir;
    std::string            dtype;
    std::map<int, ex_layer> ex_cur;          // this step
    std::set<int>          ex_done;          // layers emitted in this step
    std::map<std::pair<int, int>, ex_buf> ex_out;
    std::map<std::pair<int, int>, size_t> ex_rows;
    size_t                 ex_pending = 0;   // bytes waiting in ex_out
    int64_t                tok_base = 0;     // token number of the step's first token
    int64_t                n_ff = 0, n_expert = 0;
};

// "<base>-<il>": il, and base in *base; -1 if there is no layer number
int split_name(const char * name, std::string * base) {
    const char * dash = strrchr(name, '-');
    if (dash == nullptr || dash[1] == '\0') {
        return -1;
    }
    char * end = nullptr;
    const long il = strtol(dash + 1, &end, 10);
    if (!end || *end != '\0') {
        return -1;
    }
    base->assign(name, dash - name);
    return (int) il;
}

// the activations a MoE layer can feed its down projection with (build_moe_ffn's names)
bool is_moe_act(const std::string & b) {
    static const char * names[] = { "ffn_moe_swiglu", "ffn_moe_swiglu_limited", "ffn_moe_silu", "ffn_moe_situ", "ffn_moe_geglu",
        "ffn_moe_gelu", "ffn_moe_swiglu_oai", "ffn_moe_reglu", "ffn_moe_relu", "ffn_moe_relu_sqr" };
    for (const char * n : names) {
        if (b == n) {
            return true;
        }
    }
    return false;
}

bool is_moe_weights(const std::string & b) {
    return b == "ffn_moe_weights" || b == "ffn_moe_weights_softmax" || b == "ffn_moe_weights_norm" || b == "ffn_moe_weights_scaled" ||
           b == "ffn_moe_weights_dialed" || b == "ffn_moe_weights_standin";
}

// any tensor's values as rows of ne[0], whatever its strides (a top-k is a view of a wider sort)
template <typename T>
bool read_rows(const ggml_tensor * t, std::vector<T> & out) {
    if (t->nb[0] != sizeof(T)) {
        return false;
    }
    const int64_t n_rows = t->ne[1]*t->ne[2]*t->ne[3];
    out.resize((size_t) t->ne[0]*n_rows);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, out.data(), 0, out.size()*sizeof(T));
        return true;
    }
    size_t r = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++, r++) {
                ggml_backend_tensor_get(t, out.data() + r*t->ne[0], i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], t->ne[0]*sizeof(T));
            }
        }
    }
    return true;
}

void ex_append(act_state * st, std::vector<uint8_t> & dst, const float * x, int64_t n) {
    const size_t at = dst.size();
    if (st->dtype == "f16") {
        dst.resize(at + n*sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) (dst.data() + at), n);
    } else {
        dst.resize(at + n*sizeof(float));
        memcpy(dst.data() + at, x, n*sizeof(float));
    }
    st->ex_pending += dst.size() - at;
}

bool append_file(const std::string & path, const void * p, size_t n) {
    if (n == 0) {
        return true;
    }
    FILE * f = fopen(path.c_str(), "ab");
    if (!f) {
        return false;
    }
    const bool ok = fwrite(p, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}

// append every expert's waiting rows to its files
bool ex_flush(act_state * st) {
    for (auto & kv : st->ex_out) {
        ex_buf & b = kv.second;
        if (b.rows == 0) {
            continue;
        }
        const std::string dir = st->ex_dir + "/layer-" + std::to_string(kv.first.first);
        const std::string pre = dir + "/expert-" + std::to_string(kv.first.second);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        for (int k = 0; k < 3; k++) {
            if (st->ex_kinds[k] && !append_file(pre + "." + ex_kind[k] + "." + st->dtype, b.data[k].data(), b.data[k].size())) {
                st->bad = true;
                st->why = "could not write " + pre + " (disk full?)";
                return false;
            }
            b.data[k].clear();
        }
        if (!append_file(pre + ".tok.i32", b.tok.data(), b.tok.size()*sizeof(int32_t)) ||
            !append_file(pre + ".w.f32", b.w.data(), b.w.size()*sizeof(float))) {
            st->bad = true;
            st->why = "could not write " + pre + " (disk full?)";
            return false;
        }
        st->ex_rows[kv.first] += b.rows;
        b.tok.clear();
        b.w.clear();
        b.rows = 0;
    }
    st->ex_pending = 0;
    return true;
}

// the layer's down output came: every (token, pick) row goes to the picked expert
bool ex_emit(act_state * st, int il, const ggml_tensor * t) {
    ex_layer & L = st->ex_cur[il];
    auto fail = [&](const std::string & w) { st->bad = true; st->why = "layer " + std::to_string(il) + ": " + w; return false; };
    if (st->ex_done.count(il)) {
        return fail("two expert parts in one step (a processor share? run with --moe-cache-cpu-share 0)");
    }
    st->ex_done.insert(il);
    if (!L.has_ids) {
        return fail("no expert picks (ffn_moe_topk) before the down projection");
    }
    if ((st->ex_kinds[EX_IN] && !L.has_in) || (st->ex_kinds[EX_ACT] && !L.has_act)) {
        return fail(std::string("no ") + (!L.has_in && st->ex_kinds[EX_IN] ? "expert input (ffn_moe_in)" : "activation before the down projection") +
                    " in this brain's graph");
    }
    if (L.w_inner) { // Lamplight 0549
        return fail("the router weights it uses exist only inside a merged kernel: collect with LLAMA_COLLECT=stop");
    }
    std::vector<float> out;
    if (t->type != GGML_TYPE_F32 || !read_rows(t, out) || t->ne[1] != L.n_used || t->ne[2] != L.n_tok) {
        return fail("unexpected down output shape");
    }
    const int64_t n_embd = t->ne[0];
    for (int64_t ti = 0; ti < L.n_tok; ti++) {
        for (int64_t k = 0; k < L.n_used; k++) {
            const int32_t e = L.ids[ti*L.n_used + k];
            if (e < 0) {
                continue;
            }
            ex_buf & b = st->ex_out[{ il, e }];
            if (st->ex_kinds[EX_IN])  { ex_append(st, b.data[EX_IN],  L.in.data()  + ti*n_embd, n_embd); }
            if (st->ex_kinds[EX_ACT]) { ex_append(st, b.data[EX_ACT], L.act.data() + (ti*L.n_used + k)*L.n_ff, L.n_ff); }
            if (st->ex_kinds[EX_OUT]) { ex_append(st, b.data[EX_OUT], out.data()   + (ti*L.n_used + k)*n_embd, n_embd); }
            b.tok.push_back((int32_t) (st->tok_base + ti));
            b.w.push_back(L.has_w ? L.w[ti*L.n_used + k] : NAN);
            b.rows++;
            st->n_expert = std::max<int64_t>(st->n_expert, e + 1);
        }
    }
    st->ex_cur.erase(il);
    return st->ex_pending < ((size_t) 256 << 20) || ex_flush(st);
}

// Lamplight 0327: the expert tensors of the asked layers
int ex_wanted(const act_state * st, const char * name, std::string * base) {
    if (!st->ex_on || strncmp(name, "ffn_moe_", 8) != 0) {
        return -1;
    }
    const int il = split_name(name, base);
    if (il < 0 || st->ex_layers.count(il) == 0) {
        return -1;
    }
    const std::string & b = *base;
    if (b == "ffn_moe_topk" || b == "ffn_moe_down" || is_moe_weights(b) ||
            (b == "ffn_moe_in" && st->ex_kinds[EX_IN]) || (is_moe_act(b) && st->ex_kinds[EX_ACT])) {
        return il;
    }
    return -1;
}

bool on_expert_tensor(act_state * st, ggml_tensor * t, int il, const std::string & b) {
    ex_layer & L = st->ex_cur[il];
    if (b == "ffn_moe_topk") {
        if (t->type != GGML_TYPE_I32 || !read_rows(t, L.ids)) {
            st->bad = true; st->why = "layer " + std::to_string(il) + ": unexpected expert picks"; return false;
        }
        L.n_used = t->ne[0]; L.n_tok = t->ne[1]*t->ne[2]; L.has_ids = true;
    } else if (is_moe_weights(b)) {
        // the last one seen is the one the layer uses; normalised ones come as [picks, tokens] (Lamplight 0549: they were
        // passed over before, so the raw router share was saved for the brains that normalise)
        if (t->type == GGML_TYPE_F32 && (t->ne[0] == 1 || b == "ffn_moe_weights_norm") && read_rows(t, L.w)) {
            L.has_w = true;
            L.w_inner = false;
        }
    } else if (b == "ffn_moe_in") {
        if (t->type != GGML_TYPE_F32 || !read_rows(t, L.in)) {
            st->bad = true; st->why = "layer " + std::to_string(il) + ": unexpected expert input"; return false;
        }
        L.has_in = true;
    } else if (is_moe_act(b)) {
        if (t->type != GGML_TYPE_F32 || !read_rows(t, L.act)) {
            st->bad = true; st->why = "layer " + std::to_string(il) + ": unexpected activation"; return false;
        }
        L.n_ff = t->ne[0]; st->n_ff = t->ne[0]; L.has_act = true;
    } else if (b == "ffn_moe_down") {
        return ex_emit(st, il, t);
    }
    return true;
}

int layer_of(const char * name, const std::string & prefix) {
    const size_t n = prefix.size();
    if (strncmp(name, prefix.c_str(), n) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long il = strtol(name + n, &end, 10);
    return (end && *end == '\0' && end != name + n) ? (int) il : -1;
}

// the scheduler asks first (ask = true) whether we want a tensor, then hands it over once computed
bool on_tensor(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (act_state *) user_data;
    if (!ask && t->buffer == nullptr) { // Lamplight 0549
        // the router weights on their way (softmax, before normalising or scaling) can be inside the merged router kernel:
        // only the last ones count, the ones the layer uses, and those are always written
        std::string base;
        const int el = ex_wanted(st, t->name, &base);
        if (el >= 0 && is_moe_weights(base)) {
            st->ex_cur[el].has_w   = false;
            st->ex_cur[el].w_inner = true;
            return true;
        }
        st->bad = true;
        st->why = std::string(t->name) + " exists only inside a merged kernel in a normal run: collect it with LLAMA_COLLECT=stop "
                  "(kernels then run apart and round a little differently)";
        return false;
    }
    {
        std::string base;
        const int el = ex_wanted(st, t->name, &base);
        if (el >= 0) {
            return ask ? true : on_expert_tensor(st, t, el, base);
        }
    }
    const int il = layer_of(t->name, st->prefix);
    if (il < 0 || st->files.count(il) == 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || (st->stream_first ? t->ne[1] % st->n_embd != 0 : t->ne[0] != st->n_embd) || !ggml_is_contiguous(t) || (!st->hc_mean && t->ne[2] != 1) || t->ne[3] != 1) {
        st->bad = true;
        st->why = std::string("layer ") + std::to_string(il) + " gave an unexpected tensor (" + ggml_type_name(t->type) +
                  ", " + std::to_string(t->ne[0]) + " x " + std::to_string(t->ne[1]) + ")";
        return false;
    }
    size_t n = (size_t) ggml_nelements(t);
    st->f32.resize(n);
    ggml_backend_tensor_get(t, st->f32.data(), 0, n * sizeof(float));
    int64_t n_rows = t->ne[1];
    if (st->hc_mean) {
        // Lamplight 0332: [n_embd, hc, T] -> the mean over the hc streams, [n_embd, T] (summed in stream order, then
        // scaled, as the graph's hc_stream_mean does)
        const int64_t ne0 = t->ne[0], hc = t->ne[1], nt = t->ne[2];
        for (int64_t k = 0; k < nt; k++) {
            float * dst = st->f32.data() + k * ne0;
            const float * src = st->f32.data() + k * ne0 * hc;
            for (int64_t e = 0; e < ne0; e++) {
                float acc = src[e];
                for (int64_t s = 1; s < hc; s++) {
                    acc += src[s * ne0 + e];
                }
                dst[e] = acc * (1.0f / (float) hc);
            }
        }
        n      = (size_t) (ne0 * nt);
        n_rows = nt;
    }
    if (st->stream_first) {
        const int64_t hc = t->ne[0];
        n      = (size_t) t->ne[1];
        n_rows = t->ne[1] / st->n_embd;
        for (size_t i = 0; i < n; i++) {
            float acc = st->f32[i * hc];
            for (int64_t s = 1; s < hc; s++) {
                acc += st->f32[i * hc + s];
            }
            st->f32[i] = acc * (1.0f / (float) hc);
        }
    }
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
    st->rows[il] += (size_t) n_rows;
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
        "  --act-dtype T       f16 (default) or f32\n"
        "  --act-tensors LIST  stream (default: the hidden state after each layer), and for MoE layers in, act, out\n"
        "                      (per expert files under DIR/experts; experts = in,act,out), comma-separated\n"
        "  --act-at out|in     stream: out (default) = the stream after layer il; in = the stream entering layer il\n"
        "                      (before its PLE / ple2 add; layer 0: right after the word lookup), via the engine's layer\n"
        "                      inputs. Hyper-connection brains (qwen4exp) write the mean over the hc streams, n_embd a row\n"
        "  --act-step N        decode each prompt N tokens at a time (default: whole prompt; 1 lets expert stand-ins play)\n\n", argv0);
}

} // namespace

int main(int argc, char ** argv) {
    std::string prompts_file, layers_s = "all", out_dir, dtype = "f16";
    int max_tokens = 512;
    int step = 0;                     // Lamplight 0327: tokens a step (0: the whole prompt)
    std::string kinds_s = "stream";   // Lamplight 0327
    std::string at = "out";           // Lamplight 0332
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "--act-prompts" && has) { prompts_file = argv[++i]; }
        else if (a == "--act-layers"  && has) { layers_s     = argv[++i]; }
        else if (a == "--act-out"     && has) { out_dir      = argv[++i]; }
        else if (a == "--act-max"     && has) { max_tokens   = atoi(argv[++i]); }
        else if (a == "--act-dtype"   && has) { dtype        = argv[++i]; }
        else if (a == "--act-tensors" && has) { kinds_s      = argv[++i]; }
        else if (a == "--act-step"    && has) { step         = atoi(argv[++i]); }
        else if (a == "--act-at"      && has) { at           = argv[++i]; }
        else {
            if (a == "-h" || a == "--help") {
                print_act_usage(argv[0]);
            }
            rest.push_back(argv[i]);
        }
    }
    if (prompts_file.empty() || out_dir.empty() || max_tokens < 1 || (dtype != "f16" && dtype != "f32") || (at != "out" && at != "in")) {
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
    st.dtype = dtype;
    bool want_stream = false;
    for (const auto & k : string_split<std::string>(kinds_s, ',')) {
        if      (k == "stream")  { want_stream = true; }
        else if (k == "in")      { st.ex_kinds[EX_IN]  = true; }
        else if (k == "act")     { st.ex_kinds[EX_ACT] = true; }
        else if (k == "out")     { st.ex_kinds[EX_OUT] = true; }
        else if (k == "experts") { st.ex_kinds[EX_IN] = st.ex_kinds[EX_ACT] = st.ex_kinds[EX_OUT] = true; }
        else {
            fprintf(stderr, "act-dump: --act-tensors: \"%s\" is not stream, in, act, out or experts\n", k.c_str());
            return 1;
        }
    }
    st.ex_on = st.ex_kinds[EX_IN] || st.ex_kinds[EX_ACT] || st.ex_kinds[EX_OUT];
    if (step < 0 || step > max_tokens) {
        fprintf(stderr, "act-dump: --act-step must be 1 to --act-max\n");
        return 1;
    }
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
    const bool can_tap = common_collect_tap(ctx, GGML_EVAL_TAP_NODE, "act-dump"); // Lamplight 0549
    bool tap_on     = can_tap;
    bool stops_said = false;
    const int n_layer = llama_model_n_layer(model);
    st.n_embd = llama_model_n_embd(model);
    // Lamplight 0332: which stream tensor to read
    char arch[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const bool is_hc = strcmp(arch, "qwen4exp") == 0;
    if (at == "in") {
        st.prefix = "layer_inp-"; // the graph builds it hc-averaged already (qwen4exp: hc_stream_mean)
    } else if (is_hc) {
        st.prefix  = "l_last-";   // qwen4exp's layer output, hc-wide [n_embd, hc, T]
        st.hc_mean = true;
    } else if (strcmp(arch, "nemochonk") == 0) {
        st.stream_first = true;
    }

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
            if (std::find(layers.begin(), layers.end(), (int) l) == layers.end()) {
                layers.push_back((int) l);
            }
        }
    }
    const bool want_last = want_stream && at == "out" && std::find(layers.begin(), layers.end(), n_layer - 1) != layers.end();
    if (want_stream && at == "in") {
        for (int l : layers) {
            llama_set_embeddings_layer_inp(ctx, (uint32_t) l, true);
        }
    }
    if (st.ex_on) {
        st.ex_layers.insert(layers.begin(), layers.end());
        st.ex_dir = out_dir + "/experts";
        std::error_code ec;
        std::filesystem::remove_all(st.ex_dir, ec); // the files are appended to: start clean
        std::filesystem::create_directories(st.ex_dir, ec);
        if (ec) {
            fprintf(stderr, "act-dump: could not make %s\n", st.ex_dir.c_str());
            return 1;
        }
    }

    for (int l : want_stream ? layers : std::vector<int>{}) {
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
        for (auto & r : st.rows) {
            r.second = 0;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const size_t n_step = step > 0 ? (size_t) step : toks.size();
        for (size_t s0 = 0; s0 < toks.size() && rc == 0; s0 += n_step) {
            const size_t s1 = std::min(toks.size(), s0 + n_step);
            batch.n_tokens = (int32_t) (s1 - s0);
            for (size_t i = s0; i < s1; i++) {
                batch.token[i - s0]     = toks[i];
                batch.pos[i - s0]       = (llama_pos) i;
                batch.n_seq_id[i - s0]  = 1;
                batch.seq_id[i - s0][0] = 0;
                batch.logits[i - s0]    = want_last || i + 1 == s1;
            }
            // a step of one word on a card adds the experts' outputs up in the kernel that makes them (0436), so each expert's
            // own output is never written: those steps, and only those, are collected with stops
            const bool tap = can_tap && !(st.ex_on && batch.n_tokens == 1);
            if (tap != tap_on) {
                if (!tap && !stops_said) {
                    fprintf(stderr, "act-dump: steps of one word are collected with stops: a normal run never writes one expert's own output there\n");
                    stops_said = true;
                }
                llama_set_eval_tap(ctx, tap ? GGML_EVAL_TAP_NODE : 0);
                tap_on = tap;
            }
            st.tok_base = (int64_t) (total + s0);
            st.ex_cur.clear();
            st.ex_done.clear();
            if (llama_decode(ctx, batch) != 0 || st.bad) {
                fprintf(stderr, "act-dump: prompt %d failed%s%s\n", p, st.bad ? ": " : "", st.why.c_str());
                rc = 1;
                break;
            }
            llama_synchronize(ctx);
            if (st.ex_on && st.ex_done.empty()) {
                fprintf(stderr, "act-dump: none of the asked layers has experts (--act-tensors in/act/out are for MoE layers)\n");
                rc = 1;
            }
        }
        if (rc != 0) {
            break;
        }
        for (int l : want_stream ? layers : std::vector<int>{}) {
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
    if (st.ex_on && rc == 0 && !ex_flush(&st)) {
        fprintf(stderr, "act-dump: %s\n", st.why.c_str());
        rc = 1;
    }
    if (st.ex_on && rc == 0) {
        FILE * cf = fopen((st.ex_dir + "/counts.tsv").c_str(), "wb");
        FILE * xf = fopen((st.ex_dir + "/info.json").c_str(), "wb");
        if (!cf || !xf) {
            fprintf(stderr, "act-dump: could not write the expert counts\n");
            return 1;
        }
        fprintf(cf, "layer\texpert\trows\n");
        size_t n_rows = 0;
        for (const auto & kv : st.ex_rows) {
            fprintf(cf, "%d\t%d\t%zu\n", kv.first.first, kv.first.second, kv.second);
            n_rows += kv.second;
        }
        fclose(cf);
        fprintf(xf, "{\"n_embd\":%lld,\"n_ff\":%lld,\"n_expert_seen\":%lld,\"kinds\":[", (long long) st.n_embd, (long long) st.n_ff, (long long) st.n_expert);
        bool first = true;
        for (int k = 0; k < 3; k++) {
            if (st.ex_kinds[k]) {
                fprintf(xf, "%s\"%s\"", first ? "" : ",", ex_kind[k]);
                first = false;
            }
        }
        fprintf(xf, "],\"layers\":[");
        first = true;
        for (int l : layers) {
            fprintf(xf, "%s%d", first ? "" : ",", l);
            first = false;
        }
        fprintf(xf, "],\"rows\":%zu,\"dtype\":\"%s\",\"step\":%d,\"row\":\"one per (token, picked expert); tok.i32 = token number over all prompts; w.f32 = router weight\"}\n",
                n_rows, dtype.c_str(), step);
        fclose(xf);
    }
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
    fprintf(info, "],\"prompts\":%d,\"tokens\":%zu,\"dtype\":\"%s\",\"at\":\"%s\",\"tensor\":\"%s<il>%s\"}\n", p, total, dtype.c_str(),
            at.c_str(), st.prefix.c_str(), st.hc_mean || (is_hc && at == "in") ? " (hc mean)" : st.stream_first ? " (stream mean)" : "");
    fclose(info);

    printf("act-dump: %d prompts, %zu tokens, %zu layers -> %s\n", p, total, layers.size(), out_dir.c_str());
    return 0;
}
