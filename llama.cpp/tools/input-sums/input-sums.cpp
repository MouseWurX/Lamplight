// Lamplight 0626 input-sums (lab only): runs a text and writes, for every matrix of the chosen layers, the sum of x x^T over
// all the rows x it read (for a brain with experts: for each expert, over the rows it was picked for) and how many rows
// those were. A rounding step in the style of GPTQ works from these sums.
//
// The sums are worked out where the brain runs, in memory of their own beside the graph (llama_set_input_sums), so nothing
// is copied out while it runs. A matrix with n inputs takes n*n*4 bytes, for each expert: when the chosen layers don't fit
// at once, the text is run several times, each time for the next matrices.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

// a piece of sums never gets bigger: Vulkan binds at most 4 GiB of a buffer at once, some drivers less
static constexpr size_t MAX_PIECE = 1024u*1024u*1024u;

struct sums_options {
    std::string       out_dir;
    std::string       layers = "all";
    std::string       match;
    size_t            mib    = 0;
    bool              half   = false;
    bool              ram    = false;
    bool              output = false;
    std::vector<bool> want; // by layer
    std::regex        re;
};

static void print_sums_usage(const char * argv0) {
    printf("\nllama-input-sums (Lamplight, lab only): the sums of x x^T of what each matrix reads, over a text\n\n");
    printf("  %s -m brain.gguf -f text.txt --sums-out DIR [-c 512] [-b 2048] [-ub 512] [--chunks N] [options]\n\n", argv0);
    printf("  --sums-out DIR      where the files go\n");
    printf("  --sums-layers L     all, or a list like 0-3,7 (default: all)\n");
    printf("  --sums-match RE     only matrices whose name holds this regular expression, as in ffn_.*_exps\n");
    printf("  --sums-output       the output matrix too, where it reads the last layer's rows\n");
    printf("  --sums-mib N        memory for the sums at a time, on each device (default: what is free, less 512)\n");
    printf("  --sums-half         write only the lower triangle, row by row (1 + 2 + ... + n numbers): half the disk\n");
    printf("  --sums-ram          keep the sums in RAM and add them up on the processor: slow\n\n");
    printf("  DIR gets one file of 32-bit floats for each input, and index.json: which matrices read it, its size n, and for\n");
    printf("  each expert the rows it holds. A file is n x n numbers for each expert, expert after expert. Nothing is divided.\n");
    printf("  The text is cut into pieces of -c tokens, each run by itself. The usual options of the other tools work too.\n\n");
}

static int layer_of(const std::string & name) {
    int il = -1;
    return sscanf(name.c_str(), "blk.%d.", &il) == 1 ? il : -1;
}

static bool wanted(const sums_options & o, const std::string & name) {
    const int il = layer_of(name);
    if (il < 0) {
        if (!o.output || (name != "output.weight" && name != "token_embd.weight")) {
            return false;
        }
    } else if (o.layers != "all" && (il >= (int) o.want.size() || !o.want[il])) {
        return false;
    }
    return o.match.empty() || std::regex_search(name, o.re);
}

// all the matrices that read one input
struct sums_group {
    std::vector<std::string>    weights;
    int                         il;
    int64_t                     n;
    int64_t                     n_expert; // 1 for a plain matrix
    bool                        moe;
    ggml_backend_buffer_type_t  buft;
    int64_t                     probe_rows; // read in the first step, which asks for one output only
    std::vector<uint32_t>       rows;
    std::string                 file;
    size_t expert_bytes() const { return (size_t) n*(n + 1)*sizeof(float); }
};

// what is summed at once of a group: some of its experts
struct sums_piece {
    size_t        group;
    int64_t       expert0;
    int64_t       n_expert;
    ggml_tensor * sums = nullptr;
};

struct probe_state {
    const sums_options                                               * opt;
    std::vector<sums_group>                                            groups;
    std::map<std::pair<const ggml_tensor *, const ggml_tensor *>, size_t> by_input;
    std::set<std::string>                                              seen;
    std::set<std::string>                                              left_out;
};

// sees every node of the first step and stops at none: which matrices are read, and which of them read the same input
static bool on_node(ggml_tensor * t, bool ask, void * user) {
    if (!ask || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return !ask;
    }
    probe_state & st = *(probe_state *) user;
    const ggml_tensor * w   = t->src[0];
    const ggml_tensor * x   = t->src[1];
    const ggml_tensor * ids = t->op == GGML_OP_MUL_MAT_ID ? t->src[2] : nullptr;
    // on another device the scheduler reads a copy of the weight: "device#name#copy"
    std::string name = w->name;
    const size_t a = name.find('#'), b = name.rfind('#');
    if (a != std::string::npos && b > a) {
        name = name.substr(a + 1, b - a - 1);
    }
    if (!wanted(*st.opt, name) || !st.seen.insert(name).second) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || (ids == nullptr && w->ne[2]*w->ne[3] != 1)) {
        st.left_out.insert(name);
        return false;
    }
    const auto [it, is_new] = st.by_input.insert({ { x, ids }, st.groups.size() });
    if (is_new) {
        const ggml_tensor * mem = x->view_src ? x->view_src : x;
        sums_group g;
        g.il       = layer_of(name);
        g.n        = x->ne[0];
        g.n_expert = ids ? w->ne[2] : 1;
        g.moe      = ids != nullptr;
        g.buft     = mem->buffer ? ggml_backend_buffer_get_type(mem->buffer) : nullptr;
        g.probe_rows = ids ? ids->ne[1] : ggml_nrows(x);
        st.groups.push_back(g);
    }
    st.groups[it->second].weights.push_back(name);
    return false;
}

// the most that one layer's sums can take, from the file's header, before the brain is loaded
static size_t biggest_layer(const common_params & params, const sums_options & opt) {
    std::map<int, std::map<std::string, size_t>> need;
    for (const auto & path : params.model.get_paths()) {
        ggml_context * meta = nullptr;
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
        gguf_context * gguf = gguf_init_from_file(path.c_str(), gp);
        if (gguf == nullptr) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
            const std::string name = t->name;
            if (!wanted(opt, name) || t->ne[1] < 2 || name.find("norm") != std::string::npos) {
                continue;
            }
            // the usual matrices that read the same input count once
            std::string key = std::regex_replace(name, std::regex("ffn_(gate|up|gate_up)(_exps|_shexp)?\\."), "ffn_in$2.");
            key = std::regex_replace(key, std::regex("attn_(q|k|v|qkv)\\."), "attn_in.");
            size_t & bytes = need[layer_of(name)][key];
            bytes = std::max(bytes, (size_t) t->ne[0]*(t->ne[0] + 1)*sizeof(float)*(name.find("_exps") != std::string::npos ? t->ne[2] : 1));
        }
        gguf_free(gguf);
        ggml_free(meta);
    }
    size_t most = 0;
    for (const auto & [il, by_key] : need) {
        size_t sum = 0;
        for (const auto & [key, bytes] : by_key) {
            sum += bytes;
        }
        most = std::max(most, sum);
    }
    return most;
}

static bool write_index(const sums_options & opt, const std::vector<sums_group> & groups, const common_params & params, int n_ctx, int n_chunk) {
    FILE * f = fopen((opt.out_dir + "/index.json").c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    std::string model = std::filesystem::path(params.model.path).filename().string();
    for (char & c : model) {
        c = c == '"' || c == '\\' || (unsigned char) c < 32 ? '_' : c;
    }
    fprintf(f, "{\"model\":\"%s\",\"n_ctx\":%d,\"chunks\":%d,\"tokens\":%lld,\"form\":\"%s\",\"dtype\":\"f32\",\"inputs\":[", model.c_str(), n_ctx, n_chunk,
            (long long) n_ctx*n_chunk, opt.half ? "lower" : "full");
    bool first = true;
    for (const auto & g : groups) {
        if ((int64_t) g.rows.size() != g.n_expert) {
            continue; // not done yet
        }
        fprintf(f, "%s\n{\"file\":\"%s\",\"weights\":[", first ? "" : ",", g.file.c_str());
        for (size_t i = 0; i < g.weights.size(); i++) {
            fprintf(f, "%s\"%s\"", i ? "," : "", g.weights[i].c_str());
        }
        fprintf(f, "],\"layer\":%d,\"n\":%lld,\"experts\":%lld,\"rows\":[", g.il, (long long) g.n, (long long) (g.moe ? g.n_expert : 0));
        for (size_t e = 0; e < g.rows.size(); e++) {
            fprintf(f, "%s%u", e ? "," : "", g.rows[e]);
        }
        fprintf(f, "]}");
        first = false;
    }
    fprintf(f, "\n]}\n");
    return fclose(f) == 0;
}

// the card holds the lower triangle: the other half is its mirror image
static bool write_piece(const sums_options & opt, sums_group & g, const sums_piece & p) {
    const std::string path = opt.out_dir + "/" + g.file;
    FILE * f = fopen(path.c_str(), p.expert0 == 0 ? "wb" : "ab");
    if (f == nullptr) {
        return false;
    }
    const int64_t n = g.n;
    std::vector<float> m(n*(n + 1));
    bool ok = true;
    for (int64_t e = 0; e < p.n_expert && ok; e++) {
        ggml_backend_tensor_get(p.sums, m.data(), e*p.sums->nb[2], g.expert_bytes());
        uint32_t rows;
        memcpy(&rows, m.data() + n*n, sizeof(rows));
        g.rows.push_back(rows);
        if (opt.half) {
            for (int64_t i = 0; i < n && ok; i++) {
                ok = fwrite(m.data() + i*n, sizeof(float), i + 1, f) == (size_t) (i + 1);
            }
            continue;
        }
        for (int64_t i0 = 0; i0 < n; i0 += 64) {
            for (int64_t j0 = 0; j0 <= i0; j0 += 64) {
                for (int64_t i = i0; i < std::min(i0 + 64, n); i++) {
                    for (int64_t j = j0; j < std::min(j0 + 64, i); j++) {
                        m[j*n + i] = m[i*n + j];
                    }
                }
            }
        }
        ok = fwrite(m.data(), sizeof(float), n*n, f) == (size_t) (n*n);
    }
    return fclose(f) == 0 && ok;
}

struct text_runner {
    llama_context *          ctx;
    std::vector<llama_token> tokens;
    int                      n_ctx;   // tokens of a piece of text
    int                      n_batch;
    int                      n_seq;   // pieces run side by side
    bool                     add_bos;
    llama_token              bos;
    llama_batch              batch;

    // one step of at most n_batch tokens. all_rows: ask for every row's output, not only the last one's
    bool step(int chunk, int n_side, int pos, bool all_rows) {
        const int n = std::min(n_ctx - pos, n_batch);
        batch.n_tokens = 0;
        for (int s = 0; s < n_side; s++) {
            for (int k = 0; k < n; k++) {
                const bool is_bos = add_bos && pos + k == 0;
                const int i = batch.n_tokens++;
                batch.token[i]     = is_bos ? bos : tokens[(size_t) (chunk + s)*n_ctx + pos + k];
                batch.pos[i]       = pos + k;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = s;
                batch.logits[i]    = all_rows || k == n - 1;
            }
        }
        return llama_decode(ctx, batch) == 0;
    }

    bool run(int n_chunk, bool all_rows, int pass, int n_pass) {
        const int64_t t0 = ggml_time_us();
        for (int c = 0; c < n_chunk; c += n_seq) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const int n_side = std::min(n_seq, n_chunk - c);
            for (int pos = 0; pos < n_ctx; pos += n_batch) {
                if (!step(c, n_side, pos, all_rows)) {
                    LOG_ERR("input-sums: the brain failed at piece %d\n", c);
                    return false;
                }
            }
            llama_synchronize(ctx);
            const double s = (ggml_time_us() - t0)*1e-6;
            if (c == 0 || c + n_side >= n_chunk || (c/n_seq) % 16 == 0) {
                LOG_INF("input-sums: pass %d of %d, piece %d of %d, %.0f tokens/s\n", pass, n_pass, c + n_side, n_chunk, (double) (c + n_side)*n_ctx/s);
            }
        }
        return true;
    }
};

int main(int argc, char ** argv) {
    sums_options opt;
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "--sums-out"    && has) { opt.out_dir = argv[++i]; }
        else if (a == "--sums-layers" && has) { opt.layers  = argv[++i]; }
        else if (a == "--sums-match"  && has) { opt.match   = argv[++i]; }
        else if (a == "--sums-mib"    && has) { opt.mib     = strtoull(argv[++i], nullptr, 10); }
        else if (a == "--sums-half")          { opt.half    = true; }
        else if (a == "--sums-ram")           { opt.ram     = true; }
        else if (a == "--sums-output")        { opt.output  = true; }
        else {
            if (a == "-h" || a == "--help") {
                print_sums_usage(argv[0]);
            }
            rest.push_back(argv[i]);
        }
    }
    if (opt.out_dir.empty() && argc > 1 && rest.size() == (size_t) argc) {
        // -h goes on to the usual options below
    } else if (opt.out_dir.empty()) {
        print_sums_usage(argv[0]);
        return 1;
    }

    common_params params;
    params.n_ctx  = 512;
    params.escape = false;
    params.warmup = false;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_IMATRIX)) {
        return 1;
    }
    if (opt.out_dir.empty() || params.prompt.empty() || params.n_ctx < 2) {
        LOG_ERR("input-sums: needs --sums-out, a text (-f) and -c of at least 2\n");
        return 1;
    }
    if (opt.layers != "all") {
        for (const auto & part : string_split<std::string>(opt.layers, ',')) {
            int l0 = -1, l1 = -1, used = 0;
            const int got = sscanf(part.c_str(), "%d%n-%d%n", &l0, &used, &l1, &used);
            if (got < 1 || used != (int) part.size() || l0 < 0 || (got == 2 && l1 < l0) || l0 > 9999 || l1 > 9999) {
                LOG_ERR("input-sums: --sums-layers: \"%s\" is not a layer or a range\n", part.c_str());
                return 1;
            }
            l1 = got == 2 ? l1 : l0;
            opt.want.resize(std::max(opt.want.size(), (size_t) l1 + 1));
            std::fill(opt.want.begin() + l0, opt.want.begin() + l1 + 1, true);
        }
    }
    try {
        opt.re = std::regex(opt.match);
    } catch (const std::regex_error &) {
        LOG_ERR("input-sums: --sums-match: \"%s\" is not a regular expression\n", opt.match.c_str());
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(opt.out_dir, ec);
    if (!std::filesystem::is_directory(opt.out_dir)) {
        LOG_ERR("input-sums: can't make %s\n", opt.out_dir.c_str());
        return 1;
    }

    text_runner run;
    run.n_ctx         = params.n_ctx;
    run.n_seq         = std::max(1, params.n_batch/run.n_ctx);
    params.n_parallel = run.n_seq;
    params.n_ctx      = run.n_seq*run.n_ctx;
    params.n_batch    = std::min(params.n_batch, params.n_ctx);
    run.n_batch       = std::min(params.n_batch, run.n_ctx);

    llama_backend_init();
    llama_numa_init(params.numa);

    // the brain leaves room on each card for a layer's sums, or for what was asked, but takes at least half of the card
    if (!opt.ram) {
        const size_t want = opt.mib > 0 ? opt.mib*1024*1024 : biggest_layer(params, opt);
        size_t i = 0;
        for (size_t d = 0; d < ggml_backend_dev_count() && i < params.fit_params_target.size(); d++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(d);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                params.fit_params_target[i++] += std::min(want, total/2);
            }
        }
    }

    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("input-sums: could not load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    run.ctx     = ctx;
    run.add_bos = llama_vocab_get_add_bos(vocab);
    run.bos     = llama_vocab_bos(vocab);
    run.tokens  = common_tokenize(ctx, params.prompt, true, params.parse_special);
    const int n_chunk_max = (int) (run.tokens.size()/run.n_ctx);
    const int n_chunk     = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);
    if (n_chunk < 1) {
        LOG_ERR("input-sums: the text has %zu tokens, fewer than one piece of %d\n", run.tokens.size(), run.n_ctx);
        return 1;
    }
    run.batch = llama_batch_init(params.n_batch, 0, 1);

    // which matrices are read, and which of them read the same input
    probe_state probe;
    probe.opt = &opt;
    llama_set_eval_callback(ctx, on_node, &probe);
    const bool probed = run.step(0, std::min(run.n_seq, n_chunk), 0, false);
    llama_synchronize(ctx);
    llama_set_eval_callback(ctx, nullptr, nullptr);
    if (!probed) {
        LOG_ERR("input-sums: the brain failed on the first step\n");
        return 1;
    }
    std::vector<sums_group> & groups = probe.groups;
    for (const auto & name : probe.left_out) {
        LOG_WRN("input-sums: %s is left out: its input isn't rows of 32-bit numbers for one matrix\n", name.c_str());
    }
    if (groups.empty()) {
        LOG_ERR("input-sums: no matrix of the chosen layers was read\n");
        return 1;
    }
    std::stable_sort(groups.begin(), groups.end(), [](const auto & a, const auto & b) { return (uint32_t) a.il < (uint32_t) b.il; });

    // where: with the input. One that lies in RAM goes to the card that holds the layer's other inputs, else to any card
    ggml_backend_buffer_type_t cpu  = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t card = nullptr;
    std::map<int, ggml_backend_buffer_type_t> of_layer;
    for (const auto & g : groups) {
        if (g.buft && !ggml_backend_buft_is_host(g.buft)) {
            of_layer[g.il] = g.buft;
            card = card ? card : g.buft;
        }
    }
    for (auto & g : groups) {
        if (opt.ram) {
            g.buft = cpu;
        } else if (g.buft == nullptr || ggml_backend_buft_is_host(g.buft)) {
            const auto it = of_layer.find(g.il);
            g.buft = it != of_layer.end() ? it->second : card ? card : cpu;
        }
        g.file = g.weights[0] + ".sums.f32";
    }

    std::vector<sums_piece> pieces;
    for (size_t i = 0; i < groups.size(); i++) {
        const int64_t most = std::max<int64_t>(1, MAX_PIECE/groups[i].expert_bytes());
        for (int64_t e = 0; e < groups[i].n_expert; e += most) {
            pieces.push_back({ i, e, std::min(most, groups[i].n_expert - e) });
        }
    }

    // at least one layer's sums are in memory at a time where they fit; what a device has room for is asked again for each pass
    std::map<ggml_backend_buffer_type_t, size_t> room;
    for (const auto & g : groups) {
        if (room.count(g.buft)) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(g.buft);
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &free, &total);
        const size_t spare = (size_t) 512*1024*1024;
        room[g.buft] = opt.mib > 0 ? opt.mib*1024*1024 : free > spare ? free - spare : 0;
    }

    // the last layers (one for most brains) read only the rows whose output was asked for: then every row's has to be
    int64_t most_rows = 0;
    for (const auto & g : groups) {
        most_rows = std::max(most_rows, g.probe_rows);
    }

    int rc = 0, pass = 0;
    size_t next = 0;
    const int64_t n_tokens = (int64_t) n_chunk*run.n_ctx;
    while (next < pieces.size() && rc == 0) {
        // as many pieces as there is room for, in order
        std::map<ggml_backend_buffer_type_t, size_t> used;
        std::map<ggml_backend_buffer_type_t, ggml_context *> ctxs;
        size_t end = next;
        for (; end < pieces.size(); end++) {
            const sums_group & g = groups[pieces[end].group];
            const size_t bytes = g.expert_bytes()*pieces[end].n_expert + 4096;
            if (used[g.buft] + bytes > room[g.buft]) {
                break;
            }
            used[g.buft] += bytes;
        }
        if (end == next) {
            const sums_group & g = groups[pieces[next].group];
            if (pieces[next].n_expert > 1) {
                // half of the experts at a time
                sums_piece second = pieces[next];
                pieces[next].n_expert /= 2;
                second.expert0  += pieces[next].n_expert;
                second.n_expert -= pieces[next].n_expert;
                pieces.insert(pieces.begin() + next + 1, second);
                continue;
            }
            LOG_ERR("input-sums: %s needs %zu MiB, and %s has room for %zu MiB of sums: put less of the brain there (-ngl, -ot) or use --sums-ram\n",
                    g.weights[0].c_str(), g.expert_bytes()/1024/1024 + 1, ggml_backend_buft_name(g.buft), room[g.buft]/1024/1024);
            rc = 1;
            break;
        }
        std::vector<ggml_backend_buffer_t> buffers;
        std::vector<llama_input_sum> list;
        bool all_rows = false;
        for (size_t i = next; i < end; i++) {
            sums_piece & p = pieces[i];
            const sums_group & g = groups[p.group];
            ggml_context * & c = ctxs[g.buft];
            if (c == nullptr) {
                c = ggml_init({ (end - next)*ggml_tensor_overhead(), nullptr, true });
            }
            p.sums = ggml_new_tensor_3d(c, GGML_TYPE_F32, g.n, g.n + 1, p.n_expert);
            ggml_format_name(p.sums, "sums-%zu", i);
            list.push_back({ g.weights[0].c_str(), p.sums, (int32_t) p.expert0 });
            all_rows = all_rows || g.probe_rows < most_rows;
        }
        bool fits = true;
        for (const auto & [buft, c] : ctxs) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft);
            if (buf == nullptr) {
                fits = false;
                room[buft] = std::min(room[buft], used[buft])/4*3;
                LOG_WRN("input-sums: %s gave no %zu MiB for the sums, trying %zu\n", ggml_backend_buft_name(buft), used[buft]/1024/1024, room[buft]/1024/1024);
                break;
            }
            ggml_backend_buffer_clear(buf, 0);
            buffers.push_back(buf);
        }
        if (fits) {
            pass++;
            // the passes that are left are a guess: they may differ in size
            const int n_pass = pass - 1 + (int) ((pieces.size() - next + (end - next) - 1)/(end - next));
            for (const auto & [buft, bytes] : used) {
                LOG_INF("input-sums: pass %d of about %d: %zu MiB of sums on %s\n", pass, n_pass, bytes/1024/1024, ggml_backend_buft_name(buft));
            }
            llama_set_input_sums(ctx, list.data(), list.size());
            rc = run.run(n_chunk, all_rows, pass, n_pass) ? 0 : 1;
            llama_set_input_sums(ctx, nullptr, 0);
            for (size_t i = next; i < end && rc == 0; i++) {
                if (!write_piece(opt, groups[pieces[i].group], pieces[i])) {
                    LOG_ERR("input-sums: could not write %s (disk full?)\n", groups[pieces[i].group].file.c_str());
                    rc = 1;
                }
            }
            if (rc == 0 && !write_index(opt, groups, params, run.n_ctx, n_chunk)) {
                LOG_ERR("input-sums: could not write index.json\n");
                rc = 1;
            }
            next = end;
        }
        for (auto * buf : buffers) {
            ggml_backend_buffer_free(buf);
        }
        for (const auto & [buft, c] : ctxs) {
            ggml_free(c);
        }
    }
    for (const auto & g : groups) {
        int64_t rows = 0;
        for (const uint32_t r : g.rows) {
            rows += r;
        }
        if (rc == 0 && (g.moe ? rows == 0 || rows % n_tokens != 0 : rows != n_tokens)) {
            LOG_WRN("input-sums: %s read %lld rows for %lld tokens\n", g.weights[0].c_str(), (long long) rows, (long long) n_tokens);
        }
    }
    llama_batch_free(run.batch);
    if (rc == 0) {
        LOG_INF("input-sums: %zu inputs over %d pieces of %d tokens, in %d passes -> %s\n", groups.size(), n_chunk, run.n_ctx, pass, opt.out_dir.c_str());
    }
    llama_backend_free();
    common_log_flush(common_log_main()); // the last lines are printed by a thread of their own
    return rc;
}
