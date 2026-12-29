#include "llama-moe-focus.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <cstring>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>

llama_moe_focus_out llama_moe_focus_decide(const llama_moe_focus_in & in) {
    const size_t n = in.experts.size();
    llama_moe_focus_out out;
    out.state.assign(n, 1);

    // each layer's answers count the same, or by the harm that losing a part of them does (0611)
    std::vector<double> sum(in.n_min.size(), 0.0);
    for (const auto & x : in.experts) {
        sum[x.il] += x.d;
    }
    auto harm = [&](int32_t il) { return in.harm.empty() ? 1.0 : in.harm[il]; };
    auto part = [&](size_t i) {
        const double s = sum[in.experts[i].il];
        return s > 0 ? in.experts[i].d/s*harm(in.experts[i].il) : 0.0;
    };

    // place: first what each layer needs to work at all, then whatever carries the most a byte
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const double pa = part(a)*in.experts[a].lead/in.experts[a].bytes, pb = part(b)*in.experts[b].lead/in.experts[b].bytes;
        if (pa != pb) {
            return pa > pb;
        }
        return in.experts[a].n != in.experts[b].n ? in.experts[a].n > in.experts[b].n : a < b;
    });
    std::vector<int32_t> n_in(in.n_min.size(), 0);
    std::vector<uint8_t> must(n, 0);
    for (size_t i : order) {
        const auto & x = in.experts[i];
        if (n_in[x.il] < in.n_min[x.il]) {
            n_in[x.il]++;
            must[i] = 1;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i : order) {
            const auto & x = in.experts[i];
            // the first pass places the must-haves
            if ((pass == 0) != (must[i] != 0) || out.kept_bytes + x.bytes > in.resident) {
                continue;
            }
            out.state[i] = 0;
            out.kept_bytes += x.bytes;
        }
    }

    // stop streaming: the most reads saved for the least of the answer first
    std::vector<size_t> rest;
    for (size_t i : order) {
        out.picks += in.experts[i].n;
        if (out.state[i] == 1) {
            out.picks_out += in.experts[i].n;
            if (!must[i]) {
                rest.push_back(i);
            }
        }
    }
    size_t n_layers = 0;
    for (double s : sum) {
        n_layers += s > 0;
    }
    std::sort(rest.begin(), rest.end(), [&](size_t a, size_t b) {
        // half a pick more for each, as in decide()
        const double xa = part(a)/(in.experts[a].n + 0.5), xb = part(b)/(in.experts[b].n + 0.5);
        return xa != xb ? xa < xb : a < b;
    });
    std::vector<double> lost(in.n_min.size(), 0.0);
    double total = 0;
    for (size_t i : rest) {
        const auto & x = in.experts[i];
        const double p = part(i);
        // no layer gives up more than twice the average allowed, whatever its harm
        const double raw = p/harm(x.il);
        if (n_layers == 0 || total + p > in.loss*n_layers || lost[x.il] + raw > 2.0*in.loss) {
            continue;
        }
        total += p;
        lost[x.il] += raw;
        out.state[i] = 2;
    }
    out.loss = n_layers > 0 ? total/n_layers : 0.0;
    for (size_t i = 0; i < n; ++i) {
        out.n_kept      += out.state[i] == 0;
        out.n_streamed  += out.state[i] == 1;
        out.n_stopped   += out.state[i] == 2;
        out.picks_drive += out.state[i] == 1 ? in.experts[i].n : 0.0;
    }
    return out;
}

static double focus_num(const char * name, double def, double lo, double hi) {
    const char * v = getenv(name);
    return v != nullptr && *v != '\0' ? std::clamp(atof(v), lo, hi) : def;
}

std::unique_ptr<llama_moe_focus> llama_moe_focus::make(const llama_model & model, llama_moe_cache * cache) {
    if (const char * v = getenv("LLAMA_MOE_FOCUS"); v == nullptr || atoi(v) <= 0) {
        return nullptr;
    }
    const auto & hparams = model.hparams;
    auto refuse = [](const char * why) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! LLAMA_MOE_FOCUS NOT USED: %s\n", why);
        return nullptr;
    };
    if (cache == nullptr) {
        return refuse("it needs the MoE copy cache (--moe-cache-mib), and there is none");
    }
    if (hparams.n_expert_varies() || hparams.n_expert_groups > 1 || model.arch == LLM_ARCH_LLAMA4 || model.arch == LLM_ARCH_GROVEMOE) {
        return refuse("not for this brain's kind of router yet");
    }
    if (hparams.router_layer >= 0) {
        return refuse("this brain's layers share one router");
    }
    if (cache->looped()) {
        return refuse("not for a looped brain yet");
    }

    std::unique_ptr<llama_moe_focus> f(new llama_moe_focus());
    f->cache        = cache;
    f->n_expert     = hparams.n_expert;
    f->learn        = (int64_t) focus_num("LLAMA_MOE_FOCUS_LEARN", 1024, 1, 1e9);
    f->every        = (int64_t) focus_num("LLAMA_MOE_FOCUS_EVERY", 32, 1, 1e9);
    f->ramp         = (int64_t) focus_num("LLAMA_MOE_FOCUS_RAMP", 128, 0, 1e9);
    f->loss_max     = focus_num("LLAMA_MOE_FOCUS_LOSS", 0.05, 0.0, 1.0);
    f->margin       = focus_num("LLAMA_MOE_FOCUS_MARGIN", 4.0, 0.0, 1e6);
    f->read_margin  = focus_num("LLAMA_MOE_FOCUS_READ_MARGIN", 0.0, 0.0, 1e6);
    f->resident_set = (size_t) (focus_num("LLAMA_MOE_FOCUS_RESIDENT_MIB", 0, 0, 1e9)*1048576.0);
    if (f->margin > 0 && f->margin < 1) {
        f->margin = 1;
    }
    if (f->read_margin > 0 && f->read_margin < 1) {
        f->read_margin = 1;
    }
    if (const char * p = getenv("LLAMA_MOE_FOCUS_SAVE"); p != nullptr) {
        f->path = p;
    }
    if (const char * p = getenv("LLAMA_MOE_SCORES"); p != nullptr) {
        f->scores_path = p;
    }
    if (const char * p = getenv("LLAMA_MOE_SCORES_SAVE"); p != nullptr) {
        f->scores_save = p;
    }
    if (const char * p = getenv("LLAMA_MOE_FOCUS_TRACE"); p != nullptr) {
        f->trace = p;
    }
    if (f->resident_set == 0 && cache->focus_resident() == 0) {
        return refuse("without the drive tier (LLAMA_MOE_DRIVE=1) nothing is streamed from the drive");
    }

    const size_t n_layer = hparams.n_layer();
    f->layers.resize(n_layer);
    f->standin = llama_moe_standin::make((int32_t) n_layer, (int32_t) f->n_expert);
    std::map<ggml_backend_buffer_type_t, ggml_context *> by_buft;
    size_t n_on = 0;
    for (size_t il = 0; il < n_layer; ++il) {
        const size_t bytes = cache->focus_expert_bytes((int32_t) il);
        const ggml_tensor * router = model.layers[il].ffn_gate_inp;
        if (bytes == 0 || router == nullptr || router->buffer == nullptr || hparams.n_expert_used(il) == 0) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(router->buffer);
        if (ggml_backend_buft_is_host(buft)) {
            buft = ggml_backend_cpu_buffer_type(); // never the brain's file map
        }
        ggml_context *& ctx = by_buft[buft];
        if (ctx == nullptr) {
            const ggml_init_params ip = { /*.mem_size =*/ 10*n_layer*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            ctx = ggml_init(ip);
            if (ctx == nullptr) {
                return refuse("no memory for its counters");
            }
            f->ctxs.emplace_back(ctx);
        }
        layer & l = f->layers[il];
        l.bytes = bytes;
        l.n_min = (int32_t) std::min<int64_t>(f->n_expert, 2*(int64_t) hparams.n_expert_used(il));
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        l.vulkan = dev != nullptr && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") == 0;
        l.want  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, f->n_expert);
        l.got   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, f->n_expert);
        l.mul   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f->n_expert);
        l.add   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f->n_expert);
        l.off   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f->n_expert);
        l.offw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, f->n_expert);
        ggml_format_name(l.want, "moe_focus.want-%zu", il);
        ggml_format_name(l.got,  "moe_focus.got-%zu",  il);
        // Lamplight 0608: only where the cache's card can write and read them itself, in order with its graphs
        if (f->standin && ggml_backend_supports_buft(cache->backend((int32_t) il), buft)) {
            const int64_t nu = hparams.n_expert_used(il), nt = llama_moe_standin::max_tokens;
            f->standin->add_layer((int32_t) il, (int32_t) nu);
            llama_moe_standin::layer * s = f->standin->at((int32_t) il);
            s->w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nu, nt);
            s->f       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, f->n_expert);
            s->obs     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nu*nu + 2*nu, nt);
            s->obs_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nu, nt);
            ggml_format_name(s->w,       "moe_standin.w-%zu",   il);
            ggml_format_name(s->f,       "moe_standin.f-%zu",   il);
            ggml_format_name(s->obs,     "moe_standin.obs-%zu", il);
            ggml_format_name(s->obs_ids, "moe_standin.ids-%zu", il);
        }
        for (auto * v : { &l.n, &l.d, &l.ln, &l.ld, &l.gw2, &l.gd }) {
            v->assign(f->n_expert, 0.0);
        }
        l.state.assign(f->n_expert, 0);
        l.state_read.assign(f->n_expert, 0);
        n_on++;
    }
    if (n_on == 0) {
        return refuse("no layer's experts are streamed");
    }
    for (auto & [buft, ctx] : by_buft) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            return refuse("no memory for its counters");
        }
        ggml_backend_buffer_clear(buf, 0);
        f->bufs.emplace_back(buf);
    }
    const std::vector<float> one(f->n_expert, 1.0f);
    for (layer & l : f->layers) {
        if (l.mul != nullptr) {
            ggml_backend_tensor_set(l.mul, one.data(), 0, ggml_nbytes(l.mul));
        }
    }
    LLAMA_LOG_WARN("llama_moe_focus: !!! ON (LLAMA_MOE_FOCUS=1): %zu layers run as usual for %" PRId64 " tokens while each expert's part of the answer "
                   "is measured; then the card and RAM go to the experts that carry the most, and experts that cost drive reads for little are no "
                   "longer picked (at most %.1f%% of the answer given up). The words change.\n", n_on, f->learn, 100.0*f->loss_max);
    if (f->standin) {
        const std::vector<float> ones(2*f->n_expert, 1.0f);
        size_t n_s = 0;
        for (size_t il = 0; il < n_layer; ++il) {
            if (llama_moe_standin::layer * s = f->standin->at((int32_t) il)) {
                ggml_backend_tensor_set(s->f, ones.data(), 0, ggml_nbytes(s->f));
                n_s++;
            }
        }
        if (n_s == 0) {
            LLAMA_LOG_WARN("llama_moe_focus: !!! LLAMA_MOE_STANDIN=score NOT USED: the card that holds the router can't hold its numbers\n");
            f->standin.reset();
        } else {
            LLAMA_LOG_WARN("llama_moe_focus: !!! scored stand-ins ON (LLAMA_MOE_STANDIN=score): while writing, a picked expert that is not on the card is "
                           "waited for only if it is worth it; else one on the card plays it, or it is left out (%zu layers, at most %.1f%% of the answers "
                           "given up on top). The words change.\n", n_s, 100.0*f->standin->loss_max);
        }
    }
    cache->set_standin(f->standin.get());
    f->loaded = f->load();
    if (!f->scores_path.empty()) {
        f->loaded = f->load_scores() || f->loaded;
    }
    f->set_sizes();
    return f;
}

ggml_tensor * llama_moe_focus::factor(int32_t il, bool add, int64_t n_tokens) const {
    const double m = n_tokens > small_max ? read_margin : margin;
    if (m <= 0) {
        return nullptr;
    }
    return add ? layers[il].add : layers[il].mul;
}

ggml_tensor * llama_moe_focus::stop(int32_t il, int64_t n_tokens) const {
    if (n_tokens > small_max) {
        return read_margin <= 0 ? layers[il].off : nullptr;
    }
    return margin <= 0 ? layers[il].offw : nullptr;
}

bool llama_moe_focus::measure(int64_t n_tokens) const {
    if (n_tokens > small_max || st.rounds == 0 || !trace.empty()) {
        return true;
    }
    // once the choice is made: the first 128 small batches (what is written differs from what was read), then 16 of every
    // 32, so the rest cost nothing
    return small_run < 128 || small_run % 32 >= 16;
}

llama_moe_focus::~llama_moe_focus() {
    if (standin && cache != nullptr) {
        cache->set_standin(nullptr); // the context lets go of this before the cache
    }
}

void llama_moe_focus::set_cache(llama_moe_cache * c) {
    cache = c;
    cache->set_standin(standin.get());
}

bool llama_moe_focus::after(int64_t n_tokens, bool measured, bool standin_on) {
    if (standin) {
        standin->after(n_tokens, measured, standin_on);
    }
    since += n_tokens;
    if (n_tokens > small_max) {
        big_step = true;
        if (small_run >= fresh_after) {
            new_prompt = true;
            lost_avg   = -1;
        }
        small_run = 0;
        wrote     = 0;
    } else {
        small_run++;
        wrote += n_tokens;
    }
    if (measured) {
        pending += n_tokens;
        steps++;
    }
    if (pending == 0) {
        return false;
    }
    if (!trace.empty() && small_run % 16 == 0) {
        return true; // a fine-grained record
    }
    // a reading step may bring in something new, and its counts weigh differently; else when a measuring window closes
    return big_step || small_run % 32 == 0 || (st.rounds == 0 && tokens + pending >= learn);
}

void llama_moe_focus::start() {
    if (loaded) {
        loaded = false;
        decide("learned in an earlier run");
    }
    if (pending > 0) {
        double lost = 0;
        collect(&lost);
    }
}

double llama_moe_focus::mean_part(const layer & l) {
    // what a unit of squared weight carries in this layer, for an expert never measured
    double a = 0, b = 0;
    for (size_t i = 0; i < l.gw2.size(); ++i) {
        a += l.gd[i];
        b += l.gw2[i];
    }
    return b > 0 ? a/b : 1.0;
}

void llama_moe_focus::collect(double * lost) {
    std::vector<float> want(2*n_expert), got(2*n_expert);
    const std::vector<float> zero(2*n_expert, 0.0f);
    std::vector<double> now(n_expert);
    double sum_lost = 0;
    size_t n_lost   = 0;
    // text: "count <reading step> <tokens> <steps>", then "<layer> <expert> <picks> <w2> <gw2> <gd>" a line, as counted
    FILE * tf = trace.empty() ? nullptr : fopen(trace.c_str(), "a");
    if (tf != nullptr) {
        fprintf(tf, "count %d %" PRId64 " %" PRId64 "\n", big_step ? 1 : 0, pending, steps);
    }
    // this topic's record fades with a half-life of 1024 written tokens; a new prompt leaves a tenth of it. A prompt
    // counts as at most 128 tokens there, whatever its length, and as at most 64 in the record of all chats
    const double t      = (double) std::max<int64_t>(pending, 1);
    const double fade   = big_step ? (new_prompt ? 0.1 : 1.0) : std::exp2(-t/1024.0);
    const double as     = big_step ? std::min(t, 128.0) : t;
    const double as_l   = big_step ? std::min(t,  64.0) : t;
    const double fade_l = std::exp2(-as_l/65536.0);
    const double fade_g = std::exp2(-t/8192.0);
    for (size_t il = 0; il < layers.size(); ++il) {
        layer & l = layers[il];
        if (l.want == nullptr) {
            continue;
        }
        ggml_backend_tensor_get(l.want, want.data(), 0, ggml_nbytes(l.want));
        ggml_backend_tensor_get(l.got,  got.data(),  0, ggml_nbytes(l.got));
        ggml_backend_tensor_set(l.want, zero.data(), 0, ggml_nbytes(l.want));
        ggml_backend_tensor_set(l.got,  zero.data(), 0, ggml_nbytes(l.got));
        for (int64_t e = 0; tf != nullptr && e < n_expert; ++e) {
            if (want[2*e] > 0 || got[2*e] > 0) {
                fprintf(tf, "%zu %d %g %.4g %.4g %.4g\n", il, (int) e, want[2*e], want[2*e + 1], got[2*e], got[2*e + 1]);
            }
        }
        double all = 0, gone = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            l.gw2[e] = l.gw2[e]*fade_g + got[2*e];
            l.gd [e] = l.gd [e]*fade_g + got[2*e + 1];
        }
        const double mean = mean_part(l);
        const auto & gone_now = big_step ? l.state_read : l.state;
        for (int64_t e = 0; e < n_expert; ++e) {
            now[e] = want[2*e + 1] > 0 ? want[2*e + 1]*(l.gw2[e] > 0 ? l.gd[e]/l.gw2[e] : mean) : 0.0;
            all  += now[e];
            gone += gone_now[e] == 2 ? now[e] : 0.0;
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            // a token of each layer's answer is worth one; a reading step's picks are counted a token
            const double p = all > 0 ? now[e]/all : 0.0;
            const double n = (big_step ? want[2*e] : std::min<double>(want[2*e], steps))/t;
            l.n [e] = l.n [e]*fade   + n*as;
            l.d [e] = l.d [e]*fade   + p*as;
            l.ln[e] = l.ln[e]*fade_l + n*as_l;
            l.ld[e] = l.ld[e]*fade_l + p*as_l;
        }
        if (all > 0) {
            sum_lost += gone/all*(harm.empty() ? 1.0 : harm[il]);
            n_lost++;
        }
    }
    if (tf != nullptr) {
        fclose(tf);
    }
    set_sizes();
    *lost = n_lost > 0 ? sum_lost/n_lost : 0.0;
    tokens += pending;
    recent  = recent*fade   + as;
    total   = total *fade_l + as_l;
    if (big_step) {
        new_prompt = false;
    }
    pending = 0;
    steps   = 0;
}

void llama_moe_focus::finish() {
    const bool read = big_step;
    const double t  = (double) pending;
    double lost = 0;
    collect(&lost);
    big_step = false;
    if (st.rounds == 0) {
        if (tokens >= learn) {
            decide("learned");
        }
        return;
    }
    if (read) {
        decide("something new was read");
        return;
    }
    const double a = lost_avg < 0 ? 1.0 : 1.0 - std::exp2(-t/32.0);
    lost_avg = lost_avg < 0 ? lost : lost_avg*(1.0 - a) + lost*a;
    if (since >= every) {
        decide("on time");
    }
}

void llama_moe_focus::decide(const char * why) {
    llama_moe_focus_in in;
    in.loss     = loss_max;
    in.harm     = harm;
    in.resident = resident_set > 0 ? resident_set : cache->focus_resident();
    in.n_min.assign(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        layer & l = layers[il];
        l.bytes = l.want != nullptr ? cache->focus_expert_bytes((int32_t) il) : 0;
        if (l.bytes == 0) {
            continue;
        }
        in.n_min[il] = l.n_min;
        // this topic, and all chats as if they were prior_tokens of it; there, an expert counts as if it had been needed
        // half a time more than it was, at the layer's usual part: one not seen yet may still be picked by the next word
        const double w = total > 0 ? prior_tokens/total : 0.0;
        double sum_d = 0, sum_n = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            sum_d += l.ld[e];
            sum_n += l.ln[e];
        }
        const double prior = sum_n > 0 ? 0.5*sum_d/sum_n : 0.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const double lead = st.rounds > 0 && l.state[e] == 0 ? keep_lead : 1.0;
            in.experts.push_back({ (int32_t) il, (int32_t) e, l.n[e] + w*l.ln[e], l.d[e] + w*(l.ld[e] + prior), l.bytes, lead });
        }
    }
    const llama_moe_focus_out out_read = llama_moe_focus_decide(in);
    // while writing: little is stopped until the answer has shown what it needs, and less if too much is being lost
    if (lost_avg > loss_max) {
        in.loss *= loss_max/lost_avg*loss_max/lost_avg;
    }
    if (ramp > 0) {
        in.loss = std::min(in.loss, loss_max*wrote/ramp);
    }
    const llama_moe_focus_out out = in.loss < loss_max ? llama_moe_focus_decide(in) : out_read;

    std::vector<float> mul(n_expert), add(n_expert), off(n_expert), offw(n_expert);
    // one factor for both sizes of batch: a hard stop has a tensor of its own
    const double m = margin > 0 ? margin : read_margin;
    const float  f = m > 0 ? (float) (1.0/m) : 1.0f;
    size_t i = 0;
    std::vector<llama_moe_cache::focus_expert> keep;
    for (size_t il = 0; il < layers.size(); ++il) {
        layer & l = layers[il];
        if (l.bytes == 0) {
            continue;
        }
        for (int64_t e = 0; e < n_expert; ++e, ++i) {
            l.state[e]      = out.state[i];
            l.state_read[e] = read_margin > 0 ? out.state[i] : out_read.state[i]; // one factor serves both sizes of batch
            const bool gone = out.state[i] == 2;
            mul[e] = gone ? f : 1.0f;
            add[e] = gone ? std::log(f) : 0.0f;
            offw[e] = gone ? -INFINITY : 0.0f;
            off[e]  = l.state_read[e] == 2 ? -INFINITY : 0.0f;
            if (out.state[i] == 0) {
                keep.push_back({ (int32_t) il, (int32_t) e, in.experts[i].n });
            }
        }
        ggml_backend_tensor_set(l.mul, mul.data(), 0, ggml_nbytes(l.mul));
        ggml_backend_tensor_set(l.add, add.data(), 0, ggml_nbytes(l.add));
        ggml_backend_tensor_set(l.off,  off.data(),  0, ggml_nbytes(l.off));
        ggml_backend_tensor_set(l.offw, offw.data(), 0, ggml_nbytes(l.offw));
    }
    n_stopped      = out.n_stopped;
    n_stopped_read = read_margin > 0 ? out.n_stopped : out_read.n_stopped;
    cache->focus_place(keep);

    st.rounds++;
    st.tokens   = tokens;
    st.kept     = out.n_kept;
    st.streamed = out.n_streamed;
    st.stopped  = out.n_stopped;
    st.loss     = out.loss;
    st.learning = false;
    since       = 0;
    const double t = std::max(1.0, recent + (total > 0 ? prior_tokens : 0.0));
    LLAMA_LOG_WARN("llama_moe_focus: choice %d (%s, %" PRId64 " tokens): %zu experts stay on the card and in RAM (%.0f of %.0f MiB), %zu are still "
                   "streamed, %zu stopped; %.2f%% of the answer given up; experts a step from outside the card and RAM %.2f -> %.2f of %.2f; %zu stopped "
                   "in reading steps; %.2f%% was given up of late\n",
                   st.rounds, why, tokens, out.n_kept, out.kept_bytes/1048576.0, in.resident/1048576.0, out.n_streamed, out.n_stopped,
                   100.0*out.loss, out.picks_out/t, out.picks_drive/t, out.picks/t, n_stopped_read, 100.0*std::max(0.0, lost_avg));
    save();
    save_scores();
}

llama_moe_focus::status llama_moe_focus::get_status() const {
    status s = st;
    s.tokens = tokens + pending;
    return s;
}

// text: "lamplight-moe-focus 2 <fingerprint> <tokens> <recent> <total>", then "<layer> <expert> <n> <d> <ln> <ld> <gw2> <gd> <state>"
// a line
void llama_moe_focus::save() const {
    if (path.empty() || tokens == 0) {
        return;
    }
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! what was learned can't be saved to %s\n", path.c_str());
        return;
    }
    fprintf(f, "lamplight-moe-focus 2 %016" PRIx64 " %" PRId64 " %.3f %.3f\n", cache->focus_fingerprint(), tokens, recent, total);
    for (size_t il = 0; il < layers.size(); ++il) {
        const layer & l = layers[il];
        for (size_t e = 0; e < l.n.size(); ++e) {
            if (l.n[e] > 1e-3 || l.ln[e] > 1e-3 || l.gw2[e] > 0) {
                fprintf(f, "%zu %zu %.6g %.6g %.6g %.6g %.6g %.6g %d\n", il, e, l.n[e], l.d[e], l.ln[e], l.ld[e], l.gw2[e], l.gd[e], (int) l.state[e]);
            }
        }
    }
    const bool ok = ferror(f) == 0;
    std::error_code ec;
    if (fclose(f) == 0 && ok) {
        std::filesystem::rename(tmp, path, ec);
    }
    if (!ok || ec) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! what was learned can't be saved to %s\n", path.c_str());
    }
}

bool llama_moe_focus::load() {
    if (path.empty()) {
        return false;
    }
    FILE * f = fopen(path.c_str(), "r");
    if (f == nullptr) {
        return false; // the first run
    }
    uint64_t fp = 0;
    long long t = 0;
    double a = 0, b = 0;
    int version = 0;
    bool ok = fscanf(f, "lamplight-moe-focus %d %" SCNx64 " %lld %lf %lf", &version, &fp, &t, &a, &b) == 5 && version == 2 &&
        fp == cache->focus_fingerprint() && t > 0 && std::isfinite(a) && a >= 0 && std::isfinite(b) && b >= 0;
    std::vector<layer> read = layers;
    int il = 0, e = 0, got = 0, state = 0;
    double v[6];
    while (ok && (got = fscanf(f, "%d %d %lf %lf %lf %lf %lf %lf %d", &il, &e, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &state)) == 9) {
        ok = il >= 0 && il < (int) read.size() && e >= 0 && e < n_expert;
        for (double x : v) {
            ok = ok && std::isfinite(x) && x >= 0;
        }
        if (ok && read[il].want != nullptr) {
            read[il].n [e] = v[0]; read[il].d [e] = v[1]; read[il].ln [e] = v[2];
            read[il].ld[e] = v[3]; read[il].gw2[e] = v[4]; read[il].gd[e] = v[5];
        }
    }
    ok = ok && got == EOF;
    fclose(f);
    if (!ok) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! %s NOT USED: it is broken or was learned on another brain; learning anew\n", path.c_str());
        return false;
    }
    layers = std::move(read);
    tokens = t;
    recent = a;
    total  = b;
    return tokens >= learn;
}

// Lamplight 0608: the size of each expert's output (squared, against the layer's others), as measured so far
void llama_moe_focus::set_sizes() {
    for (size_t il = 0; standin && il < layers.size(); ++il) {
        const layer & l = layers[il];
        llama_moe_standin::layer * s = standin->at((int32_t) il);
        if (s == nullptr) {
            continue;
        }
        const double mean = mean_part(l);
        for (int64_t e = 0; e < n_expert; ++e) {
            s->size[e] = (float) (l.gw2[e] > 0 ? l.gd[e]/l.gw2[e] : mean);
        }
    }
}

// Lamplight 0609: scores worked out ahead (LLAMA_MOE_SCORES) stand for what all chats have shown so far, as far as nothing
// was learned here yet, so the first word already finds a choice
bool llama_moe_focus::load_scores() {
    llama_moe_scores s;
    std::string err;
    if (!s.read(scores_path, err)) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! LLAMA_MOE_SCORES NOT USED: %s: %s\n", scores_path.c_str(), err.c_str());
        return false;
    }
    if (s.n_layer != (int32_t) layers.size() || s.n_expert != n_expert) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! LLAMA_MOE_SCORES NOT USED: %s is of a brain with %d layers of %d experts, this one has %zu of %" PRId64 "\n",
                       scores_path.c_str(), s.n_layer, s.n_expert, layers.size(), n_expert);
        return false;
    }
    // Lamplight 0611: how much a loss in each layer harms the final answer
    std::vector<uint8_t> on(layers.size());
    for (size_t il = 0; il < layers.size(); ++il) {
        on[il] = layers[il].want != nullptr;
    }
    harm = s.layer_harm(on);
    if (standin) {
        standin->set_harm(harm);
    }
    if (!harm.empty()) {
        double lo = 1e9, hi = 0;
        for (size_t il = 0; il < harm.size(); ++il) {
            if (on[il]) {
                lo = std::min(lo, harm[il]);
                hi = std::max(hi, harm[il]);
            }
        }
        LLAMA_LOG_WARN("llama_moe_focus: losses count by the harm of their layer, from %.2f to %.2f of the average\n", lo, hi);
    }
    const bool fresh = tokens == 0;
    const double t = std::clamp(s.tokens, 1024.0, 65536.0);
    size_t n_scored = 0;
    for (size_t il = 0; fresh && il < layers.size(); ++il) {
        layer & l = layers[il];
        if (l.want == nullptr) {
            continue;
        }
        const size_t at = il*n_expert;
        double sum_i = 0, sum_r = 0, sum_s = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            sum_i += s.importance[at + e];
            sum_r += s.rate[at + e];
            sum_s += s.rate[at + e]*s.size[at + e];
        }
        if (!(sum_i > 0)) {
            continue;
        }
        n_scored++;
        for (int64_t e = 0; e < n_expert; ++e) {
            l.ln[e] = t*s.rate[at + e];
            l.ld[e] = t*s.importance[at + e]/sum_i;
            if (sum_s > 0 && s.size[at + e] > 0) {
                // as if the picks of 64 words had been measured, all with the same weight: together one answer a word
                l.gw2[e] = 64.0*std::max(s.rate[at + e], 1e-3)/(sum_r*sum_r);
                l.gd [e] = l.gw2[e]*s.size[at + e]*sum_r*sum_r/sum_s;
            }
        }
    }
    if (standin) {
        standin->seed(s);
    }
    LLAMA_LOG_WARN("llama_moe_focus: scores from %s: %zu layers%s, %zu pairs of experts%s\n", scores_path.c_str(), n_scored,
                   fresh ? "" : " (what was learned here before goes first)", s.pairs.size(), standin ? "" : " (not used without LLAMA_MOE_STANDIN=score)");
    if (!fresh || n_scored == 0) {
        return false;
    }
    tokens = std::max<int64_t>(learn, (int64_t) t);
    total  = t;
    return true;
}

void llama_moe_focus::save_scores() const {
    if (scores_save.empty() || total <= 0) {
        return;
    }
    llama_moe_scores s;
    s.n_layer  = (int32_t) layers.size();
    s.n_expert = (int32_t) n_expert;
    s.tokens   = total;
    s.harm     = harm;
    for (auto * v : { &s.rate, &s.importance, &s.size }) {
        v->assign(layers.size()*n_expert, 0.0);
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        const layer & l = layers[il];
        for (int64_t e = 0; l.want != nullptr && e < n_expert; ++e) {
            s.rate      [il*n_expert + e] = l.ln[e]/total;
            s.importance[il*n_expert + e] = l.ld[e]/total;
            s.size      [il*n_expert + e] = l.gw2[e] > 0 ? l.gd[e]/l.gw2[e] : 0.0;
        }
    }
    if (standin) {
        standin->export_pairs(s, 8);
    }
    if (!s.write(scores_save)) {
        LLAMA_LOG_WARN("llama_moe_focus: !!! the scores can't be saved to %s\n", scores_save.c_str());
    }
}
