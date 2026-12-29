#include "llama-moe-standin.h"

#include "llama-impl.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

static double standin_num(const char * name, double def, double lo, double hi) {
    const char * v = getenv(name);
    return v != nullptr && *v != '\0' ? std::clamp(atof(v), lo, hi) : def;
}

//
// the file of scores
//

bool llama_moe_scores::read(const std::string & path, std::string & err) {
    FILE * f = fopen(path.c_str(), "r");
    if (f == nullptr) {
        err = "it can't be opened";
        return false;
    }
    int  no   = 0;
    bool head = false;
    char line[512];
    while (err.empty() && fgets(line, sizeof(line), f) != nullptr) {
        no++;
        const size_t len = strlen(line);
        const size_t at  = strspn(line, " \t\r\n");
        if (line[at] == '\0' || line[at] == '#') {
            while (line[strlen(line) - 1] != '\n' && fgets(line, sizeof(line), f) != nullptr) {} // the rest of a long comment
            continue;
        }
        auto bad = [&]() { err = "line " + std::to_string(no) + " is not as it should be"; };
        if (len + 1 == sizeof(line) && line[len - 1] != '\n') {
            bad();
        } else if (!head) {
            int version = 0;
            head = sscanf(line, "lamplight-expert-scores %d %d %d %lf", &version, &n_layer, &n_expert, &tokens) == 4 && version == 1 &&
                n_layer > 0 && n_layer <= 4096 && n_expert > 1 && n_expert <= 4096 && std::isfinite(tokens) && tokens >= 0;
            if (!head) {
                bad();
                break;
            }
            for (auto * v : { &rate, &importance, &size }) {
                v->assign((size_t) n_layer*n_expert, 0.0);
            }
            harm.assign(n_layer, 0.0);
        } else {
            int il = -1, e = -1, by = -1;
            double x[3] = { 0, 0, 0 };
            if (sscanf(line, "l %d %lf", &il, &x[0]) == 2) {
                if (il < 0 || il >= n_layer || !std::isfinite(x[0]) || x[0] < 0) {
                    bad();
                    break;
                }
                harm[il] = x[0];
                continue;
            }
            if (sscanf(line, "e %d %d %lf %lf %lf", &il, &e, &x[0], &x[1], &x[2]) == 5) {
                by = e;
            } else if (sscanf(line, "p %d %d %d %lf %lf %lf", &il, &e, &by, &x[0], &x[1], &x[2]) >= 5) {
                x[2] = x[2] > 0 ? x[2] : 64; // the words it was worked out from: enough, when it isn't said
            } else {
                bad();
                break;
            }
            const bool is_pair = line[at] == 'p';
            bool ok = il >= 0 && il < n_layer && e >= 0 && e < n_expert && by >= 0 && by < n_expert;
            for (double y : x) {
                ok = ok && std::isfinite(y);
            }
            ok = ok && x[1] >= 0 && x[2] >= 0 && (is_pair ? by != e && x[1] <= 1 : x[0] >= 0);
            if (!ok) {
                bad();
            } else if (is_pair) {
                pairs.push_back({ il, e, by, x[0], x[1], x[2] });
            } else {
                const size_t i = (size_t) il*n_expert + e;
                rate[i] = x[0];
                importance[i] = x[1];
                size[i] = x[2];
            }
        }
    }
    if (err.empty() && (!head || ferror(f))) {
        err = head ? "it can't be read" : "it is empty";
    }
    fclose(f);
    return err.empty();
}

bool llama_moe_scores::write(const std::string & path) const {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        return false;
    }
    fprintf(f, "lamplight-expert-scores 1 %d %d %.0f\n", n_layer, n_expert, tokens);
    fprintf(f, "# e <layer> <expert> <picked, part of the words> <importance> <mean square of its output>\n");
    fprintf(f, "# p <layer> <missed expert> <stand-in> <factor> <match, 0 to 1> <words seen together>\n");
    fprintf(f, "# l <layer> <harm to the final answer of losing a part of this layer's>\n");
    for (int32_t il = 0; il < (int32_t) harm.size(); ++il) {
        if (harm[il] > 0) {
            fprintf(f, "l %d %.5g\n", il, harm[il]);
        }
    }
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < n_expert; ++e) {
            const size_t i = (size_t) il*n_expert + e;
            if (rate[i] > 0 || importance[i] > 0 || size[i] > 0) {
                fprintf(f, "e %d %d %.5g %.5g %.5g\n", il, e, rate[i], importance[i], size[i]);
            }
        }
    }
    for (const pair & p : pairs) {
        fprintf(f, "p %d %d %d %.4g %.4g %.4g\n", p.il, p.miss, p.by, p.factor, p.match, p.n);
    }
    const bool ok = ferror(f) == 0;
    std::error_code ec;
    if (fclose(f) != 0 || !ok) {
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

std::vector<double> llama_moe_scores::layer_harm(const std::vector<uint8_t> & on) const {
    double sum = 0;
    size_t n   = 0;
    for (size_t il = 0; il < harm.size() && il < on.size(); ++il) {
        if (on[il] && harm[il] > 0) {
            sum += harm[il];
            n++;
        }
    }
    std::vector<double> res;
    if (n > 0) {
        res.assign(on.size(), 1.0);
        for (size_t il = 0; il < harm.size() && il < on.size(); ++il) {
            if (harm[il] > 0) {
                res[il] = std::clamp(harm[il]*n/sum, 0.05, 20.0);
            }
        }
    }
    return res;
}

//
// stand-ins
//

bool llama_moe_standin::asked() {
    const char * v = getenv("LLAMA_MOE_STANDIN");
    return v != nullptr && strcmp(v, "score") == 0;
}

std::unique_ptr<llama_moe_standin> llama_moe_standin::make(int32_t n_layer, int32_t n_expert) {
    if (!asked()) {
        return nullptr;
    }
    std::unique_ptr<llama_moe_standin> s(new llama_moe_standin());
    s->n_expert = n_expert;
    s->layers.resize(n_layer);
    s->loss_max = standin_num("LLAMA_MOE_STANDIN_LOSS", s->loss_max, 0.0, 1.0);
    s->cap      = standin_num("LLAMA_MOE_STANDIN_CAP",  s->cap,      0.0, 1.0);
    s->ram_cost = standin_num("LLAMA_MOE_STANDIN_RAM",  s->ram_cost, 0.0, 1.0);
    s->price    = std::min(s->price, s->loss_max);
    return s;
}

void llama_moe_standin::add_layer(int32_t il, int32_t n_used) {
    layer & l = layers[il];
    l.n_used = n_used;
    l.host_w.assign((size_t) n_used*max_tokens, 0.0f);
    l.host_f.assign((size_t) 2*n_expert, 1.0f);
    l.host_obs.assign((size_t) (n_used*n_used + 2*n_used)*max_tokens, 0.0f);
    l.host_ids.assign((size_t) n_used*max_tokens, 0);
    l.played.assign(n_expert, 0);
    l.size.assign(n_expert, 0.0f);
    l.stats.assign((size_t) n_expert*n_expert, {});
    l.debt.assign(n_expert, 0.0);
    l.debt_at.assign(n_expert, 0);
    n_on++;
}

void llama_moe_standin::fit(const layer::stat & s, double * factor, double * match) {
    *factor = 0;
    *match  = 0;
    if (s.n <= 0 || s.a <= 0 || s.b <= 0 || s.c <= 0) {
        return; // never seen together, or it points the other way: leaving the pick out is better than guessing
    }
    // few words prove little: the factor is pulled towards 0
    const double k = s.n/(s.n + 8.0);
    *factor = k*s.a/s.b;
    *match  = std::clamp((double) s.a*s.a/((double) s.b*s.c)*(2*k - k*k), 0.0, 1.0);
}

void llama_moe_standin::fetch(int32_t il, ggml_backend_t backend, int64_t n_tokens) {
    layer & l = layers[il];
    ggml_backend_tensor_get_async(backend, l.w, l.host_w.data(), 0, n_tokens*l.w->nb[1]);
    if (l.n_obs > 0) {
        // read, then cleared: a graph can measure fewer rows than it has tokens (the last layer works out the output rows only)
        static const std::vector<float> zero(4096, 0.0f);
        ggml_backend_tensor_get_async(backend, l.obs,     l.host_obs.data(), 0, l.n_obs*l.obs->nb[1]);
        ggml_backend_tensor_get_async(backend, l.obs_ids, l.host_ids.data(), 0, l.n_obs*l.obs_ids->nb[1]);
        for (size_t at = 0; at < l.n_obs*l.obs->nb[1]; at += zero.size()*sizeof(float)) {
            ggml_backend_tensor_set_async(backend, l.obs, zero.data(), at, std::min(zero.size()*sizeof(float), l.n_obs*l.obs->nb[1] - at));
        }
    }
}

void llama_moe_standin::learn(layer & l) {
    const int32_t nu = l.n_used;
    const int64_t n  = l.n_obs;
    l.n_obs = 0;
    std::vector<double> o2(nu);
    for (int64_t t = 0; t < n; ++t) {
        const float * g = &l.host_obs[t*(nu*nu + 2*nu)];
        const float * e = g + nu*nu;
        const float * w = e + nu;
        const int32_t * id = &l.host_ids[t*nu];
        double sum = 0;
        for (int32_t i = 0; i < nu; ++i) {
            const double w2 = (double) w[i]*w[i];
            const bool ok = w2 > 1e-14 && e[i] > 0 && g[i*nu + i] > 0 && std::isfinite(e[i]) && std::isfinite(g[i*nu + i]) &&
                id[i] >= 0 && id[i] < n_expert && !(l.obs_standin && l.played[id[i]]);
            o2[i] = ok ? e[i]/w2 : 0.0;
            sum  += o2[i];
        }
        if (!(sum > 0) || !std::isfinite(sum)) {
            continue;
        }
        for (int32_t i = 0; i < nu; ++i) {
            for (int32_t j = 0; j < nu; ++j) {
                if (i == j || o2[i] <= 0 || o2[j] <= 0 || id[i] == id[j]) {
                    continue;
                }
                const double c = g[i*nu + j]/std::sqrt((double) g[i*nu + i]*g[j*nu + j]);
                if (!std::isfinite(c)) {
                    continue;
                }
                layer::stat & s = l.stats[(size_t) id[i]*n_expert + id[j]];
                s.a += (float) (std::clamp(c, -1.0, 1.0)*std::sqrt(o2[i]*o2[j])/sum);
                s.b += (float) (o2[j]/sum);
                s.c += (float) (o2[i]/sum);
                s.n += 1.0f;
            }
        }
    }
}

void llama_moe_standin::end_step() {
    if (step_tokens <= 0) {
        return;
    }
    const double lost = step_lost/((double) step_tokens*std::max(1, n_on));
    const double a    = 1.0 - std::exp2(-(double) step_tokens/64.0);
    avg      = avg*(1.0 - a) + lost*a;
    sum_lost += lost*step_tokens;
    clock    += step_tokens;
    // the price of a drive read follows what is given up
    const double up = std::pow(1.02, (double) step_tokens), down = std::pow(0.9, (double) step_tokens);
    price = std::clamp(price*(avg > loss_max ? down : up), 1e-6, 1.0);
    step_tokens = 0;
    step_lost   = 0;
    if (clock - logged_at >= 256) {
        logged_at = clock;
        log(false);
    }
}

int32_t llama_moe_standin::choose(int32_t il, std::vector<int32_t> & ids, int64_t n_tokens, const view & v, std::vector<int32_t> & want) {
    layer & l = layers[il];
    learn(l);
    if (il <= last_il) {
        end_step();
    }
    last_il     = il;
    step_tokens = std::max(step_tokens, n_tokens); // the last layer may see fewer

    for (const auto & p : l.pairs) {
        l.played[p.miss] = 0;
    }
    l.pairs.clear();
    if (loss_max <= 0) {
        return 0;
    }

    // no word loses more than this here; less where it harms more
    const double cap_l = cap/std::max(1.0, l.harm);

    // each pick's part of its word's answer, by expert
    const int32_t nu = l.n_used;
    enum { K_NONE, K_CARD, K_MISS };
    kind.assign(n_expert, K_NONE);
    part.assign(n_expert, 0.0);
    most.assign(n_expert, 0.0);
    tok_part.assign((size_t) n_tokens*nu, 0.0);
    tok_lost.assign(n_tokens, 0.0);
    miss.clear();
    int32_t some_hit = -1;
    for (int64_t t = 0; t < n_tokens; ++t) {
        double sum = 0;
        for (int32_t k = 0; k < nu; ++k) {
            const size_t  i = t*nu + k;
            const int32_t e = ids[i];
            const double  w = l.host_w[i];
            tok_part[i] = w*w*(l.size[e] > 0 ? l.size[e] : 1.0);
            sum += tok_part[i];
        }
        for (int32_t k = 0; k < nu; ++k) {
            const size_t  i = t*nu + k;
            const int32_t e = ids[i];
            tok_part[i] = sum > 0 && std::isfinite(sum) ? tok_part[i]/sum : 1.0; // not known: too much to give up
            part[e] += tok_part[i];
            most[e]  = std::max(most[e], tok_part[i]);
            if (kind[e] == K_NONE) {
                const bool on = v.slots[e] < v.n_slots;
                kind[e] = on ? K_CARD : K_MISS;
                if (!on) {
                    miss.push_back(e);
                } else if (some_hit < 0) {
                    some_hit = e;
                }
            }
        }
    }
    if (miss.empty()) {
        return 0;
    }
    std::sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return part[a] != part[b] ? part[a] < part[b] : a < b; });

    // plays m with the best of the experts that may (usable), if m isn't worth its wait
    enum { K_WAIT = K_MISS + 1, K_PLAYS };
    auto play = [&](int32_t m, bool first, const std::function<bool(int32_t)> & usable) {
        int32_t by = -1;
        double  best = 0, factor = 0;
        const layer::stat * row = &l.stats[(size_t) m*n_expert];
        for (int32_t r = 0; r < n_expert; ++r) {
            if (r == m || row[r].n <= 0 || !usable(r)) {
                continue;
            }
            double f = 0, c = 0;
            fit(row[r], &f, &c);
            if (c > best) {
                best   = c;
                factor = f;
                by     = r;
            }
        }
        if (!first && by < 0) {
            return false;
        }
        const double left = 1.0 - best;
        const double lost = part[m]*left*l.harm; // 0611
        const bool   ram  = v.in_ram(m);
        const double cost = price*(ram ? ram_cost : 1.0);
        if (lost >= cost || most[m]*left > cap_l || (by < 0 && some_hit < 0)) {
            return false;
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int32_t k = 0; k < nu; ++k) {
                if (ids[t*nu + k] == m && tok_lost[t] + tok_part[t*nu + k]*left > cap_l) {
                    return false;
                }
            }
        }
        if (!ram) {
            const double debt = l.debt[m]*std::exp2(-(double) (clock - l.debt_at[m])/256.0) + lost;
            l.debt_at[m] = clock;
            l.debt[m]    = debt < cost ? debt : 0.0;
            if (debt >= cost) {
                if (!v.behind) {
                    return false; // what waiting costs has been given up already
                }
                want.push_back(m);
                n_behind++;
            }
        }
        if (by < 0) {
            by = some_hit; // any slot will do, its output counts for nothing
            n_left_out++;
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int32_t k = 0; k < nu; ++k) {
                if (ids[t*nu + k] == m) {
                    tok_lost[t] += tok_part[t*nu + k]*left;
                }
            }
        }
        if (kind[by] == K_WAIT) {
            kind[by] = K_PLAYS; // it comes in for sure
        }
        l.pairs.push_back({ m, by });
        l.played[m]       = 1;
        l.host_f[2*m]     = (float) factor;
        l.host_f[2*m + 1] = 0.0f;
        step_lost += lost;
        sum_raw   += part[m]*left/std::max(1, n_on);
        sum_match += best;
        n_stood++;
        n_ram_stood += ram;
        return true;
    };
    for (int32_t m : miss) {
        if (!play(m, true, [&](int32_t r) { return v.slots[r] < v.n_slots; })) {
            kind[m] = K_WAIT;
        }
    }
    // of those waited for, one can play another
    for (int32_t m : miss) {
        if (kind[m] == K_WAIT && !play(m, false, [&](int32_t r) { return kind[r] == K_WAIT || kind[r] == K_PLAYS; })) {
            l.debt[m] = 0;
            (v.in_ram(m) ? n_ram_copied : n_waited)++;
        } else if (kind[m] == K_WAIT) {
            kind[m] = K_MISS;
        } else if (kind[m] == K_PLAYS) {
            l.debt[m] = 0;
            (v.in_ram(m) ? n_ram_copied : n_waited)++;
        }
    }
    // the plan sees the stand-ins as this batch's picks, so none of them leaves the card for a miss
    if (!l.pairs.empty()) {
        for (int32_t & e : ids) {
            if (l.played[e]) {
                for (const auto & p : l.pairs) {
                    if (p.miss == e) {
                        e = p.by;
                        break;
                    }
                }
            }
        }
    }
    return (int32_t) l.pairs.size();
}

const int32_t * llama_moe_standin::apply(int32_t il, ggml_backend_t backend, const int32_t * slots, int64_t n_map) {
    layer & l = layers[il];
    if (l.pairs.empty()) {
        none(il, backend);
        return nullptr;
    }
    // host_f: ones, but for what choose() set; back to ones for the next batch once sent, so a copy goes up
    l.map.assign(slots, slots + n_map);
    std::vector<float> & up = l.host_f;
    for (int32_t e = 0; e < n_expert; ++e) {
        if (!l.played[e]) {
            up[2*e] = up[2*e + 1] = 1.0f;
        }
    }
    for (const auto & p : l.pairs) {
        l.map[p.miss] = slots[p.by];
    }
    ggml_backend_tensor_set_async(backend, l.f, up.data(), 0, ggml_nbytes(l.f));
    l.dirty = true;
    return l.map.data();
}

void llama_moe_standin::none(int32_t il, ggml_backend_t backend) {
    layer & l = layers[il];
    if (l.dirty) {
        ggml_backend_synchronize(backend); // the last factors may still be on their way from host_f
        std::fill(l.host_f.begin(), l.host_f.end(), 1.0f);
        ggml_backend_tensor_set_async(backend, l.f, l.host_f.data(), 0, ggml_nbytes(l.f));
        l.dirty = false;
    }
}

void llama_moe_standin::after(int64_t n_tokens, bool measured, bool standin) {
    for (layer & l : layers) {
        if (l.n_used > 0 && measured) {
            l.n_obs       = std::max(l.n_obs, std::min<int64_t>(n_tokens, max_tokens));
            l.obs_standin = standin;
        }
    }
}

void llama_moe_standin::set_harm(const std::vector<double> & harm) {
    for (size_t il = 0; il < layers.size() && il < harm.size(); ++il) {
        layers[il].harm = harm[il];
    }
    by_harm = !harm.empty();
}

void llama_moe_standin::seed(const llama_moe_scores & s) {
    for (const auto & p : s.pairs) {
        layer * l = at(p.il);
        if (l == nullptr || p.factor <= 0 || p.match <= 0) {
            continue;
        }
        // sums that give back this factor and match: a/b = factor, a^2/(b*c) = match
        const double u = p.n/l->n_used;
        layer::stat & x = l->stats[(size_t) p.miss*n_expert + p.by];
        x.n = (float) p.n;
        x.b = (float) u;
        x.a = (float) (u*p.factor);
        x.c = (float) (u*p.factor*p.factor/p.match);
    }
}

void llama_moe_standin::export_pairs(llama_moe_scores & s, int32_t n_best) const {
    std::vector<std::pair<double, int32_t>> best;
    for (size_t il = 0; il < layers.size(); ++il) {
        const layer & l = layers[il];
        for (int32_t m = 0; l.n_used > 0 && m < n_expert; ++m) {
            best.clear();
            for (int32_t r = 0; r < n_expert; ++r) {
                double f = 0, c = 0;
                fit(l.stats[(size_t) m*n_expert + r], &f, &c);
                if (c > 0) {
                    best.emplace_back(-c, r);
                }
            }
            std::sort(best.begin(), best.end());
            for (size_t i = 0; i < best.size() && i < (size_t) n_best; ++i) {
                const layer::stat & x = l.stats[(size_t) m*n_expert + best[i].second];
                s.pairs.push_back({ (int32_t) il, m, best[i].second, (double) x.a/x.b, std::min(1.0, (double) x.a*x.a/((double) x.b*x.c)), x.n });
            }
        }
    }
}

void llama_moe_standin::log(bool all) const {
    char raw[96] = "";
    if (by_harm) {
        snprintf(raw, sizeof(raw), "; losses count by layer, %.2f%% with all layers alike", clock > 0 ? 100.0*sum_raw/clock : 0.0);
    }
    LLAMA_LOG_INFO("llama_moe_standin: %s%" PRId64 " tokens written: %zu misses stood in (%zu of them only left out, %zu were in RAM, mean match %.3f), "
                   "%zu waited for from the drive, %zu copied from RAM, %zu asked for in the background; %.2f%% of the answers given up "
                   "(%.2f%% of late, limit %.2f%%), a drive read is worth %.3f%%%s\n",
                   all ? "in all, " : "", clock, n_stood, n_left_out, n_ram_stood, n_stood > 0 ? sum_match/n_stood : 0.0, n_waited, n_ram_copied, n_behind,
                   clock > 0 ? 100.0*sum_lost/clock : 0.0, 100.0*avg, 100.0*loss_max, 100.0*price, raw);
}
