// Lamplight 0344 prompt-prefetch, see llama-prompt-prefetch.h

#include "llama-prompt-prefetch.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-table-window.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

static int prompt_prefetch_threads() {
    const char * s = getenv("LLAMA_PROMPT_PREFETCH_THREADS");
    const int n = s ? atoi(s) : 0;
    return n > 0 ? std::min(n, 64) : 16;
}

// Lamplight 0490: Hy4 flash's Engram table, the rows of llama_model_hy_v4_flash::engram_hash() for every module: ids go
// through the file's token map first, and a missing or picture token counts as the pad token
static void prompt_prefetch_rows_hy4(const llama_model & model, const llama_token * tokens, int32_t n, int32_t i0,
                                     std::vector<int32_t> & rows) {
    const auto & hp  = model.hparams;
    const auto & map = model.engram_token_map;

    const size_t  n_gram = hp.ple_ngram_size;
    const size_t  n_head = hp.ple_heads_per_ngram;
    const size_t  n_cols = hp.ple_n_heads;
    const size_t  n_mod  = hp.ple_n_modules;
    const int64_t n_rows = model.per_layer_tok_embd->ne[1];
    if (hp.engram_pad_id >= map.size() || model.engram_multipliers.size() != n_mod*n_gram || n_cols != (n_gram - 1)*n_head) {
        return;
    }
    const auto cid = [&](int64_t k) -> uint64_t {
        const bool known = k >= 0 && tokens[k] >= 0 && (size_t) tokens[k] < map.size();
        const int64_t id = known ? map[(size_t) tokens[k]] : -1;
        return (uint64_t) (id == -1 ? (int64_t) map[hp.engram_pad_id] : id);
    };

    std::unordered_set<int32_t> seen;
    seen.reserve((size_t) (n - i0)*n_cols*n_mod);
    for (int64_t i = i0; i < n; ++i) {
        for (size_t e = 0; e < n_mod; ++e) {
            const uint64_t * mult = model.engram_multipliers.data() + e*n_gram;
            uint64_t rolling = cid(i)*mult[0];
            for (size_t o = 1; o < n_gram; ++o) {
                rolling ^= cid(i - (int64_t) o)*mult[o];
                for (size_t h = 0; h < n_head; ++h) {
                    const size_t  c = e*n_cols + (o - 1)*n_head + h;
                    const int32_t r = (int32_t) (rolling % hp.ple_head_vocab_sizes[c] + hp.ple_head_offsets[c]);
                    if (r >= 0 && r < n_rows && seen.insert(r).second) {
                        rows.push_back(r);
                    }
                }
            }
        }
    }
}

void llama_prompt_prefetch_rows(const llama_model & model, const llama_token * tokens, int32_t n, int32_t i0,
                                std::vector<int32_t> & rows) {
    rows.clear();
    const auto & hp = model.hparams;
    if (model.arch == LLM_ARCH_HY_V4_FLASH) {
        if (model.per_layer_tok_embd && hp.ple_n_heads > 0 && hp.ple_ngram_size >= 2 && tokens && n > 0) {
            prompt_prefetch_rows_hy4(model, tokens, n, std::max<int32_t>(0, std::min(i0, n)), rows);
        }
        return;
    }
    if (model.arch != LLM_ARCH_QWEN4EXP || !model.per_layer_tok_embd || hp.ple_n_heads == 0 || hp.ple_ngram_size < 2 ||
        !tokens || n <= 0) {
        return;
    }
    i0 = std::max<int32_t>(0, std::min(i0, n));

    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_rows   = model.per_layer_tok_embd->ne[1];
    const llama_token img_tok = hp.ple_image_token_id != 0 ? (llama_token) hp.ple_image_token_id : (llama_token) eos;

    std::unordered_set<int32_t> seen;
    seen.reserve((size_t) (n - i0) * hp.ple_n_heads);
    std::vector<int64_t> ctx(n_gram);

    for (int64_t i = i0; i < n; ++i) {
        // the same window as set_input: an EOS or a missing predecessor cuts everything at or before it
        ctx[0] = tokens[i] < 0 ? img_tok : tokens[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const int64_t k = i - s;
            const llama_token t = (cut || k < 0) ? LLAMA_TOKEN_NULL : (tokens[k] < 0 ? img_tok : tokens[k]);
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int64_t g_n = 2; g_n <= n_gram; ++g_n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < g_n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (g_n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                const int32_t r = (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
                if (r >= 0 && r < n_rows && seen.insert(r).second) {
                    rows.push_back(r);
                }
            }
        }
    }
}

void llama_prompt_prefetch_stop(std::unique_ptr<llama_prompt_prefetch> & pp) {
    pp.reset();
}

void llama_prompt_prefetch_start(std::unique_ptr<llama_prompt_prefetch> & pp, const llama_model & model,
                                 const llama_token * tokens, int32_t n, int32_t i0) {
    const char * on = getenv("LLAMA_PROMPT_PREFETCH");
    if (!on || atoi(on) <= 0) {
        return;
    }
    llama_prompt_prefetch_stop(pp);

    const ggml_tensor * t = model.per_layer_tok_embd;
    if (!t || !model.can_prefetch.count(t) || llama_table_window_of(t) || !t->data || !t->buffer ||
        !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_matrix(t)) {
        return; // only a table read lazily from the mapped file (a table window reads its own rows)
    }

    std::vector<int32_t> rows;
    llama_prompt_prefetch_rows(model, tokens, n, i0, rows);
    if (rows.empty()) {
        return;
    }

    // test key: append the rows of each call as one line of text
    if (const char * dump = getenv("LLAMA_PROMPT_PREFETCH_DUMP"); dump && *dump) {
        if (FILE * f = fopen(dump, "a")) {
            for (size_t k = 0; k < rows.size(); ++k) {
                fprintf(f, k ? " %d" : "%d", rows[k]);
            }
            fprintf(f, "\n");
            fclose(f);
        }
    }

    const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
    const size_t row_step  = t->nb[1];
    const char * base      = (const char *) t->data;
    const int    n_threads = prompt_prefetch_threads();

    // Lamplight 0426 (LLAMA_PROMPT_PREFETCH_READ=1): read the rows' pages with plain buffered file reads, one file
    // handle per thread, instead of asking the memory map for them. On a big table the map's page faults came in at
    // about 8K pages a second (177K pages in 21-24 s on a 48K prompt, with 16 or 64 threads); a file read fills the
    // same system file cache the map reads from, so the touch afterwards only finds pages already in RAM.
    std::string file_path;
    size_t      file_offset = 0;
    if (const char * rd = getenv("LLAMA_PROMPT_PREFETCH_READ"); rd && atoi(rd) > 0) {
        auto it = model.can_prefetch_file.find(t);
        if (it == model.can_prefetch_file.end()) {
            LLAMA_LOG_WARN("llama_prompt_prefetch: !!! LLAMA_PROMPT_PREFETCH_READ NOT USED: the table's file is not known\n");
        } else {
            file_path   = it->second.first;
            file_offset = it->second.second;
        }
    }

    LLAMA_LOG_WARN("llama_prompt_prefetch: %zu word-table rows (%.1f MiB) for %d prompt tokens are read in the background "
                   "by %d threads%s (LLAMA_PROMPT_PREFETCH, Lamplight 0344)\n",
                   rows.size(), rows.size() * row_bytes / 1048576.0, n - i0, n_threads,
                   file_path.empty() ? "" : " with file reads (LLAMA_PROMPT_PREFETCH_READ, Lamplight 0426)");

    pp = std::make_unique<llama_prompt_prefetch>();
    llama_prompt_prefetch * self = pp.get();
    self->thread = std::thread([self, rows = std::move(rows), base, row_bytes, row_step, n_threads, file_path, file_offset]() {
        const int64_t t0 = ggml_time_us();
        int64_t t_read = 0;
        uint64_t n_read_pages = 0, n_read_calls = 0;
        bool read_failed = false;
        if (file_path.empty()) {
            // one OS hint for all of it first (PrefetchVirtualMemory / madvise), then threads fault the pages in prompt
            // order, many at a time, so the drive sees a deep queue instead of one page per get_rows fault
            std::vector<llama_memory_range> mr;
            mr.reserve(rows.size());
            for (int32_t r : rows) {
                mr.push_back({ base + (size_t) r * row_step, row_bytes });
            }
            llama_prefetch(std::move(mr));
        } else {
            // 0426: each thread claims rows in prompt order, sorts the pages of its claim, reads runs of neighbouring
            // pages in one call through its own buffered handle and throws the bytes away
            constexpr size_t PG = 4096;
            const size_t rchunk = 64;
            std::atomic<size_t>   rnext{0};
            std::atomic<uint64_t> pages_done{0}, calls_done{0};
            std::atomic<bool>     failed{false};
            auto rwork = [&]() {
                std::unique_ptr<llama_file> f;
                try {
                    f = std::make_unique<llama_file>(file_path.c_str(), "rb", /*use_direct_io =*/ false);
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("llama_prompt_prefetch: !!! could not open the table's file: %s\n", e.what());
                    failed = true;
                    return;
                }
                std::vector<size_t> pages;
                std::vector<char>   buf;
                uint64_t np_done = 0, nc_done = 0;
                for (;;) {
                    if (self->stop.load(std::memory_order_relaxed) || failed.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const size_t c0 = rnext.fetch_add(rchunk);
                    if (c0 >= rows.size()) {
                        break;
                    }
                    const size_t c1 = std::min(rows.size(), c0 + rchunk);
                    pages.clear();
                    for (size_t k = c0; k < c1; ++k) {
                        const size_t b = file_offset + (size_t) rows[k] * row_step, e = b + row_bytes;
                        for (size_t pg = b / PG; pg <= (e - 1) / PG; ++pg) {
                            pages.push_back(pg);
                        }
                    }
                    std::sort(pages.begin(), pages.end());
                    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
                    for (size_t k = 0; k < pages.size(); ) {
                        size_t k1 = k + 1;
                        while (k1 < pages.size() && pages[k1] == pages[k1 - 1] + 1) {
                            k1++;
                        }
                        const size_t off = pages[k] * PG;
                        const size_t len = std::min((k1 - k) * PG, f->size() > off ? f->size() - off : 0);
                        if (len > 0) {
                            if (buf.size() < len) {
                                buf.resize(len);
                            }
                            try {
                                f->seek(off, SEEK_SET);
                                f->read_raw(buf.data(), len);
                            } catch (const std::exception & e) {
                                LLAMA_LOG_WARN("llama_prompt_prefetch: !!! file read failed: %s\n", e.what());
                                failed = true;
                                break;
                            }
                            np_done += k1 - k;
                            nc_done++;
                        }
                        k = k1;
                    }
                }
                pages_done += np_done;
                calls_done += nc_done;
            };
            std::vector<std::thread> rpool;
            for (int i = 1; i < n_threads; ++i) {
                rpool.emplace_back(rwork);
            }
            rwork();
            for (auto & th : rpool) {
                th.join();
            }
            t_read       = ggml_time_us() - t0;
            n_read_pages = pages_done.load();
            n_read_calls = calls_done.load();
            read_failed  = failed.load();
        }
        const size_t chunk = 64; // rows per claim, in prompt order
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> sink{0};
        auto work = [&]() {
            uint64_t acc = 0;
            for (;;) {
                if (self->stop.load(std::memory_order_relaxed)) {
                    break;
                }
                const size_t c0 = next.fetch_add(chunk);
                if (c0 >= rows.size()) {
                    break;
                }
                const size_t c1 = std::min(rows.size(), c0 + chunk);
                for (size_t k = c0; k < c1; ++k) {
                    const volatile char * p = (const volatile char *) (base + (size_t) rows[k] * row_step);
                    for (size_t off = 0; off < row_bytes; off += 4096) {
                        acc += (uint8_t) p[off];
                    }
                    acc += (uint8_t) p[row_bytes - 1];
                }
            }
            sink.fetch_add(acc);
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < n_threads; ++i) {
            pool.emplace_back(work);
        }
        work();
        for (auto & th : pool) {
            th.join();
        }
        const double s = (ggml_time_us() - t0) / 1e6;
        if (self->stop.load()) {
            LLAMA_LOG_WARN("llama_prompt_prefetch: stopped after %.2f s\n", s);
        } else {
            LLAMA_LOG_WARN("llama_prompt_prefetch: %zu rows in memory after %.2f s (%llu)\n", rows.size(), s,
                           (unsigned long long) (sink.load() & 1));
        }
        if (!file_path.empty()) {
            LLAMA_LOG_WARN("llama_prompt_prefetch: file reads %s: %llu pages in %llu reads, %.2f s; touch %.2f s\n",
                           read_failed ? "FAILED (the touch read the rest)" : "done",
                           (unsigned long long) n_read_pages, (unsigned long long) n_read_calls, t_read / 1e6,
                           s - t_read / 1e6);
        }
    });
}
