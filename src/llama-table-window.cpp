// Lamplight 0030: see llama-table-window.h
#include "llama-table-window.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr size_t PAGE = 4096;
static constexpr uint64_t PINNED = UINT64_MAX; // Lamplight 0306: a hot page, never given back

struct llama_table_window {
    ggml_tensor * tensor = nullptr;
    void        * old_data = nullptr;
    ggml_backend_buffer_t old_buffer = nullptr;
    ggml_backend_buffer_t buffer = nullptr; // over the window, so the gather sees an ordinary host tensor
    std::unique_ptr<llama_file> file;
    size_t  file_offset = 0;
    size_t  n_bytes = 0, n_pages = 0;
    char  * base = nullptr;
    size_t  budget_pages = 0, n_resident = 0;
    uint64_t stamp = 0;
    std::vector<uint64_t> last_use; // 0 = not resident
    uint64_t n_reads = 0, n_read_pages = 0, n_evicted = 0, n_calls = 0;
    uint64_t n_calls_read = 0;      // gathers that had to read the drive
    // Lamplight 0306 (LLAMA_TABLE_HOT): hot pages, read once by a loader thread and kept
    size_t   n_pinned = 0, n_pin_reads = 0;
    std::thread       pin_thread;
    std::atomic<bool> pin_stop {false};
    std::unique_ptr<llama_file> pin_file; // the loader's own handle, so it reads without the lock
    // Lamplight 0306: extra handles so a gather's missing runs are read by several threads at once
    std::vector<std::unique_ptr<llama_file>> files;
    std::string path;
    std::mutex mtx;
};

// Lamplight 0306: on Linux the window used to be PROT_NONE with mprotect per page run; every run split the mapping, and
// scattered hot pages ran into vm.max_map_count (mprotect ENOMEM, Models' report). Now the window is one read-write
// mapping and a page is given back with MADV_DONTNEED alone (a read of it then sees zeros instead of faulting).
// LLAMA_TABLE_DIRECT_GUARD=1 brings back the faulting pages, for tests.
static bool g_guard = false;

static std::mutex g_mtx;
static std::unordered_map<const ggml_tensor *, llama_table_window *> g_windows;

static char * reserve(size_t n) {
#ifdef _WIN32
    return (char *) VirtualAlloc(nullptr, n, MEM_RESERVE, PAGE_NOACCESS);
#else
    void * p = mmap(nullptr, n, g_guard ? PROT_NONE : PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : (char *) p;
#endif
}
static void release(char * p, size_t n) {
#ifdef _WIN32
    (void) n; VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, n);
#endif
}
static bool commit(char * p, size_t n) {
#ifdef _WIN32
    return VirtualAlloc(p, n, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return !g_guard || mprotect(p, n, PROT_READ | PROT_WRITE) == 0;
#endif
}
// gives the memory back and makes the page fault if it is read again before it is read in (never silently zero)
static void decommit(char * p, size_t n) {
#ifdef _WIN32
    VirtualFree(p, n, MEM_DECOMMIT);
#else
    madvise(p, n, MADV_DONTNEED);
    if (g_guard) {
        mprotect(p, n, PROT_NONE);
    }
#endif
}

llama_table_window * llama_table_window_open(ggml_tensor * t, const std::string & path, size_t file_offset, size_t budget) {
    if (t == nullptr || path.empty() || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
        LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: not a host tensor with a known file\n", __func__, t ? t->name : "?");
        return nullptr;
    }
    if (const char * g = getenv("LLAMA_TABLE_DIRECT_GUARD")) {
        g_guard = strcmp(g, "1") == 0;
    }
    auto w = std::make_unique<llama_table_window>();
    w->tensor = t;
    w->path = path;
    w->n_bytes = ggml_nbytes(t);
    w->n_pages = (w->n_bytes + PAGE - 1) / PAGE;
    w->file_offset = file_offset;
    w->budget_pages = std::max<size_t>(8, budget / PAGE);
    try {
        w->file = std::make_unique<llama_file>(path.c_str(), "rb", /*use_direct_io =*/ true);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: %s\n", __func__, t->name, e.what());
        return nullptr;
    }
    if (file_offset + w->n_bytes > w->file->size()) {
        LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: the table is past the end of its file\n", __func__, t->name);
        return nullptr;
    }
    w->base = reserve(w->n_pages*PAGE);
    if (w->base == nullptr) {
        LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: could not reserve %.1f GiB of address space\n", __func__, t->name,
                w->n_pages*PAGE/1073741824.0);
        return nullptr;
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    w->buffer = cpu ? ggml_backend_dev_buffer_from_host_ptr(cpu, w->base, w->n_pages*PAGE, w->n_pages*PAGE) : nullptr;
    if (w->buffer == nullptr) {
        release(w->base, w->n_pages*PAGE);
        LLAMA_LOG_WARN("%s: !!! table window NOT USED for %s: no processor buffer over the window\n", __func__, t->name);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(w->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w->last_use.assign(w->n_pages, 0);
    w->old_data   = t->data;
    w->old_buffer = t->buffer;
    t->data   = w->base;
    t->buffer = w->buffer;
    LLAMA_LOG_INFO("%s: table %s (%.2f GiB) read on demand %s into a window of at most %.2f MiB\n", __func__, t->name,
            w->n_bytes/1073741824.0, w->file->has_direct_io() ? "with unbuffered I/O" : "(buffered: this system has no unbuffered I/O)",
            w->budget_pages*PAGE/1048576.0);
    std::lock_guard<std::mutex> lock(g_mtx);
    g_windows[t] = w.get();
    return w.release();
}

void llama_table_window_close(llama_table_window * w) {
    if (!w) {
        return;
    }
    w->pin_stop = true;
    if (w->pin_thread.joinable()) {
        w->pin_thread.join();
    }
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        g_windows.erase(w->tensor);
    }
    llama_log_internal(w->n_pinned ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, "%s: table %s: %llu gathers (%llu read the drive), %llu reads (%.1f MiB), %llu pages given back, %zu hot pages kept\n",
            __func__, w->tensor->name, (unsigned long long) w->n_calls, (unsigned long long) w->n_calls_read,
            (unsigned long long) w->n_reads, w->n_read_pages*PAGE/1048576.0, (unsigned long long) w->n_evicted, w->n_pinned);
    w->tensor->data   = w->old_data;
    w->tensor->buffer = w->old_buffer;
    ggml_backend_buffer_free(w->buffer);
    release(w->base, w->n_pages*PAGE);
    delete w;
}

llama_table_window * llama_table_window_of(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_mtx);
    auto it = g_windows.find(t);
    return it == g_windows.end() ? nullptr : it->second;
}

// give back the n pages used least recently, never one stamped `now` and never a hot one
static void evict(llama_table_window * w, size_t want, uint64_t now) {
    std::vector<std::pair<uint64_t, size_t>> old;
    old.reserve(w->n_resident);
    for (size_t p = 0; p < w->n_pages; ++p) {
        if (w->last_use[p] != 0 && w->last_use[p] != now && w->last_use[p] != PINNED) {
            old.emplace_back(w->last_use[p], p);
        }
    }
    want = std::min(old.size(), want);
    std::partial_sort(old.begin(), old.begin() + want, old.end());
    for (size_t k = 0; k < want; ++k) {
        const size_t p = old[k].second;
        decommit(w->base + p*PAGE, PAGE);
        w->last_use[p] = 0;
        w->n_resident--;
        w->n_evicted++;
    }
}

// Lamplight 0306: how many threads read a gather's missing runs (LLAMA_TABLE_DIRECT_THREADS, default 8, 1 = as before)
static size_t read_threads() {
    static const size_t n = [] {
        const char * t = getenv("LLAMA_TABLE_DIRECT_THREADS");
        const long v = t ? atol(t) : 8;
        return (size_t) std::clamp<long>(v, 1, 64);
    }();
    return n;
}

bool llama_table_window_ensure(llama_table_window * w, const int32_t * rows, size_t n_rows) {
    std::lock_guard<std::mutex> lock(w->mtx);
    const size_t row_bytes = ggml_row_size(w->tensor->type, w->tensor->ne[0]);
    const size_t nb1 = w->tensor->nb[1];
    const uint64_t now = ++w->stamp;
    w->n_calls++;

    // the pages of every row, sorted, so neighbouring pages are read together
    std::vector<size_t> pages;
    pages.reserve(n_rows*2);
    for (size_t i = 0; i < n_rows; ++i) {
        GGML_ASSERT(rows[i] >= 0 && rows[i] < w->tensor->ne[1]);
        const size_t b = (size_t) rows[i]*nb1, e = b + row_bytes;
        for (size_t p = b/PAGE; p <= (e - 1)/PAGE; ++p) {
            pages.push_back(p);
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    // stamp what is in, collect the runs of neighbours that are not
    std::vector<std::pair<size_t, size_t>> runs; // first page, pages
    size_t n_new = 0;
    for (size_t k = 0; k < pages.size(); ) {
        if (w->last_use[pages[k]] != 0) {
            if (w->last_use[pages[k]] != PINNED) {
                w->last_use[pages[k]] = now;
            }
            k++;
            continue;
        }
        size_t k1 = k + 1;
        while (k1 < pages.size() && pages[k1] == pages[k1 - 1] + 1 && w->last_use[pages[k1]] == 0) {
            k1++;
        }
        runs.emplace_back(pages[k], k1 - k);
        n_new += k1 - k;
        k = k1;
    }
    // make room first: a quarter of the window at a time, so the scan isn't done every word (also when a big gather left
    // the window over its budget: its own pages are never given back while it needs them)
    if (w->n_resident + n_new > w->budget_pages) {
        evict(w, std::max(w->n_resident + n_new - w->budget_pages, w->budget_pages/4), now);
    }
    if (runs.empty()) {
        return true;
    }
    w->n_calls_read++;
    for (const auto & [p0, np] : runs) {
        if (!commit(w->base + p0*PAGE, np*PAGE)) {
            // Lamplight 0306: give back half the window and try once more before giving up
            evict(w, w->n_resident/2, now);
            if (!commit(w->base + p0*PAGE, np*PAGE)) {
                LLAMA_LOG_ERROR("%s: table %s: could not take %zu KiB of memory for the window\n", __func__, w->tensor->name, np*PAGE/1024);
                return false;
            }
        }
    }

    // read the runs; with several, on several threads, each with its own handle (Lamplight 0306)
    const size_t nt = std::min(read_threads(), runs.size() >= 4 ? runs.size()/2 : (size_t) 1);
    while (w->files.size() + 1 < nt) {
        try {
            w->files.push_back(std::make_unique<llama_file>(w->path.c_str(), "rb", /*use_direct_io =*/ true));
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: table %s: one reader only: %s\n", __func__, w->tensor->name, e.what());
            break;
        }
    }
    const size_t n_threads = std::min(nt, w->files.size() + 1);
    std::atomic<bool> ok {true};
    auto read_part = [&](size_t t) {
        llama_file * f = t == 0 ? w->file.get() : w->files[t - 1].get();
        for (size_t r = t; r < runs.size() && ok; r += n_threads) {
            const size_t off = runs[r].first*PAGE, len = std::min(runs[r].second*PAGE, w->n_bytes - off);
            try {
                f->seek(w->file_offset + off, SEEK_SET);
                f->read_raw(w->base + off, len);
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("%s: table %s: read failed: %s\n", __func__, w->tensor->name, e.what());
                ok = false;
            }
        }
    };
    if (n_threads <= 1) {
        read_part(0);
    } else {
        std::vector<std::thread> th;
        for (size_t t = 1; t < n_threads; ++t) {
            th.emplace_back(read_part, t);
        }
        read_part(0);
        for (auto & x : th) {
            x.join();
        }
    }
    if (!ok) {
        for (const auto & [p0, np] : runs) {
            decommit(w->base + p0*PAGE, np*PAGE);
        }
        return false;
    }
    for (const auto & [p0, np] : runs) {
        for (size_t p = p0; p < p0 + np; ++p) {
            w->last_use[p] = now;
        }
        w->n_resident += np;
        w->n_reads++;
        w->n_read_pages += np;
    }
    return true;
}

// Lamplight 0306: keep these pages (wanted order) in RAM for good, up to max_pages, read by a loader thread of its own:
// it reads spans of neighbours (gaps of up to 32 pages read through, at most 1 MiB a read) into its own buffer
// without the lock, then copies the wanted pages in under the lock, so a gather waits for a copy, not for the drive
static void pin_pages(llama_table_window * w, std::vector<size_t> pages, const char * what) {
    if (pages.empty()) {
        return;
    }
    try {
        w->pin_file = std::make_unique<llama_file>(w->path.c_str(), "rb", /*use_direct_io =*/ true);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("table window: !!! hot rows NOT USED: %s\n", e.what());
        return;
    }
    std::sort(pages.begin(), pages.end());
    LLAMA_LOG_WARN("table window: %s: %zu hot pages (%.1f MiB) %s, loading in the background\n", w->tensor->name, pages.size(),
            pages.size()*PAGE/1048576.0, what);
    w->pin_thread = std::thread([w, pages = std::move(pages)]() {
        const auto t0 = std::chrono::steady_clock::now();
        constexpr size_t SPAN = 256, GAP = 32;
        std::vector<char> buf;
        size_t k = 0;
        bool failed = false;
        while (k < pages.size() && !w->pin_stop && !failed) {
            size_t k1 = k + 1;
            while (k1 < pages.size() && pages[k1] - pages[k1 - 1] <= GAP && pages[k1] - pages[k] < SPAN) {
                k1++;
            }
            const size_t p0 = pages[k], np = pages[k1 - 1] - p0 + 1;
            const size_t off = p0*PAGE, len = std::min(np*PAGE, w->n_bytes - off);
            buf.resize(np*PAGE);
            try {
                w->pin_file->seek(w->file_offset + off, SEEK_SET);
                w->pin_file->read_raw(buf.data(), len);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("table window: !!! hot rows stopped: read failed: %s\n", e.what());
                break;
            }
            std::lock_guard<std::mutex> lock(w->mtx);
            for (size_t j = k; j < k1; ++j) {
                const size_t p = pages[j];
                if (w->last_use[p] == PINNED) {
                    continue;
                }
                if (w->last_use[p] != 0) {      // a gather read it meanwhile: keep it
                    w->n_resident--;
                } else {
                    if (!commit(w->base + p*PAGE, PAGE)) {
                        LLAMA_LOG_WARN("table window: !!! hot rows stopped: no memory for page %zu\n", p);
                        failed = true;
                        break;
                    }
                    memcpy(w->base + p*PAGE, buf.data() + (p - p0)*PAGE, std::min(PAGE, w->n_bytes - p*PAGE));
                }
                w->last_use[p] = PINNED;
                w->n_pinned++;
            }
            w->n_pin_reads++;
            k = k1;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LLAMA_LOG_WARN("table window: %s: %zu hot pages (%.1f MiB) in RAM after %.2f s, %zu reads%s\n", w->tensor->name, w->n_pinned,
                w->n_pinned*PAGE/1048576.0, s, w->n_pin_reads, w->pin_stop ? " (stopped early)" : "");
    });
}

void llama_table_window_pin_rows(llama_table_window * w, const std::vector<int64_t> & rows, size_t max_bytes) {
    const size_t row_bytes = ggml_row_size(w->tensor->type, w->tensor->ne[0]);
    const size_t nb1 = w->tensor->nb[1];
    const size_t max_pages = max_bytes / PAGE;
    std::vector<uint8_t> want(w->n_pages, 0);
    std::vector<size_t> pages;
    size_t n_rows = 0;
    for (int64_t r : rows) {
        if (r < 0 || r >= w->tensor->ne[1]) {
            continue;
        }
        const size_t b = (size_t) r*nb1, e = b + row_bytes;
        size_t add = 0;
        for (size_t p = b/PAGE; p <= (e - 1)/PAGE; ++p) {
            add += !want[p];
        }
        if (pages.size() + add > max_pages) {
            break;
        }
        for (size_t p = b/PAGE; p <= (e - 1)/PAGE; ++p) {
            if (!want[p]) {
                want[p] = 1;
                pages.push_back(p);
            }
        }
        n_rows++;
    }
    LLAMA_LOG_WARN("%s: table %s: %zu of %zu hot rows on %zu pages (%.1f MiB) are kept in RAM%s\n", __func__, w->tensor->name,
            n_rows, rows.size(), pages.size(), pages.size()*PAGE/1048576.0, n_rows < rows.size() ? " (LLAMA_TABLE_HOT_MIB reached)" : "");
    pin_pages(w, std::move(pages), "from the row list");
}

void llama_table_window_pin_counts(llama_table_window * w, const std::vector<uint32_t> & counts, size_t max_bytes) {
    const size_t row_bytes = ggml_row_size(w->tensor->type, w->tensor->ne[0]);
    const size_t nb1 = w->tensor->nb[1];
    std::vector<uint64_t> heat(w->n_pages, 0);
    const size_t n = std::min(counts.size(), (size_t) w->tensor->ne[1]);
    uint64_t total = 0;
    for (size_t r = 0; r < n; ++r) {
        if (counts[r] == 0) {
            continue;
        }
        const size_t b = r*nb1, e = b + row_bytes;
        for (size_t p = b/PAGE; p <= (e - 1)/PAGE; ++p) {
            heat[p] += counts[r];
        }
        total += counts[r];
    }
    std::vector<size_t> pages;
    for (size_t p = 0; p < w->n_pages; ++p) {
        if (heat[p] > 0) {
            pages.push_back(p);
        }
    }
    std::stable_sort(pages.begin(), pages.end(), [&](size_t a, size_t b) { return heat[a] > heat[b]; });
    pages.resize(std::min(pages.size(), max_bytes / PAGE));
    uint64_t covered = 0;
    for (size_t p : pages) {
        covered += heat[p];
    }
    LLAMA_LOG_WARN("%s: table %s: the %zu busiest pages (%.1f MiB) hold %.1f%% of the counted reads\n", __func__, w->tensor->name,
            pages.size(), pages.size()*PAGE/1048576.0, total ? 100.0*covered/total : 0.0);
    pin_pages(w, std::move(pages), "from the read counts");
}
