// Lamplight 0298 grow-load: see llama-grow.h
#include "llama-grow.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {

struct grow_file {
    std::string path;
    std::mutex  mu;
    size_t      read_pos   = 0;      // bytes of the have file already read
    std::string partial;             // an unfinished last line
    size_t      total      = 0;
    size_t      header     = 0;      // 0 until the "header" line
    bool        done       = false;
    std::string error;
    std::map<size_t, size_t> have;   // start -> end, merged
    std::map<size_t, size_t> wanted; // start -> end, merged

    // stats
    uint64_t n_waits  = 0;
    uint64_t n_wants  = 0;
    uint64_t wanted_b = 0;
    int64_t  waited_us = 0;
    int64_t  t_open_us = 0;
    bool     logged_done = false;

    static void add(std::map<size_t, size_t> & m, size_t a, size_t b) {
        if (a >= b) {
            return;
        }
        auto it = m.upper_bound(a);
        if (it != m.begin()) {
            auto prev = std::prev(it);
            if (prev->second >= a) {
                a = prev->first;
                b = std::max(b, prev->second);
                it = m.erase(prev);
            }
        }
        while (it != m.end() && it->first <= b) {
            b = std::max(b, it->second);
            it = m.erase(it);
        }
        m.emplace(a, b);
    }

    static bool covers(const std::map<size_t, size_t> & m, size_t a, size_t b) {
        if (a >= b) {
            return true;
        }
        auto it = m.upper_bound(a);
        if (it == m.begin()) {
            return false;
        }
        --it;
        return it->first <= a && it->second >= b;
    }

    void line(const char * s) {
        unsigned long long x = 0, y = 0;
        char word[32];
        if (strncmp(s, "lamplight-have ", 15) == 0) {
            if (sscanf(s, "lamplight-have %llu %llu", &x, &y) == 2) {
                total = (size_t) y;
            }
        } else if (strncmp(s, "header ", 7) == 0) {
            if (sscanf(s, "header %llu", &x) == 1) {
                header = (size_t) x;
            }
        } else if (strcmp(s, "done") == 0 || strncmp(s, "done ", 5) == 0) {
            done = true;
        } else if (strncmp(s, "error", 5) == 0) {
            error = s[5] ? s + 6 : "the downloader stopped";
        } else if (sscanf(s, "%llu %llu", &x, &y) == 2) {
            add(have, (size_t) x, (size_t) x + (size_t) y);
        } else if (sscanf(s, "%31s", word) == 1) {
            // unknown lines are skipped, so later downloaders can add their own
        }
    }

    // reads what was appended to the have file since the last poll (mu held)
    void poll() {
        FILE * f = ggml_fopen((path + ".lamplight-have").c_str(), "rb");
        if (f == nullptr) {
            return;
        }
        if (fseek(f, (long) 0, SEEK_END) == 0) {
            const long end = ftell(f);
            if (end > 0 && (size_t) end > read_pos) {
#ifdef _WIN32
                _fseeki64(f, (long long) read_pos, SEEK_SET);
#else
                fseeko(f, (off_t) read_pos, SEEK_SET);
#endif
                std::string buf((size_t) end - read_pos, '\0');
                const size_t got = fread(buf.data(), 1, buf.size(), f);
                buf.resize(got);
                read_pos += got;
                partial += buf;
                size_t at = 0;
                for (size_t nl; (nl = partial.find('\n', at)) != std::string::npos; at = nl + 1) {
                    std::string l = partial.substr(at, nl - at);
                    if (!l.empty() && l.back() == '\r') {
                        l.pop_back();
                    }
                    line(l.c_str());
                }
                partial.erase(0, at);
            }
        }
        fclose(f);
    }

    void want(size_t a, size_t b) {
        if (covers(wanted, a, b)) {
            return;
        }
        FILE * f = ggml_fopen((path + ".lamplight-want").c_str(), "ab");
        if (f != nullptr) {
            fprintf(f, "%llu %llu\n", (unsigned long long) a, (unsigned long long) (b - a));
            fclose(f);
        }
        add(wanted, a, b);
        n_wants++;
        wanted_b += b - a;
    }

    // waits for [a, b); returns an empty string, or why it couldn't
    std::string wait(size_t a, size_t b) {
        static const int64_t timeout_us = [] {
            const char * v = getenv("LLAMA_LOAD_GROW_TIMEOUT_S");
            return (int64_t) (v ? atof(v) : 1800.0) * 1000000;
        }();
        std::unique_lock<std::mutex> lk(mu);
        if (done || covers(have, a, b)) {
            return {};
        }
        poll();
        if (done || covers(have, a, b)) {
            return {};
        }
        want(a, b);
        n_waits++;
        const int64_t t0 = ggml_time_us();
        int sleep_us = 200;
        for (;;) {
            if (!error.empty()) {
                return "the downloader stopped: " + error;
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            sleep_us = std::min(sleep_us * 2, 5000);
            lk.lock();
            if (done || covers(have, a, b)) {
                break;
            }
            poll();
            if (done || covers(have, a, b)) {
                break;
            }
            if (timeout_us > 0 && ggml_time_us() - t0 > timeout_us) {
                return "waited too long for bytes " + std::to_string(a) + " to " + std::to_string(b) +
                       " (LLAMA_LOAD_GROW_TIMEOUT_S)";
            }
        }
        waited_us += ggml_time_us() - t0;
        if (done && !logged_done) {
            logged_done = true;
            LLAMA_LOG_INFO("grow-load: %s has finished downloading (%.1f s after the load began); %llu waits, %.1f s waited, "
                           "%llu ranges asked for first (%.1f MiB)\n", path.c_str(), (ggml_time_us() - t_open_us)/1e6,
                           (unsigned long long) n_waits, waited_us/1e6, (unsigned long long) n_wants, wanted_b/1048576.0);
        }
        return {};
    }
};

struct registry {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<grow_file>> files;
    std::map<const uint8_t *, std::pair<size_t, std::shared_ptr<grow_file>>> maps; // addr -> (size, file)
    std::atomic<int> n_maps{0};
};

registry & reg() {
    static registry r;
    return r;
}

std::shared_ptr<grow_file> find_file(const std::string & path) {
    std::lock_guard<std::mutex> lk(reg().mu);
    auto it = reg().files.find(path);
    return it == reg().files.end() ? nullptr : it->second;
}

} // namespace

bool llama_grow_enabled() {
    // LLAMA_LOAD_GROW=1, or GUPPI on (LLAMA_GUPPI=1) with LLAMA_LOAD_GROW unset: GUPPI sets every dial itself
    static const bool on = [] {
        const char * v = getenv("LLAMA_LOAD_GROW");
        if (v != nullptr && *v != '\0') {
            return atoi(v) > 0;
        }
        const char * g = getenv("LLAMA_GUPPI");
        return g != nullptr && atoi(g) > 0;
    }();
    return on;
}

bool llama_grow_open(const std::string & path) {
    if (!llama_grow_enabled()) {
        return false;
    }
    FILE * f = ggml_fopen((path + ".lamplight-have").c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    fclose(f);
    auto g = find_file(path);
    if (!g) {
        g = std::make_shared<grow_file>();
        g->path      = path;
        g->t_open_us = ggml_time_us();
        std::lock_guard<std::mutex> lk(reg().mu);
        reg().files[path] = g;
    }
    {
        std::lock_guard<std::mutex> lk(g->mu);
        g->poll();
        if (g->done) {
            return false;
        }
    }
    LLAMA_LOG_INFO("grow-load: %s is still downloading; it loads as it arrives (LLAMA_LOAD_GROW)\n", path.c_str());
    // the header: wait for its line, then for its bytes
    const int64_t t0 = ggml_time_us();
    for (;;) {
        size_t header = 0;
        {
            std::lock_guard<std::mutex> lk(g->mu);
            g->poll();
            if (!g->error.empty()) {
                throw std::runtime_error("grow-load: " + path + ": the downloader stopped: " + g->error);
            }
            if (g->done) {
                return false;
            }
            header = g->header;
        }
        if (header > 0) {
            const std::string err = g->wait(0, header);
            if (!err.empty()) {
                throw std::runtime_error("grow-load: " + path + ": " + err);
            }
            break;
        }
        if (ggml_time_us() - t0 > 600LL*1000000) {
            throw std::runtime_error("grow-load: " + path + ": no header line in the have file after 10 minutes");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::lock_guard<std::mutex> lk(g->mu);
    return !g->done;
}

bool llama_grow_is(const std::string & path) {
    auto g = find_file(path);
    if (!g) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g->mu);
    return !g->done;
}

void llama_grow_wait(const std::string & path, size_t offs, size_t n) {
    auto g = find_file(path);
    if (!g || n == 0) {
        return;
    }
    const std::string err = g->wait(offs, offs + n);
    if (!err.empty()) {
        throw std::runtime_error("grow-load: " + path + ": " + err);
    }
}

void llama_grow_map(const std::string & path, const void * addr, size_t size) {
    auto g = find_file(path);
    if (!g || addr == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(reg().mu);
    reg().maps[(const uint8_t *) addr] = { size, g };
    reg().n_maps = (int) reg().maps.size();
}

void llama_grow_unmap(const void * addr) {
    if (reg().n_maps.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(reg().mu);
    reg().maps.erase((const uint8_t *) addr);
    reg().n_maps = (int) reg().maps.size();
}

void llama_grow_wait_ptr(const void * p, size_t n) {
    if (reg().n_maps.load(std::memory_order_relaxed) == 0 || p == nullptr || n == 0) {
        return;
    }
    std::shared_ptr<grow_file> g;
    size_t offs = 0;
    {
        std::lock_guard<std::mutex> lk(reg().mu);
        const uint8_t * q = (const uint8_t *) p;
        auto it = reg().maps.upper_bound(q);
        if (it == reg().maps.begin()) {
            return;
        }
        --it;
        if (q < it->first || q + n > it->first + it->second.first) {
            return;
        }
        g    = it->second.second;
        offs = (size_t) (q - it->first);
    }
    const std::string err = g->wait(offs, offs + n);
    if (!err.empty()) {
        GGML_ABORT("grow-load: %s: %s", g->path.c_str(), err.c_str());
    }
}

bool llama_grow_active() {
    std::lock_guard<std::mutex> lk(reg().mu);
    for (auto & [_, g] : reg().files) {
        std::lock_guard<std::mutex> lg(g->mu);
        if (!g->done) {
            return true;
        }
    }
    return false;
}

void llama_grow_settle(const std::vector<llama_grow_deferred> & deferred, const std::set<const ggml_tensor *> & served,
                       const char * why) {
    size_t n_served = 0, n_wait = 0, b_served = 0, b_wait = 0;
    for (const auto & d : deferred) {
        if (served.count(d.t)) {
            n_served++;
            b_served += d.size;
        } else {
            n_wait++;
            b_wait += d.size;
        }
    }
    if (deferred.empty()) {
        return;
    }
    if (n_wait == 0) {
        LLAMA_LOG_INFO("grow-load: answering before the download ends: %zu expert weights (%.1f MiB) come to the card "
                       "through the MoE cache as they are needed\n", n_served, b_served/1048576.0);
        return;
    }
    LLAMA_LOG_WARN("grow-load: waiting for %zu expert weights (%.1f MiB) before answering: %s\n", n_wait, b_wait/1048576.0, why);
    const int64_t t0 = ggml_time_us();
    for (const auto & d : deferred) {
        if (!served.count(d.t)) {
            llama_grow_wait(d.path, d.offs, d.size);
        }
    }
    LLAMA_LOG_INFO("grow-load: waited %.1f s for them\n", (ggml_time_us() - t0)/1e6);
}

void llama_grow_log_stats(const char * when) {
    std::lock_guard<std::mutex> lk(reg().mu);
    for (auto & [_, g] : reg().files) {
        std::lock_guard<std::mutex> lg(g->mu);
        LLAMA_LOG_INFO("grow-load: %s (%s): %s, %.1f s since the load began; %llu waits, %.1f s waited, %llu ranges asked for "
                       "first (%.1f MiB)\n", g->path.c_str(), when, g->done ? "downloaded" : "still downloading",
                       (ggml_time_us() - g->t_open_us)/1e6, (unsigned long long) g->n_waits, g->waited_us/1e6,
                       (unsigned long long) g->n_wants, g->wanted_b/1048576.0);
    }
}
