// Lamplight 0299 grow-load: llama-grow-get, a downloader that lets Lamplight load a brain while it arrives.
//
//   llama-grow-get <url> <out.gguf> [--ranking FILE] [--jobs N] [--urgent N] [--chunk-mib M] [--token-env NAME]
//
// It makes <out.gguf> at its full size and fetches it with HTTP range requests, --jobs at a time (default 8, in pieces
// of --chunk-mib, default 16), in this order:
//   1. the GGUF header (metadata and tensor list),
//   2. the first and last 64 bytes of each expert weight (the MoE cache's brain fingerprint reads them),
//   3. every weight that is not an expert weight (the shared core: attention, norms, router, shared experts, output),
//   4. the expert weights: with --ranking (a bob-moe-ranking file, e.g. a saved hot set), the busiest experts first,
//      one expert of one layer at a time, then the rest in file order.
// Each finished range is appended to <out.gguf>.lamplight-have (see src/llama-grow.h). Whatever Lamplight appends to
// <out.gguf>.lamplight-want jumps the queue (an expert asked for brings the same expert of its layer's other expert
// weights with it), and --urgent more connections (default 4) take only those asks, so an ask never waits behind a
// planned piece. When every byte is in it appends "done". Started again on the same file it fetches only what is
// missing.
//
// It sends nothing but the range requests for the file (no usage data). HF_TOKEN (or --token-env NAME) is sent only to
// the host of <url> itself, not to the server it redirects to. Every response must carry the ETag of the first one,
// so a file that changes on the server mid-download stops the download with an error line.

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include "gguf.h"
#include "http.h"
#include "download.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using range = std::pair<size_t, size_t>; // [first, last)

struct out_file {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool open(const std::string & path, size_t size) {
#ifdef _WIN32
        h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        DWORD ret = 0;
        DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr); // holes cost nothing
        LARGE_INTEGER cur;
        if (!GetFileSizeEx(h, &cur)) {
            return false;
        }
        if ((size_t) cur.QuadPart != size) {
            LARGE_INTEGER li;
            li.QuadPart = (LONGLONG) size;
            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
                return false;
            }
        }
        return true;
#else
        fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0) {
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            return false;
        }
        return (size_t) st.st_size == size || ftruncate(fd, (off_t) size) == 0;
#endif
    }
    bool write_at(size_t offs, const char * p, size_t n) {
        while (n > 0) {
#ifdef _WIN32
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) (offs & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (offs >> 32);
            DWORD k = 0;
            if (!WriteFile(h, p, (DWORD) std::min<size_t>(n, 1u << 30), &k, &ov) || k == 0) {
                return false;
            }
#else
            const ssize_t k = pwrite(fd, p, n, (off_t) offs);
            if (k <= 0) {
                return false;
            }
#endif
            offs += (size_t) k;
            p    += k;
            n    -= (size_t) k;
        }
        return true;
    }
    bool read_at(size_t offs, char * p, size_t n) {
#ifdef _WIN32
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (offs & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (offs >> 32);
        DWORD k = 0;
        return ReadFile(h, p, (DWORD) n, &k, &ov) && k == n;
#else
        return pread(fd, p, n, (off_t) offs) == (ssize_t) n;
#endif
    }
};

struct range_set {
    std::map<size_t, size_t> m;
    void add(size_t a, size_t b) {
        if (a >= b) {
            return;
        }
        auto it = m.upper_bound(a);
        if (it != m.begin()) {
            auto p = std::prev(it);
            if (p->second >= a) {
                a = p->first;
                b = std::max(b, p->second);
                it = m.erase(p);
            }
        }
        while (it != m.end() && it->first <= b) {
            b = std::max(b, it->second);
            it = m.erase(it);
        }
        m.emplace(a, b);
    }
    bool covers(size_t a, size_t b) const {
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
    // the parts of [a, b) not in the set
    std::vector<range> missing(size_t a, size_t b) const {
        std::vector<range> res;
        auto it = m.upper_bound(a);
        if (it != m.begin()) {
            --it;
        }
        size_t at = a;
        for (; it != m.end() && it->first < b; ++it) {
            if (it->second <= at) {
                continue;
            }
            if (it->first > at) {
                res.emplace_back(at, std::min(it->first, b));
            }
            at = std::max(at, it->second);
            if (at >= b) {
                break;
            }
        }
        if (at < b) {
            res.emplace_back(at, b);
        }
        return res;
    }
    size_t bytes() const {
        size_t n = 0;
        for (auto & [a, b] : m) {
            n += b - a;
        }
        return n;
    }
};

struct expert_weight {
    std::string name;
    int         layer;
    size_t      offs;  // absolute
    size_t      size;
    size_t      slice; // one expert
};

std::string g_url;        // as given
std::string g_final;      // after redirects
std::string g_token;
std::string g_etag;       // the file's own tag (Hugging Face's X-Linked-Etag), the same across links
std::string g_etag_final; // the tag of the server the link leads to
std::mutex  g_url_mu;
int         g_url_gen = 0;

std::string strip_etag(std::string e) {
    if (e.rfind("W/", 0) == 0) {
        e = e.substr(2);
    }
    e.erase(std::remove(e.begin(), e.end(), '"'), e.end());
    return e;
}

std::string origin_of(const std::string & url) {
    const common_http_url p = common_http_parse_url(url);
    return p.scheme + "://" + common_http_format_host(p.host) + ":" + std::to_string(p.port);
}

// follows redirects by hand (so the token stays with the first host); returns the file's size, or 0
size_t resolve(std::string & err) {
    std::string url = g_url;
    for (int hop = 0; hop < 10; ++hop) {
        auto [cli, parts] = common_http_client(url);
        cli.set_follow_location(false);
        cli.set_connection_timeout(30);
        cli.set_read_timeout(60);
        httplib::Headers h = { { "Range", "bytes=0-0" }, { "User-Agent", common_download_user_agent() } };
        if (hop == 0 && !g_token.empty()) {
            h.emplace("Authorization", "Bearer " + g_token);
        }
        std::string path = parts.path;
        auto res = cli.Get(path, h);
        if (!res) {
            err = "no answer from " + parts.host;
            return 0;
        }
        if (res->status >= 300 && res->status < 400 && res->has_header("Location")) {
            if (hop == 0 && res->has_header("X-Linked-Etag")) {
                const std::string tag = strip_etag(res->get_header_value("X-Linked-Etag"));
                if (!g_etag.empty() && tag != g_etag) {
                    err = "the file changed on the server during the download (X-Linked-Etag)";
                    return 0;
                }
                g_etag = tag;
            }
            url = common_http_resolve_location(url, res->get_header_value("Location"));
            continue;
        }
        if (res->status != 206) {
            err = "the server answered " + std::to_string(res->status) + " to a range request (ranges are needed)";
            return 0;
        }
        const std::string cr = res->get_header_value("Content-Range"); // bytes 0-0/TOTAL
        const size_t slash = cr.find('/');
        if (slash == std::string::npos) {
            err = "no Content-Range";
            return 0;
        }
        std::lock_guard<std::mutex> lk(g_url_mu);
        const std::string tag = res->has_header("ETag") ? strip_etag(res->get_header_value("ETag")) : "";
        if (!g_etag_final.empty() && g_final == url && tag != g_etag_final) {
            err = "the file changed on the server during the download (ETag)";
            return 0;
        }
        g_etag_final = tag;
        g_final = url;
        g_url_gen++;
        return (size_t) std::stoull(cr.substr(slash + 1));
    }
    err = "too many redirects";
    return 0;
}

struct downloader {
    std::string path;
    size_t      total = 0;
    out_file    out;
    FILE *      have_f = nullptr;
    std::mutex  mu;
    std::condition_variable cv;
    range_set   have;      // written and logged
    range_set   inflight;  // taken by a worker
    std::deque<range> plan;    // the planned order
    std::deque<range> urgent;  // what the engine asked for
    size_t      want_pos = 0;
    std::vector<expert_weight> experts;
    size_t      chunk = 16u << 20;
    std::string fatal;
    std::atomic<size_t> got{0};
    size_t      n_wants = 0;
    bool        finished = false; // the planned ranges are all in; the urgent workers stop

    void log_have(size_t a, size_t b) {
        std::lock_guard<std::mutex> lk(mu);
        have.add(a, b);
        inflight.m.erase(a); // taken as [a, b) whole
        fprintf(have_f, "%zu %zu\n", a, b - a);
        fflush(have_f);
        cv.notify_all();
    }

    void push_split(std::deque<range> & q, size_t a, size_t b, bool front) {
        std::vector<range> parts;
        for (size_t at = a; at < b; at += chunk) {
            parts.emplace_back(at, std::min(b, at + chunk));
        }
        if (front) {
            q.insert(q.begin(), parts.begin(), parts.end());
        } else {
            q.insert(q.end(), parts.begin(), parts.end());
        }
    }

    // reads new lines of the want file (mu held)
    void poll_wants() {
        FILE * f = fopen((path + ".lamplight-want").c_str(), "rb");
        if (f == nullptr) {
            return;
        }
        fseek(f, 0, SEEK_END);
        const long end = ftell(f);
        if (end > 0 && (size_t) end > want_pos) {
            fseek(f, (long) want_pos, SEEK_SET);
            std::string buf((size_t) end - want_pos, '\0');
            buf.resize(fread(buf.data(), 1, buf.size(), f));
            const size_t last_nl = buf.rfind('\n');
            if (last_nl != std::string::npos) {
                want_pos += last_nl + 1;
                buf.resize(last_nl + 1);
                std::vector<range> asked;
                size_t at = 0;
                for (size_t nl; (nl = buf.find('\n', at)) != std::string::npos; at = nl + 1) {
                    unsigned long long x = 0, y = 0;
                    if (sscanf(buf.c_str() + at, "%llu %llu", &x, &y) == 2 && y > 0 && x + y <= total) {
                        asked.emplace_back((size_t) x, (size_t) (x + y));
                        // the same expert of the layer's other expert weights comes with it
                        for (const expert_weight & w : experts) {
                            if (x >= w.offs && x < w.offs + w.size) {
                                const size_t e = (x - w.offs)/w.slice;
                                for (const expert_weight & o : experts) {
                                    if (o.layer == w.layer && &o != &w) {
                                        asked.emplace_back(o.offs + e*o.slice, o.offs + (e + 1)*o.slice);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                // newest asks first, the engine waits on them now
                for (auto it = asked.rbegin(); it != asked.rend(); ++it) {
                    for (const range & r : have.missing(it->first, it->second)) {
                        for (const range & r2 : inflight.missing(r.first, r.second)) {
                            push_split(urgent, r2.first, r2.second, true);
                            n_wants++;
                        }
                    }
                }
            }
        }
        fclose(f);
    }

    // the next range to fetch, or false when there is nothing left (lk holds mu)
    bool take(std::unique_lock<std::mutex> & lk, range & r, bool urgent_only) {
        for (;;) {
            if (!fatal.empty() || (urgent_only && finished)) {
                return false;
            }
            poll_wants();
            std::deque<range> * qs[2] = { &urgent, &plan };
            for (auto * q : qs) {
                if (urgent_only && q == &plan) {
                    break;
                }
                while (!q->empty()) {
                    range c = q->front();
                    q->pop_front();
                    auto miss = have.missing(c.first, c.second);
                    std::vector<range> todo;
                    for (const range & m : miss) {
                        for (const range & m2 : inflight.missing(m.first, m.second)) {
                            todo.push_back(m2);
                        }
                    }
                    if (todo.empty()) {
                        continue;
                    }
                    r = todo[0];
                    for (size_t i = todo.size(); i-- > 1;) {
                        q->push_front(todo[i]);
                    }
                    inflight.m[r.first] = r.second;
                    return true;
                }
            }
            if (!urgent_only && inflight.m.empty()) {
                return false; // everything planned is in
            }
            // others are still fetching: the engine may yet ask for something
            cv.wait_for(lk, std::chrono::milliseconds(5));
        }
    }

    // urgent_only: a worker kept free for what the engine asks for, so an ask never waits behind a big planned range
    void worker(bool urgent_only = false) {
        int gen = -1;
        std::unique_ptr<httplib::Client> cli;
        std::string fpath;
        std::vector<char> buf;
        for (;;) {
            range r;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (!take(lk, r, urgent_only)) {
                    return;
                }
            }
            bool ok = false;
            std::string why;
            for (int attempt = 0; attempt < 6 && !ok; ++attempt) {
                if (attempt > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(500 << std::min(attempt, 4)));
                }
                {
                    std::lock_guard<std::mutex> lk(g_url_mu);
                    if (gen != g_url_gen || !cli) {
                        auto [c, parts] = common_http_client(g_final);
                        cli = std::make_unique<httplib::Client>(std::move(c));
                        cli->set_follow_location(false);
                        cli->set_connection_timeout(30);
                        cli->set_read_timeout(120);
                        cli->set_keep_alive(true);
                        fpath = parts.path;
                        gen   = g_url_gen;
                    }
                }
                httplib::Headers h = { { "Range", "bytes=" + std::to_string(r.first) + "-" + std::to_string(r.second - 1) },
                                       { "User-Agent", common_download_user_agent() } };
                size_t at = r.first;
                bool bad = false;
                bool changed = false;
                int  status = 0;
                buf.clear();
                auto res = cli->Get(fpath, h,
                    [&](const httplib::Response & resp) {
                        status = resp.status;
                        if (resp.status != 206) {
                            return false;
                        }
                        // the range must start where it was asked to
                        const std::string cr = resp.get_header_value("Content-Range");
                        unsigned long long a = 0, b = 0, t = 0;
                        if (sscanf(cr.c_str(), "bytes %llu-%llu/%llu", &a, &b, &t) != 3 || a != r.first || t != total) {
                            bad = true;
                            return false;
                        }
                        // and come from the same file
                        std::string tag;
                        {
                            std::lock_guard<std::mutex> lk(g_url_mu);
                            tag = g_etag_final;
                        }
                        if (!tag.empty() && resp.has_header("ETag") && strip_etag(resp.get_header_value("ETag")) != tag) {
                            changed = true;
                            return false;
                        }
                        return true;
                    },
                    [&](const char * data, size_t len) {
                        if (at + len > r.second) {
                            bad = true;
                            return false;
                        }
                        buf.insert(buf.end(), data, data + len);
                        if (buf.size() >= (4u << 20)) {
                            if (!out.write_at(at, buf.data(), buf.size())) {
                                bad = true;
                                return false;
                            }
                            at += buf.size();
                            buf.clear();
                        }
                        return true;
                    });
                if (!bad && res && status == 206 && !buf.empty()) {
                    if (!out.write_at(at, buf.data(), buf.size())) {
                        bad = true;
                    }
                    at += buf.size();
                }
                if (changed) {
                    why = "the file changed on the server during the download (ETag)";
                    break;
                }
                if (!bad && res && status == 206 && at == r.second) {
                    ok = true;
                } else {
                    why = !res ? "connection: " + httplib::to_string(res.error()) : "status " + std::to_string(status);
                    if (status == 403 || status == 410 || status == 401) {
                        std::string err;
                        resolve(err); // a signed link ran out
                    }
                    cli.reset();
                }
            }
            if (!ok) {
                std::lock_guard<std::mutex> lk(mu);
                fatal = "bytes " + std::to_string(r.first) + "-" + std::to_string(r.second) + ": " + why;
                cv.notify_all();
                return;
            }
            got += r.second - r.first;
            log_have(r.first, r.second);
        }
    }
};

// parses the header from a prefix of the file; false if more bytes are needed
bool parse_header(const std::string & tmp, gguf_context ** out) {
    gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    *out = gguf_init_from_file(tmp.c_str(), p);
    return *out != nullptr;
}

int layer_of(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) {
        return -1;
    }
    return atoi(name.c_str() + 4);
}

bool ends_with(const std::string & s, const char * sfx) {
    const size_t n = strlen(sfx);
    return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <url> <out.gguf> [--ranking FILE] [--jobs N] [--urgent N] [--chunk-mib M] [--token-env NAME]\n", argv[0]);
        return 2;
    }
    g_url = argv[1];
    downloader d;
    d.path = argv[2];
    std::string ranking;
    int jobs = 8;
    int urgent_jobs = 4;
    const char * token_env = "HF_TOKEN";
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--ranking") {
            ranking = argv[i + 1];
        } else if (a == "--jobs") {
            jobs = std::max(1, atoi(argv[i + 1]));
        } else if (a == "--urgent") {
            urgent_jobs = std::max(0, atoi(argv[i + 1]));
        } else if (a == "--chunk-mib") {
            d.chunk = (size_t) std::max(1, atoi(argv[i + 1])) << 20;
        } else if (a == "--token-env") {
            token_env = argv[i + 1];
        } else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (const char * t = getenv(token_env)) {
        g_token = t;
    }

    std::string err;
    d.total = resolve(err);
    if (d.total == 0) {
        fprintf(stderr, "grow-get: %s\n", err.c_str());
        return 1;
    }
    if (!d.out.open(d.path, d.total)) {
        fprintf(stderr, "grow-get: can't make %s at %zu bytes\n", d.path.c_str(), d.total);
        return 1;
    }

    // the have file: resume from it if it is for a file of this size
    const std::string have_path = d.path + ".lamplight-have";
    bool header_known = false;
    if (FILE * f = fopen(have_path.c_str(), "rb")) {
        char line[256];
        unsigned long long x = 0, y = 0;
        bool ours = fgets(line, sizeof(line), f) && sscanf(line, "lamplight-have %llu %llu", &x, &y) == 2 && y == d.total;
        bool done = false;
        while (ours && fgets(line, sizeof(line), f)) {
            if (strncmp(line, "done", 4) == 0) {
                done = true;
            } else if (strncmp(line, "header", 6) == 0) {
                header_known = true;
            } else if (strncmp(line, "error", 5) == 0) {
                // a new run tries again
            } else if (sscanf(line, "%llu %llu", &x, &y) == 2) {
                d.have.add((size_t) x, (size_t) (x + y));
            }
        }
        fclose(f);
        if (ours && done) {
            printf("grow-get: %s is already complete\n", d.path.c_str());
            return 0;
        }
        if (!ours) {
            d.have = {};
            header_known = false;
            remove(have_path.c_str());
        }
    }
    const bool fresh = d.have.m.empty();
    d.have_f = fopen(have_path.c_str(), "ab");
    if (d.have_f == nullptr) {
        fprintf(stderr, "grow-get: can't write %s\n", have_path.c_str());
        return 1;
    }
    if (fresh) {
        fprintf(d.have_f, "lamplight-have 1 %zu\n", d.total);
        fflush(d.have_f);
    }
    if (header_known) {
        // the next lines must still be able to say "header" again; the engine reads the first one
    }

    // 1. the header
    const auto t0 = std::chrono::steady_clock::now();
    gguf_context * gg = nullptr;
    const std::string tmp = d.path + ".lamplight-head";
    for (size_t n = std::min<size_t>(d.total, 1u << 20); ; n = std::min(d.total, n*4)) {
        for (const range & r : d.have.missing(0, n)) {
            std::lock_guard<std::mutex> lk(d.mu);
            d.plan.emplace_back(r);
        }
        std::thread w([&] { d.worker(); });
        w.join();
        if (!d.fatal.empty()) {
            fprintf(d.have_f, "error %s\n", d.fatal.c_str());
            fflush(d.have_f);
            fprintf(stderr, "grow-get: %s\n", d.fatal.c_str());
            return 1;
        }
        std::vector<char> buf(n);
        if (!d.out.read_at(0, buf.data(), n)) {
            fprintf(stderr, "grow-get: can't read back the header\n");
            return 1;
        }
        FILE * f = fopen(tmp.c_str(), "wb");
        fwrite(buf.data(), 1, n, f);
        fclose(f);
        const bool ok = parse_header(tmp, &gg);
        remove(tmp.c_str());
        if (ok) {
            break;
        }
        if (n >= d.total) {
            fprintf(d.have_f, "error not a GGUF file\n");
            fflush(d.have_f);
            fprintf(stderr, "grow-get: not a GGUF file\n");
            return 1;
        }
    }
    const size_t data_offset = gguf_get_data_offset(gg);
    {
        // the header line may only come once its bytes are in
        for (const range & r : d.have.missing(0, data_offset)) {
            std::lock_guard<std::mutex> lk(d.mu);
            d.plan.emplace_back(r);
        }
        std::thread w([&] { d.worker(); });
        w.join();
        fprintf(d.have_f, "header %zu\n", data_offset);
        fflush(d.have_f);
    }

    // the tensors
    std::string arch;
    if (int64_t k = gguf_find_key(gg, "general.architecture"); k >= 0) {
        arch = gguf_get_val_str(gg, k);
    }
    uint32_t n_expert = 0;
    if (int64_t k = gguf_find_key(gg, (arch + ".expert_count").c_str()); k >= 0) {
        n_expert = gguf_get_val_u32(gg, k);
    }
    std::vector<range> core;
    const int64_t n_t = gguf_get_n_tensors(gg);
    for (int64_t i = 0; i < n_t; ++i) {
        const std::string name = gguf_get_tensor_name(gg, i);
        const size_t offs = data_offset + gguf_get_tensor_offset(gg, i);
        const size_t size = gguf_get_tensor_size(gg, i);
        if (n_expert > 1 && ends_with(name, "_exps.weight") && size % n_expert == 0) {
            d.experts.push_back({ name, layer_of(name), offs, size, size/n_expert });
        } else {
            core.emplace_back(offs, offs + size);
        }
    }
    gguf_free(gg);
    std::sort(core.begin(), core.end());

    // 2. the fingerprint bytes (small ranges, merged where close)
    {
        std::vector<range> fp;
        for (const expert_weight & w : d.experts) {
            fp.emplace_back(w.offs, w.offs + std::min<size_t>(64, w.size));
            fp.emplace_back(w.offs + w.size - std::min<size_t>(64, w.size), w.offs + w.size);
        }
        std::sort(fp.begin(), fp.end());
        std::vector<range> merged;
        for (const range & r : fp) {
            if (!merged.empty() && r.first <= merged.back().second + (64u << 10)) {
                merged.back().second = std::max(merged.back().second, r.second);
            } else {
                merged.push_back(r);
            }
        }
        for (const range & r : merged) {
            d.plan.emplace_back(r);
        }
    }
    // 3. the shared core, in file order, close weights merged into one range
    {
        std::vector<range> merged;
        for (const range & r : core) {
            if (!merged.empty() && r.first <= merged.back().second + (1u << 20)) {
                merged.back().second = std::max(merged.back().second, r.second);
            } else {
                merged.push_back(r);
            }
        }
        for (const range & r : merged) {
            d.push_split(d.plan, r.first, r.second, false);
        }
    }
    // 4. the experts, busiest first with a ranking
    size_t n_ranked = 0;
    if (!ranking.empty()) {
        std::vector<std::tuple<double, int, int>> rk; // count, layer, expert
        if (FILE * f = fopen(ranking.c_str(), "r")) {
            char line[256];
            if (fgets(line, sizeof(line), f) && strncmp(line, "bob-moe-ranking", 15) == 0) {
                int l = 0, e = 0;
                double c = 0;
                while (fgets(line, sizeof(line), f)) {
                    if (sscanf(line, "%d %d %lf", &l, &e, &c) == 3 && e >= 0 && (uint32_t) e < n_expert) {
                        rk.emplace_back(c, l, e);
                    }
                }
            } else {
                fprintf(stderr, "grow-get: %s is not a ranking file, experts go in file order\n", ranking.c_str());
            }
            fclose(f);
        } else {
            fprintf(stderr, "grow-get: can't read %s, experts go in file order\n", ranking.c_str());
        }
        std::stable_sort(rk.begin(), rk.end(), [](auto & a, auto & b) { return std::get<0>(a) > std::get<0>(b); });
        for (auto & [c, l, e] : rk) {
            for (const expert_weight & w : d.experts) {
                if (w.layer == l) {
                    d.plan.emplace_back(w.offs + (size_t) e*w.slice, w.offs + (size_t) (e + 1)*w.slice);
                }
            }
            n_ranked++;
        }
    }
    {
        std::vector<range> ex;
        for (const expert_weight & w : d.experts) {
            ex.emplace_back(w.offs, w.offs + w.size);
        }
        std::sort(ex.begin(), ex.end());
        for (const range & r : ex) {
            d.push_split(d.plan, r.first, r.second, false);
        }
    }
    // and anything else (padding between weights), so the file is whole
    d.push_split(d.plan, 0, d.total, false);

    printf("grow-get: %s, %.2f GiB, %zu expert weights (%u experts each), %zu ranked experts first, %d at a time\n",
           d.path.c_str(), d.total/1073741824.0, d.experts.size(), n_expert, n_ranked, jobs);
    fflush(stdout);

    std::atomic<bool> stop{false};
    std::thread progress([&] {
        size_t last = 0;
        int ticks = 0;
        while (!stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (++ticks % 50 == 0) {
                const size_t now = d.got;
                printf("grow-get: %.2f of %.2f GiB, %.0f MiB/s, %zu asked for first\n", d.have.bytes()/1073741824.0,
                       d.total/1073741824.0, (now - last)/1048576.0/10.0, d.n_wants);
                fflush(stdout);
                last = now;
            }
        }
    });
    std::vector<std::thread> ws, us;
    for (int i = 0; i < urgent_jobs; ++i) {
        us.emplace_back([&] { d.worker(true); });
    }
    for (int i = 0; i < jobs; ++i) {
        ws.emplace_back([&] { d.worker(); });
    }
    for (auto & w : ws) {
        w.join();
    }
    {
        std::lock_guard<std::mutex> lk(d.mu);
        d.finished = true;
        d.cv.notify_all();
    }
    for (auto & w : us) {
        w.join();
    }
    stop = true;
    progress.join();

    if (!d.fatal.empty() || !d.have.covers(0, d.total)) {
        const std::string why = d.fatal.empty() ? "some bytes never arrived" : d.fatal;
        fprintf(d.have_f, "error %s\n", why.c_str());
        fflush(d.have_f);
        fprintf(stderr, "grow-get: %s (start it again to fetch what is missing)\n", why.c_str());
        return 1;
    }
    fprintf(d.have_f, "done\n");
    fflush(d.have_f);
    fclose(d.have_f);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("grow-get: done, %.2f GiB in %.1f s (%.0f MiB/s), %zu ranges asked for first by the engine\n",
           d.total/1073741824.0, s, d.total/1048576.0/s, d.n_wants);
    return 0;
}
