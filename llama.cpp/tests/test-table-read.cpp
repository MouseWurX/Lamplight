// Lamplight 0457 table-read-probe: how fast can this machine bring a big table's scattered rows in from the drive?
//
// Qwen 4's word table (per_layer_token_embd, about 20 GB) is read lazily from the mapped brain file. A 48K prompt
// needs about 177K hashed rows of 136 bytes, each on its own 4 KiB page, so a cold read of the table is ~180K random
// page reads. On npc both 0344 (map + PrefetchVirtualMemory) and 0426 (buffered file reads) ran at 7-8K pages a second.
// This lab tool times the same kind of read in one way per run, so we can tell whether the drive or the path is
// the limit:
//
//   test-table-read <brain.gguf> [more split files] --mode <mode> [--rows N] [--threads T] [--depth D] [--seed S]
//                   [--tensor name]
//
//   map        map the file, touch one byte of each row's page with T threads (what the reading steps do)
//   map-hint   the same after one PrefetchVirtualMemory / madvise(WILLNEED) call over all pages (0344)
//   read       T threads, buffered 4 KiB reads through the system file cache (0426)
//   direct     unbuffered (no file cache) reads with D reads in flight: overlapped I/O on Windows, T threads x pread
//              with O_DIRECT elsewhere. The drive's own random-read rate.
//
// Rows are picked at random (seed S) from the table, sorted per run the way the prefetcher sorts them. The drive
// cache is not flushed here: the npc script reads an unrelated big file before each run so every run starts cold.
// Prints one line: "table-read: mode=... pages=... seconds=... pages_per_s=... MiB_per_s=...". Only reads.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

static constexpr uint64_t PG = 4096;

struct table_loc {
    std::string file;
    uint64_t    offset    = 0; // of row 0 in the file
    uint64_t    row_bytes = 0;
    uint64_t    row_step  = 0;
    int64_t     n_rows    = 0;
    uint64_t    file_size = 0;
};

static bool find_table(const std::vector<std::string> & files, const std::string & name, table_loc & loc) {
    for (const auto & f : files) {
        ggml_context * meta = nullptr;
        gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ &meta };
        gguf_context * g = gguf_init_from_file(f.c_str(), ip);
        if (!g) {
            fprintf(stderr, "table-read: cannot read %s as GGUF\n", f.c_str());
            continue;
        }
        const int64_t id = gguf_find_tensor(g, name.c_str());
        if (id >= 0) {
            const ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
            loc.file      = f;
            loc.offset    = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
            loc.row_bytes = ggml_row_size(t->type, t->ne[0]);
            loc.row_step  = t->nb[1];
            loc.n_rows    = t->ne[1];
        }
        gguf_free(g);
        ggml_free(meta);
        if (id >= 0) {
            FILE * fp = fopen(f.c_str(), "rb");
            if (fp) {
#ifdef _WIN32
                _fseeki64(fp, 0, SEEK_END);
                loc.file_size = (uint64_t) _ftelli64(fp);
#else
                fseeko(fp, 0, SEEK_END);
                loc.file_size = (uint64_t) ftello(fp);
#endif
                fclose(fp);
            }
            return true;
        }
    }
    return false;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the file pages the rows live on, sorted and each once
static std::vector<uint64_t> pick_pages(const table_loc & loc, int64_t n_pick, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> d(0, loc.n_rows - 1);
    std::vector<uint64_t> pages;
    pages.reserve((size_t) n_pick * 2);
    for (int64_t i = 0; i < n_pick; ++i) {
        const uint64_t b = loc.offset + (uint64_t) d(rng) * loc.row_step;
        const uint64_t e = b + loc.row_bytes;
        for (uint64_t p = b / PG; p <= (e - 1) / PG; ++p) {
            pages.push_back(p);
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    // the prefetcher claims rows in prompt order, not file order: shuffle so threads don't walk the file in order
    std::shuffle(pages.begin(), pages.end(), rng);
    return pages;
}

template <typename F> static void run_threads(int n, F && f) {
    std::vector<std::thread> th;
    for (int i = 1; i < n; ++i) {
        th.emplace_back(f, i);
    }
    f(0);
    for (auto & t : th) {
        t.join();
    }
}

static int mode_map(const table_loc & loc, const std::vector<uint64_t> & pages, int n_threads, bool hint) {
#ifdef _WIN32
    HANDLE fh = CreateFileA(loc.file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { fprintf(stderr, "table-read: open failed\n"); return 1; }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const char * base = mh ? (const char *) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!base) { fprintf(stderr, "table-read: map failed\n"); return 1; }
    if (hint) {
        // our own copy of WIN32_MEMORY_RANGE_ENTRY: the SDK only declares it when _WIN32_WINNT >= 0x0602
        struct range_entry { PVOID VirtualAddress; SIZE_T NumberOfBytes; };
        typedef BOOL (WINAPI * pvm_t)(HANDLE, ULONG_PTR, range_entry *, ULONG);
        pvm_t pvm = (pvm_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        if (pvm) {
            std::vector<range_entry> e(pages.size());
            for (size_t i = 0; i < pages.size(); ++i) { e[i].VirtualAddress = (PVOID) const_cast<char *>(base + pages[i] * PG); e[i].NumberOfBytes = PG; }
            if (!pvm(GetCurrentProcess(), (ULONG_PTR) e.size(), e.data(), 0)) { fprintf(stderr, "table-read: PrefetchVirtualMemory failed (%lu)\n", GetLastError()); }
        } else {
            fprintf(stderr, "table-read: no PrefetchVirtualMemory\n");
        }
    }
#else
    int fd = open(loc.file.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "table-read: open failed\n"); return 1; }
    const char * base = (const char *) mmap(nullptr, loc.file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { fprintf(stderr, "table-read: map failed\n"); return 1; }
    if (hint) {
        for (uint64_t p : pages) { madvise(const_cast<char *>(base + p * PG), PG, MADV_WILLNEED); }
    }
#endif
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> sink{0};
    run_threads(n_threads, [&](int) {
        uint64_t acc = 0;
        for (;;) {
            const size_t k0 = next.fetch_add(64);
            if (k0 >= pages.size()) break;
            const size_t k1 = std::min(pages.size(), k0 + 64);
            for (size_t k = k0; k < k1; ++k) { acc += (uint8_t) ((const volatile char *) base)[pages[k] * PG]; }
        }
        sink += acc;
    });
#ifdef _WIN32
    UnmapViewOfFile(base); CloseHandle(mh); CloseHandle(fh);
#else
    munmap(const_cast<char *>(base), loc.file_size); close(fd);
#endif
    return sink.load() == 0xFFFFFFFFFFFFFFFFull ? 2 : 0;
}

static int mode_read(const table_loc & loc, const std::vector<uint64_t> & pages, int n_threads) {
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    run_threads(n_threads, [&](int) {
#ifdef _WIN32
        HANDLE fh = CreateFileA(loc.file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (fh == INVALID_HANDLE_VALUE) { bad = true; return; }
#else
        int fd = open(loc.file.c_str(), O_RDONLY);
        if (fd < 0) { bad = true; return; }
#endif
        char buf[PG];
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= pages.size()) break;
            const uint64_t off = pages[k] * PG;
#ifdef _WIN32
            OVERLAPPED ov = {};
            ov.Offset = (DWORD) off; ov.OffsetHigh = (DWORD) (off >> 32);
            DWORD got = 0;
            if (!ReadFile(fh, buf, (DWORD) PG, &got, &ov)) { bad = true; break; }
#else
            if (pread(fd, buf, PG, (off_t) off) < 0) { bad = true; break; }
#endif
        }
#ifdef _WIN32
        CloseHandle(fh);
#else
        close(fd);
#endif
    });
    return bad ? 1 : 0;
}

static int mode_direct(const table_loc & loc, const std::vector<uint64_t> & pages, int n_threads, int depth) {
#ifdef _WIN32
    (void) n_threads;
    HANDLE fh = CreateFileA(loc.file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { fprintf(stderr, "table-read: unbuffered open failed (%lu)\n", GetLastError()); return 1; }
    char * mem = (char *) VirtualAlloc(nullptr, (size_t) depth * PG, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::vector<OVERLAPPED> ov(depth);
    std::vector<HANDLE> ev(depth);
    for (int i = 0; i < depth; ++i) { ev[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr); }
    std::vector<bool> busy(depth, false);
    size_t next = 0, done = 0;
    int bad = 0;
    auto issue = [&](int s) {
        const uint64_t off = pages[next++] * PG;
        ov[s] = {};
        ov[s].Offset = (DWORD) off; ov[s].OffsetHigh = (DWORD) (off >> 32); ov[s].hEvent = ev[s];
        ResetEvent(ev[s]);
        if (!ReadFile(fh, mem + (size_t) s * PG, (DWORD) PG, nullptr, &ov[s]) && GetLastError() != ERROR_IO_PENDING) { bad = 1; }
        busy[s] = true;
    };
    for (int s = 0; s < depth && next < pages.size(); ++s) { issue(s); }
    while (done < pages.size() && !bad) {
        // wait for any read in flight (64 handles at most per wait)
        for (int b0 = 0; b0 < depth && done < pages.size(); b0 += MAXIMUM_WAIT_OBJECTS) {
            const int nb = std::min(depth - b0, (int) MAXIMUM_WAIT_OBJECTS);
            const DWORD w = WaitForMultipleObjects((DWORD) nb, ev.data() + b0, FALSE, depth > MAXIMUM_WAIT_OBJECTS ? 0 : INFINITE);
            if (w == WAIT_TIMEOUT) continue;
            if (w >= WAIT_OBJECT_0 + (DWORD) nb) { bad = 1; break; }
            const int s = b0 + (int) (w - WAIT_OBJECT_0);
            DWORD got = 0;
            if (!GetOverlappedResult(fh, &ov[s], &got, FALSE)) { bad = 1; break; }
            busy[s] = false; done++;
            if (next < pages.size()) { issue(s); } else { ResetEvent(ev[s]); }
        }
    }
    for (int i = 0; i < depth; ++i) { CloseHandle(ev[i]); }
    VirtualFree(mem, 0, MEM_RELEASE);
    CloseHandle(fh);
    if (bad) { fprintf(stderr, "table-read: unbuffered read failed (%lu)\n", GetLastError()); }
    return bad;
#else
    // depth reads in flight = depth threads, each with its own O_DIRECT handle
    (void) n_threads;
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    run_threads(depth, [&](int) {
        int fd = open(loc.file.c_str(), O_RDONLY
#ifdef O_DIRECT
                                            | O_DIRECT
#endif
        );
        if (fd < 0) { bad = true; return; }
        void * buf = nullptr;
        if (posix_memalign(&buf, PG, PG) != 0) { bad = true; close(fd); return; }
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= pages.size()) break;
            if (pread(fd, buf, PG, (off_t) (pages[k] * PG)) < 0) { bad = true; break; }
        }
        free(buf);
        close(fd);
    });
    return bad ? 1 : 0;
#endif
}

int main(int argc, char ** argv) {
    std::vector<std::string> files;
    std::string mode = "map", tensor = "per_layer_token_embd.weight";
    int64_t n_pick = 177328;
    int n_threads = 16, depth = 32;
    uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * { if (i + 1 >= argc) { fprintf(stderr, "table-read: %s needs a value\n", a.c_str()); exit(1); } return argv[++i]; };
        if      (a == "--mode")    { mode = val(); }
        else if (a == "--rows")    { n_pick = atoll(val()); }
        else if (a == "--threads") { n_threads = std::max(1, atoi(val())); }
        else if (a == "--depth")   { depth = std::max(1, atoi(val())); }
        else if (a == "--seed")    { seed = strtoull(val(), nullptr, 10); }
        else if (a == "--tensor")  { tensor = val(); }
        else                       { files.push_back(a); }
    }
    if (files.empty()) {
        fprintf(stderr, "usage: %s <brain.gguf> [more split files] --mode map|map-hint|read|direct [--rows N] [--threads T] [--depth D] [--seed S] [--tensor name]\n", argv[0]);
        return 1;
    }
    table_loc loc;
    if (!find_table(files, tensor, loc) || loc.n_rows <= 0) {
        fprintf(stderr, "table-read: tensor %s not found\n", tensor.c_str());
        return 1;
    }
    fprintf(stderr, "table-read: %s in %s: %lld rows of %llu bytes (step %llu), %.1f GiB from offset %llu\n", tensor.c_str(),
            loc.file.c_str(), (long long) loc.n_rows, (unsigned long long) loc.row_bytes, (unsigned long long) loc.row_step,
            loc.n_rows * (double) loc.row_step / (1u << 30), (unsigned long long) loc.offset);
    const std::vector<uint64_t> pages = pick_pages(loc, n_pick, seed);

    const double t0 = now_s();
    int rc = 1;
    if      (mode == "map")      { rc = mode_map(loc, pages, n_threads, false); }
    else if (mode == "map-hint") { rc = mode_map(loc, pages, n_threads, true); }
    else if (mode == "read")     { rc = mode_read(loc, pages, n_threads); }
    else if (mode == "direct")   { rc = mode_direct(loc, pages, n_threads, depth); }
    else { fprintf(stderr, "table-read: unknown mode %s\n", mode.c_str()); return 1; }
    const double dt = now_s() - t0;

    printf("table-read: mode=%s rows=%lld pages=%zu threads=%d depth=%d seconds=%.2f pages_per_s=%.0f MiB_per_s=%.1f%s\n",
           mode.c_str(), (long long) n_pick, pages.size(), n_threads, mode == "direct" ? depth : 0, dt,
           pages.size() / std::max(dt, 1e-9), pages.size() * PG / 1048576.0 / std::max(dt, 1e-9), rc ? " FAILED" : "");
    return rc;
}
