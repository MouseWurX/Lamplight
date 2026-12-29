// Lamplight 0200: see llama-load-stream.h
#include "llama-load-stream.h"
#include "llama-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool env_on(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

// Lamplight 0374: read at every call, not once: GUPPI sets LLAMA_LOAD_STREAM (0372) after its own measuring load has
// asked, and a value kept from that first call left the stream off for the real load
bool llama_load_stream_on() {
    return env_on("LLAMA_LOAD_STREAM");
}

// Lamplight 0423: the expert tables in buffers of their own (read at every call, as GUPPI sets it after its own pass)
bool llama_pin_pieces_wanted() {
    return env_on("LLAMA_PINNED_PIECES");
}

// Lamplight 0622: the word table read from the file's map rather than kept in the process's own RAM (--load-mode none)
bool llama_embd_map_wanted() {
    return env_on("LLAMA_EMBD_MAP");
}

bool llama_load_mem_report_on() {
    return env_on("LLAMA_LOAD_MEM_REPORT") || llama_load_stream_on();
}

#ifdef _WIN32
// PROCESS_MEMORY_COUNTERS_EX, declared here so no psapi header or library is needed (K32GetProcessMemoryInfo is in
// kernel32 since Windows 7)
struct lamplight_pmc_ex {
    DWORD  cb;
    DWORD  PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
    SIZE_T PrivateUsage;
};
#endif

llama_host_mem llama_host_mem_now() {
    llama_host_mem m;
#ifdef _WIN32
    const double MiB = 1048576.0;
    using get_pmi_t = BOOL (WINAPI *)(HANDLE, void *, DWORD);
    static get_pmi_t get_pmi = (get_pmi_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "K32GetProcessMemoryInfo");
    lamplight_pmc_ex pmc{};
    pmc.cb = sizeof(pmc);
    if (get_pmi && get_pmi(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        m.known       = true;
        m.commit_mib  = pmc.PrivateUsage / MiB;
        m.ws_mib      = pmc.WorkingSetSize / MiB;
        m.peak_ws_mib = pmc.PeakWorkingSetSize / MiB;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        m.avail_mib            = ms.ullAvailPhys / MiB;
        m.sys_commit_limit_mib = ms.ullTotalPageFile / MiB;
        m.sys_commit_mib       = (ms.ullTotalPageFile - ms.ullAvailPageFile) / MiB;
    }
#elif defined(__linux__)
    auto read_kib = [](const char * path, const char * key, double & out) {
        FILE * f = fopen(path, "r");
        if (!f) {
            return false;
        }
        char line[256];
        const size_t klen = strlen(key);
        bool found = false;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, key, klen) == 0 && line[klen] == ':') {
                out = atof(line + klen + 1) / 1024.0;
                found = true;
                break;
            }
        }
        fclose(f);
        return found;
    };
    double anon = 0, swap = 0;
    m.known = read_kib("/proc/self/status", "VmRSS", m.ws_mib);
    read_kib("/proc/self/status", "RssAnon", anon);
    read_kib("/proc/self/status", "VmSwap", swap);
    read_kib("/proc/self/status", "RssFile", m.ws_file_mib);
    read_kib("/proc/self/status", "VmHWM", m.peak_ws_mib);
    m.commit_mib = anon + swap;
    read_kib("/proc/meminfo", "MemAvailable", m.avail_mib);
    read_kib("/proc/meminfo", "Committed_AS", m.sys_commit_mib);
    read_kib("/proc/meminfo", "CommitLimit", m.sys_commit_limit_mib);
#endif
    return m;
}

void llama_load_mem_report(const char * stage) {
    if (!llama_load_mem_report_on()) {
        return;
    }
    const llama_host_mem m = llama_host_mem_now();
    // Lamplight 0376: asked for by name, the lines are warnings, so llama-server's log shows them (it leaves out the
    // engine's info lines: npc run 1g set the key and saw none)
    const bool asked = env_on("LLAMA_LOAD_MEM_REPORT");
#define LOAD_MEM_LOG(...) do { if (asked) { LLAMA_LOG_WARN(__VA_ARGS__); } else { LLAMA_LOG_INFO(__VA_ARGS__); } } while (0)
    if (!m.known) {
        LOAD_MEM_LOG("load memory: %-24s (this system gives no per-process figures)\n", stage);
        return;
    }
#ifdef _WIN32
    LOAD_MEM_LOG("load memory: %-24s commit %8.0f MiB, working set %8.0f MiB (peak %8.0f), system available %8.0f MiB, system commit %8.0f / %8.0f MiB\n",
            stage, m.commit_mib, m.ws_mib, m.peak_ws_mib, m.avail_mib, m.sys_commit_mib, m.sys_commit_limit_mib);
#else
    LOAD_MEM_LOG("load memory: %-24s anon+swap %8.0f MiB, resident %8.0f MiB (file %8.0f, peak %8.0f), system available %8.0f MiB, system commit %8.0f / %8.0f MiB\n",
            stage, m.commit_mib, m.ws_mib, m.ws_file_mib, m.peak_ws_mib, m.avail_mib, m.sys_commit_mib, m.sys_commit_limit_mib);
#endif
#undef LOAD_MEM_LOG
}

bool llama_trim_pages(void * addr, size_t n) {
    if (addr == nullptr || n == 0) {
        return true;
    }
#ifdef _WIN32
    // VirtualUnlock on pages that are not locked takes them out of the working set (they go to the standby list,
    // which counts as available, and soft-fault back in on the next touch). It then fails with
    // ERROR_NOT_LOCKED, which is the expected answer here.
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const size_t page = si.dwPageSize;
    char * beg = (char *) (((uintptr_t) addr + page - 1) & ~(uintptr_t) (page - 1));
    char * end = (char *) (((uintptr_t) addr + n) & ~(uintptr_t) (page - 1));
    if (beg >= end) {
        return true;
    }
    if (!VirtualUnlock(beg, end - beg) && GetLastError() != ERROR_NOT_LOCKED) {
        return false;
    }
    return true;
#elif defined(__linux__) || defined(__APPLE__)
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    char * beg = (char *) (((uintptr_t) addr + page - 1) & ~(uintptr_t) (page - 1));
    char * end = (char *) (((uintptr_t) addr + n) & ~(uintptr_t) (page - 1));
    if (beg >= end) {
        return true;
    }
    // MADV_DONTNEED on a read-only file mapping drops the pages from this process; the data stays in the file and
    // the page cache, and is read again on the next touch. Never used on private writable memory here.
    return madvise(beg, end - beg, MADV_DONTNEED) == 0;
#else
    (void) addr; (void) n;
    return false;
#endif
}

// Lamplight 0379: npc run 1h lost 6 GB of free RAM within 15 s of the first answer, after every load stage was reported
void llama_load_mem_watch(int n_tokens) {
    static const bool on = env_on("LLAMA_LOAD_MEM_REPORT");
    if (!on) {
        return;
    }
    static const double step = [] {
        const char * e = getenv("LLAMA_LOAD_MEM_WATCH_MIB");
        return e != nullptr && atof(e) > 0 ? atof(e) : 512.0;
    }();
    static double last_avail = -1.0, last_ws = -1.0;
    static long long n_steps = 0, n_tok = 0;
    n_steps++;
    n_tok += n_tokens;
    const llama_host_mem m = llama_host_mem_now();
    if (last_avail >= 0.0 && fabs(m.avail_mib - last_avail) < step && fabs(m.ws_mib - last_ws) < step) {
        return;
    }
    last_avail = m.avail_mib;
    last_ws    = m.ws_mib;
    char stage[64];
    snprintf(stage, sizeof(stage), "step %lld (%lld tok)", n_steps, n_tok);
    llama_load_mem_report(stage);
}
