// Lamplight 0200: see llama-load-stream.h
#include "llama-load-stream.h"
#include "llama-impl.h"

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

bool llama_load_stream_on() {
    static const bool on = env_on("LLAMA_LOAD_STREAM");
    return on;
}

bool llama_load_mem_report_on() {
    static const bool on = env_on("LLAMA_LOAD_MEM_REPORT") || llama_load_stream_on();
    return on;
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
    if (!m.known) {
        LLAMA_LOG_INFO("load memory: %-24s (this system gives no per-process figures)\n", stage);
        return;
    }
#ifdef _WIN32
    LLAMA_LOG_INFO("load memory: %-24s commit %8.0f MiB, working set %8.0f MiB (peak %8.0f), system available %8.0f MiB, system commit %8.0f / %8.0f MiB\n",
            stage, m.commit_mib, m.ws_mib, m.peak_ws_mib, m.avail_mib, m.sys_commit_mib, m.sys_commit_limit_mib);
#else
    LLAMA_LOG_INFO("load memory: %-24s anon+swap %8.0f MiB, resident %8.0f MiB (file %8.0f, peak %8.0f), system available %8.0f MiB, system commit %8.0f / %8.0f MiB\n",
            stage, m.commit_mib, m.ws_mib, m.ws_file_mib, m.peak_ws_mib, m.avail_mib, m.sys_commit_mib, m.sys_commit_limit_mib);
#endif
}

