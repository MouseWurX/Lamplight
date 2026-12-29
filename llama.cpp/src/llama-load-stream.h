#pragma once

// Lamplight 0200 load-stream: less RAM while a brain loads, lossless (the same bytes reach the same buffers).
// Off unless LLAMA_LOAD_STREAM=1.
//  - With mmap on, the weights bound for a card (any buffer that is not plain host memory) are read from the file with
//    unbuffered I/O instead of through the mapped view. On Windows a read-only view cannot drop part of itself
//    (unmap_fragment is a no-op there), so today every card weight stays in llama-server's mapping after the load;
//    on Linux the card weights between RAM weights stay mapped too. The whole-file prefetch also skips them.
//  - With mmap off (--load-mode none), RAM tensors of 8 MiB or more are read with unbuffered I/O, so the load does not
//    fill the file cache with a second copy (ikawrakow/ik_llama.cpp #3056; --load-mode dio does this for every read).
// LLAMA_LOAD_MEM_REPORT=1 (also on with LLAMA_LOAD_STREAM=1) logs this process's commit and working set at each load
// stage, to find what reserves memory that is never touched.

#include <cstddef>

struct llama_host_mem {
    bool   known      = false;
    double commit_mib = 0;  // Windows: private commit (PrivateUsage). Linux: anonymous resident (RssAnon) + swap
    double ws_mib     = 0;  // working set / resident set
    double ws_file_mib = 0; // Linux only: resident pages of mapped files (RssFile)
    double peak_ws_mib = 0;
    double avail_mib  = 0;  // system: available physical memory
    double sys_commit_mib = 0, sys_commit_limit_mib = 0; // system commit charge and limit (Windows; Linux Committed_AS / CommitLimit)
};

bool           llama_load_stream_on();
bool           llama_pin_pieces_wanted(); // Lamplight 0423: LLAMA_PINNED_PIECES=1, read at every call
bool           llama_embd_map_wanted();   // Lamplight 0622: LLAMA_EMBD_MAP=1, read at every call
bool           llama_load_mem_report_on();
llama_host_mem llama_host_mem_now();
void           llama_load_mem_report(const char * stage);
// Lamplight 0379: after each step, a report line when free RAM or this process's working set moved by
// LLAMA_LOAD_MEM_WATCH_MIB (default 512) since the last line; on with LLAMA_LOAD_MEM_REPORT=1 (not with the stream alone)
void           llama_load_mem_watch(int n_tokens);

// drop the pages of [addr, addr + n) from this process's working set (mapped file pages: they stay in the file cache
// and come back on the next touch; nothing is changed). Returns false where the system has no way to do it.
bool           llama_trim_pages(void * addr, size_t n);
