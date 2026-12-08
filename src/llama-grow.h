#pragma once

// Lamplight 0299 grow-load: load a brain while it is still downloading.
//
// A downloader (tools/grow-get, or any other that keeps the same two side files) writes the brain into a file of its
// full size and appends each finished byte range to "<brain>.lamplight-have":
//     lamplight-have 1 <file size>
//     header <bytes>          the GGUF header, metadata and tensor list are in [0, bytes)
//     <offset> <length>       a finished range (any order, any size)
//     done                    the whole file is there
//     error <text>            the downloader gave up
// The engine appends the ranges it is waiting for to "<brain>.lamplight-want" ("<offset> <length>" per line), and a
// downloader fetches those first.
//
// Off unless LLAMA_LOAD_GROW=1 (GUPPI, LLAMA_GUPPI=1, turns it on too unless LLAMA_LOAD_GROW=0). With it on, a brain whose have file exists and doesn't say "done" is loaded as it
// arrives: every read of the file waits for its bytes first, so the same bytes reach the same places as in a load of the
// finished file and the words can't change. The experts that stay in RAM (mapped) are not waited for at load; the MoE
// cache waits for each one when it first copies it to the card, and a context that might read them any other way waits
// for all of them before it is made (llama_grow_settle).

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

struct ggml_tensor;

// a mapped expert weight not waited for at load
struct llama_grow_deferred {
    const ggml_tensor * t;
    std::string         path;
    size_t              offs;
    size_t              size;
};

// LLAMA_LOAD_GROW=1 (or LLAMA_GUPPI=1 with LLAMA_LOAD_GROW unset)
bool llama_grow_enabled();

// true if the file is still arriving (LLAMA_LOAD_GROW=1, its have file exists and doesn't say done); waits for the
// header first, so gguf_init_from_file can read it
bool llama_grow_open(const std::string & path);

// true if the file was opened as a growing file and hasn't finished yet
bool llama_grow_is(const std::string & path);

// waits until [offs, offs + n) of the file is there (asks the downloader for it first); throws on a downloader error
// or after LLAMA_LOAD_GROW_TIMEOUT_S seconds (default 1800, 0 = no limit)
void llama_grow_wait(const std::string & path, size_t offs, size_t n);

// a mapping of a growing file, so a pointer into it can be waited for
void llama_grow_map(const std::string & path, const void * addr, size_t size);
void llama_grow_unmap(const void * addr);

// waits for n bytes at p if p is inside the mapping of a growing file; returns at once otherwise (one atomic load
// when nothing is growing). Aborts on a downloader error or timeout (it runs where nothing can be thrown).
void llama_grow_wait_ptr(const void * p, size_t n);

// any growing file not finished yet
bool llama_grow_active();

// waits for every deferred weight not in `served` (the ones the MoE cache copies to the card itself, one expert at a
// time); logs what it waited for and why
void llama_grow_settle(const std::vector<llama_grow_deferred> & deferred, const std::set<const ggml_tensor *> & served,
                       const char * why);

// one log line with the waits so far
void llama_grow_log_stats(const char * when);
