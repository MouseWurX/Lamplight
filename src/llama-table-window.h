#pragma once
// Lamplight 0030 (LLAMA_TABLE_DIRECT=1): a big lookup table read on demand (Qwen3.8-Flash-Next's n-gram table,
// DeepSeek V4.1's Engram, Gemma 4's per-layer embeddings - the tensors upstream reads lazily) is read with unbuffered
// I/O into a window of our own instead of through the memory map, so its rows never fill the system's file cache and
// push the brain's experts out of RAM. The window holds at most LLAMA_TABLE_DIRECT_MIB of the table (default 512),
// the pages used least recently go first. Idea from Strata (github Jackwwg83/Strata-DS, MIT): "--ple-io direct".
#include "ggml.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_table_window;

// make a window for a lazy table; returns nullptr (and says why) when it can't, then the memory map is used as before
llama_table_window * llama_table_window_open(ggml_tensor * t, const std::string & path, size_t file_offset, size_t budget);
void                 llama_table_window_close(llama_table_window * w);
// the window of a tensor, or nullptr
llama_table_window * llama_table_window_of(const ggml_tensor * t);
// read the rows the next gather needs; false if a read failed (logged)
bool                 llama_table_window_ensure(llama_table_window * w, const int32_t * rows, size_t n_rows);
// Lamplight 0306 (LLAMA_TABLE_HOT): keep the pages of these rows (busiest first) in RAM for good, up to max_bytes; they
// are read by a thread of their own after load, and never count against the window's budget
void                 llama_table_window_pin_rows(llama_table_window * w, const std::vector<int64_t> & rows, size_t max_bytes);
// Lamplight 0306 (LLAMA_TABLE_HOT_COUNTS): the same, but the busiest pages by summed read counts (one uint32 per row, as
// LLAMA_TABLE_COUNT writes), so a page holding many warm rows beats one holding a single hot row
void                 llama_table_window_pin_counts(llama_table_window * w, const std::vector<uint32_t> & counts, size_t max_bytes);
