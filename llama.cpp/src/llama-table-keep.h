#pragma once
// Lamplight 0305 (LLAMA_TABLE_KEEP=file): a live row mask for a big lookup table (Qwen 4's word-pair table,
// per_layer_token_embd). Rows on the keep list are read as before; every other row reads as zeros. Off unless the key
// is set. It lets one file be swept at several keep levels with no rebuilds (Models ask A11), like the live expert mask
// used for REAP.
//   LLAMA_TABLE_KEEP=path       the keep list: text ("12 40-47 ...", commas, new lines, # comments), a .u32 file
//                               (little-endian uint32 ids) or a .bits file (bit u of byte u/8, lowest bit first, = keep)
//   LLAMA_TABLE_KEEP_TILE=N     the ids are tiles of N rows (row / N), default 1
//   LLAMA_TABLE_KEEP_TOP=P      keep only the first P percent of the table's tiles, taken from the list in its order
//                               (busiest first); text and .u32 lists only
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct llama_table_keep {
    int64_t  n_rows = 0;
    int64_t  tile   = 1;
    int64_t  n_kept_rows = 0;
    int32_t  fill_row    = 0;   // a kept row (or 0): dropped lookups read it, then are multiplied by 0
    std::string what;           // for the log
    std::vector<uint64_t> bits; // one bit per tile

    bool kept(int64_t row) const {
        const uint64_t u = (uint64_t) (row / tile);
        return (bits[u >> 6] >> (u & 63)) & 1;
    }

    // lookups seen and dropped, said when the brain is freed
    mutable std::atomic<uint64_t> n_looked {0};
    mutable std::atomic<uint64_t> n_dropped {0};

    ~llama_table_keep();
};

// read a list of ids (text, .u32 or .bits, see above) for a table of n_units ids: unique ids in the list's order (.bits:
// ascending), cut to the first top percent of n_units when top >= 0; ids past the end are counted in *n_out. Throws when
// the list can't be read. Also used by 0306's hot rows (LLAMA_TABLE_HOT).
std::vector<int64_t> llama_table_list_read(const char * key, const std::string & path, int64_t n_units, double top, int64_t * n_out);

// read the keep list named by LLAMA_TABLE_KEEP for a table of n_rows rows; nullptr when the key is not set.
// A list that can't be read throws: a sweep must never run on the whole table by mistake.
std::shared_ptr<llama_table_keep> llama_table_keep_from_env(const char * table_name, int64_t n_rows);

// Lamplight 0305 (LLAMA_TABLE_COUNT=out.u32, Models ask A11b): how often each row of the table is read, counted from the
// engine's own n-gram hash before any mask, written at exit as one little-endian uint32 per row (saturating). Off unless
// set. Takes 4 bytes of RAM per row (about 640 MB for Qwen 4 35B's table).
struct llama_table_count {
    std::string path, what;
    std::vector<uint32_t> n;
    std::mutex mtx;
    void add(const int32_t * rows, size_t n_rows);
    ~llama_table_count();
};
std::shared_ptr<llama_table_count> llama_table_count_from_env(const char * table_name, int64_t n_rows);
