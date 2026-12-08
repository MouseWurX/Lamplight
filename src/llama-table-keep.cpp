// Lamplight 0305: a live row mask for a big lookup table (see llama-table-keep.h)
#include "llama-table-keep.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

static bool ends_with(const std::string & s, const char * end) {
    const size_t n = strlen(end);
    return s.size() >= n && s.compare(s.size() - n, n, end) == 0;
}

llama_table_keep::~llama_table_keep() {
    const uint64_t looked = n_looked.load(), dropped = n_dropped.load();
    if (looked > 0) {
        LLAMA_LOG_INFO("table keep: %llu of %llu lookups of %s (%.2f%%) read a dropped row\n",
                       (unsigned long long) dropped, (unsigned long long) looked, what.c_str(), 100.0 * dropped / looked);
    }
}

std::shared_ptr<llama_table_keep> llama_table_keep_from_env(const char * table_name, int64_t n_rows) {
    const char * path = getenv("LLAMA_TABLE_KEEP");
    if (!path || !*path) {
        return nullptr;
    }
    const std::string p = path;

    int64_t tile = 1;
    if (const char * t = getenv("LLAMA_TABLE_KEEP_TILE"); t && *t) {
        tile = atoll(t);
        if (tile < 1) {
            throw std::runtime_error(format("LLAMA_TABLE_KEEP_TILE=%s: must be 1 or more", t));
        }
    }
    double top = -1.0;
    if (const char * t = getenv("LLAMA_TABLE_KEEP_TOP"); t && *t) {
        top = atof(t);
        if (!(top >= 0.0 && top <= 100.0)) {
            throw std::runtime_error(format("LLAMA_TABLE_KEEP_TOP=%s: must be a percent from 0 to 100", t));
        }
    }

    auto k = std::make_shared<llama_table_keep>();
    k->n_rows = n_rows;
    k->tile   = tile;
    k->what   = table_name;
    const int64_t n_units = (n_rows + tile - 1) / tile;
    k->bits.assign((size_t) (n_units + 63) / 64, 0);

    std::ifstream f(p, std::ios::binary);
    if (!f) {
        throw std::runtime_error(format("LLAMA_TABLE_KEEP=%s: the keep list can't be opened", path));
    }

    int64_t n_out = 0;   // ids past the table's end, ignored
    if (ends_with(p, ".bits")) {
        if (top >= 0.0) {
            LLAMA_LOG_WARN("table keep: !!! LLAMA_TABLE_KEEP_TOP NOT USED: a .bits list has no order\n");
        }
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if ((int64_t) b.size() < (n_units + 7) / 8) {
            throw std::runtime_error(format("LLAMA_TABLE_KEEP=%s: %zu bytes, but the table has %lld tiles of %lld rows (%lld bytes)",
                path, b.size(), (long long) n_units, (long long) tile, (long long) ((n_units + 7) / 8)));
        }
        for (int64_t u = 0; u < n_units; ++u) {
            if ((b[u >> 3] >> (u & 7)) & 1) {
                k->bits[u >> 6] |= 1ull << (u & 63);
            }
        }
    } else {
        // an ordered list of ids, text or .u32
        std::vector<int64_t> ids;
        if (ends_with(p, ".u32")) {
            uint32_t v;
            while (f.read((char *) &v, sizeof(v))) {
                ids.push_back(v);
            }
        } else {
            std::string line;
            int64_t ln = 0;
            while (std::getline(f, line)) {
                ++ln;
                if (const size_t h = line.find('#'); h != std::string::npos) {
                    line.resize(h);
                }
                for (char & c : line) {
                    if (c == ',' || c == '\t' || c == '\r') c = ' ';
                }
                size_t i = 0;
                while (i < line.size()) {
                    while (i < line.size() && line[i] == ' ') ++i;
                    if (i >= line.size()) break;
                    char * end = nullptr;
                    const long long a = strtoll(line.c_str() + i, &end, 10);
                    long long b = a;
                    size_t j = end - line.c_str();
                    if (j == i || a < 0) {
                        throw std::runtime_error(format("LLAMA_TABLE_KEEP=%s line %lld: not an id or a range (a-b)", path, (long long) ln));
                    }
                    if (j < line.size() && line[j] == '-') {
                        b = strtoll(line.c_str() + j + 1, &end, 10);
                        if ((size_t) (end - line.c_str()) == j + 1 || b < a) {
                            throw std::runtime_error(format("LLAMA_TABLE_KEEP=%s line %lld: a bad range", path, (long long) ln));
                        }
                        j = end - line.c_str();
                    }
                    for (long long v = a; v <= b && v < n_units; ++v) {
                        ids.push_back(v);
                    }
                    if (b >= n_units) {
                        n_out += b - std::max<long long>(a, n_units) + 1;
                    }
                    i = j;
                }
            }
        }
        int64_t take = (int64_t) ids.size();
        if (top >= 0.0) {
            take = std::min<int64_t>(take, (int64_t) std::ceil(top / 100.0 * (double) n_units - 1e-9));
        }
        int64_t got = 0;
        for (size_t i = 0; i < ids.size() && got < take; ++i) {
            const int64_t u = ids[i];
            if (u >= n_units) {
                ++n_out;
                continue;
            }
            uint64_t & w = k->bits[u >> 6];
            const uint64_t m = 1ull << (u & 63);
            if (!(w & m)) {
                w |= m;
                ++got;
            }
        }
    }

    int64_t first = -1;
    for (int64_t u = 0; u < n_units; ++u) {
        if ((k->bits[u >> 6] >> (u & 63)) & 1) {
            if (first < 0) first = u;
            k->n_kept_rows += std::min(tile, n_rows - u * tile);
        }
    }
    k->fill_row = first < 0 ? 0 : (int32_t) (first * tile);

    LLAMA_LOG_INFO("table keep: %s keeps %lld of %lld rows (%.2f%%), tiles of %lld rows, from %s%s\n",
                   table_name, (long long) k->n_kept_rows, (long long) n_rows, 100.0 * k->n_kept_rows / std::max<int64_t>(n_rows, 1),
                   (long long) tile, path, top >= 0.0 ? format(", top %.4g%%", top).c_str() : "");
    if (n_out > 0) {
        LLAMA_LOG_WARN("table keep: %lld ids past the table's end (%lld tiles) were ignored\n", (long long) n_out, (long long) n_units);
    }
    return k;
}
