// Lamplight 0304: WickBook v1 host helpers (the format is the Models project's FORMAT.md; see ggml.h,
// ggml_wickbook_mul_mat). Written from the format description; the Models project's Python decoder is only the test
// oracle (lamplight/tests/wickbook.py).
#include "ggml.h"
#include "ggml-impl.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

static int wickbook_shape_ok(int dim, int bits) {
    return (dim == 4 && bits >= 6 && bits <= 12) || (dim == 2 && bits >= 7 && bits <= 12);
}

const char * ggml_wickbook_meta(int64_t K, int64_t N, const int32_t * books, int n_books, const int32_t * desc,
                                int n_desc, const float * book_scale, int n_book_scale, int64_t book_bytes,
                                int64_t idx_bytes, int32_t * meta) {
    if (K <= 0 || N <= 0 || K % GGML_WICKBOOK_TILE != 0) {
        return "K must be a positive multiple of 128 and N positive";
    }
    if (n_books <= 0 || n_books % 3 != 0 || n_book_scale != n_books / 3) {
        return "the book table needs 3 numbers a book and one book scale a book";
    }
    const int64_t n_tiles = (N + GGML_WICKBOOK_TILE - 1) / GGML_WICKBOOK_TILE;
    if ((int64_t) n_desc != 2 * n_tiles) {
        return "the tile table needs 2 numbers for each 128-row tile";
    }
    for (int b = 0; b < n_books / 3; b++) {
        const int dim = books[3*b + 0], bits = books[3*b + 1];
        const int64_t off = books[3*b + 2];
        if (!wickbook_shape_ok(dim, bits)) {
            return "a book has a dim and bits this version does not know (dim 4: bits 6-12, dim 2: bits 7-12)";
        }
        if (off < 0 || off + ((int64_t) 1 << bits) * dim > book_bytes) {
            return "a book lies outside the book tensor";
        }
        if (!isfinite(book_scale[b])) {
            return "a book scale is not a finite number";
        }
    }
    int64_t at = 0;
    for (int64_t t = 0; t < n_tiles; t++) {
        const int b = desc[2*t + 0];
        const int64_t off = (uint32_t) desc[2*t + 1];
        if (b < 0 || b >= n_books / 3) {
            return "a tile names a book that is not in the book table";
        }
        if (off != at) {
            return "the tiles' index bytes are not in order without gaps";
        }
        const int dim = books[3*b + 0], bits = books[3*b + 1];
        const int64_t rows = (t + 1) * GGML_WICKBOOK_TILE <= N ? GGML_WICKBOOK_TILE : N - t * GGML_WICKBOOK_TILE;
        at += rows * (K / dim) * bits / 8;
        if (at > idx_bytes) {
            return "the tiles hold more index bytes than the index tensor";
        }
        float sc = book_scale[b];
        int32_t sc_bits;
        memcpy(&sc_bits, &sc, sizeof(sc_bits));
        meta[4*t + 0] = dim | (bits << 8);
        meta[4*t + 1] = books[3*b + 2];
        meta[4*t + 2] = (int32_t) off;
        meta[4*t + 3] = sc_bits;
    }
    if (at != idx_bytes) {
        return "the index tensor holds more bytes than the tiles use";
    }
    return NULL;
}

// Lamplight 0309: E experts, each checked as its own part against its own run of index bytes
const char * ggml_wickbook_meta_experts(int64_t K, int64_t N, int64_t E, const int32_t * books, int n_books,
                                       const int32_t * desc, int n_desc, const float * book_scale, int n_book_scale,
                                       int64_t book_bytes, int64_t idx_bytes, int32_t * meta) {
    if (E <= 0 || N <= 0) {
        return "an expert tensor needs at least one expert and one row";
    }
    const int64_t n_tiles = (N + GGML_WICKBOOK_TILE - 1) / GGML_WICKBOOK_TILE;
    if ((int64_t) n_desc != 2 * n_tiles * E) {
        return "the tile table needs 2 numbers for each 128-row tile of each expert";
    }
    if (idx_bytes > (int64_t) UINT32_MAX) {
        return "the index tensor is over 4 GiB, more than this version addresses";
    }
    int32_t * local = (int32_t *) malloc(sizeof(int32_t) * 2 * n_tiles);
    if (local == NULL) {
        return "out of memory";
    }
    const char * err = NULL;
    for (int64_t e = 0; e < E && err == NULL; e++) {
        const int32_t * d = desc + 2 * n_tiles * e;
        const int64_t start = (uint32_t) d[1];
        const int64_t end = e + 1 < E ? (int64_t) (uint32_t) desc[2 * n_tiles * (e + 1) + 1] : idx_bytes;
        if (end < start) {
            err = "the experts' index bytes are not in expert order";
            break;
        }
        for (int64_t t = 0; t < n_tiles; t++) {
            local[2*t + 0] = d[2*t + 0];
            local[2*t + 1] = (int32_t) ((int64_t) (uint32_t) d[2*t + 1] - start);
        }
        int32_t * m = meta + 4 * n_tiles * e;
        err = ggml_wickbook_meta(K, N, books, n_books, local, (int) (2 * n_tiles), book_scale, n_book_scale, book_bytes,
                                 end - start, m);
        for (int64_t t = 0; err == NULL && t < n_tiles; t++) {
            m[4*t + 2] = (int32_t) (uint32_t) ((int64_t) (uint32_t) m[4*t + 2] + start);
        }
    }
    if (err == NULL && E > 0 && (uint32_t) desc[1] != 0) {
        err = "the first expert's index bytes do not start at 0";
    }
    free(local);
    return err;
}

void ggml_wickbook_fwht(float * v, int64_t n) {
    const float norm = 1.0f / sqrtf((float) GGML_WICKBOOK_TILE);
    for (int64_t b = 0; b < n; b += GGML_WICKBOOK_TILE) {
        float * x = v + b;
        for (int h = 1; h < GGML_WICKBOOK_TILE; h *= 2) {
            for (int i = 0; i < GGML_WICKBOOK_TILE; i += 2*h) {
                for (int j = i; j < i + h; j++) {
                    const float a = x[j], c = x[j + h];
                    x[j] = a + c;
                    x[j + h] = a - c;
                }
            }
        }
        for (int i = 0; i < GGML_WICKBOOK_TILE; i++) {
            x[i] *= norm;
        }
    }
}

void ggml_wickbook_decode_rows(const uint8_t * idx, const int8_t * book, const int32_t * meta,
                               const ggml_fp16_t * row_scale, int64_t K, int64_t n0, int64_t n_rows, float * out) {
    for (int64_t r = 0; r < n_rows; r++) {
        const int64_t n = n0 + r;
        const int32_t * m = meta + 4*(n / GGML_WICKBOOK_TILE);
        const int dim = m[0] & 0xff, bits = (m[0] >> 8) & 0xff;
        float sc;
        memcpy(&sc, &m[3], sizeof(sc));
        sc *= GGML_FP16_TO_FP32(row_scale[n]);
        const int8_t  * E   = book + m[1];
        const uint8_t * row = idx + (int64_t) m[2] + (n % GGML_WICKBOOK_TILE) * ((K / dim) * bits / 8);
        const uint32_t mask = (1u << bits) - 1;
        float * o = out + r*K;
        for (int64_t j = 0; j < K / dim; j++) {
            const int64_t p = j * bits;
            const uint8_t * q = row + (p >> 3);
            // bits <= 12 and a shift <= 7: the index is within 3 bytes; never read past its last byte
            const int64_t end = (p & 7) + bits;
            uint32_t v = q[0];
            if (end > 8) {
                v |= (uint32_t) q[1] << 8;
            }
            if (end > 16) {
                v |= (uint32_t) q[2] << 16;
            }
            const uint32_t e = (v >> (p & 7)) & mask;
            for (int d = 0; d < dim; d++) {
                o[j*dim + d] = (float) E[e*dim + d] * sc;
            }
        }
    }
}
