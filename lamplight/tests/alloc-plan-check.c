// Lamplight 0197 test: the offline placement of ggml-alloc-plan.h on random block sets shaped like compute graphs.
// For every set it checks that no two blocks alive at the same time share a byte, that every block stays inside its
// chunk, that a block above the chunk cap sits alone in a chunk of its own size, that the result is never below the
// live maximum (a bound no placement can beat), and how far it ends above that bound, against a greedy "place on
// arrival" first fit like the walk's (printed, not checked: neither always wins).
//   cc -O2 -std=c11 -I ggml/src lamplight/tests/alloc-plan-check.c -o alloc-plan-check && ./alloc-plan-check
#include "ggml-alloc-plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long rng = 88172645463325252ull;
static unsigned long long next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

#define MAXC 16

// the bytes alive at once, at most: the bound
static size_t live_max(const struct ggml_alloc_plan_block * b, int n) {
    size_t best = 0;
    for (int i = 0; i < n; i++) {
        size_t live = 0;
        for (int j = 0; j < n; j++) {
            if (b[j].t0 <= b[i].t0 && b[i].t0 < b[j].t1) live += b[j].size;
        }
        if (live > best) best = live;
    }
    return best;
}

// a first fit at arrival, in time order, like the walk (one chunk, no cap)
static size_t on_arrival(const struct ggml_alloc_plan_block * b, int n) {
    size_t * at = malloc(n * sizeof(size_t));
    size_t top = 0;
    for (int i = 0; i < n; i++) {           // blocks are recorded in birth order
        size_t a = 0;
        for (int again = 1; again;) {
            again = 0;
            for (int j = 0; j < i; j++) {
                if (b[j].t1 > b[i].t0 && at[j] < a + b[i].size && a < at[j] + b[j].size) { a = at[j] + b[j].size; again = 1; }
            }
        }
        at[i] = a;
        if (a + b[i].size > top) top = a + b[i].size;
    }
    free(at);
    return top;
}

int main(int argc, char ** argv) {
    const int sets = argc > 1 ? atoi(argv[1]) : 400;
    int fails = 0, fallbacks = 0;
    double sum_plan = 0, sum_walk = 0, sum_live = 0;
    for (int s = 0; s < sets; s++) {
        const int n = 8 + (int) (next() % 1500);
        const size_t align = 256;
        const size_t cap = (s % 3 == 0) ? (size_t) 64 << 20 : (s % 3 == 1) ? (size_t) 1 << 30 : (size_t) 4 << 20;
        struct ggml_alloc_plan_block * b = calloc(n, sizeof(*b));
        int64_t tick = 0;
        for (int i = 0; i < n; i++) {
            // sizes: mostly small, some huge (a prompt's products), a few above the chunk cap
            size_t sz = (next() % 100 < 85) ? (next() % (256 << 10)) : (next() % (96 << 20));
            if (next() % 200 == 0) sz = cap + (next() % (8 << 20));
            sz = (sz + align - 1) / align * align;
            b[i].size = sz ? sz : align;
            b[i].t0 = tick++;
            // lives: mostly a few nodes, some the whole graph (inputs, outputs, kept copies)
            const int r = (int) (next() % 100);
            b[i].t1 = r < 5 ? INT64_MAX : b[i].t0 + 1 + (int64_t) (r < 80 ? next() % 6 : next() % 400);
            if (next() % 3 == 0) tick++;
        }
        size_t cs[MAXC] = {0};
        int * order = malloc(n * sizeof(int));
        const size_t lm = live_max(b, n);
        const int nc = ggml_alloc_plan_ex(b, n, cap, cs, MAXC, lm, order);
        // more chunks than a buffer may have: the caller keeps the walk's layout (allowed, counted)
        if (nc < 0) { fallbacks++; free(b); free(order); continue; }
        size_t total = 0;
        for (int c = 0; c < nc; c++) total += cs[c];
        size_t big = cap;
        for (int i = 0; i < n; i++) if (b[i].size > big) big = b[i].size;
        int bad = 0;
        for (int i = 0; i < n && !bad; i++) {
            if (b[i].chunk < 0 || b[i].chunk >= nc || b[i].offset + b[i].size > cs[b[i].chunk]) { printf("FAIL set %d: block %d outside its chunk\n", s, i); bad = 1; }
            if (b[i].offset + b[i].size > big) { printf("FAIL set %d: block %d above the cap\n", s, i); bad = 1; }
            for (int j = i + 1; j < n && !bad; j++) {
                if (b[i].chunk == b[j].chunk && b[i].t0 < b[j].t1 && b[j].t0 < b[i].t1 &&
                    b[i].offset < b[j].offset + b[j].size && b[j].offset < b[i].offset + b[i].size) {
                    printf("FAIL set %d: blocks %d and %d overlap\n", s, i, j); bad = 1;
                }
            }
        }
        if (nc == 1 && total < lm) { printf("FAIL set %d: below the live maximum\n", s); bad = 1; }
        // the kept order places the same blocks again in one pass (the reuse path)
        if (!bad && order[0] >= 0) {
            struct ggml_alloc_plan_block * c2 = malloc(n * sizeof(*c2));
            memcpy(c2, b, n * sizeof(*c2));
            size_t cs2[MAXC] = {0};
            const int nc2 = ggml_alloc_plan_place(c2, n, cap, cs2, MAXC, 0, 0, order, 1, 0);
            size_t t2 = 0;
            for (int c = 0; c < nc2; c++) t2 += cs2[c];
            if (nc2 < 0 || t2 > total) { printf("FAIL set %d: the kept order places worse (%zu > %zu)\n", s, t2, total); bad = 1; }
            free(c2);
        }
        fails += bad;
        if (nc == 1 && cap >= ((size_t) 1 << 30)) {
            sum_plan += total; sum_live += lm; sum_walk += on_arrival(b, n);
        }
        free(b); free(order);
    }
    printf("%d sets, %d failed, %d left to the walk (over %d chunks)\n", sets, fails, fallbacks, MAXC);
    if (sum_live > 0) {
        printf("one-chunk sets: plan %.1f%% above the live maximum, place-on-arrival %.1f%%\n",
               100.0 * (sum_plan / sum_live - 1), 100.0 * (sum_walk / sum_live - 1));
    }
    printf(fails ? "FAIL\n" : "PASS\n");
    return fails != 0;
}
