#include "ggml-alloc.h"
#include "ggml-alloc-plan.h" // Lamplight 0197
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <time.h>
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

    // Lamplight 0572: the sizes of the chunks a graph is placed into (ggml_gallocr_keep_chunks), n_keep = 0: none
    size_t keep[GGML_VBUFFER_MAX_CHUNKS];
    int n_keep;
    size_t own_most; // the most bytes a graph's own layout took

    // Lamplight 0197: bytes live now and at most during the walk, the bound no placement can go under
    size_t live;
    size_t live_max;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    // Lamplight 0572: the buffers that are there already keep their sizes, only the last of them may grow
    if (alloc->n_chunks < alloc->n_keep - 1) {
        chunk->free_blocks[0].size = alloc->keep[alloc->n_chunks];
    } else if (alloc->n_chunks == alloc->n_keep - 1) {
        chunk->free_blocks[0].size = MAX(chunk->free_blocks[0].size, alloc->keep[alloc->n_chunks]);
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                // Lamplight 0572: all of a kept buffer is there already
                const size_t have = c < alloc->n_keep ? MAX(chunk->max_size, alloc->keep[c]) : chunk->max_size;
                int64_t reuse_factor = have - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size); // 0572: the kept ones are all open by now
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    alloc->live += size;
    alloc->live_max = MAX(alloc->live_max, alloc->live);
    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    // Lamplight 0464 (upstream #34898): a zero-size alloc takes no space; an empty block inserted inside a free block would
    // stop it from merging with its neighbours
    if (size == 0) {
        return;
    }
    alloc->live -= MIN(alloc->live, size);

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;
    alloc->live = 0;
    alloc->live_max = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
        /*.keep           = */ {0},
        /*.n_keep         = */ 0,
        /*.own_most       = */ 0,
        /*.live           = */ 0,
        /*.live_max       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_total_size(struct ggml_dyn_tallocr * alloc) {
    size_t total = 0;
    for (int c = 0; c < alloc->n_chunks; c++) {
        total += alloc->chunks[c]->max_size;
    }
    return total;
}

// Lamplight 0572: start with the sizes of the buffers there are
static void ggml_dyn_tallocr_open_kept(struct ggml_dyn_tallocr * alloc) {
    while (alloc->n_chunks < alloc->n_keep) {
        ggml_dyn_tallocr_new_chunk(alloc, 0);
    }
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < talloc->n_chunks; n++) {
        size_t chunk_size = talloc->chunks[n]->max_size;
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

// Lamplight 0572 (GGML_ALLOC_REST_MS, 0): the time between freeing big working memory and making it again. On a nearly full
// card under Windows the new memory can end up in the PC's RAM, though it fits on the card once the old one is gone
static void ggml_vbuffer_rest(size_t freed) {
    static int ms = -1;
    if (ms < 0) {
        const char * e = getenv("GGML_ALLOC_REST_MS");
        ms = e != NULL ? MIN(MAX(atoi(e), 0), 10000) : 0;
    }
    if (ms == 0 || freed < (size_t) 128*1024*1024) {
        return;
    }
    GGML_LOG_INFO("%s: %.2f MiB freed, new working memory in %d ms\n", __func__, freed/1048576.0, ms);
#ifdef _WIN32
    Sleep(ms);
#else
    struct timespec ts = { ms/1000, (long) (ms%1000)*1000000 };
    nanosleep(&ts, NULL);
#endif
}

// Lamplight 0572: only the chunks that are too small are made again
static bool ggml_vbuffer_grow(struct vbuffer * buf, ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage) {
    size_t freed = 0;
    for (int n = 0; n < talloc->n_chunks; n++) {
        const size_t have = ggml_vbuffer_chunk_size(buf, n);
        if (buf->chunks[n] != NULL && talloc->chunks[n]->max_size > have) {
            freed += have;
            ggml_backend_buffer_free(buf->chunks[n]);
            buf->chunks[n] = NULL;
        }
    }
    ggml_vbuffer_rest(freed);
    for (int n = 0; n < talloc->n_chunks; n++) {
        const size_t size = talloc->chunks[n]->max_size;
        if (buf->chunks[n] != NULL) {
            continue;
        }
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, size);
        if (buf->chunks[n] == NULL) {
            return false;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return true;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
    int block; // Lamplight 0197: 1 + the index of its block in the recorded walk, 0 if none
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;

    // Lamplight 0416: an allocator without memory of its own, its graphs lie in the buffers of `owner`
    struct ggml_gallocr * owner;
    size_t * owner_max;   // Lamplight 0466: the most bytes of each of its buffers these graphs may use, NULL: all
    uint64_t owner_gen;   // the owner's buffers_gen these allocations were made for
    uint64_t buffers_gen; // goes up each time a buffer is allocated again

    // Lamplight 0197 (GGML_ALLOC_PLAN=1): the blocks of a reservation's walk, placed again offline (ggml_gallocr_plan)
    bool plan_rec;
    int64_t plan_tick;
    struct ggml_alloc_plan_block * plan_blocks;
    int * plan_buffer;
    int plan_n, plan_cap;
    // the blocks a node's parents free end after the next node's output is placed: a fused kernel writes the second
    // node's output while it reads the first node's inputs, so the two never share an address
    int * plan_defer;
    int plan_defer_n, plan_defer_cap;
    // the last plans, reused for a graph of the same topology (graph shapes alternate between prompt and token steps)
    struct ggml_alloc_plan_memo {
        const void * alloc;
        size_t cap;
        int n;
        struct ggml_alloc_plan_block * blocks; // sizes, lifetimes and the result
        int * order;                           // the order that placed them, order[0] = -1 if unknown
        int n_chunks;
    } plan_memo[8];
    int plan_memo_next;
};

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }
    free(galloc->owner_max);
    free(galloc->plan_blocks);
    free(galloc->plan_buffer);
    free(galloc->plan_defer);
    for (int m = 0; m < 8; m++) {
        free(galloc->plan_memo[m].blocks);
        free(galloc->plan_memo[m].order);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buffers[j] == galloc->buffers[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed && galloc->owner == NULL) {
                ggml_vbuffer_free(galloc->buffers[i]);
            }
        }
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buffers);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc);
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && view_src->data == parent->data) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            assert(view_src_hn->addr.chunk == p_hn->addr.chunk && view_src_hn->addr.offset == p_hn->addr.offset);
                            hn->buffer_id = p_hn->buffer_id;
                            hn->addr = p_hn->addr;
                            hn->block = view_src_hn->block;
                            p_hn->allocated = false; // avoid freeing the parent
                            view_src_hn->allocated = false;
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        hn->block = p_hn->block;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
        if (galloc->plan_rec) {
            if (galloc->plan_n == galloc->plan_cap) {
                galloc->plan_cap = galloc->plan_cap ? 2*galloc->plan_cap : 4096;
                galloc->plan_blocks = (struct ggml_alloc_plan_block *) realloc(galloc->plan_blocks, galloc->plan_cap*sizeof(struct ggml_alloc_plan_block));
                galloc->plan_buffer = (int *) realloc(galloc->plan_buffer, galloc->plan_cap*sizeof(int));
                GGML_ASSERT(galloc->plan_blocks && galloc->plan_buffer);
            }
            // the extra space a reusing child frees early (ggml_gallocr_free_extra_space) stays in the block
            struct ggml_alloc_plan_block b = { aligned_offset(NULL, size, alloc->alignment), galloc->plan_tick++, INT64_MAX, 0, 0 };
            galloc->plan_blocks[galloc->plan_n] = b;
            galloc->plan_buffer[galloc->plan_n] = buffer_id;
            hn->block = ++galloc->plan_n;
        }
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    if (galloc->plan_rec && hn->block > 0) {
        if (galloc->plan_defer_n == galloc->plan_defer_cap) {
            galloc->plan_defer_cap = galloc->plan_defer_cap ? 2*galloc->plan_defer_cap : 256;
            galloc->plan_defer = (int *) realloc(galloc->plan_defer, galloc->plan_defer_cap*sizeof(int));
            GGML_ASSERT(galloc->plan_defer);
        }
        galloc->plan_defer[galloc->plan_defer_n++] = hn->block - 1;
    }
    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

// Lamplight 0197: the blocks deferred by ggml_gallocr_free_node end now
static void ggml_gallocr_plan_end_deferred(ggml_gallocr_t galloc) {
    for (int k = 0; k < galloc->plan_defer_n; k++) {
        galloc->plan_blocks[galloc->plan_defer[k]].t1 = galloc->plan_tick++;
    }
    galloc->plan_defer_n = 0;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);
    galloc->plan_n       = 0;
    galloc->plan_tick    = 0;
    galloc->plan_defer_n = 0;

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);
        // what the previous node freed ends after this node's output (Lamplight 0197)
        if (galloc->plan_rec) {
            ggml_gallocr_plan_end_deferred(galloc);
        }

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
    if (galloc->plan_rec) {
        ggml_gallocr_plan_end_deferred(galloc);
    }
}

// Lamplight 0197 (GGML_ALLOC_PLAN=1, off unless set; lossless: only where tensors sit changes, never what is computed).
// Ported from Avalon (freriadoc/Avalon 98bc077b, c10afc10, 05bd0648, c1d215a3, 25d85151, 07b22954; MIT).
// The walk above places each block when it is born, without knowing the sizes to come, and leaves holes: the compute
// buffer can end hundreds of MiB above the bytes ever live at once. Once the walk is done, every block's size and life
// are known, so the blocks are placed again offline (ggml-alloc-plan.h: a few orders, the largest-first rule of TFLite's
// and TVM's planners, a local search), per allocator, and the result kept only when it is smaller than the walk's.
// A graph of the same topology with blocks no larger reuses a kept plan; one with larger blocks is placed in one pass in
// the order of the kept plan.
static void ggml_gallocr_plan(ggml_gallocr_t galloc) {
    if (galloc->plan_n == 0) {
        return;
    }
    static int log_plan = -1;
    if (log_plan < 0) {
        log_plan = getenv("GGML_ALLOC_PLAN_LOG") && atoi(getenv("GGML_ALLOC_PLAN_LOG")) != 0;
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[i];
        bool seen = false;
        for (int j = 0; j < i; j++) {
            seen = seen || galloc->buf_tallocs[j] == alloc;
        }
        if (seen) {
            continue;
        }
        // the blocks of the buffers sharing this allocator, in recording order
        int n = 0;
        for (int k = 0; k < galloc->plan_n; k++) {
            n += galloc->buf_tallocs[galloc->plan_buffer[k]] == alloc;
        }
        if (n == 0) {
            continue;
        }
        struct ggml_alloc_plan_block * blocks = (struct ggml_alloc_plan_block *) malloc(n*sizeof(struct ggml_alloc_plan_block));
        int * index = (int *) malloc(n*sizeof(int));
        int * order = (int *) malloc(n*sizeof(int));
        if (!blocks || !index || !order) {
            free(blocks); free(index); free(order);
            continue;
        }
        order[0] = -1;
        n = 0;
        for (int k = 0; k < galloc->plan_n; k++) {
            if (galloc->buf_tallocs[galloc->plan_buffer[k]] == alloc) {
                blocks[n] = galloc->plan_blocks[k];
                index[n] = k;
                n++;
            }
        }
        const size_t walk_total = ggml_dyn_tallocr_total_size(alloc);
        size_t chunk_sizes[GGML_VBUFFER_MAX_CHUNKS] = {0};
        const int64_t t_plan = ggml_time_us();
        int n_chunks = -2;
        // a kept plan of the same topology (every block born and freed at the same events) with blocks no larger: each
        // fits at its planned address. The smallest of those, and only when below the walk's own layout
        {
            int    best_m     = -1;
            size_t best_total = 0;
            for (int m = 0; m < 8; m++) {
                const struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[m];
                if (pm->blocks == NULL || pm->alloc != (const void *) alloc || pm->cap != alloc->max_chunk_size || pm->n != n) {
                    continue;
                }
                bool fits = true;
                for (int k = 0; k < n && fits; k++) {
                    fits = blocks[k].size <= pm->blocks[k].size && pm->blocks[k].t0 == blocks[k].t0 && pm->blocks[k].t1 == blocks[k].t1;
                }
                if (!fits) {
                    continue;
                }
                size_t cs[GGML_VBUFFER_MAX_CHUNKS] = {0};
                for (int k = 0; k < n; k++) {
                    cs[pm->blocks[k].chunk] = MAX(cs[pm->blocks[k].chunk], pm->blocks[k].offset + blocks[k].size);
                }
                size_t total = 0;
                for (int c = 0; c < pm->n_chunks; c++) {
                    total += cs[c];
                }
                if (best_m < 0 || total < best_total) {
                    best_m     = m;
                    best_total = total;
                }
            }
            if (best_m >= 0 && best_total < walk_total) {
                const struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[best_m];
                for (int k = 0; k < n; k++) {
                    blocks[k].chunk  = pm->blocks[k].chunk;
                    blocks[k].offset = pm->blocks[k].offset;
                    chunk_sizes[blocks[k].chunk] = MAX(chunk_sizes[blocks[k].chunk], blocks[k].offset + blocks[k].size);
                }
                n_chunks = pm->n_chunks;
            }
        }
        const bool memo_hit = n_chunks != -2;
        // the same topology with larger blocks (the next prompt batch, deeper in the cache): the kept plan's order places
        // it in one pass, kept when in one chunk within 1 % of the live maximum; otherwise the full plan
        bool reordered = false;
        if (!memo_hit) {
            for (int q = 0; q < 8 && !reordered; q++) {
                const struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[(galloc->plan_memo_next + 7 - q) % 8];
                if (pm->blocks == NULL || pm->order == NULL || pm->order[0] < 0 || pm->alloc != (const void *) alloc ||
                        pm->cap != alloc->max_chunk_size || pm->n != n) {
                    continue;
                }
                bool same = true;
                for (int k = 0; k < n && same; k++) {
                    same = pm->blocks[k].t0 == blocks[k].t0 && pm->blocks[k].t1 == blocks[k].t1;
                }
                if (!same) {
                    continue;
                }
                memcpy(order, pm->order, n*sizeof(int));
                const int nc = ggml_alloc_plan_place(blocks, n, alloc->max_chunk_size, chunk_sizes, GGML_VBUFFER_MAX_CHUNKS, 0, 0, order, 1, 0);
                if (nc == 1 && chunk_sizes[0] <= alloc->live_max + alloc->live_max / 100) {
                    n_chunks  = nc;
                    reordered = true;
                }
                break;
            }
            if (!reordered) {
                order[0] = -1;
                n_chunks = ggml_alloc_plan_ex(blocks, n, alloc->max_chunk_size, chunk_sizes, GGML_VBUFFER_MAX_CHUNKS, alloc->live_max, order);
            }
            struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[galloc->plan_memo_next];
            struct ggml_alloc_plan_block * copy = (struct ggml_alloc_plan_block *) realloc(pm->blocks, n*sizeof(struct ggml_alloc_plan_block));
            if (copy && n_chunks > 0) {
                galloc->plan_memo_next = (galloc->plan_memo_next + 1) % 8;
                memcpy(copy, blocks, n*sizeof(struct ggml_alloc_plan_block));
                pm->blocks = copy;
                free(pm->order);
                pm->order = order;
                order = NULL;
                pm->alloc = alloc;
                pm->cap = alloc->max_chunk_size;
                pm->n = n;
                pm->n_chunks = n_chunks;
            } else if (copy) {
                pm->blocks = copy;
                pm->n = -1; // not a usable plan
            }
        }
        const double plan_ms = (ggml_time_us() - t_plan) / 1000.0;
        size_t plan_total = 0;
        for (int c = 0; c < n_chunks; c++) {
            plan_total += chunk_sizes[c];
        }
        const bool keep = n_chunks > 0 && plan_total < walk_total;
        if (keep) {
            // the addresses: every tensor of a block (the block's owner and the children reusing it in place)
            for (size_t h = 0; h < galloc->hash_set.size; h++) {
                if (!ggml_bitset_get(galloc->hash_set.used, h)) {
                    continue;
                }
                struct hash_node * hn = &galloc->hash_values[h];
                if (hn->block <= 0 || galloc->buf_tallocs[hn->buffer_id] != alloc) {
                    continue;
                }
                int lo = 0, hi = n - 1, b = -1;
                while (lo <= hi) {
                    const int mid = (lo + hi) / 2;
                    if (index[mid] == hn->block - 1) { b = mid; break; }
                    if (index[mid] < hn->block - 1) lo = mid + 1; else hi = mid - 1;
                }
                GGML_ASSERT(b >= 0);
                hn->addr.chunk  = blocks[b].chunk;
                hn->addr.offset = blocks[b].offset;
            }
            // the chunks, sized by the plan
            const size_t live_max = alloc->live_max;
            ggml_dyn_tallocr_reset(alloc);
            for (int c = 0; c < n_chunks; c++) {
                const int id = ggml_dyn_tallocr_new_chunk(alloc, 0);
                GGML_ASSERT(id == c);
                alloc->chunks[c]->max_size = MAX(chunk_sizes[c], alloc->alignment);
            }
            alloc->live_max = live_max;
        }
        if (log_plan) {
            GGML_LOG_INFO("alloc plan: %s %d blocks: walk %.2f MiB, plan %.2f MiB in %d chunk(s)%s, live max %.2f MiB, %.2f ms%s\n",
                    ggml_backend_buft_name(galloc->bufts[i]), n, walk_total/1048576.0, plan_total/1048576.0, n_chunks,
                    keep ? " kept" : " not kept", alloc->live_max/1048576.0, plan_ms,
                    memo_hit ? " (reused)" : reordered ? " (earlier order)" : "");
        }
        free(blocks);
        free(index);
        free(order);
    }
}

// Lamplight 0572 keep-chunks (GGML_ALLOC_KEEP_CHUNKS=1): a card whose buffers have a largest size (Vulkan: 1 GiB) holds the
// working memory in several of them. Where one ends and the next begins moves a little with every new graph, so a step that
// needs no more than there is still got all of it freed and made again, in the middle of a read. On Windows the new memory
// can then end up in shared RAM, where it stays and slows each later step. So when a graph's own layout doesn't fit the
// buffers there are, it is placed again with their sizes given; only the last one may grow. Only where tensors sit changes.
// Returns false when the graph's own layout is to be used after all.
static bool ggml_gallocr_keep_chunks(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    bool any = false;
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[i];
        struct vbuffer * buf = galloc->buffers[i];
        if (alloc->n_keep == 0) {
            alloc->own_most = MAX(alloc->own_most, ggml_dyn_tallocr_total_size(alloc));
        }
        if (buf == NULL || alloc->n_keep > 0) { // the same buffer type again
            continue;
        }
        int n = 0;
        while (n < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[n]) {
            n++;
        }
        bool fits = true;
        for (int c = 0; c < alloc->n_chunks; c++) {
            fits = fits && ggml_dyn_tallocr_max_size(alloc, c) <= ggml_vbuffer_chunk_size(buf, c);
        }
        if (fits || n == 0 || n >= GGML_VBUFFER_MAX_CHUNKS || (n == 1 && alloc->n_chunks == 1)) {
            continue;
        }
        for (int c = 0; c < n; c++) {
            alloc->keep[c] = ggml_vbuffer_chunk_size(buf, c);
        }
        alloc->n_keep = n;
        any = true;
    }
    while (any) {
        for (int i = 0; i < galloc->n_buffers; i++) {
            ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
        }
        for (int i = 0; i < galloc->n_buffers; i++) {
            ggml_dyn_tallocr_open_kept(galloc->buf_tallocs[i]);
        }
        ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

        // when more memory is needed, the kept sizes may leave holes: past 1/16 above the most any graph took by itself,
        // the graph's own layout is used, so the working memory never creeps up
        bool again = false;
        any = false;
        for (int i = 0; i < galloc->n_buffers; i++) {
            struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[i];
            if (alloc->n_keep == 0) {
                continue;
            }
            size_t have = 0;
            size_t need = 0;
            for (int c = 0; c < MAX(alloc->n_chunks, alloc->n_keep); c++) {
                const size_t k = c < alloc->n_keep ? alloc->keep[c] : 0;
                have += k;
                need += MAX(k, ggml_dyn_tallocr_max_size(alloc, c));
            }
            if (need > have && need > alloc->own_most + alloc->own_most/16) {
                alloc->n_keep = 0;
                again = true;
            } else {
                any = true;
            }
        }
        if (!again) {
            return true;
        }
        if (!any) { // none is left: the graph's own layout again
            for (int i = 0; i < galloc->n_buffers; i++) {
                ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
            }
            ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);
        }
    }
    return false;
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        galloc->buf_tallocs[i]->n_keep = 0; // Lamplight 0572
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table; Lamplight 0197 (GGML_ALLOC_PLAN=1): the walk's blocks recorded and placed again offline
    static int plan_env = -1;
    if (plan_env < 0) {
        plan_env = getenv("GGML_ALLOC_PLAN") && atoi(getenv("GGML_ALLOC_PLAN")) != 0;
        if (plan_env) {
            GGML_LOG_INFO("%s: compute buffer placement planned offline (GGML_ALLOC_PLAN=1)\n", __func__);
        }
    }
    galloc->plan_rec = plan_env != 0;
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    if (galloc->plan_rec) {
        galloc->plan_rec = false;
        ggml_gallocr_plan(galloc);
    }

    // Lamplight 0572
    static int keep_env = -1;
    if (keep_env < 0) {
        keep_env = getenv("GGML_ALLOC_KEEP_CHUNKS") && atoi(getenv("GGML_ALLOC_KEEP_CHUNKS")) != 0;
        if (keep_env) {
            GGML_LOG_INFO("%s: a new graph is placed into the working memory there is (GGML_ALLOC_KEEP_CHUNKS=1)\n", __func__);
        }
    }
    if (keep_env && !plan_env && !no_alloc && galloc->owner == NULL) {
        ggml_gallocr_keep_chunks(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    }

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

    // Lamplight 0416: the owner's buffers must hold it all, nothing is allocated here
    if (galloc->owner != NULL) {
        GGML_ASSERT(galloc->owner->n_buffers == galloc->n_buffers);
        if (no_alloc) {
            galloc->n_nodes = 0; // only measured
            galloc->n_leafs = 0;
            return true;
        }
        for (int i = 0; i < galloc->n_buffers; i++) {
            struct vbuffer * buf = galloc->owner->buffers[i];
            bool ok = buf != NULL;
            for (int c = 0; ok && c < galloc->buf_tallocs[i]->n_chunks; c++) {
                ok = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) <= ggml_vbuffer_chunk_size(buf, c);
            }
            if (ok && galloc->owner_max != NULL && galloc->owner_max[i] != SIZE_MAX) {
                ok = galloc->buf_tallocs[i]->n_chunks <= 1 && ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], 0) <= galloc->owner_max[i];
            }
            for (int c = 0; ok && c < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[c]; c++) {
                ok = buf->chunks[c]->iface.reset == NULL; // a buffer that keeps something per tensor can't be shared
            }
            if (!ok) {
                galloc->n_nodes = 0; // these allocations are never used
                galloc->n_leafs = 0;
                return false;
            }
            galloc->buffers[i] = buf;
        }
        galloc->owner_gen = galloc->owner->buffers_gen;
        return true;
    }

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        if (realloc) {
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            if (!no_alloc && galloc->buffers[i] != NULL) { // Lamplight 0572: seen in the log, it can cost speed
                char sizes[512] = "";
                size_t len = 0;
                for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && len < sizeof(sizes); c++) {
                    const size_t cur = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
                    const size_t req = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
                    if (cur > 0 || req > 0) {
                        len += snprintf(sizes + len, sizeof(sizes) - len, "%s%.2f -> %.2f", c > 0 ? ", " : "", cur/1048576.0, req/1048576.0);
                    }
                }
                GGML_LOG_INFO("%s: %s working memory made again%s: %s MiB\n", __func__, ggml_backend_buft_name(galloc->bufts[i]),
                        galloc->buf_tallocs[i]->n_keep > 0 ? " (only what is too small)" : "", sizes);
            }
            if (galloc->buf_tallocs[i]->n_keep > 0) {
                galloc->buffers_gen++;
                if (!ggml_vbuffer_grow(galloc->buffers[i], galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    ggml_vbuffer_free(galloc->buffers[i]);
                    galloc->buffers[i] = NULL;
                    return false;
                }
                continue;
            }
            const size_t freed = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
            ggml_vbuffer_free(galloc->buffers[i]);
            galloc->buffers_gen++;
            if (no_alloc) {
                galloc->buffers[i] = NULL;
            } else {
                ggml_vbuffer_rest(freed);
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
        }
    }

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->owner != NULL && galloc->owner_gen != galloc->owner->buffers_gen) {
        return true;
    }

    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1 && galloc->owner == NULL) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
        }
    }

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

// Lamplight 0416
void ggml_gallocr_set_owner(ggml_gallocr_t galloc, ggml_gallocr_t owner) {
    GGML_ASSERT(owner != NULL && owner->n_buffers == galloc->n_buffers);
    if (owner->owner != NULL) { // Lamplight 0466: an owner without memory of its own passes its owner's on
        ggml_gallocr_set_owner_limits(galloc, owner->owner_max);
        owner = owner->owner;
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        GGML_ASSERT(galloc->buffers[i] == NULL && galloc->bufts[i] == owner->bufts[i]);
    }
    galloc->owner = owner;
}

uint64_t ggml_gallocr_get_buffers_gen(ggml_gallocr_t galloc) {
    return galloc->owner != NULL ? galloc->owner->buffers_gen : galloc->buffers_gen;
}

// Lamplight 0466
void ggml_gallocr_set_owner_limits(ggml_gallocr_t galloc, const size_t * max_sizes) {
    free(galloc->owner_max);
    galloc->owner_max = NULL;
    if (max_sizes != NULL) {
        galloc->owner_max = malloc(galloc->n_buffers*sizeof(size_t));
        GGML_ASSERT(galloc->owner_max != NULL);
        memcpy(galloc->owner_max, max_sizes, galloc->n_buffers*sizeof(size_t));
    }
}

// Lamplight 0048: how many bytes of buffer buffer_id the graph planned last uses (0 if none), from offset 0 up
size_t ggml_gallocr_get_plan_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    struct ggml_dyn_tallocr * talloc = galloc->buf_tallocs[buffer_id];
    if (talloc == NULL || talloc->n_chunks == 0) {
        return 0;
    }
    // a buffer of more than one chunk has no single range from offset 0, report all of it
    size_t res = 0;
    for (int c = 0; c < talloc->n_chunks; c++) {
        res += ggml_dyn_tallocr_max_size(talloc, c);
    }
    return res;
}

// Lamplight 0511
ggml_backend_buffer_t ggml_gallocr_get_chunk(ggml_gallocr_t galloc, int buffer_id, int chunk, size_t * plan_size) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    struct ggml_dyn_tallocr * talloc = galloc->buf_tallocs[buffer_id];
    if (plan_size != NULL) {
        *plan_size = talloc != NULL ? ggml_dyn_tallocr_max_size(talloc, chunk) : 0;
    }
    if (galloc->buffers[buffer_id] == NULL || chunk < 0 || chunk >= GGML_VBUFFER_MAX_CHUNKS) {
        return NULL;
    }
    return galloc->buffers[buffer_id]->chunks[chunk];
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
