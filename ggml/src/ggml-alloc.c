#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

// V174: GGML_ALLOC_TRACE_MIB=<n> logs every graph reserve and each allocation and free of a tensor of n MiB or more,
// to see what is alive at the peak of a compute buffer (build_logs/nail-report/alloc_trace.py reads it)
static size_t ggml_alloc_trace_min(void) {
    static int    init = 0;
    static size_t min_bytes = 0;
    if (!init) {
        const char * e = getenv("GGML_ALLOC_TRACE_MIB");
        min_bytes = e != NULL && e[0] != '\0' ? (size_t) strtoull(e, NULL, 10) << 20 : 0;
        init = 1;
    }
    return min_bytes;
}

// R176: with the trace on, a reserve whose node list differs from the closest of the last few reserve graphs (by
// node count) logs the first differing nodes. A real graph that differs from its reserve graph re-plans the compute
// buffers on every ubatch as the KV grows; that made the 475K fills of R176 page out to shared memory.
#define GGML_ALLOC_TRACE_GRAPHS 8
#define GGML_ALLOC_TRACE_NAME   96

struct ggml_alloc_trace_graph {
    int    n_nodes;
    char * names; // n_nodes * GGML_ALLOC_TRACE_NAME: "op name"
};

static void ggml_alloc_trace_diff(const struct ggml_cgraph * graph) {
    static struct ggml_alloc_trace_graph seen[GGML_ALLOC_TRACE_GRAPHS];
    static int next = 0;

    const int n = graph->n_nodes;
    // zeroed: the slots are compared whole
    char * names = (char *) calloc((size_t) MAX(n, 1), GGML_ALLOC_TRACE_NAME);
    if (names == NULL) {
        return;
    }
    for (int i = 0; i < n; i++) {
        snprintf(names + (size_t) i * GGML_ALLOC_TRACE_NAME, GGML_ALLOC_TRACE_NAME, "%s %s",
                 ggml_op_desc(graph->nodes[i]), graph->nodes[i]->name);
    }

    // the closest earlier graph by node count; an identical one ends the search
    int best = -1;
    for (int k = 0; k < GGML_ALLOC_TRACE_GRAPHS; k++) {
        const struct ggml_alloc_trace_graph * g = &seen[k];
        if (g->names == NULL) {
            continue;
        }
        if (g->n_nodes == n && memcmp(g->names, names, (size_t) n * GGML_ALLOC_TRACE_NAME) == 0) {
            best = -2;
            break;
        }
        if (best < 0 || abs(g->n_nodes - n) < abs(seen[best].n_nodes - n)) {
            best = k;
        }
    }
    if (best >= 0) {
        const struct ggml_alloc_trace_graph * g = &seen[best];
        const int m = g->n_nodes < n ? g->n_nodes : n;
        int head = 0;
        while (head < m && strcmp(g->names + (size_t) head * GGML_ALLOC_TRACE_NAME,
                                  names + (size_t) head * GGML_ALLOC_TRACE_NAME) == 0) {
            head++;
        }
        int tail = 0;
        while (tail < m - head && strcmp(g->names + (size_t) (g->n_nodes - 1 - tail) * GGML_ALLOC_TRACE_NAME,
                                         names + (size_t) (n - 1 - tail) * GGML_ALLOC_TRACE_NAME) == 0) {
            tail++;
        }
        GGML_LOG_INFO("ggml_alloc_trace: graph of %d nodes differs from an earlier one of %d at node %d "
                      "(%d and %d nodes in between)\n", n, g->n_nodes, head, g->n_nodes - head - tail, n - head - tail);
        for (int i = head; i < head + 6 && i < g->n_nodes - tail; i++) {
            GGML_LOG_INFO("ggml_alloc_trace:   was %5d %s\n", i, g->names + (size_t) i * GGML_ALLOC_TRACE_NAME);
        }
        for (int i = head; i < head + 6 && i < n - tail; i++) {
            GGML_LOG_INFO("ggml_alloc_trace:   now %5d %s\n", i, names + (size_t) i * GGML_ALLOC_TRACE_NAME);
        }
    }
    if (best == -2) {
        free(names);
        return;
    }
    free(seen[next].names);
    seen[next].n_nodes = n;
    seen[next].names   = names;
    next = (next + 1) % GGML_ALLOC_TRACE_GRAPHS;
}

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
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
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_XCHG:  // only a SUM has the layout of its source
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
    for (int i = idx; i < chunk->n_free_blocks; i++) {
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
                int64_t reuse_factor = chunk->max_size - block->offset - size;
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
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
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
    if (ggml_alloc_trace_min() != 0 && size >= ggml_alloc_trace_min()) {
        GGML_LOG_INFO("ggml_alloc_trace: alloc %s op=%s ne=[%lld,%lld,%lld,%lld] %.1f MiB chunk %d off %.1f max %.1f\n", tensor->name, ggml_op_desc(tensor),
            (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3],
            size / 1048576.0, addr.chunk, addr.offset / 1048576.0, chunk->max_size / 1048576.0);
    }

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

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
        size += ggml_vbuffer_chunk_size(buf, i);
    }
    return size;
}

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const size_t * chunk_sizes, int n_chunks, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < n_chunks; n++) {
        size_t chunk_size = chunk_sizes[n];
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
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
    int block; // 1 + index of its plan_block, 0 = none
    struct buffer_address addr;
    bool allocated;
};

// R178: one allocation of the last plan and the graph nodes between which it is alive (both ends included)
struct plan_block {
    struct ggml_dyn_tallocr * alloc;
    size_t size; // aligned
    int    start;
    int    end;
    struct buffer_address addr;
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

    struct plan_block * blocks; // [n_blocks], see ggml_gallocr_plan_by_size
    int n_blocks;
    int max_blocks;
    int cur_node; // 1 + index of the node being planned, 0 = leafs and inputs
};

#define GGML_ROCM_COMPUTE_VBUFFER_MAX_CHUNK_SIZE (256ull * 1024ull * 1024ull)

static bool ggml_env_is_enabled(const char * name) {
    const char * value = getenv(name);
    return value != NULL && value[0] != '\0' && strcmp(value, "0") != 0;
}

static size_t ggml_parse_size_env(const char * name) {
    const char * value = getenv(name);
    if (value == NULL || value[0] == '\0') {
        return 0;
    }

    char * end = NULL;
    unsigned long long parsed = strtoull(value, &end, 0);
    if (end == value || parsed == 0) {
        return 0;
    }

    return (size_t) parsed;
}

// V174: a backend whose get_max_size is a batching preference for weights rather than an allocation limit can
// report the size one compute buffer may really have ("ggml_backend_buft_compute_max_chunk", 0 = no opinion).
// Vulkan batches weights into 1 GiB buffers; with that as the chunk limit, a graph of 4092 tokens that differed
// from the reserved 4096 only in its sizes was laid out over two chunks of 1010 + 1024 MiB with 509 MiB of large
// tensors alive at the peak, against 1514 MiB in one chunk (Qwen4, 98K, ub 4096).
typedef size_t (*ggml_backend_buft_compute_max_chunk_t)(ggml_backend_buffer_type_t buft);

static size_t ggml_gallocr_backend_max_chunk(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == NULL) {
        return 0;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == NULL) {
        return 0;
    }
    ggml_backend_buft_compute_max_chunk_t fn =
        (ggml_backend_buft_compute_max_chunk_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_compute_max_chunk");
    return fn != NULL ? fn(buft) : 0;
}

static size_t ggml_gallocr_max_chunk_size(ggml_backend_buffer_type_t buft, size_t max_buffer_size) {
    const size_t backend_max = ggml_gallocr_backend_max_chunk(buft);
    if (backend_max > max_buffer_size) {
        max_buffer_size = backend_max;
    }

    const size_t env_max_chunk = ggml_parse_size_env("GGML_COMPUTE_VBUFFER_MAX_CHUNK_SIZE");
    if (env_max_chunk > 0) {
        return MIN(env_max_chunk, max_buffer_size);
    }

    // (R177: a ROCm expert arena reports its own limit: its buffers are pieces of one block, chunks only fragment it)
    const char * name = ggml_backend_buft_name(buft);
    if (backend_max == 0 && name != NULL && strncmp(name, "ROCm", 4) == 0 && !ggml_env_is_enabled("GGML_ROCM_COMPUTE_VBUFFER_SINGLE_CHUNK")) {
        return MIN((size_t) GGML_ROCM_COMPUTE_VBUFFER_MAX_CHUNK_SIZE, max_buffer_size);
    }

    return max_buffer_size;
}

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
            size_t max_size = ggml_gallocr_max_chunk_size(bufts[i], ggml_backend_buft_get_max_size(bufts[i]));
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
            if (!freed) {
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
    free(galloc->blocks);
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

static int ggml_gallocr_add_block(ggml_gallocr_t galloc, struct ggml_dyn_tallocr * alloc, size_t size, struct buffer_address addr) {
    if (galloc->n_blocks == galloc->max_blocks) {
        galloc->max_blocks = MAX(1024, galloc->max_blocks * 2);
        galloc->blocks = realloc(galloc->blocks, sizeof(struct plan_block) * galloc->max_blocks);
        GGML_ASSERT(galloc->blocks != NULL);
    }
    galloc->blocks[galloc->n_blocks++] = (struct plan_block) {
        /*.alloc = */ alloc,
        /*.size  = */ aligned_offset(NULL, size, alloc->alignment),
        /*.start = */ galloc->cur_node,
        /*.end   = */ INT_MAX,
        /*.addr  = */ addr,
    };
    return galloc->n_blocks;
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
        hn->block = ggml_gallocr_add_block(galloc, alloc, size, hn->addr);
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
    if (ggml_alloc_trace_min() != 0 && size >= ggml_alloc_trace_min()) {
        GGML_LOG_INFO("ggml_alloc_trace: free %s %.1f MiB chunk %d off %.1f\n", node->name, size / 1048576.0, hn->addr.chunk, hn->addr.offset / 1048576.0);
    }

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
    if (hn->block > 0) {
        galloc->blocks[hn->block - 1].end = galloc->cur_node;
    }
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);
    galloc->n_blocks = 0;
    galloc->cur_node = 0;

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
        galloc->cur_node = i + 1;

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
}

// R178: the plan above places tensors in graph order, so its size depends on the order in which tensors of different
// sizes come and go. A graph that is smaller than the reserved one in every tensor can still need a larger buffer: a
// prompt tail of 819 tokens grew the compute buffers of a 1024-token reserve from 342 to 408 MiB (Qwen4, slices of 128),
// and on a full card under WDDM such a new buffer lands in shared memory. All lifetimes are known once the graph is
// planned, so the same tensors can be placed again, the largest first, into the chunks that already exist.
struct plan_order {
    double key;
    int    start;
    int    block;
};

static int ggml_plan_order_cmp(const void * pa, const void * pb) {
    const struct plan_order * a = (const struct plan_order *) pa;
    const struct plan_order * b = (const struct plan_order *) pb;
    if (a->key != b->key) {
        return a->key > b->key ? -1 : 1;
    }
    if (a->start != b->start) {
        return a->start < b->start ? -1 : 1;
    }
    return a->block < b->block ? -1 : a->block > b->block;
}

// place the blocks in the given order, each into the smallest hole that is free during its whole life
// used[c]: the size of chunk c that the plan needs
// returns the position in the order of the first block that does not fit, -1 when all of them do
static int ggml_plan_place_once(struct plan_block * blocks, const struct plan_order * order, int n,
        const size_t * caps, int n_chunks, int * placed /* [n_chunks*n] */, size_t * used, int64_t * budget) {
    int n_placed[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
    for (int c = 0; c < n_chunks; c++) {
        used[c] = 0;
    }

    for (int k = 0; k < n; k++) {
        struct plan_block * b = &blocks[order[k].block];
        if (b->size == 0) {
            b->addr = (struct buffer_address) { 0, 0 };
            continue;
        }

        int    best_chunk = -1;
        size_t best_off   = 0;
        size_t best_hole  = SIZE_MAX;
        bool   best_inner = false; // a hole between two blocks is better than the free end of a chunk

        for (int c = 0; c < n_chunks; c++) {
            const int * list = placed + (size_t) c*n;
            size_t off = 0;
            *budget -= n_placed[c];
            for (int i = 0; i < n_placed[c]; i++) {
                const struct plan_block * o = &blocks[list[i]];
                if (o->end < b->start || o->start > b->end) {
                    continue;
                }
                if (o->addr.offset > off) {
                    const size_t hole = o->addr.offset - off;
                    if (hole >= b->size && (!best_inner || hole < best_hole)) {
                        best_chunk = c;
                        best_off   = off;
                        best_hole  = hole;
                        best_inner = true;
                    }
                }
                off = MAX(off, o->addr.offset + o->size);
            }
            if (!best_inner && caps[c] >= off && caps[c] - off >= b->size && caps[c] - off < best_hole) {
                best_chunk = c;
                best_off   = off;
                best_hole  = caps[c] - off;
            }
        }
        if (best_chunk < 0) {
            return k;
        }

        b->addr = (struct buffer_address) { best_chunk, best_off };
        used[best_chunk] = MAX(used[best_chunk], best_off + b->size);

        // keep the list of the chunk sorted by offset
        int * list = placed + (size_t) best_chunk*n;
        int lo = 0;
        int hi = n_placed[best_chunk];
        while (lo < hi) {
            const int mid = (lo + hi)/2;
            if (blocks[list[mid]].addr.offset < best_off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        memmove(list + lo + 1, list + lo, sizeof(int)*(n_placed[best_chunk] - lo));
        list[lo] = order[k].block;
        n_placed[best_chunk]++;
    }

    return -1;
}

// the order is by size; if that finds no plan, by size times life, then by life. A block that does not fit goes to the
// front of the order and the plan starts again: the few blocks that are hard to place get their holes first
// budget: the steps that may still be spent on this graph
static bool ggml_plan_place(struct plan_block * blocks, struct plan_order * order, int n, int n_nodes,
        const size_t * caps, int n_chunks, int * placed, size_t * used, int64_t * budget) {
    for (int kind = 0; kind < 3; kind++) {
        for (int k = 0; k < n; k++) {
            const struct plan_block * b = &blocks[order[k].block];
            const double size = (double) b->size;
            const double life = (double) (MIN(b->end, n_nodes) - b->start + 1);
            order[k].key   = kind == 0 ? size : kind == 1 ? size*life : life;
            order[k].start = b->start;
        }
        qsort(order, n, sizeof(struct plan_order), ggml_plan_order_cmp);

        for (int attempt = 0; attempt < 32 && *budget > 0; attempt++) {
            const int k = ggml_plan_place_once(blocks, order, n, caps, n_chunks, placed, used, budget);
            if (k < 0) {
                return true;
            }
            if (k == 0) {
                return false;
            }
            const struct plan_order failed = order[k];
            memmove(order + 1, order, sizeof(struct plan_order)*k);
            order[0] = failed;
        }
    }
    return false;
}

// the largest number of bytes that are alive at the same time: no plan can be smaller
static size_t ggml_plan_peak(const struct plan_block * blocks, int n_blocks, const struct ggml_dyn_tallocr * alloc, int n_nodes) {
    int64_t * delta = (int64_t *) calloc((size_t) n_nodes + 2, sizeof(int64_t));
    GGML_ASSERT(delta != NULL);
    for (int i = 0; i < n_blocks; i++) {
        if (blocks[i].alloc == alloc) {
            delta[blocks[i].start] += (int64_t) blocks[i].size;
            if (blocks[i].end != INT_MAX) {
                delta[blocks[i].end + 1] -= (int64_t) blocks[i].size;
            }
        }
    }
    int64_t cur  = 0;
    int64_t peak = 0;
    for (int i = 0; i <= n_nodes; i++) {
        cur += delta[i];
        peak = MAX(peak, cur);
    }
    free(delta);
    return (size_t) peak;
}

// GGML_ALLOC_BY_SIZE: 0 = off, 1 = when the plan does not fit the existing chunks (default), 2 = always (for tests)
static int ggml_alloc_by_size(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("GGML_ALLOC_BY_SIZE");
        mode = e != NULL && e[0] != '\0' ? atoi(e) : 1;
    }
    return mode;
}

#define GGML_PLAN_BUDGET_FIT  (32ll*1000*1000)  // steps to fit a graph into the existing chunks (about 0.1 s)
#define GGML_PLAN_BUDGET_SIZE (256ll*1000*1000) // steps to size a new buffer
#define GGML_PLAN_MIN_GAIN    (8ull*1024*1024)  // a new buffer keeps the first plan (tensors close together) for less

// plan buffer i again if the plan of ggml_gallocr_alloc_graph_impl needs larger chunks than the buffer has. A buffer
// that has to be allocated (the first reserve, or a graph that is really larger) gets the smallest of a few sizes from
// 1/16 above the peak that holds the graph, if that saves GGML_PLAN_MIN_GAIN: at 475K context 368 instead of 416 MiB
static void ggml_gallocr_plan_by_size(ggml_gallocr_t galloc, int i, int n_nodes) {
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[i];
    if (ggml_alloc_by_size() == 0 || alloc->n_chunks == 0) {
        return;
    }

    size_t caps[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
    size_t used[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
    size_t cap_size = 0;
    int    n_caps   = 0;
    if (galloc->buffers[i] != NULL) {
        while (n_caps < GGML_VBUFFER_MAX_CHUNKS && galloc->buffers[i]->chunks[n_caps] != NULL) {
            caps[n_caps] = ggml_vbuffer_chunk_size(galloc->buffers[i], n_caps);
            cap_size += caps[n_caps++];
        }
    }

    // grow_size: the size of the buffer with the first plan
    bool   fits      = true;
    size_t grow_size = 0;
    for (int c = 0; c < MAX(n_caps, alloc->n_chunks); c++) {
        const size_t need = ggml_dyn_tallocr_max_size(alloc, c);
        fits = fits && c < n_caps && need <= caps[c];
        grow_size += MAX(caps[c], need);
    }
    if (fits && ggml_alloc_by_size() < 2) {
        return;
    }

    int    n         = 0;
    size_t max_block = 0;
    struct plan_order     * order  = (struct plan_order *)     malloc(sizeof(struct plan_order)     * MAX(galloc->n_blocks, 1));
    struct buffer_address * old    = (struct buffer_address *) malloc(sizeof(struct buffer_address) * MAX(galloc->n_blocks, 1));
    int                   * placed = NULL;
    GGML_ASSERT(order != NULL && old != NULL);
    for (int b = 0; b < galloc->n_blocks; b++) {
        old[b] = galloc->blocks[b].addr;
        if (galloc->blocks[b].alloc == alloc) {
            order[n++] = (struct plan_order) { 0.0, 0, b };
            max_block  = MAX(max_block, galloc->blocks[b].size);
        }
    }
    placed = (int *) malloc(sizeof(int) * (size_t) MAX(n, 1) * GGML_VBUFFER_MAX_CHUNKS);
    GGML_ASSERT(placed != NULL);

    const size_t peak     = ggml_plan_peak(galloc->blocks, galloc->n_blocks, alloc, n_nodes);
    int          n_chunks = n_caps;
    int64_t      budget   = GGML_PLAN_BUDGET_FIT;
    bool         grown    = false;

    bool ok = n_caps > 0 && peak <= cap_size &&
        ggml_plan_place(galloc->blocks, order, n, n_nodes, caps, n_chunks, placed, used, &budget);

    if (!ok && !fits) {
        budget = GGML_PLAN_BUDGET_SIZE;
        for (int k = 1; k <= 8 && !ok && budget > 0; k++) {
            const size_t target = aligned_offset(NULL, MAX(peak + peak/16*k, max_block), alloc->alignment);
            if (target + (ggml_alloc_by_size() == 2 ? 0 : GGML_PLAN_MIN_GAIN) >= grow_size) {
                break;
            }
            if (target <= cap_size) {
                continue;
            }
            // extend the last chunk to the limit of a chunk, then add chunks
            size_t new_caps[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
            size_t left = target - cap_size;
            n_chunks = n_caps;
            memcpy(new_caps, caps, sizeof(caps));
            for (int c = MAX(n_caps - 1, 0); c < GGML_VBUFFER_MAX_CHUNKS && left > 0; c++) {
                const size_t limit = MAX(alloc->max_chunk_size, max_block);
                const size_t add   = new_caps[c] >= limit ? 0 : MIN(left, limit - new_caps[c]);
                new_caps[c] += add;
                left        -= add;
                n_chunks     = MAX(n_chunks, c + 1);
            }
            ok = left == 0 && ggml_plan_place(galloc->blocks, order, n, n_nodes, new_caps, n_chunks, placed, used, &budget);
            if (ok) {
                grown = true;
                // the whole target is allocated: smaller graphs get the same room above their peak
                memcpy(used, new_caps, sizeof(used));
            }
        }
    }

    if (ggml_alloc_trace_min() != 0) {
        size_t new_size = 0;
        for (int c = 0; ok && c < n_chunks; c++) {
            new_size += used[c];
        }
        GGML_LOG_INFO("ggml_alloc_trace: plan %s: %.1f MiB (%s), by size %.1f MiB (%s), peak %.1f MiB, buffer %.1f MiB, %d blocks, %lld steps\n",
            ggml_backend_buft_name(galloc->bufts[i]), grow_size / 1048576.0, fits ? "fits" : "does not fit",
            new_size / 1048576.0, !ok ? "no plan" : grown ? "new" : "fits", peak / 1048576.0, cap_size / 1048576.0, n,
            (long long) ((grown || (!ok && !fits) ? GGML_PLAN_BUDGET_SIZE : GGML_PLAN_BUDGET_FIT) - budget));
    }

    if (ok) {
        for (size_t h = 0; h < galloc->hash_set.size; h++) {
            struct hash_node * hn = &galloc->hash_values[h];
            if (hn->block > 0 && galloc->blocks[hn->block - 1].alloc == alloc) {
                hn->addr = galloc->blocks[hn->block - 1].addr;
            }
        }
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            if (c < n_chunks) {
                if (alloc->chunks[c] == NULL) {
                    alloc->chunks[c] = calloc(1, sizeof(struct tallocr_chunk));
                    GGML_ASSERT(alloc->chunks[c] != NULL);
                }
                alloc->chunks[c]->max_size = used[c];
            } else {
                free(alloc->chunks[c]);
                alloc->chunks[c] = NULL;
            }
        }
        alloc->n_chunks = n_chunks;
    } else {
        for (int b = 0; b < galloc->n_blocks; b++) {
            galloc->blocks[b].addr = old[b];
        }
    }

    free(placed);
    free(old);
    free(order);
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        bool no_alloc, bool in_place) {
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
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    if (ggml_alloc_trace_min() != 0) {
        GGML_LOG_INFO("ggml_alloc_trace: reserve nodes=%d leafs=%d buffers=%d\n", graph->n_nodes, graph->n_leafs, galloc->n_buffers);
        ggml_alloc_trace_diff(graph);
    }
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // a buffer type that is used several times has one allocator and one buffer
    for (int i = 0; i < galloc->n_buffers; i++) {
        bool seen = false;
        for (int j = 0; j < i; j++) {
            seen = seen || galloc->buf_tallocs[j] == galloc->buf_tallocs[i];
        }
        if (!seen) {
            ggml_gallocr_plan_by_size(galloc, i, graph->n_nodes);
        }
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
        if (realloc && in_place) {
            return false;
        }
        if (realloc) {
            // R176: a buffer that has to grow keeps every chunk at least at its current size, and the chunks the
            // new plan does not use: graphs that alternate between plans (a partial ubatch, a verify of another
            // width) then settle on the largest of them instead of freeing and allocating the buffer each time,
            // which on a nearly full card under WDDM moved compute buffers to shared memory (475K agent turns)
            size_t chunk_sizes[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
            int    n_chunks   = galloc->buf_tallocs[i]->n_chunks;
            size_t alloc_size = 0;
            // a chunk that grows again gets 1/16 headroom: a graph sized by the first real ubatch (a TG graph slot)
            // grows with the KV by a few MiB per agent turn, and each step was a new allocation of the whole buffer
            for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                const size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
                const size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
                chunk_sizes[c] = cur_chunk_size > 0 && new_chunk_size > cur_chunk_size ?
                    new_chunk_size + new_chunk_size / 16 : MAX(cur_chunk_size, new_chunk_size);
                if (cur_chunk_size > 0) {
                    n_chunks = MAX(n_chunks, c + 1);
                }
                alloc_size += chunk_sizes[c];
            }
            if (ggml_alloc_trace_min() != 0) {
                const size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                GGML_LOG_INFO("ggml_alloc_trace: buffer %d %s %.1f -> %.1f MiB (plan %.1f MiB in %d chunks, graph of %d nodes)\n",
                    i, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1048576.0, alloc_size / 1048576.0,
                    new_size / 1048576.0, galloc->buf_tallocs[i]->n_chunks, graph->n_nodes);
            }
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            ggml_vbuffer_free(galloc->buffers[i]);
            if (no_alloc) {
                galloc->buffers[i] = NULL;
            } else {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], chunk_sizes, n_chunks, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL && alloc_size > new_size) {
                    // the kept sizes do not fit any more: the plan's own sizes
                    for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                        chunk_sizes[c] = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
                    }
                    alloc_size = new_size;
                    galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], chunk_sizes, galloc->buf_tallocs[i]->n_chunks,
                        GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                }
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), alloc_size);
                    return false;
                }
            }
        }
    }

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true, /*in_place =*/ false));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false, /*in_place =*/ false);
}

bool ggml_gallocr_reserve_n_in_place(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false, /*in_place =*/ true);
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

    // D165 M6 step 2: a leaf that no node reads (an input kept allocated for set_input) is not
    // covered by the src checks below, so a grown one would be placed past its slot
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        if (!ggml_gallocr_node_needs_realloc(galloc, leaf, &galloc->leaf_allocs[i].leaf)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: leaf %s is not valid\n", __func__, leaf->name);
#endif
            return true;
        }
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
        if (galloc->n_buffers == 1) {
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

ggml_backend_buffer_t ggml_gallocr_get_buffer(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    const struct vbuffer * buf = galloc->buffers[buffer_id];
    ggml_backend_buffer_t  res = NULL;
    for (int i = 0; buf != NULL && i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i] != NULL; ++i) {
        if (res == NULL || ggml_backend_buffer_get_size(buf->chunks[i]) > ggml_backend_buffer_get_size(res)) {
            res = buf->chunks[i];
        }
    }
    return res;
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

static void free_buffers(ggml_backend_buffer_t ** buffers, const size_t * n_buffers) {
    for (size_t i = 0; i < *n_buffers; i++) {
        ggml_backend_buffer_free((*buffers)[i]);
    }
    free(*buffers);
}

static bool alloc_tensor_range(struct ggml_context * ctx,
        struct ggml_tensor * first, struct ggml_tensor * last,
        ggml_backend_buffer_type_t buft, size_t size,
        ggml_backend_buffer_t ** buffers, size_t * n_buffers) {

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), size);
        free_buffers(buffers, n_buffers);
        return false;
    }

    *buffers = realloc(*buffers, sizeof(ggml_backend_buffer_t) * (*n_buffers + 1));
    (*buffers)[(*n_buffers)++] = buffer;

    struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

    for (struct ggml_tensor * t = first; t != last; t = ggml_get_next_tensor(ctx, t)) {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        if (t->data == NULL) {
            if (t->view_src == NULL) {
                status = ggml_tallocr_alloc(&tallocr, t);
            } else if (t->buffer == NULL) {
                status = ggml_backend_view_init(t);
            }
        } else {
            if (t->view_src != NULL && t->buffer == NULL) {
                // view of a pre-allocated tensor
                status = ggml_backend_view_init(t);
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
            free_buffers(buffers, n_buffers);
            return false;
        }
    }

    return true;
}

static ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft_impl(
        struct ggml_context * ctx, ggml_backend_buffer_type_t buft, size_t * nbytes_total, bool no_alloc) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t max_size = ggml_backend_buft_get_max_size(buft);

    ggml_backend_buffer_t * buffers = NULL;
    size_t n_buffers = 0;
    *nbytes_total = 0;

    size_t cur_buf_size = 0;
    struct ggml_tensor * first = ggml_get_first_tensor(ctx);
    for (struct ggml_tensor * t = first; t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        size_t this_size = 0;
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            // allocate tensors in the current buffer
            if (!no_alloc && !alloc_tensor_range(ctx, first, t, buft, cur_buf_size, &buffers, &n_buffers)) {
                return NULL;
            }
            first = t;
            *nbytes_total += cur_buf_size;
            cur_buf_size = this_size;
        } else {
            cur_buf_size += this_size;
        }
    }

    // allocate remaining tensors
    if (cur_buf_size > 0) {
        *nbytes_total += cur_buf_size;
        if (!no_alloc && !alloc_tensor_range(ctx, first, NULL, buft, cur_buf_size, &buffers, &n_buffers)) {
            return NULL;
        }
    }

    if (no_alloc) {
        return NULL;
    }

    if (n_buffers == 0) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: all tensors in the context are already allocated\n", __func__);
#endif
        GGML_ASSERT(!buffers);
        return NULL;
    }

    ggml_backend_buffer_t buffer;
    if (n_buffers == 1) {
        buffer = buffers[0];
    } else {
        buffer = ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);
    }
    if (buffers) {
        free(buffers); // can be NULL if context is empty or no_alloc
    }
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc=*/ true);
    GGML_ASSERT(!buf);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    if (ggml_backend_buft_is_meta(buft)) {
        return ggml_backend_meta_alloc_ctx_tensors_from_buft(ctx, buft);
    }
    return ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc =*/ false);
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
