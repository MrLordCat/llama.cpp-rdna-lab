#include "xchg.cuh"

#include "ggml-impl.h"
#include "q8-reuse.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

bool ggml_cuda_xchg_is_apart(const ggml_tensor * t) {
    if (t->op != GGML_OP_XCHG) {
        return false;
    }
    const int32_t mode = ggml_get_op_params_i32(t, 0);
    return mode == GGML_XCHG_BEGIN || mode == GGML_XCHG_END;
}

#if defined(GGML_USE_HIP)


#define XCHG_BLOCK_SIZE 64

// SUMs up to this size take one float4 per thread and block, larger ones XCHG_LARGE_STEPS
static constexpr size_t XCHG_SMALL_BYTES = 256*1024;
static constexpr int    XCHG_LARGE_STEPS = 4;
static constexpr int    XCHG_FLAG_STRIDE = 16;  // uint32_t, a cache line per flag

// The blocks of both sides are cut alike and dispatched in order, so the lowest waiting block always finds its
// counterpart running or done, however many blocks there are.
//
// Why two slots are enough for a chain of SUMs: exchange k + 2 writes the slot of k again after exchange k + 1 has seen
// every flag of the other side, which that side sets only after its kernel k has ended, and so has read slot k.
template <int mode>
static __global__ void xchg_kernel(
        const float4 * a, float4 * dst, const int n, const int steps, const int row,
        float4 * __restrict__ out, uint32_t * __restrict__ out_flag, const float4 * in, const uint32_t * in_flag,
        uint32_t * __restrict__ seqs, uint32_t * __restrict__ lost, uint32_t * __restrict__ err, const uint64_t timeout_ticks) {
    const int block = blockIdx.x;
    const int begin = block*XCHG_BLOCK_SIZE*steps + threadIdx.x;
    const int end   = min(n, (block + 1)*XCHG_BLOCK_SIZE*steps);

    if (mode != GGML_XCHG_JOIN) {
        for (int i = begin; i < end; i += XCHG_BLOCK_SIZE) {
            out[i] = a[i];
        }
        __threadfence_system();
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint32_t seq = seqs[block] + 1;
        seqs[block] = seq;
        if (mode != GGML_XCHG_JOIN) {
            __hip_atomic_store(out_flag + block*XCHG_FLAG_STRIDE, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (mode != GGML_XCHG_SEND && *lost == 0) {
            const uint64_t t0 = wall_clock64();
            while ((int32_t) (__hip_atomic_load(in_flag + block*XCHG_FLAG_STRIDE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
                if (wall_clock64() - t0 > timeout_ticks) {
                    *lost = 1;  // the rest of the graph does not wait, the host stops at the next one
                    __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
            }
        }
    }

    if (mode == GGML_XCHG_SEND) {
        return;
    }
    __syncthreads();

    for (int i = begin; i < end; i += XCHG_BLOCK_SIZE) {
        const float4 x = a[i];
        const float4 y = in[i];
        if (mode == GGML_XCHG_SUM) {
            dst[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        } else {
            const int r = i / row;
            const int c = i - r*row;
            dst[2*r*row + c]       = y;
            dst[2*r*row + row + c] = x;
        }
    }
}

// up to XCHG_NORM_ROWS rows of up to XCHG_NORM_MAX floats, a block per row
static constexpr int XCHG_NORM_ROWS  = 8;
static constexpr int XCHG_NORM_BLOCK = 1024;
static constexpr int XCHG_NORM_STEPS = 7;
static constexpr int XCHG_NORM_MAX   = XCHG_NORM_BLOCK*XCHG_NORM_STEPS;

// How a row travels: 7 values of 16 bits with a common exponent, and in each half 4 bits of the sequence number, so that a
// packet shows itself that it has arrived. A separate flag costs two more ways over PCIe, one for the acknowledgement of
// the data before the flag is set and one for the data after it is seen. The error is 256 times smaller than that of the
// 8-bit activations (q8_1) the matrix kernels make of the sum
typedef uint64_t xchg_packet __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ xchg_packet xchg_packet_make(const float * v, const uint32_t seq) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        m = fmaxf(m, fabsf(v[k]));
    }
    const int e = min(max(__builtin_amdgcn_frexp_expf(m), -120), 127);
    uint64_t q[XCHG_NORM_STEPS];
#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        q[k] = (uint64_t) ((uint32_t) min(max((int) rintf(__builtin_amdgcn_ldexpf(v[k], 15 - e)), -32767), 32767) & 0xffffu);
    }
    xchg_packet p;
    p.x = (seq & 15u) | (uint64_t) (e + 128) << 4 | q[0] << 12 | q[1] << 28 | q[2] << 44 | q[3] << 60;
    p.y = (seq & 15u) | (q[3] & 0xfff0u) | q[4] << 16 | q[5] << 32 | q[6] << 48;
    return p;
}

static __device__ __forceinline__ void xchg_packet_add(float * v, const xchg_packet p) {
    const int e = (int) ((p.x >> 4) & 0xffu) - 128 - 15;
    const uint16_t q[XCHG_NORM_STEPS] = {
        (uint16_t) (p.x >> 12), (uint16_t) (p.x >> 28), (uint16_t) (p.x >> 44), (uint16_t) ((p.x >> 60) | (p.y & 0xfff0u)),
        (uint16_t) (p.y >> 16), (uint16_t) (p.y >> 32), (uint16_t) (p.y >> 48),
    };
#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        v[k] += __builtin_amdgcn_ldexpf((float) (int16_t) q[k], e);
    }
}

static __device__ __forceinline__ bool xchg_packet_is(const xchg_packet p, const uint32_t seq) {
    return ((uint32_t) p.x & 15u) == (seq & 15u) && ((uint32_t) p.y & 15u) == (seq & 15u);
}

// x = a + (a of the other side), y = norm(x)*w1 + res, z = norm(y)*w2, with the reductions of rms_norm_f32. Without
// do_norm1 y = x + res. Every row is read before it is written, so an output may be one of the inputs
template <bool do_norm1, bool do_q8>
static __global__ void xchg_norm_kernel(
        const float * a, const float * res, const float * w1, const float * w2, float * y, float * z,
        const int n, const float eps1, const float eps2,
        volatile xchg_packet * out, const volatile xchg_packet * in,
        uint32_t * last_seq, uint32_t * __restrict__ lost, uint32_t * __restrict__ err, const uint64_t timeout_ticks,
        block_q8_1 * q8y, const int q8_row) {
    const int row = blockIdx.x;
    a        += row*n;
    res      += row*n;
    y        += row*n;
    z        += row*n;
    out      += row*XCHG_NORM_BLOCK;
    in       += row*XCHG_NORM_BLOCK;
    last_seq += row;
    q8y      += row*q8_row;

    const int      tid = threadIdx.x;
    const uint32_t seq = *last_seq + 1;

    float x[XCHG_NORM_STEPS];
    float r[XCHG_NORM_STEPS];
    float m[XCHG_NORM_STEPS];
    float w[XCHG_NORM_STEPS];

#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        const int col = tid + k*XCHG_NORM_BLOCK;
        x[k] = col < n ? a[col] : 0.0f;
    }

    const xchg_packet own = xchg_packet_make(x, seq);
    out[tid] = own;

    // on the way of the other part
#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        const int col = tid + k*XCHG_NORM_BLOCK;
        r[k] = col < n ? res[col] : 0.0f;
        m[k] = do_norm1 && col < n ? w1[col] : 0.0f;
        w[k] = col < n ? w2[col]  : 0.0f;
        x[k] = 0.0f;
    }

    xchg_packet theirs = own;
    if (*lost == 0) {
        const uint64_t t0 = wall_clock64();
        // one packet of a warp, then all of them
        bool late = false;
        if (tid % WARP_SIZE == 0) {
            while (!xchg_packet_is(in[tid], seq) && !(late = wall_clock64() - t0 > timeout_ticks)) {
            }
        }
        while (!xchg_packet_is(theirs = in[tid], seq) && !(late = wall_clock64() - t0 > timeout_ticks)) {
        }
        if (late) {
            *(volatile uint32_t *) lost = 1;  // the rest of the graph does not wait, the host stops at the next one
            __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // both sides add the same rounded values
    xchg_packet_add(x, own);
    xchg_packet_add(x, theirs);

    extern __shared__ float s_sum[];
    float sum = 0.0f;
    if constexpr (do_norm1) {
#pragma unroll
        for (int k = 0; k < XCHG_NORM_STEPS; k++) {
            const int col = tid + k*XCHG_NORM_BLOCK;
            if (col < n) {
                sum += x[k]*x[k];
            }
        }
        sum = block_reduce<block_reduce_method::SUM, XCHG_NORM_BLOCK>(sum, s_sum);

        const float scale1 = rsqrtf(sum/n + eps1);
#pragma unroll
        for (int k = 0; k < XCHG_NORM_STEPS; k++) {
            x[k] *= scale1*m[k];
        }
        sum = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        if (tid + k*XCHG_NORM_BLOCK < n) {
            x[k] += r[k];
            sum  += x[k]*x[k];
        }
    }
    __syncthreads();
    sum = block_reduce<block_reduce_method::SUM, XCHG_NORM_BLOCK>(sum, s_sum);

    const float scale2 = rsqrtf(sum/n + eps2);

    if (tid == 0) {
        *last_seq = seq;
    }

#pragma unroll
    for (int k = 0; k < XCHG_NORM_STEPS; k++) {
        const int col = tid + k*XCHG_NORM_BLOCK;
        if (col < n) {
            const float v = scale2*x[k]*w[k];
            y[col] = x[k];
            z[col] = v;
            if constexpr (do_q8) {
                ggml_cuda_q8_1_store_warp(v, q8y + col/QK8_1, col % QK8_1);
            }
        }
    }
}

// the inputs of xchg_norm_kernel, when a row of an output lies on another row of an input
static __global__ void xchg_norm_copy_kernel(const float * a, const float * res, float * out, const int n) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        out[i]     = a[i];
        out[n + i] = res[i];
    }
}

// BEGIN and END. One kernel carries all sums of a graph, or XCHG_APART_BATCH of them, in two large blocks: one writes the
// own part, one reads the other one and adds, chunk by chunk, with a flag that counts the chunks. Every block takes a place
// that the matrix kernels of the main stream want: with 16 + 16 blocks of 64 threads they took a third longer.
static constexpr int XCHG_APART_BLOCKS = 1;
static constexpr int XCHG_APART_SIZE   = 512; // threads
static constexpr int XCHG_APART_SLOTS  = 2;
static constexpr int XCHG_APART_STEPS  = 24;  // about, units per thread and chunk
static constexpr int XCHG_APART_UNIT   = 3;   // float4 that travel together
static constexpr int XCHG_APART_BATCH  = 64;
static constexpr int XCHG_APART_OPEN   = 16;  // BEGINs without their END at a time

// in device memory, uint32_t
enum { XCHG_APART_READY = 0, XCHG_APART_DONE = 64, XCHG_APART_COUNT = 128, XCHG_APART_LOST = 192, XCHG_APART_WORDS = 256 };

struct xchg_apart_sum {
    const float4 * a;
    float4 *       dst;
    int            n;      // float4
    int            steps;  // units per thread and chunk
};

struct xchg_apart_batch {
    int            count;
    uint32_t       seq;    // of the first one
    xchg_apart_sum sums[XCHG_APART_BATCH];
};

// what a wait is for, reported after a timeout together with the sequence number
enum xchg_wait_kind { XCHG_WAIT_READY = 1, XCHG_WAIT_DONE, XCHG_WAIT_ACK, XCHG_WAIT_DATA };

template <xchg_wait_kind kind>
static __device__ __forceinline__ void xchg_wait(const uint32_t * flag, const uint32_t seq, uint32_t * lost, uint32_t * err,
        const uint64_t timeout_ticks) {
    constexpr bool host = kind == XCHG_WAIT_ACK || kind == XCHG_WAIT_DATA;
    if (*(volatile uint32_t *) lost != 0) {
        return;
    }
    const uint64_t t0 = wall_clock64();
    while (true) {
        const uint32_t cur = host ? __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) :
                                    __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if ((int32_t) (cur - seq) >= 0) {
            return;
        }
        if (wall_clock64() - t0 > timeout_ticks) {
            *(volatile uint32_t *) lost = 1;
            err[1] = kind;
            err[2] = seq;
            err[3] = cur;
            __hip_atomic_store(err, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
        __builtin_amdgcn_s_sleep(8);
    }
}

// main stream: a is complete
static __global__ void xchg_ready_kernel(uint32_t * marks, const uint32_t seq) {
    __hip_atomic_store(marks + XCHG_APART_READY, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// main stream: goes on when the sum is complete and a may be overwritten
static __global__ void xchg_done_kernel(uint32_t * marks, const uint32_t seq, uint32_t * err, const uint64_t timeout_ticks) {
    xchg_wait<XCHG_WAIT_DONE>(marks + XCHG_APART_DONE, seq, marks + XCHG_APART_LOST, err, timeout_ticks);
}

// How large sums travel: 12 values of 10 bits with a common exponent, 128 bits, two thirds of f16. The error is about 0.15%
// of the values, a quarter of what the matrix kernels allow themselves with their 8-bit activations (q8_1), and no value is
// too large or too small for it. Bits 30 and 31 of the words hold the exponent
struct alignas(16) xchg_unit {
    uint32_t w[4];
};

struct alignas(16) xchg_unit_f32 {
    float4 v[XCHG_APART_UNIT];
};

static __device__ __forceinline__ void xchg_pack(xchg_unit & y, const float4 * a, const int n) {
    float v[4*XCHG_APART_UNIT];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < XCHG_APART_UNIT; i++) {
        const float4 x = i < n ? a[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v[4*i + 0] = x.x;
        v[4*i + 1] = x.y;
        v[4*i + 2] = x.z;
        v[4*i + 3] = x.w;
        m = fmaxf(m, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    }
    // m in [2^(e - 1), 2^e): the values in units of 2^(e - 9)
    const int e = min(max(__builtin_amdgcn_frexp_expf(m), -120), 127);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t w = (uint32_t) ((e + 128) >> (2*i)) << 30;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int q = min(max((int) rintf(__builtin_amdgcn_ldexpf(v[3*i + k], 9 - e)), -511), 511);
            w |= ((uint32_t) q & 1023u) << (10*k);
        }
        y.w[i] = w;
    }
}

static __device__ __forceinline__ void xchg_unpack(float * v, const xchg_unit & y) {
    const int e = (int) ((y.w[0] >> 30) | (y.w[1] >> 30) << 2 | (y.w[2] >> 30) << 4 | (y.w[3] >> 30) << 6) - 128;
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int k = 0; k < 3; k++) {
            v[3*i + k] = __builtin_amdgcn_ldexpf((float) ((int32_t) (y.w[i] << (22 - 10*k)) >> 22), e - 9);
        }
    }
}

static __device__ __forceinline__ void xchg_pack(xchg_unit_f32 & y, const float4 * a, const int n) {
#pragma unroll
    for (int i = 0; i < XCHG_APART_UNIT; i++) {
        y.v[i] = i < n ? a[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

static __device__ __forceinline__ void xchg_unpack(float * v, const xchg_unit_f32 & y) {
#pragma unroll
    for (int i = 0; i < XCHG_APART_UNIT; i++) {
        v[4*i + 0] = y.v[i].x;
        v[4*i + 1] = y.v[i].y;
        v[4*i + 2] = y.v[i].z;
        v[4*i + 3] = y.v[i].w;
    }
}

// T: how a unit travels
template <typename T>
static __global__ void xchg_apart_kernel(
        const xchg_apart_batch batch, const size_t slot_size,  // T
        T * __restrict__ out, uint32_t * __restrict__ out_flag, uint32_t * __restrict__ out_ack,
        const T * in, const uint32_t * in_flag, const uint32_t * in_ack,
        uint32_t * marks, uint32_t * err, const uint64_t timeout_ticks) {
    const bool get   = blockIdx.x & 1;
    const int  block = blockIdx.x >> 1;

    uint32_t * lost = marks + XCHG_APART_LOST;

    for (int k = 0; k < batch.count; k++) {
        const uint32_t seq   = batch.seq + k;
        const size_t   slot  = (seq % XCHG_APART_SLOTS)*slot_size;
        const float4 * a     = batch.sums[k].a;
        float4 *       dst   = batch.sums[k].dst;
        const int      n4    = batch.sums[k].n;
        const int      n     = (n4 + XCHG_APART_UNIT - 1)/XCHG_APART_UNIT;
        const int      chunk = XCHG_APART_SIZE*batch.sums[k].steps;

        if (threadIdx.x == 0) {
            xchg_wait<XCHG_WAIT_READY>(marks + XCHG_APART_READY, seq, lost, err, timeout_ticks);
            if (!get) {
                // the other side has read what this slot held before
                xchg_wait<XCHG_WAIT_ACK>(in_ack + block*XCHG_FLAG_STRIDE, seq - XCHG_APART_SLOTS, lost, err, timeout_ticks);
            }
        }
        __syncthreads();
        __threadfence();

        uint32_t tag = seq << 12;
        for (int begin = block*chunk; begin < n; begin += XCHG_APART_BLOCKS*chunk) {
            const int end = min(n, begin + chunk);
            tag++;
            if (!get) {
                for (int i = begin + threadIdx.x; i < end; i += XCHG_APART_SIZE) {
                    T own;
                    xchg_pack(own, a + i*XCHG_APART_UNIT, n4 - i*XCHG_APART_UNIT);
                    out[slot + i] = own;
                }
                __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0) {
                    __hip_atomic_store(out_flag + block*XCHG_FLAG_STRIDE, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            } else {
                if (threadIdx.x == 0) {
                    xchg_wait<XCHG_WAIT_DATA>(in_flag + block*XCHG_FLAG_STRIDE, tag, lost, err, timeout_ticks);
                }
                __syncthreads();
                for (int i = begin + threadIdx.x; i < end; i += XCHG_APART_SIZE) {
                    const T theirs = in[slot + i];
                    T own;
                    xchg_pack(own, a + i*XCHG_APART_UNIT, n4 - i*XCHG_APART_UNIT);  // as the other side sees it
                    float p[4*XCHG_APART_UNIT];
                    float q[4*XCHG_APART_UNIT];
                    xchg_unpack(p, own);
                    xchg_unpack(q, theirs);
#pragma unroll
                    for (int v = 0; v < XCHG_APART_UNIT; v++) {
                        const int j = i*XCHG_APART_UNIT + v;
                        if (j < n4) {
                            dst[j] = make_float4(p[4*v] + q[4*v], p[4*v + 1] + q[4*v + 1], p[4*v + 2] + q[4*v + 2], p[4*v + 3] + q[4*v + 3]);
                        }
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            if (get) {
                __hip_atomic_store(out_ack + block*XCHG_FLAG_STRIDE, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            // the blocks that write have to end too: they read a. The last block of a sum takes part in the next one
            // later, so DONE only grows
            uint32_t * count = marks + XCHG_APART_COUNT + seq % XCHG_APART_OPEN;
            if (__hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 2*XCHG_APART_BLOCKS - 1) {
                __hip_atomic_store(count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(marks + XCHG_APART_DONE, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

namespace {

// buffers for BEGINs up to one size
struct xchg_apart_lane {
    size_t     cap      = 0;        // bytes of a slot
    char *     host     = nullptr;  // coherent: per side the slots, a flag per block, an acknowledgement per block
    uint32_t * marks[2] = {};       // memory of each side, XCHG_APART_*
    uint32_t   seq[2]   = {};       // of the last sum

    size_t       bytes_side() const { return XCHG_APART_SLOTS*cap + 2*XCHG_APART_BLOCKS*XCHG_FLAG_STRIDE*sizeof(uint32_t); }
    char *       data(int side, int slot) const { return host + side*bytes_side() + slot*cap; }
    uint32_t *   flag(int side) const { return (uint32_t *) (host + side*bytes_side() + XCHG_APART_SLOTS*cap); }
    uint32_t *   ack (int side) const { return flag(side) + XCHG_APART_BLOCKS*XCHG_FLAG_STRIDE; }
};

// buffers for transfers up to one size
struct xchg_lane {
    size_t     cap      = 0;  // bytes of a slot
    int        steps    = 1;
    int        n_blocks = 0;
    int        n_slots  = 1;
    char *     host     = nullptr;  // coherent: per side and slot the data, then the flags
    uint32_t * seqs[2]  = {};       // memory of each side: the last sequence number of every slot and block, then "lost"

    size_t bytes_slot() const { return cap + n_blocks*XCHG_FLAG_STRIDE*sizeof(uint32_t); }
    float4 *   data(int side, int slot) const { return (float4 *) (host + (side*n_slots + slot)*bytes_slot()); }
    uint32_t * flag(int side, int slot) const { return (uint32_t *) (host + (side*n_slots + slot)*bytes_slot() + cap); }
};

// buffers for ggml_cuda_op_xchg_norm
struct xchg_norm_lane {
    static constexpr int N_SEQS = 2*XCHG_NORM_ROWS;

    xchg_packet * host    = nullptr;  // coherent: the rows per side and slot
    uint32_t *    seqs[2] = {};       // memory of each side: the last sequence number of every row of the slots, then "lost"
    float *       tmp[2]  = {};       // memory of each side: a copy of both inputs

    xchg_packet * rows(int side, int slot) const { return host + (2*side + slot)*XCHG_NORM_ROWS*XCHG_NORM_BLOCK; }
};

struct xchg_channel {
    uint32_t *                             err    = nullptr;  // coherent, a cache line per side
    xchg_norm_lane                         norm;
    const ggml_backend_cuda_context *      ctx[2] = {};
    std::map<std::pair<bool, size_t>, xchg_lane> lanes;  // (SUM, bytes of a slot)

    std::map<size_t, xchg_apart_lane> apart;                                  // by bytes of a slot
    cudaStream_t                      stream[2]   = {};                       // for the kernels that carry the sums
    std::vector<cudaStream_t>         spare[2];                               // streams that were not good enough for that
    std::map<int, std::pair<xchg_apart_lane *, uint32_t>> open[2];            // index: lane and seq of a sum
    std::vector<xchg_apart_batch>     batches[2];                             // of the graph that is being launched
    xchg_apart_lane *                 lane[2]     = {};                       // theirs
    bool                              last[2]     = {};                       // it has a SEND or JOIN
    bool                              running[2]  = {};                       // the main stream works on the graphs before it
    uint32_t *                        started     = nullptr;                  // coherent, a cache line per side: counts those
    uint32_t                          starts[2]   = {};                       // times it was not
};

std::mutex                  xchg_mutex;
std::map<int, xchg_channel> xchg_channels;

// GGML_CUDA_XCHG_F32=1: a diagnostic, large sums travel as f32
bool xchg_apart_f32() {
    static const bool f32 = [] {
        const char * env = getenv("GGML_CUDA_XCHG_F32");
        return env != nullptr && atoi(env) != 0;
    }();
    return f32;
}

// what a sum of that many bytes takes in host memory
size_t xchg_apart_bytes(size_t size) {
    const size_t unit = XCHG_APART_UNIT*sizeof(float4);
    return (size + unit - 1)/unit*(xchg_apart_f32() ? sizeof(xchg_unit_f32) : sizeof(xchg_unit));
}

struct xchg_op {
    ggml_xchg_mode mode;
    int            side, channel, index;
    size_t         cap;

    explicit xchg_op(const ggml_tensor * t) :
        mode   ((ggml_xchg_mode) ggml_get_op_params_i32(t, 0)),
        side   (ggml_get_op_params_i32(t, 1)),
        channel(ggml_get_op_params_i32(t, 2)),
        index  (ggml_get_op_params_i32(t, 3)) {
        const size_t size = ggml_nbytes(t->src[0]);
        if (mode == GGML_XCHG_SUM) {
            cap = size <= XCHG_SMALL_BYTES ? XCHG_SMALL_BYTES : ggml_get_op_params_i32(t, 4)*t->src[0]->nb[1];
        } else if (mode == GGML_XCHG_BEGIN || mode == GGML_XCHG_END) {
            for (cap = XCHG_SMALL_BYTES; cap < xchg_apart_bytes(size); cap *= 2) {}
        } else {
            for (cap = 2*XCHG_SMALL_BYTES; cap < size; cap *= 2) {}
        }
    }

    std::pair<bool, size_t> key() const { return { mode == GGML_XCHG_SUM, cap }; }
};

void * xchg_host_alloc(size_t size) {
    void * p = nullptr;
    CUDA_CHECK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    memset(p, 0, size);
    return p;
}

uint64_t xchg_timeout_ticks(int device) {
    // 1 s of the device wall clock (stays below the 2 s Windows TDR)
    static uint64_t ticks[GGML_CUDA_MAX_DEVICES] = {};
    if (ticks[device] == 0) {
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
            (void) hipGetLastError();
            khz = 100000;
        }
        ticks[device] = (uint64_t) khz*1000ull;
    }
    return ticks[device];
}

} // namespace

bool ggml_cuda_xchg_supported() {
    return true;
}

static __global__ void xchg_hold_kernel(uint32_t * flags, const uint64_t timeout_ticks) {
    __hip_atomic_store(flags, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(flags + 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0 && wall_clock64() - t0 < timeout_ticks) {
        __builtin_amdgcn_s_sleep(8);
    }
}

static __global__ void xchg_pad_kernel() {
}

// HIP on Windows submits the launches of a stream in groups of 129. A query submits the rest, but once in about 100 times
// that last group does not start before a running kernel of another stream ends: here one that waits for this group.
// Groups that HIP submits by itself always started. So the rest is filled up instead
static void xchg_submit(cudaStream_t stream) {
    for (int i = 0; i < 130; ++i) {
        xchg_pad_kernel<<<1, 1, 0, stream>>>();
    }
}

// R192: HIP gives a hardware queue scratch memory when the first kernel comes that needs it, and more for one that needs more.
// For that it waits until the device is idle, inside the launch: a kernel of side 0 that waits for side 1 would wait forever,
// since the graph of side 1 is submitted later. So the memory is there before the first exchange: the prompt kernels need up to
// 784 bytes per thread (attention over f16 keys), only those of Q2_K weights with 48 rows per tile need more
static __global__ void xchg_scratch_kernel(uint32_t * out, const int n) {
    volatile uint32_t mem[1024/sizeof(uint32_t)];
    for (int i = 0; i < n; ++i) {
        mem[(i*7) % (1024/sizeof(uint32_t))] = i;
    }
    if (n > 0) {
        out[0] = mem[n % (1024/sizeof(uint32_t))];
    }
}

static __global__ void xchg_started_kernel(uint32_t * flag, const uint32_t n) {
    __hip_atomic_store(flag, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __global__ void xchg_set_kernel(uint32_t * flag) {
    __hip_atomic_store(flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// how long new work of a stream takes to start while another stream has a running kernel and more work behind it, in us
static int64_t xchg_start_us(cudaStream_t busy, cudaStream_t s, uint32_t * flags, const uint64_t timeout_ticks) {
    constexpr int64_t LIMIT_US = 4000;
    memset(flags, 0, 4096);
    const auto wait = [&](int i, int64_t us) {
        const int64_t t0 = ggml_time_us();
        while (__atomic_load_n(flags + i, __ATOMIC_ACQUIRE) == 0 && ggml_time_us() - t0 < us) {}
        return ggml_time_us() - t0;
    };
    xchg_hold_kernel<<<1, 1, 0, busy>>>(flags, timeout_ticks);
    for (int i = 0; i < 4; ++i) {
        xchg_set_kernel<<<1, 1, 0, busy>>>(flags + 48);
    }
    (void) cudaStreamQuery(busy);
    wait(0, 200000);
    xchg_set_kernel<<<1, 1, 0, s>>>(flags + 32);
    (void) cudaStreamQuery(s);
    const int64_t us = wait(32, LIMIT_US);
    __atomic_store_n(flags + 16, 1u, __ATOMIC_RELEASE);
    CUDA_CHECK(cudaStreamSynchronize(busy));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return us;
}

// A stream for the sums. HIP on Windows deals the streams out over four hardware queues. A queue that main shares would be
// a deadlock, and two of the four share a pipe of the command processor: there main, once it has run dry, starts again
// after 1.5 ms. So: a stream where neither delays the other.
// Nothing is freed here: a free waits for all kernels of all devices, also for one that waits for this device
static cudaStream_t xchg_stream_apart(cudaStream_t main, const uint64_t timeout_ticks, std::vector<cudaStream_t> & made) {
    constexpr int64_t GOOD_US = 500;
    static uint32_t * flags = (uint32_t *) xchg_host_alloc(4096);

    cudaStream_t best    = nullptr;
    int64_t      best_us = INT64_MAX;
    while (made.size() < 8 && best_us > GOOD_US) {
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        made.push_back(s);
        for (cudaStream_t x : { main, s }) {  // the first kernel of a stream takes longer
            xchg_set_kernel<<<1, 1, 0, x>>>(flags + 48);
            CUDA_CHECK(cudaStreamSynchronize(x));
        }
        const int64_t us = std::max(xchg_start_us(main, s, flags, timeout_ticks), xchg_start_us(s, main, flags, timeout_ticks));
        if (us < best_us) {
            best    = s;
            best_us = us;
        }
    }
    if (best_us > GOOD_US) {
        GGML_LOG_WARN("%s: every stream delays the main one, by %d us or more: prompts will be slow\n", __func__, (int) best_us);
    }
    GGML_LOG_DEBUG("%s: stream %zu, starts within %d us\n", __func__, made.size(), (int) best_us);
    made.erase(std::find(made.begin(), made.end(), best));
    return best;
}

// the sums of a graph, in batches
static void xchg_apart_begin(ggml_backend_cuda_context & ctx, const std::vector<const ggml_tensor *> & sums) {
    const xchg_op first(sums[0]);
    const int     side  = first.side;
    size_t        cap   = 0;
    for (const auto * t : sums) {
        cap = std::max(cap, xchg_op(t).cap);
    }

    std::lock_guard<std::mutex> lock(xchg_mutex);
    xchg_channel &    ch   = xchg_channels.at(first.channel);
    xchg_apart_lane & lane = ch.apart[cap];
    if (lane.host == nullptr) {
        lane.cap  = cap;
        lane.host = (char *) xchg_host_alloc(2*lane.bytes_side());
        GGML_LOG_DEBUG("%s: channel %d: %.1f MiB of pinned memory for sums of up to %zu KiB beside the compute\n", __func__,
            first.channel, 2*lane.bytes_side()/1048576.0, cap >> 10);
    }
    if (lane.marks[side] == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &lane.marks[side], XCHG_APART_WORDS*sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(lane.marks[side], 0, XCHG_APART_WORDS*sizeof(uint32_t), ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
    if (ch.stream[side] == nullptr) {
        ch.stream[side] = xchg_stream_apart(ctx.stream(), xchg_timeout_ticks(ctx.device), ch.spare[side]);
    }

    for (size_t i0 = 0; i0 < sums.size(); i0 += XCHG_APART_BATCH) {
        xchg_apart_batch batch;
        batch.count = (int) std::min<size_t>(XCHG_APART_BATCH, sums.size() - i0);
        batch.seq   = lane.seq[side] + 1;
        for (int k = 0; k < batch.count; ++k) {
            const ggml_tensor * t = sums[i0 + k];
            const ggml_tensor * a = t->src[0];

            const size_t size = ggml_nbytes(a);
            GGML_ASSERT(xchg_apart_bytes(size) <= lane.cap && size % sizeof(float4) == 0 && a->data != t->data);
            GGML_ASSERT((uintptr_t) a->data % sizeof(float4) == 0 && (uintptr_t) t->data % sizeof(float4) == 0);

            const int n      = (int) (size/sizeof(float4));
            const int units  = (n + XCHG_APART_UNIT - 1)/XCHG_APART_UNIT;
            const int wave   = XCHG_APART_BLOCKS*XCHG_APART_SIZE;  // units of one step of all blocks
            const int rounds = std::max(1, (units + wave*XCHG_APART_STEPS/2) / (wave*XCHG_APART_STEPS));
            GGML_ASSERT(rounds < 4096);

            batch.sums[k] = { (const float4 *) a->data, (float4 *) t->data, n, (units + wave*rounds - 1) / (wave*rounds) };

            ch.open[side][xchg_op(t).index] = { &lane, ++lane.seq[side] };
        }
        ch.batches[side].push_back(batch);
    }
    ch.lane[side] = &lane;
    if (!ch.running[side]) {
        if (ch.started == nullptr) {
            ch.started = (uint32_t *) xchg_host_alloc(2*64);
        }
        xchg_started_kernel<<<1, 1, 0, ctx.stream()>>>(ch.started + side*16, ++ch.starts[side]);
    }
}

// The kernels that carry the sums start when the main stream is at work
void ggml_cuda_xchg_end(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(xchg_mutex);
    for (auto & c : xchg_channels) {
        xchg_channel & ch = c.second;
        for (int side = 0; side < 2; ++side) {
            if (ch.ctx[side] != &ctx) {
                continue;
            }
            if (ch.batches[side].empty()) {
                if (ch.running[side]) {
                    xchg_submit(ctx.stream());  // the end of a graph with large sums
                } else {
                    (void) cudaStreamQuery(ctx.stream());
                }
                ch.running[side] = false;
                continue;
            }
            if (ch.last[side]) {
                xchg_submit(ctx.stream());
            }
            if (!ch.running[side]) {
                const uint32_t * flag = ch.started + side*16;
                bool             late = ch.last[side];
                for (const int64_t t0 = ggml_time_us(); (int32_t) (__atomic_load_n(flag, __ATOMIC_ACQUIRE) - ch.starts[side]) < 0;) {
                    const int64_t us = ggml_time_us() - t0;
                    if (us > 5000 && !late) {
                        xchg_submit(ctx.stream());
                        late = true;
                    }
                    if (us > 500000) {
                        break;
                    }
                }
            }
            ch.running[side] = !ch.last[side];
            const xchg_apart_lane & lane  = *ch.lane[side];
            const int               other = 1 - side;
            for (const auto & batch : ch.batches[side]) {
                const auto launch = [&](auto * out, const auto * in) {
                    xchg_apart_kernel<<<2*XCHG_APART_BLOCKS, XCHG_APART_SIZE, 0, ch.stream[side]>>>(
                            batch, lane.cap/sizeof(*out), out, lane.flag(side), lane.ack(side), in, lane.flag(other), lane.ack(other),
                            lane.marks[side], ch.err + side*16, xchg_timeout_ticks(ctx.device));
                };
                if (xchg_apart_f32()) {
                    launch((xchg_unit_f32 *) lane.data(side, 0), (const xchg_unit_f32 *) lane.data(other, 0));
                } else {
                    launch((xchg_unit *) lane.data(side, 0), (const xchg_unit *) lane.data(other, 0));
                }
            }
            ch.batches[side].clear();
            xchg_submit(ch.stream[side]);
        }
    }
}

int ggml_cuda_xchg_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    std::vector<const ggml_tensor *> apart;
    bool last  = false;
    int  found = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        if (t->op != GGML_OP_XCHG) {
            continue;
        }
        const xchg_op op(t);
        std::lock_guard<std::mutex> lock(xchg_mutex);
        xchg_channel & ch = xchg_channels[op.channel];
        if (ch.err == nullptr) {
            ch.err = (uint32_t *) xchg_host_alloc(2*64);
        }
        if (found == 0) {
            GGML_ASSERT((ch.ctx[op.side] == nullptr || ch.ctx[op.side] == &ctx) && "a side of an exchange moved to another device");
            if (ch.ctx[op.side] == nullptr) {
                xchg_scratch_kernel<<<1, WARP_SIZE, 0, ctx.stream()>>>(ch.err, 0);
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            }
            ch.ctx[op.side] = &ctx;
            for (int s = 0; s < 2; ++s) {
                if (((volatile uint32_t *) ch.err)[s*16] != 0) {
                    GGML_ABORT("the two devices lost each other: an exchange waited longer than 1 s (side %d, wait %u for %x, seen %x; other side: %u, %u for %x, seen %x)",
                        s, ch.err[s*16 + 1], ch.err[s*16 + 2], ch.err[s*16 + 3],
                        ch.err[16 - s*16], ch.err[16 - s*16 + 1], ch.err[16 - s*16 + 2], ch.err[16 - s*16 + 3]);
                }
            }
        }
        found = 1 + op.side;

        last = last || op.mode == GGML_XCHG_SEND || op.mode == GGML_XCHG_JOIN;
        if (op.mode == GGML_XCHG_END || ggml_is_empty(t)) {
            continue;  // empty: a batch without outputs
        }
        if (op.mode == GGML_XCHG_BEGIN) {
            apart.push_back(t);
            continue;
        }

        if (op.mode == GGML_XCHG_SUM && t->ne[1] <= XCHG_NORM_ROWS) {
            if (ch.norm.host == nullptr) {
                ch.norm.host = (xchg_packet *) xchg_host_alloc(4*XCHG_NORM_ROWS*XCHG_NORM_BLOCK*sizeof(xchg_packet));
            }
            if (ch.norm.seqs[op.side] == nullptr) {
                const size_t size = (xchg_norm_lane::N_SEQS + 1)*sizeof(uint32_t);
                CUDA_CHECK(cudaMalloc((void **) &ch.norm.seqs[op.side], size));
                CUDA_CHECK(cudaMemsetAsync(ch.norm.seqs[op.side], 0, size, ctx.stream()));
                // now: while a kernel waits for the other side nothing can be allocated
                CUDA_CHECK(cudaMalloc((void **) &ch.norm.tmp[op.side], 2*XCHG_NORM_ROWS*XCHG_NORM_MAX*sizeof(float)));
            }
        }

        xchg_lane & lane = ch.lanes[op.key()];
        if (lane.host == nullptr) {
            lane.cap      = GGML_PAD(op.cap, 64);
            lane.steps    = lane.cap <= XCHG_SMALL_BYTES ? 1 : XCHG_LARGE_STEPS;
            lane.n_blocks = (int) ((lane.cap/sizeof(float4) + XCHG_BLOCK_SIZE*lane.steps - 1) / (XCHG_BLOCK_SIZE*lane.steps));
            lane.n_slots  = op.mode == GGML_XCHG_SUM ? 2 : 1;
            // a SEND goes one way, from side 0 or from side 1: data() of the receiver stays unused
            lane.host     = (char *) xchg_host_alloc(2*lane.n_slots*lane.bytes_slot());
            GGML_LOG_DEBUG("%s: channel %d: %.1f MiB of pinned memory for %s of up to %zu KiB\n", __func__, op.channel,
                2*lane.n_slots*lane.bytes_slot()/1048576.0, op.mode == GGML_XCHG_SUM ? "sums" : "rows", lane.cap >> 10);
        }
        if (lane.seqs[op.side] == nullptr) {
            const size_t size = (lane.n_slots*lane.n_blocks + 1)*sizeof(uint32_t);
            CUDA_CHECK(cudaMalloc((void **) &lane.seqs[op.side], size));
            CUDA_CHECK(cudaMemsetAsync(lane.seqs[op.side], 0, size, ctx.stream()));
        }
    }
    if (!apart.empty()) {
        xchg_apart_begin(ctx, apart);
    }
    if (found > 0) {
        std::lock_guard<std::mutex> lock(xchg_mutex);
        for (auto & c : xchg_channels) {
            if (c.second.ctx[found - 1] == &ctx) {
                c.second.last[found - 1] = last;
            }
        }
    }
    return found;
}

static void xchg_op_apart(ggml_backend_cuda_context & ctx, const xchg_op & op) {
    std::lock_guard<std::mutex> lock(xchg_mutex);
    xchg_channel & ch = xchg_channels.at(op.channel);

    const auto it = ch.open[op.side].find(op.index);
    GGML_ASSERT(it != ch.open[op.side].end() && "the end of an exchange without its begin");

    uint32_t *     marks = it->second.first->marks[op.side];
    const uint32_t seq   = it->second.second;
    if (op.mode == GGML_XCHG_BEGIN) {
        xchg_ready_kernel<<<1, 1, 0, ctx.stream()>>>(marks, seq);
    } else {
        xchg_done_kernel<<<1, 1, 0, ctx.stream()>>>(marks, seq, ch.err + op.side*16, xchg_timeout_ticks(ctx.device));
        ch.open[op.side].erase(it);
    }
}

void ggml_cuda_op_xchg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    const xchg_op       op(dst);

    if (ggml_cuda_xchg_is_apart(dst)) {
        xchg_op_apart(ctx, op);
        return;
    }

    xchg_channel * ch;
    xchg_lane *    lane;
    {
        std::lock_guard<std::mutex> lock(xchg_mutex);
        ch   = &xchg_channels.at(op.channel);
        lane = &ch->lanes.at(op.key());
    }

    const size_t size = ggml_nbytes(a);
    GGML_ASSERT(size <= lane->cap && size % sizeof(float4) == 0);
    GGML_ASSERT((uintptr_t) a->data % sizeof(float4) == 0 && (uintptr_t) dst->data % sizeof(float4) == 0);

    const int n      = (int) (size/sizeof(float4));
    const int blocks = (n + XCHG_BLOCK_SIZE*lane->steps - 1) / (XCHG_BLOCK_SIZE*lane->steps);
    const int slot   = lane->n_slots == 1 ? 0 : op.index & 1;
    const int other  = 1 - op.side;

    const auto kernel = op.mode == GGML_XCHG_SUM ? xchg_kernel<GGML_XCHG_SUM> :
                        op.mode == GGML_XCHG_SEND ? xchg_kernel<GGML_XCHG_SEND> : xchg_kernel<GGML_XCHG_JOIN>;

    kernel<<<blocks, XCHG_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float4 *) a->data, (float4 *) dst->data, n, lane->steps, (int) (a->ne[0]/4),
            lane->data(op.side, slot), lane->flag(op.side, slot), lane->data(other, slot), lane->flag(other, slot),
            lane->seqs[op.side] + slot*lane->n_blocks, lane->seqs[op.side] + lane->n_slots*lane->n_blocks,
            ch->err + op.side*16, xchg_timeout_ticks(ctx.device));
}

// the operand of a MUL or ADD that is not x: null if the node is another op or has another shape. A MUL has one row for all
static const ggml_tensor * xchg_other_operand(const ggml_tensor * t, ggml_op op, const ggml_tensor * x) {
    if (t->op != op || t->type != GGML_TYPE_F32 || (t->src[0] == x) == (t->src[1] == x)) {
        return nullptr;
    }
    const ggml_tensor * o = t->src[0] == x ? t->src[1] : t->src[0];
    const bool shape = op == GGML_OP_MUL ? o->ne[0] == x->ne[0] && ggml_nrows(o) == 1 : ggml_are_same_shape(o, x);
    return o->type == GGML_TYPE_F32 && shape && ggml_are_same_shape(t, x) && ggml_is_contiguous(o) &&
        ggml_is_contiguous(t) ? o : nullptr;
}

// an output of the rows at t may not overlap other rows of an input: the blocks do not wait for each other
static bool xchg_rows_apart(const ggml_tensor * in, const ggml_tensor * out) {
    const char * a = (const char *) in->data;
    const char * b = (const char *) out->data;
    return a == b || a + ggml_nbytes(in) <= b || b + ggml_nbytes(out) <= a;
}

// the nodes of the pattern
struct xchg_norm_nodes {
    const ggml_tensor * sum;
    const ggml_tensor * norm1 = nullptr;  // null: the sum has no norm of its own
    const ggml_tensor * mul1  = nullptr;
    const ggml_tensor * add;
    const ggml_tensor * norm2;
    const ggml_tensor * mul2;

    xchg_norm_nodes(const ggml_cgraph * cgraph, int i, int n) {
        ggml_tensor * const * t = cgraph->nodes + i;
        sum = t[0];
        if (n == 6) {
            norm1 = t[1];
            mul1  = t[2];
        }
        add   = t[n - 3];
        norm2 = t[n - 2];
        mul2  = t[n - 1];
    }
    const ggml_tensor * res() const { return xchg_other_operand(add,  GGML_OP_ADD, mul1 != nullptr ? mul1 : sum); }
    const ggml_tensor * w1()  const { return xchg_other_operand(mul1, GGML_OP_MUL, norm1); }
    const ggml_tensor * w2()  const { return xchg_other_operand(mul2, GGML_OP_MUL, norm2); }
};

int ggml_cuda_xchg_norm_match(const ggml_cgraph * cgraph, int i) {
    const ggml_op ops6[6]     = { GGML_OP_XCHG, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const ggml_op ops4[4]     = { GGML_OP_XCHG, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int     outputs6[2] = { i + 3, i + 5 };
    const int     outputs4[2] = { i + 1, i + 3 };

    const int n = ggml_can_fuse_subgraph(cgraph, i, 6, ops6, outputs6, 2) ? 6 :
                  ggml_can_fuse_subgraph(cgraph, i, 4, ops4, outputs4, 2) ? 4 : 0;
    if (n == 0 || xchg_apart_f32()) {
        return 0;
    }
    const xchg_norm_nodes t(cgraph, i, n);
    if (xchg_op(t.sum).mode != GGML_XCHG_SUM || ggml_nrows(t.sum) > XCHG_NORM_ROWS || ggml_nrows(t.sum) != t.sum->ne[1] ||
            t.sum->ne[0] > XCHG_NORM_MAX || t.sum->ne[0] % QK8_1 != 0) {
        return 0;
    }
    if (t.norm1 != nullptr && (t.norm1->src[0] != t.sum || t.w1() == nullptr)) {
        return 0;
    }
    return t.res() != nullptr && t.norm2->src[0] == t.add && t.w2() != nullptr ? n : 0;
}

void ggml_cuda_op_xchg_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_nodes) {
    const xchg_norm_nodes t(cgraph, i, n_nodes);
    const ggml_tensor *   a   = t.sum->src[0];
    const ggml_tensor *   res = t.res();
    const xchg_op         op(t.sum);
    const int             rows = (int) a->ne[1];


    xchg_channel * ch;
    {
        std::lock_guard<std::mutex> lock(xchg_mutex);
        ch = &xchg_channels.at(op.channel);
    }
    const xchg_norm_lane & lane  = ch->norm;
    const int              slot  = op.index & 1;
    const int              other = 1 - op.side;

    // the other side waits for the packets, so this fusion cannot be refused for the memory layout of one side. The planner
    // does not know that the inputs are still read here: with a few rows it does put an output over them
    const float * a_data   = (const float *) a->data;
    const float * res_data = (const float *) res->data;
    if (rows > 1 && !(xchg_rows_apart(a, t.add) && xchg_rows_apart(a, t.mul2) && xchg_rows_apart(res, t.add) &&
                      xchg_rows_apart(res, t.mul2))) {
        const int n = rows*(int) a->ne[0];
        xchg_norm_copy_kernel<<<rows, 512, 0, ctx.stream()>>>(a_data, res_data, lane.tmp[op.side], n);
        a_data   = lane.tmp[op.side];
        res_data = lane.tmp[op.side] + n;
    }

    const ggml_cuda_q8_out q8     = ggml_cuda_q8_produce(ctx, t.mul2);
    const auto             kernel = t.norm1 != nullptr ?
        (q8.y != nullptr ? xchg_norm_kernel<true,  true> : xchg_norm_kernel<true,  false>) :
        (q8.y != nullptr ? xchg_norm_kernel<false, true> : xchg_norm_kernel<false, false>);

    kernel<<<rows, XCHG_NORM_BLOCK, WARP_SIZE*sizeof(float), ctx.stream()>>>(
            a_data, res_data,
            t.norm1 != nullptr ? (const float *) t.w1()->data : nullptr, (const float *) t.w2()->data,
            (float *) t.add->data, (float *) t.mul2->data, (int) a->ne[0],
            t.norm1 != nullptr ? ggml_get_op_params_f32(t.norm1, 0) : 0.0f, ggml_get_op_params_f32(t.norm2, 0),
            lane.rows(op.side, slot), lane.rows(other, slot),
            lane.seqs[op.side] + slot*XCHG_NORM_ROWS, lane.seqs[op.side] + xchg_norm_lane::N_SEQS,
            ch->err + op.side*16, xchg_timeout_ticks(ctx.device), q8.y, (int) (q8.ne10_padded/QK8_1));
}

void ggml_cuda_xchg_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(xchg_mutex);
    for (auto it = xchg_channels.begin(); it != xchg_channels.end();) {
        xchg_channel & ch = it->second;
        for (int s = 0; s < 2; ++s) {
            if (ch.ctx[s] != ctx) {
                continue;
            }
            CUDA_CHECK(cudaSetDevice(ctx->device));
            CUDA_CHECK(cudaDeviceSynchronize());
            for (auto & l : ch.lanes) {
                if (l.second.seqs[s] != nullptr) {
                    CUDA_CHECK(cudaFree(l.second.seqs[s]));
                    l.second.seqs[s] = nullptr;
                }
            }
            if (ch.norm.seqs[s] != nullptr) {
                CUDA_CHECK(cudaFree(ch.norm.seqs[s]));
                ch.norm.seqs[s] = nullptr;
                CUDA_CHECK(cudaFree(ch.norm.tmp[s]));
                ch.norm.tmp[s] = nullptr;
            }
            for (auto & l : ch.apart) {
                if (l.second.marks[s] != nullptr) {
                    CUDA_CHECK(cudaFree(l.second.marks[s]));
                    l.second.marks[s] = nullptr;
                }
            }
            if (ch.stream[s] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(ch.stream[s]));
                ch.stream[s] = nullptr;
            }
            for (auto x : ch.spare[s]) {
                CUDA_CHECK(cudaStreamDestroy(x));
            }
            ch.spare[s].clear();
            ch.ctx[s] = nullptr;
        }
        if (ch.ctx[0] == nullptr && ch.ctx[1] == nullptr) {
            for (auto & l : ch.lanes) {
                CUDA_CHECK(cudaFreeHost(l.second.host));
            }
            for (auto & l : ch.apart) {
                CUDA_CHECK(cudaFreeHost(l.second.host));
            }
            if (ch.norm.host != nullptr) {
                CUDA_CHECK(cudaFreeHost(ch.norm.host));
            }
            if (ch.started != nullptr) {
                CUDA_CHECK(cudaFreeHost(ch.started));
            }
            CUDA_CHECK(cudaFreeHost(ch.err));
            it = xchg_channels.erase(it);
        } else {
            ++it;
        }
    }
}

#else

bool ggml_cuda_xchg_supported() {
    return false;
}

int ggml_cuda_xchg_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    return 0;
}

void ggml_cuda_xchg_end(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}

void ggml_cuda_op_xchg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("not implemented");
}

int ggml_cuda_xchg_norm_match(const ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return 0;
}

void ggml_cuda_op_xchg_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_nodes) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    GGML_UNUSED(n_nodes);
    GGML_ABORT("not implemented");
}

void ggml_cuda_xchg_free(const ggml_backend_cuda_context * ctx) {
    GGML_UNUSED(ctx);
}

#endif
