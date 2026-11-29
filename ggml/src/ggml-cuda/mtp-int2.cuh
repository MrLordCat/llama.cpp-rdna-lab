#pragma once
#include "vecdotq.cuh"

// D142: independent INT2-g128 scalar-dot scout, not Radiance kernel code.
namespace d142 {
struct int2_group { unsigned char q[32]; uint16_t scale4, bias; };
static_assert(sizeof(int2_group) == 36 && sizeof(block_q6_K) == 210, "layout");

__host__ __device__ static float bf16_float(uint16_t h) {
    union { uint32_t u; float f; } v; v.u = uint32_t(h) << 16; return v.f;
}
__host__ __device__ static uint16_t to_bf16(float f) {
    union { uint32_t u; float f; } v; v.f = f;
    return uint16_t((v.u + 0x7fff + ((v.u >> 16) & 1)) >> 16);
}
__device__ static float q6_value(const block_q6_K * w, int k) {
    const auto & b = w[k / 256];
    const int i = k % 256, h = i / 128, p = (i % 128) / 32, l = i % 32;
    const int lo = (b.ql[h * 64 + l + (p % 2) * 32] >> (4 * (p / 2))) & 15;
    const int hi = (b.qh[h * 32 + l] >> (2 * p)) & 3;
    return __half2float(*reinterpret_cast<const __half *>(&b.d)) * b.scales[i / 16] * ((lo | hi << 4) - 32);
}
__global__ static void scalar_checks(const block_q6_K * w, const int2 * coords, float * out, int k, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = q6_value(w + coords[i].x * (k / 256), coords[i].y);
}
__global__ static void pack_int2(const block_q6_K * w, int2_group * packed, int k) {
    const int group = blockIdx.x, lane = threadIdx.x;
    const int ng = k / 128, row = group / ng, g = group % ng;
    float v[4], lo = INFINITY, hi = -INFINITY;
    for (int t = 0; t < 4; ++t) {
        v[t] = q6_value(w + row * (k / 256), g * 128 + lane + t * 32);
        lo = fminf(lo, v[t]); hi = fmaxf(hi, v[t]);
    }
    for (int off = 16; off; off /= 2) {
        lo = fminf(lo, __shfl_xor(lo, off)); hi = fmaxf(hi, __shfl_xor(hi, off));
    }
    const float s = fmaxf((hi - lo) / 3.0f, 1e-8f);
    const float z = fminf(3.0f, fmaxf(0.0f, nearbyintf(-lo / s)));
    unsigned char q = 0;
    for (int t = 0; t < 4; ++t) {
        const int c = int(fminf(3.0f, fmaxf(0.0f, nearbyintf(v[t] / s + z))));
        q |= c << (2 * t);
    }
    packed[group].q[lane] = q;
    if (lane == 0) {
        packed[group].scale4 = to_bf16(4 * s);
        packed[group].bias = to_bf16((4 + z) * s);
    }
}
__global__ static void project_int2(const int2_group * w, const float * x, float * out, int k, int n) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (row >= n) return;
    float sum = 0;
    for (int g = 0; g < k / 128; ++g) {
        const auto & b = w[row * (k / 128) + g];
        const unsigned q = b.q[lane];
        const float s = bf16_float(b.scale4), z = bf16_float(b.bias);
        for (int t = 0; t < 4; ++t) {
            sum += x[g * 128 + lane + t * 32] * (s * (1.0f + float((q >> (2 * t)) & 3) * 0.25f) - z);
        }
    }
    for (int off = 16; off; off /= 2) sum += __shfl_down(sum, off);
    if (lane == 0) out[row] = sum;
}
__host__ __device__ static bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}
__global__ static void select_blocks(const float * scores, float * values, int * indices, int n) {
    __shared__ float val[256]; __shared__ int id[256];
    const int t = threadIdx.x, i = blockIdx.x * 256 + t;
    val[t] = i < n ? scores[i] : -INFINITY; id[t] = i;
    __syncthreads();
    for (int width = 2; width <= 256; width *= 2) {
        for (int step = width / 2; step; step /= 2) {
            const int other = t ^ step;
            if (other > t) {
                const bool descending = (t & width) == 0;
                if (descending ? better(val[other], id[other], val[t], id[t]) : better(val[t], id[t], val[other], id[other])) {
                    const float v = val[t]; val[t] = val[other]; val[other] = v;
                    const int j = id[t]; id[t] = id[other]; id[other] = j;
                }
            }
            __syncthreads();
        }
    }
    if (t < 64) { values[blockIdx.x * 64 + t] = val[t]; indices[blockIdx.x * 64 + t] = id[t]; }
}
__global__ static void merge_top64(const float * input, const int * ids, float * output, int * out_ids, int lists) {
    const int t = threadIdx.x, first = blockIdx.x * 2, side = t / 64, pos = t % 64;
    if (first + 1 >= lists) {
        if (side == 0) { output[blockIdx.x * 64 + pos] = input[first * 64 + pos]; out_ids[blockIdx.x * 64 + pos] = ids[first * 64 + pos]; }
        return;
    }
    const int own = (first + side) * 64 + pos, other = (first + 1 - side) * 64;
    const float value = input[own]; const int id = ids[own];
    int lo = 0, hi = 64;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (better(input[other + mid], ids[other + mid], value, id)) lo = mid + 1; else hi = mid;
    }
    if (pos + lo < 64) { output[blockIdx.x * 64 + pos + lo] = value; out_ids[blockIdx.x * 64 + pos + lo] = id; }
}
// Exact same non-fused ncols=1 Q6_K/Q8_1 dot and 8-warp reduction for both
// full-head control and selected-row reranking. No dequantized F32 substitute.
__global__ static void project_q6(const block_q6_K * w, const block_q8_1 * x,
                                 float * out, int k, const int * indices) {
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int row = indices ? indices[blockIdx.x] : blockIdx.x;
    float sum = 0;
    constexpr int qi = QI6_K, vdr = VDR_Q6_K_Q8_1_MMVQ;
    for (int bx = tid / (qi / vdr); bx < k / 256; bx += vdr * 8 * 32 / qi) {
        const int ix = vdr * (tid % (qi / vdr));
        sum += vec_dot_q6_K_q8_1(w, x + bx * 8, row * (k / 256) + bx, ix);
    }
    for (int off = 16; off; off /= 2) sum += __shfl_down(sum, off);
    __shared__ float partial[8];
    if (threadIdx.x == 0) partial[threadIdx.y] = sum;
    __syncthreads();
    if (tid == 0) { sum = 0; for (float v : partial) sum += v; out[blockIdx.x] = sum; }
}
} // namespace d142
