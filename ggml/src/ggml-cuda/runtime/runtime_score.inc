// R219: statistics of rows of logits for llama-perplexity (ggml_backend_score_rows in ggml-backend.h). A row of 248K logits stays on the
// card, 16 parts of 48 bytes leave it.

static __device__ bool ggml_cuda_score_better(float v, int i, float w, int j) {
    return v > w || (v == w && i < j);  // the first of equal ones
}

// one block per part of a row
static __global__ void ggml_cuda_score_kernel(const float * __restrict__ x, const int n, const int n_parts, const int first,
        const int * __restrict__ targets, const int * __restrict__ slots, const uint16_t * __restrict__ base, const size_t stride,
        ggml_backend_score_part * __restrict__ parts) {
    __shared__ float  s_max[256], s_min[256];
    __shared__ int    s_imax[256], s_base[256], s_ibase[256];
    __shared__ double s_exp[256], s_a[256], s_b[256];

    const int t    = threadIdx.x;
    const int row  = blockIdx.x / n_parts;
    const int part = blockIdx.x % n_parts;
    const int i0   = part * GGML_SCORE_PART;
    const int i1   = min(i0 + GGML_SCORE_PART, n);
    x += (size_t) row * n;

    float v_max = -INFINITY, v_min = INFINITY;
    int   i_max = INT_MAX;
    for (int i = i0 + t; i < i1; i += 256) {
        const float v = x[i];
        if (v > v_max || i_max == INT_MAX) {
            v_max = v;
            i_max = i;
        }
        v_min = fminf(v_min, v);
    }
    s_max[t] = v_max; s_min[t] = v_min; s_imax[t] = i_max;
    for (int d = 128; d > 0; d /= 2) {
        __syncthreads();
        if (t < d) {
            if (ggml_cuda_score_better(s_max[t + d], s_imax[t + d], s_max[t], s_imax[t])) {
                s_max[t] = s_max[t + d]; s_imax[t] = s_imax[t + d];
            }
            s_min[t] = fminf(s_min[t], s_min[t + d]);
        }
    }
    __syncthreads();
    const float top = s_max[0];

    const uint16_t * q = nullptr;
    float scale = 0.0f, low = 0.0f;
    if (base != nullptr && slots[row] >= 0) {
        q     = base + (size_t) row * stride;
        scale = ((const float *) q)[0];
        low   = ((const float *) q)[1];
        q    += 4 + first;
    }
    double e = 0.0, a = 0.0, b = 0.0;
    int    v_base = -1, i_base = INT_MAX;
    for (int i = i0 + t; i < i1; i += 256) {
        const float v = x[i];
        e += expf(v - top);
        if (q != nullptr) {
            const int   u  = q[i];
            const float lp = scale * u + low;
            if (u > v_base) {
                v_base = u;
                i_base = i;
            }
            if (lp > -16.0f) {
                const float p = expf(lp);
                a += (double) p * (double) (lp - v);
                b += p;
            }
        }
    }
    s_exp[t] = e; s_a[t] = a; s_b[t] = b; s_base[t] = v_base; s_ibase[t] = i_base;
    for (int d = 128; d > 0; d /= 2) {
        __syncthreads();
        if (t < d) {
            s_exp[t] += s_exp[t + d];
            s_a[t]   += s_a[t + d];
            s_b[t]   += s_b[t + d];
            if (s_base[t + d] > s_base[t] || (s_base[t + d] == s_base[t] && s_ibase[t + d] < s_ibase[t])) {
                s_base[t] = s_base[t + d]; s_ibase[t] = s_ibase[t + d];
            }
        }
    }
    if (t == 0) {
        const int target = targets[row] - first;
        ggml_backend_score_part p;
        p.max       = top;
        p.min       = s_min[0];
        p.imax      = s_imax[0] + first;
        p.max_base  = s_base[0];
        p.imax_base = s_ibase[0] + first;
        p.logit     = target >= i0 && target < i1 ? x[target] : 0.0f;
        p.sum_exp   = s_exp[0];
        p.kld_a     = s_a[0];
        p.kld_b     = s_b[0];
        parts[blockIdx.x] = p;
    }
}

// log-probs in 16 bits, the format of llama-perplexity --kl-divergence-base; the CPU writes the first 4 values of a row
static __global__ void ggml_cuda_score_quant_kernel(const float * __restrict__ x, const int n, const int n_parts,
        const ggml_backend_score_part * __restrict__ parts, const size_t stride, uint16_t * __restrict__ out) {
    const int row  = blockIdx.x / n_parts;
    const int part = blockIdx.x % n_parts;
    const int i0   = part * GGML_SCORE_PART;
    const int i1   = min(i0 + GGML_SCORE_PART, n);
    x   += (size_t) row * n;
    out += (size_t) row * stride;
    float v_max = -INFINITY, v_min = INFINITY;
    for (int i = 0; i < n_parts; ++i) {
        v_max = fmaxf(v_max, parts[row * n_parts + i].max);
        v_min = fminf(v_min, parts[row * n_parts + i].min);
    }
    v_min = fmaxf(v_min, v_max - 16);
    const float scale = (v_max - v_min) / 65535.f;
    const float inv   = scale != 0.0f ? 1 / scale : 0.0f;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float d = x[i] - v_min;
        out[4 + i] = scale != 0.0f && x[i] > v_min ? (uint16_t) rintf(inv * d) : 0;
    }
    if (part == 0 && threadIdx.x < 4) {
        out[threadIdx.x] = 0;
    }
    if (part == n_parts - 1 && threadIdx.x == 0 && (size_t) (4 + n) < stride) {
        out[4 + n] = 0;
    }
}

static bool ggml_backend_cuda_score_rows(ggml_backend_t backend, const ggml_tensor * logits, const ggml_backend_score_args * args) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = logits->view_src ? logits->view_src->buffer : logits->buffer;
    if (buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(ctx->device) || logits->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(logits) || logits->ne[2] != 1 || logits->ne[3] != 1 || (args->quant != nullptr && args->first != 0)) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    const auto   stream  = ctx->stream();
    const int    n       = (int) logits->ne[0];
    const int    n_rows  = (int) logits->ne[1];
    const int    n_parts = (n + GGML_SCORE_PART - 1) / GGML_SCORE_PART;
    const bool   wide    = args->base != nullptr || args->quant != nullptr;
    const int    step    = wide ? 128 : n_rows;  // rows at once: base or quantized rows of 0.5 MB lie on the card for a moment
    const size_t sz_row  = args->stride * sizeof(uint16_t);

    for (int r0 = 0; r0 < n_rows; r0 += step) {
        const int m = std::min(step, n_rows - r0);
        ggml_cuda_pool_alloc<int>                     ids  (ctx->pool(), 2 * (size_t) m);
        ggml_cuda_pool_alloc<ggml_backend_score_part> parts(ctx->pool(), (size_t) m * n_parts);
        ggml_cuda_pool_alloc<uint16_t>                rows (ctx->pool());
        CUDA_CHECK(cudaMemcpyAsync(ids.get(),     args->targets + r0, m * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ids.get() + m, args->slots   + r0, m * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (wide) {
            rows.alloc((size_t) m * args->stride);
        }
        // rows that lie together on the host are copied together. On the card a row lies at its number among these m
        const auto copy_rows = [&](bool to_card) {
            for (int r = 0; r < m; ) {
                const int s = args->slots[r0 + r];
                int k = 1;
                while (s >= 0 && r + k < m && args->slots[r0 + r + k] == s + k) {
                    ++k;
                }
                if (s >= 0) {
                    uint16_t * card = rows.get() + r * args->stride;
                    if (to_card) {
                        CUDA_CHECK(cudaMemcpyAsync(card, args->base + s * args->stride, k * sz_row, cudaMemcpyHostToDevice, stream));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(args->quant + s * args->stride, card, k * sz_row, cudaMemcpyDeviceToHost, stream));
                    }
                }
                r += k;
            }
        };
        if (args->base != nullptr) {
            copy_rows(true);
        }
        const float * x = (const float *) logits->data + (size_t) r0 * n;
        ggml_cuda_score_kernel<<<(unsigned) (m * n_parts), 256, 0, stream>>>(x, n, n_parts, args->first, ids.get(), ids.get() + m,
                args->base != nullptr ? rows.get() : nullptr, args->stride, parts.get());
        CUDA_CHECK(cudaGetLastError());
        if (args->quant != nullptr) {
            ggml_cuda_score_quant_kernel<<<(unsigned) (m * n_parts), 256, 0, stream>>>(x, n, n_parts, parts.get(), args->stride, rows.get());
            CUDA_CHECK(cudaGetLastError());
            copy_rows(false);
        }
        CUDA_CHECK(cudaMemcpyAsync(args->parts + (size_t) r0 * n_parts, parts.get(), (size_t) m * n_parts * sizeof(ggml_backend_score_part),
                cudaMemcpyDeviceToHost, stream));
    }
    return true;
}
