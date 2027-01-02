#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "mmvq-grid.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_PQ2_0:   return vec_dot_pq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_PQ2_0:   return VDR_PQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (GGML_CUDA_CC_IS_RDNA4(cc) && type == GGML_TYPE_Q3_K) {
        static const int64_t max_batch = [] {
            const char * env = std::getenv("GGML_MMVQ_RDNA4_Q3K_MAX_BATCH");
            if (env == nullptr || env[0] == '\0') {
                return int64_t{1};
            }

            char * end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end == env) {
                return int64_t{1};
            }

            return std::clamp<int64_t>(parsed, 0, MMVQ_MAX_BATCH_SIZE);
        }();

        return ne11 <= max_batch;
    }

    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// D145: RDNA4 launch shape for 2..4 dst columns (MTP verify batches). The old
// shape (1 warp, 1 row) re-read the q8_1 activations of every column per row;
// 2 warps x 2 rows cut 4-column cost on VRAM-streamed weights from 1.43x to 1.24x
// of one column (q5_K 1.66 -> 1.46, q6_K 1.36 -> 1.13, iq4_xs 1.17 -> 1.02).
#ifndef GGML_MMVQ_RDNA4_MC_NWARPS
#define GGML_MMVQ_RDNA4_MC_NWARPS 2
#endif
#ifndef GGML_MMVQ_RDNA4_MC_ROWS
#define GGML_MMVQ_RDNA4_MC_ROWS 2
#endif

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts. Q3_K
        // likes a middle point on the local RDNA4 decode lane.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q3_K:
                    return 2;
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_MXFP4:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        if (ncols_dst >= 2 && ncols_dst <= 4) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_MXFP4:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return GGML_MMVQ_RDNA4_MC_NWARPS;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }

    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (small_k && ncols_dst == 1 && nwarps > 1) {
            return nwarps;
        }
        if (ncols_dst >= 2 && ncols_dst <= 4) {
            return GGML_MMVQ_RDNA4_MC_ROWS;
        }
        return 1;
    }

    return 1;
}

static constexpr __host__ __device__ bool ggml_cuda_mmvq_is_qwen_hot_type(ggml_type type) {
    return type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K;
}

static bool ggml_cuda_trace_mmvq_small_k_enabled() {
    static const bool enabled = std::getenv("GGML_TRACE_MMVQ_SMALL_K") != nullptr;
    return enabled;
}

static bool ggml_cuda_trace_mmvq_timing_enabled() {
    static const bool enabled = std::getenv("GGML_TRACE_MMVQ_TIMING") != nullptr;
    return enabled;
}

static bool ggml_cuda_trace_mmvq_timing_sync_enabled() {
    static const bool enabled = std::getenv("GGML_TRACE_MMVQ_TIMING_SYNC") != nullptr;
    return enabled;
}

static bool ggml_cuda_trace_mmvq_resources_enabled() {
    static const bool enabled = std::getenv("GGML_TRACE_MMVQ_RESOURCES") != nullptr;
    return enabled;
}

// D145: multi-column Q4_K/Q5_K dot for 2..4 dst columns (MTP verify batches).
// The generic loop calls vec_dot once per (row, column): it reloads the q8_1
// slice and recomputes its sum for every row, and re-decodes the packed 6-bit
// scales/mins of x for every column. That made K-quants ALU-bound at 3..4
// columns (q4_K gate+up 1.6x of one column, iq4_xs ~1.05x). Here y is loaded
// and summed once per column, x is decoded once per row, and each
// (row, column) pair only costs its 4 dp4a + a few FMAs.
#ifndef GGML_MMVQ_KQ_MULTI
#define GGML_MMVQ_KQ_MULTI 1
#endif

template <ggml_type type, int ncols_dst>
static constexpr __device__ bool mmvq_use_kq_multi() {
#if GGML_MMVQ_KQ_MULTI
    return ncols_dst > 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K);
#else
    return false;
#endif
}

template <ggml_type type, int ncols_dst, int rows>
static __device__ __forceinline__ void vec_dot_kq_q8_1_multi(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const uint32_t stride_col_y,
        const int kbx0, const uint32_t stride_row_x, const int kby, const int iqs,
        float (&tmp)[ncols_dst][rows]) {
    static_assert(QR4_K == 2 && QR5_K == 2, "multi-column K-quant dot assumes 2 q8_1 blocks per call");

    // iqs is in 0,2..30; same slice math as vec_dot_q4_K_q8_1 / vec_dot_q5_K_q8_1
    const int bq8_offset = 2 * ((iqs/2) / (QI8_1/2));
    const int qoff       = (iqs/2) % 4;

    int   u [ncols_dst][4];
    float d8[ncols_dst][2];
    float ds[ncols_dst][2]; // d8 * sum(u): multiplies the per-block min

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * bq8i = y + j*stride_col_y + kby + bq8_offset + i;
            const int * q8 = (const int *) bq8i->qs + qoff;
            u[j][2*i+0] = q8[0];
            u[j][2*i+1] = q8[4];
            d8[j][i] = __low2float(bq8i->ds);
            const int usum = ggml_cuda_dp4a(0x01010101, u[j][2*i+1], ggml_cuda_dp4a(0x01010101, u[j][2*i+0], 0));
            ds[j][i] = d8[j][i] * usum;
        }
    }

#pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int kbx = kbx0 + r*stride_row_x;

        const uint8_t * qs;
        const uint8_t * scales8;
        half2 dm;
        int vh0 = 0;
        int vh1 = 0;
        if constexpr (type == GGML_TYPE_Q4_K) {
            const block_q4_K * bq = (const block_q4_K *) vx + kbx;
            qs = bq->qs; scales8 = bq->scales; dm = bq->dm;
        } else {
            const block_q5_K * bq = (const block_q5_K *) vx + kbx;
            qs = bq->qs; scales8 = bq->scales; dm = bq->dm;
            const int * qh = (const int *)(bq->qh + 4*qoff);
            vh0 = qh[0] >> bq8_offset;
            vh1 = qh[4] >> bq8_offset;
        }

        const int * q4 = (const int *)(qs + 16*bq8_offset + 4*qoff);
        const int v0 = q4[0];
        const int v1 = q4[4];

        const uint16_t * scales = (const uint16_t *) scales8;
        uint16_t aux[2];
        const int js = bq8_offset/2;
        if (js < 2) {
            aux[0] = scales[js+0] & 0x3f3f;
            aux[1] = scales[js+2] & 0x3f3f;
        } else {
            aux[0] = ((scales[js+2] >> 0) & 0x0f0f) | ((scales[js-2] & 0xc0c0) >> 2);
            aux[1] = ((scales[js+2] >> 4) & 0x0f0f) | ((scales[js-0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;

        const float2 dmf = __half22float2(dm);
        const float scd0 = dmf.x * sc[0];
        const float scd1 = dmf.x * sc[1];
        const float mn0  = dmf.y * m[0];
        const float mn1  = dmf.y * m[1];

        int x00 = (v0 >> 0) & 0x0F0F0F0F;
        int x01 = (v1 >> 0) & 0x0F0F0F0F;
        int x10 = (v0 >> 4) & 0x0F0F0F0F;
        int x11 = (v1 >> 4) & 0x0F0F0F0F;
        if constexpr (type == GGML_TYPE_Q5_K) {
            x00 |= ((vh0 >> 0) << 4) & 0x10101010;
            x01 |= ((vh1 >> 0) << 4) & 0x10101010;
            x10 |= ((vh0 >> 1) << 4) & 0x10101010;
            x11 |= ((vh1 >> 1) << 4) & 0x10101010;
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int dot0 = ggml_cuda_dp4a(x01, u[j][1], ggml_cuda_dp4a(x00, u[j][0], 0));
            const int dot1 = ggml_cuda_dp4a(x11, u[j][3], ggml_cuda_dp4a(x10, u[j][2], 0));
            float acc = d8[j][0]*dot0*scd0;
            acc = fmaf(d8[j][1]*dot1, scd1, acc);
            acc = fmaf(-ds[j][0], mn0, acc);
            acc = fmaf(-ds[j][1], mn1, acc);
            tmp[j][r] += acc;
        }
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool use_gate_fast = false, bool use_pairdot = true>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride,
        const bool q3k_padded_storage) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        if constexpr (use_gate_fast) {
            use_gate = true;
        } else {
            use_gate = fusion.gate != nullptr;
        }
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
    }


    float x_biases[ncols_dst]    = { 0.0f };
    float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias = x_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            // 1. Hide latency by prefetching bias and gate here
            // 2. load only on threads that won't die after partial sum calculation
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
        if (use_gate_bias) {
            gate_bias = gate_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    // R172 K17: two K iterations per pass put both iterations' weight loads in flight before the first dot (rows of
    // K 4096 and 8192 are 2 and 4 iterations, latency-bound on cold weights): +1.1% decode, same hashes. Unrolling
    // by 4 lets the compiler reassociate the partial sums (another hash) and is slower.
#pragma unroll 2
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        if constexpr (!has_fusion && mmvq_use_kq_multi<type, ncols_dst>()) {
            vec_dot_kq_q8_1_multi<type, ncols_dst, rows_per_cuda_block>(
                vx, y, stride_col_y, kbx_offset + kbx, stride_row_x, kby, kqs, tmp);
            continue;
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if constexpr (type == GGML_TYPE_Q3_K && has_fusion && ncols_dst == 1 && use_gate_fast && use_pairdot) {
                    float dot_x = 0.0f;
                    float dot_g = 0.0f;
                    if (q3k_padded_storage) {
                        vec_dot_q3_K_padded_q8_1_pair_streaming(
                            vx,
                            vgate,
                            &y[j*stride_col_y + kby],
                            kbx_offset + i*stride_row_x + kbx,
                            kqs,
                            dot_x,
                            dot_g);
                    } else {
                        vec_dot_q3_K_q8_1_pair_streaming(
                            vx,
                            vgate,
                            &y[j*stride_col_y + kby],
                            kbx_offset + i*stride_row_x + kbx,
                            kqs,
                            dot_x,
                            dot_g);
                    }
                    tmp[j][i] += dot_x;
                    tmp_gate[j][i] += dot_g;
                    continue;
                }

                if constexpr (type == GGML_TYPE_Q3_K && has_fusion && ncols_dst == 1 && !use_gate_fast && use_pairdot) {
                    if (use_gate) {
                        float dot_x = 0.0f;
                        float dot_g = 0.0f;
                        if (q3k_padded_storage) {
                            vec_dot_q3_K_padded_q8_1_pair_streaming(
                                vx,
                                vgate,
                                &y[j*stride_col_y + kby],
                                kbx_offset + i*stride_row_x + kbx,
                                kqs,
                                dot_x,
                                dot_g);
                        } else {
                            vec_dot_q3_K_q8_1_pair_streaming(
                                vx,
                                vgate,
                                &y[j*stride_col_y + kby],
                                kbx_offset + i*stride_row_x + kbx,
                                kqs,
                                dot_x,
                                dot_g);
                        }
                        tmp[j][i] += dot_x;
                        tmp_gate[j][i] += dot_g;
                        continue;
                    }
                }

                if constexpr (type == GGML_TYPE_Q3_K) {
                    tmp[j][i] += q3k_padded_storage ?
                        vec_dot_q3_K_padded_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs) :
                        vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                } else {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        if constexpr (type == GGML_TYPE_Q3_K) {
                            tmp_gate[j][i] += q3k_padded_storage ?
                                vec_dot_q3_K_padded_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs) :
                                vec_dot_q_cuda(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        } else {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // Staged x/gate reduce (W13 C1b): the gate partials reuse the x-partial
    // buffer instead of a second shared array. Halves the shared footprint of
    // the fused FFN path (the occupancy limit at 8 rows/CTA: 14336 -> 7168 B,
    // 50% -> 100% occupancy) at the cost of two extra barriers on the fused
    // gate path; no extra registers.
    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                }
            }
        }
    }
    if constexpr (has_fusion) {
        if (use_gate) {
            __syncthreads();
            if (threadIdx.y > 0) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
            __syncthreads();
            if (threadIdx.y == 0) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                        for (int l = 0; l < nwarps-1; ++l) {
                            tmp_gate[j][i] += tmp_shared[l][j][i][threadIdx.x];
                        }
                    }
                }
            }
        }
    }
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            float result = tmp[j][threadIdx.x];
            if constexpr (has_fusion) {
                if (use_bias) {
                    result += x_biases[j];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[j][threadIdx.x];
                    if (use_gate_bias) {
                        gate_value += gate_biases[j];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI: {
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        }
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[j*stride_col_dst + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias, tmp_gate);
    }
}

struct mmvq_kernel_resource_trace {
    int block_threads = 0;
    int nbytes_shared = 0;
    int num_regs = -1;
    int max_dyn_shared_bytes = -1;
    size_t static_shared_bytes = 0;
    int max_blocks_per_sm = -1;
    int max_threads_per_sm = -1;
    float occupancy_pct = -1.0f;
    float waves_per_sm = -1.0f;
};

template <ggml_type type, int c_ncols_dst, bool has_fusion, bool small_k, bool use_gate_fast = false, bool use_pairdot = true>
static mmvq_kernel_resource_trace mmvq_collect_kernel_resource_trace(
        const dim3 & block_dims, const int nbytes_shared, const int warp_size) {
    mmvq_kernel_resource_trace trace;
    trace.block_threads = block_dims.x * block_dims.y * block_dims.z;
    trace.nbytes_shared = nbytes_shared;

    int max_blocks_per_sm = -1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm,
            mul_mat_vec_q<type, c_ncols_dst, has_fusion, small_k, use_gate_fast, use_pairdot>,
            trace.block_threads,
            nbytes_shared) == cudaSuccess) {
        trace.max_blocks_per_sm = max_blocks_per_sm;
    }

    int max_threads_per_sm = 0;
    const int device = ggml_cuda_get_device();
#ifdef GGML_USE_HIP
    if (hipDeviceGetAttribute(&max_threads_per_sm, hipDeviceAttributeMaxThreadsPerMultiProcessor, device) == hipSuccess) {
        trace.max_threads_per_sm = max_threads_per_sm;
    }

    hipFuncAttributes attr;
    if (hipFuncGetAttributes(&attr, (const void *) mul_mat_vec_q<type, c_ncols_dst, has_fusion, small_k, use_gate_fast, use_pairdot>) == hipSuccess) {
        trace.num_regs = attr.numRegs;
        trace.static_shared_bytes = attr.sharedSizeBytes;
    }
#else
    if (cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device) == cudaSuccess) {
        trace.max_threads_per_sm = max_threads_per_sm;
    }

    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, mul_mat_vec_q<type, c_ncols_dst, has_fusion, small_k, use_gate_fast, use_pairdot>) == cudaSuccess) {
        trace.num_regs = attr.numRegs;
        trace.max_dyn_shared_bytes = attr.maxDynamicSharedSizeBytes;
        trace.static_shared_bytes = attr.sharedSizeBytes;
    }
#endif

    if (trace.max_blocks_per_sm > 0 && trace.max_threads_per_sm > 0 && warp_size > 0) {
        const int active_threads = trace.max_blocks_per_sm * trace.block_threads;
        trace.occupancy_pct = 100.0f * (float) active_threads / (float) trace.max_threads_per_sm;
        trace.waves_per_sm = (float) active_threads / (float) warp_size;
    }

    return trace;
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const bool q3k_padded_storage) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            // the weights of a q3_K tensor are stored in padded blocks on HIP (GGML_CUDA_Q3K_PADDED_STORAGE,
            // on by default there), so this kernel has to read them the same way mul_mat_vec_q does
            if constexpr (type == GGML_TYPE_Q3_K) {
                tmp[i] += q3k_padded_storage ?
                    vec_dot_q3_K_padded_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs) :
                    vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            } else {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = tmp[threadIdx.x];
    }
}

// D147: short-row single-token kernel (RDNA4). One warp owns one output row and its lanes
// split K, so when a row fits in one or two warp iterations (Qwen4: q8_0 K=256 hyper-connection
// gate, K=512 shared/routed expert down) every thread of the block is busy. The generic
// kernel either gives a whole 8-warp block to one row (7 warps idle) or, with small_k, shares
// K across the block so only the first warp's worth of threads works on 8 rows.
// Grid: (ceil(nrows_x / nwarps), nchannels_dst, nsamples_dst); block: (warp_size, nwarps).
// R172 K13: has_gate - the fused gate/up GLU of an FFN (gate-only fusion, no biases): both rows are dotted with
// the same q8_1 activation and lane 0 applies the GLU like mul_mat_vec_q does.
// R172 K28: x_bias - the fused bias or residual ADD of a one-token MUL_MAT, added before the GLU as in mul_mat_vec_q.
template <ggml_type type, int nwarps, bool has_gate = false>
__launch_bounds__(nwarps*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_warp_row(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst, const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const void * __restrict__ vgate = nullptr, const ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU,
        const float * __restrict__ x_bias = nullptr) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t row = blockIdx.x*nwarps + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;
    const int blocks_per_row_x = ncols_x / qk;

    float sum   = 0.0f;
    float sum_g = 0.0f;
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
        sum += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
        if constexpr (has_gate) {
            sum_g += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + kbx, kqs);
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);
    if constexpr (has_gate) {
        sum_g = warp_reduce_sum<warp_size>(sum_g);
    }

    if (threadIdx.x == 0) {
        float result = sum;
        if (x_bias != nullptr) {
            const uint32_t channel_bias = ids ? channel_x : channel_dst;
            result += x_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row];
        }
        if constexpr (has_gate) {
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(sum_g);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(sum_g);
                    break;
                default:
                    result = result * sum_g;
                    break;
            }
        }
        dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = result;
    }
    if constexpr (!has_gate) {
        GGML_UNUSED_VARS(vgate, glu_op, sum_g);
    }
}

// R172 K16: mul_mat_vec_q_warp_row for one token with an epilogue instead of the dst write. Each slot's dot is the
// warp_row dot (same lane split and reduction), and every product and sum below is rounded on its own like the
// separate MUL / ADD kernels it replaces, so the result is bit-identical to the unfused graph.
//   R172_EPI_MOE_SUM: MUL_MAT_ID down -> MUL(router weights) -> ADD chain. A block is one row, its warp y the slot y
//     (as many warps and the same work per warp as the unfused launch); the weighted dots meet in LDS and are summed
//     in slot order. Grid: (nrows_x, 1, 1); block: (warp_size, n_slots).
//   R172_EPI_GATE_ADD: MUL_MAT -> MUL(sigmoid(gate)) -> ADD(residual) (the qwen shared-expert tail).
//     Grid: (ceil(nrows_x / nwarps), 1, 1); block: (warp_size, nwarps).
enum { R172_EPI_MOE_SUM = 1, R172_EPI_GATE_ADD = 2 };

static __device__ __forceinline__ float r172_mul_rn(const float a, const float b) {
#pragma clang fp contract(off)
    return a * b;
}

static __device__ __forceinline__ float r172_add_rn(const float a, const float b) {
#pragma clang fp contract(off)
    return a + b;
}

template <ggml_type type, int nwarps, int epi>
__launch_bounds__(nwarps*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_warp_row_epi(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t n_slots, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const float * __restrict__ moe_w, const int moe_w_stride,
        const float * __restrict__ epi_gate, const float * __restrict__ epi_add, float * __restrict__ epi_dst) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t row  = epi == R172_EPI_MOE_SUM ? blockIdx.x  : blockIdx.x*nwarps + threadIdx.y;
    const uint32_t slot = epi == R172_EPI_MOE_SUM ? threadIdx.y : 0;
    if (row >= nrows_x) {
        return;  // MOE_SUM: row < nrows_x for the whole block, the barrier below is uniform
    }

    const int blocks_per_row_x = ncols_x / qk;

    const uint32_t channel_x = epi == R172_EPI_MOE_SUM ? (uint32_t) ids[slot] : 0;
    const uint32_t channel_y = epi == R172_EPI_MOE_SUM ? fastmodulo(slot, nchannels_y) : 0;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y;
    const int kbx_offset = channel_x*stride_channel_x + row*stride_row_x;

    float sum = 0.0f;
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
        sum += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
    }
    sum = warp_reduce_sum<warp_size>(sum);

    if constexpr (epi == R172_EPI_MOE_SUM) {
        __shared__ float part[nwarps];
        if (threadIdx.x == 0) {
            part[slot] = r172_mul_rn(sum, moe_w[slot*moe_w_stride]);
        }
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            float acc = part[0];
            for (uint32_t s = 1; s < n_slots; ++s) {
                acc = r172_add_rn(acc, part[s]);
            }
            epi_dst[row] = acc;
        }
    } else {
        if (threadIdx.x == 0) {
            const float g = 1.0f / (1.0f + expf(-epi_gate[0]));  // op_sigmoid of unary.cu
            epi_dst[row] = r172_add_rn(epi_add[row], r172_mul_rn(sum, g));
        }
    }
    if constexpr (epi != R172_EPI_MOE_SUM) {
        GGML_UNUSED_VARS(ids, n_slots, nchannels_y, stride_channel_x, stride_channel_y, moe_w, moe_w_stride);
    }
    if constexpr (epi != R172_EPI_GATE_ADD) {
        GGML_UNUSED_VARS(epi_gate, epi_add);
    }
}

// R172: GGML_MMVQ_RDNA4_SHORT_ROWS=2 takes the one-warp-per-row kernel for rows of any length (experiment), 0 never
static int ggml_cuda_mmvq_rdna4_short_rows() {
    static const int short_rows = [] {
        const char * env = std::getenv("GGML_MMVQ_RDNA4_SHORT_ROWS");
        return env == nullptr ? 1 : std::atoi(env);
    }();
    return short_rows;
}

// R172 K28: one-token q4_K / q5_K matvecs of at least this many rows take one warp per row (0 = never). A row of
// K 5120 is 20 blocks; the 8-warp row block covers 16 per pass, so its second pass ran a quarter full and every row
// paid a cross-warp reduction: q4_K reached ~470 GB/s against Vulkan's ~585 on Qwen3.8 (17408 x 5120: 106 -> 86.5 us,
// Vulkan 85.7). q6_K, iq4_xs, iq4_nl and q8_0 do not gain (q8_0 of 48 rows: 2.8 -> 7.4 us), so they keep the block.
static int ggml_cuda_mmvq_rdna4_kq_warp_row_min_rows() {
    static const int min_rows = [] {
        const char * env = std::getenv("GGML_MMVQ_RDNA4_KQ_WARP_ROW_MIN_ROWS");
        return env == nullptr ? 1024 : std::atoi(env);
    }();
    return min_rows;
}

// R172 K13: GGML_MMVQ_RDNA4_WARP_ROW_ID=0 restores the old single-token MUL_MAT_ID path
static bool ggml_cuda_mmvq_rdna4_warp_row_id() {
    static const bool warp_row_id = [] {
        const char * env = std::getenv("GGML_MMVQ_RDNA4_WARP_ROW_ID");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return warp_row_id;
}

// the case-1 (one token) choice of mul_mat_vec_q_switch_ncols_dst for an unfused launch: one warp per row?
template <ggml_type type>
static bool ggml_cuda_mmvq_warp_row_taken(const int ncols_x, const bool has_ids, const int warp_size) {
    if constexpr (type == GGML_TYPE_Q3_K) {
        GGML_UNUSED_VARS(ncols_x, has_ids, warp_size);
        return false;
    } else {
        constexpr int qk  = ggml_cuda_type_traits<type>::qk;
        constexpr int qi  = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr = get_vdr_mmvq(type);
        const int blocks_per_row_x      = ncols_x / qk;
        const int blocks_per_iter_1warp = vdr * warp_size / qi;
        const int short_rows            = ggml_cuda_mmvq_rdna4_short_rows();
        return warp_size == 32 && blocks_per_iter_1warp > 0 &&
            ((has_ids && ggml_cuda_mmvq_rdna4_warp_row_id()) ||
             (short_rows != 0 && (short_rows == 2 || blocks_per_row_x <= 2*blocks_per_iter_1warp)));
    }
}

bool ggml_cuda_mmvq_warp_row_epilogue_ok(const int device, const ggml_type type, const int64_t ncols_x, const bool has_ids) {
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (get_device_table_id(cc) != MMVQ_PARAMETERS_RDNA4 || ncols_x <= 0 || ncols_x > INT32_MAX) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q4_0>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q4_1:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q4_1>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q5_0:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q5_0>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q5_1:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q5_1>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q8_0:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q8_0>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q4_K:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q4_K>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q5_K:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q5_K>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_Q6_K:   return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_Q6_K>  ((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_IQ4_NL: return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_IQ4_NL>((int) ncols_x, has_ids, warp_size);
        case GGML_TYPE_IQ4_XS: return ggml_cuda_mmvq_warp_row_taken<GGML_TYPE_IQ4_XS>((int) ncols_x, has_ids, warp_size);
        default:               return false;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    const int rpb = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, const bool q3k_padded_storage, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool trace_timing = ggml_cuda_trace_mmvq_timing_enabled();
    const bool trace_resources = ggml_cuda_trace_mmvq_resources_enabled();
    const bool trace_timing_sync = trace_timing && ggml_cuda_trace_mmvq_timing_sync_enabled();
    const bool trace_timing_pre_sync = trace_timing_sync && std::getenv("GGML_TRACE_MMVQ_TIMING_PRE_SYNC") != nullptr;
    const int device = trace_resources ? ggml_cuda_get_device() : 0;
    const size_t smpbo = trace_resources ? ggml_cuda_info().devices[device].smpbo : 0;
    const int warp_size = trace_resources ? ggml_cuda_info().devices[device].warp_size : 0;
    mmvq_kernel_resource_trace kernel_trace;
    double pre_sync_ms = 0.0;
    bool pre_sync_applied = false;
    if (trace_timing_pre_sync) {
#ifdef GGML_USE_HIP
        hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
        CUDA_CHECK(hipStreamIsCapturing(stream, &capture_status));
        const bool capture_active = capture_status != hipStreamCaptureStatusNone;
#else
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        const bool capture_active = capture_status != cudaStreamCaptureStatusNone;
#endif
        if (!capture_active) {
            const auto pre_sync_start = std::chrono::high_resolution_clock::now();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto pre_sync_end = std::chrono::high_resolution_clock::now();
            pre_sync_ms = std::chrono::duration<double, std::milli>(pre_sync_end - pre_sync_start).count();
            pre_sync_applied = true;
        }
    }
    const auto timing_start = trace_timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    auto log_timing = [&](const bool launched_with_fusion) {
        if (!trace_timing && !trace_resources) {
            return;
        }

        const auto timing_after_launch = trace_timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
        const double enqueue_ms = trace_timing ? std::chrono::duration<double, std::milli>(timing_after_launch - timing_start).count() : 0.0;
        double sync_ms = 0.0;
        int capture_active = 0;
        bool sync_applied = false;

        if (trace_timing && trace_timing_sync) {
#ifdef GGML_USE_HIP
            hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
            CUDA_CHECK(hipStreamIsCapturing(stream, &capture_status));
            capture_active = capture_status != hipStreamCaptureStatusNone;
#else
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
            capture_active = capture_status != cudaStreamCaptureStatusNone;
#endif

            if (!capture_active) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto timing_after_sync = std::chrono::high_resolution_clock::now();
                sync_ms = std::chrono::duration<double, std::milli>(timing_after_sync - timing_after_launch).count();
                sync_applied = true;
            }
        }

        const size_t shared_total = (size_t) kernel_trace.nbytes_shared + kernel_trace.static_shared_bytes;

        GGML_LOG_INFO(
            "%s: timing type=%d/%s ncols_dst=%d small_k=%d fusion=%d ncols_x=%u grid=(%u,%u,%u) block=(%u,%u,%u) trace_resources=%d block_threads=%d nbytes_shared=%d static_shared=%zu shared_total=%zu smpbo=%zu shared_pct=%.2f regs=%d max_dyn_shared=%d max_blocks_per_sm=%d max_threads_per_sm=%d occupancy_pct=%.2f waves_per_sm=%.2f sync_req=%d pre_sync_applied=%d sync_applied=%d capture=%d pre_sync_ms=%.3f enqueue_ms=%.3f sync_ms=%.3f total_ms=%.3f\n",
            __func__,
            (int) type,
            ggml_type_name(type),
            c_ncols_dst,
            small_k ? 1 : 0,
            launched_with_fusion ? 1 : 0,
            ncols_x,
            block_nums.x,
            block_nums.y,
            block_nums.z,
            block_dims.x,
            block_dims.y,
            block_dims.z,
            trace_resources ? 1 : 0,
            kernel_trace.block_threads,
            kernel_trace.nbytes_shared,
            kernel_trace.static_shared_bytes,
            shared_total,
            smpbo,
            smpbo > 0 ? 100.0 * (double) shared_total / (double) smpbo : 0.0,
            kernel_trace.num_regs,
            kernel_trace.max_dyn_shared_bytes,
            kernel_trace.max_blocks_per_sm,
            kernel_trace.max_threads_per_sm,
            kernel_trace.occupancy_pct,
            kernel_trace.waves_per_sm,
            trace_timing_sync ? 1 : 0,
            pre_sync_applied ? 1 : 0,
            sync_applied ? 1 : 0,
            capture_active,
            pre_sync_ms,
            enqueue_ms,
            sync_ms,
            enqueue_ms + sync_ms);
    };

    GGML_ASSERT(!q3k_padded_storage || type == GGML_TYPE_Q3_K);

    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const bool use_gate = fusion.gate != nullptr;
            bool use_gate_fast_kernel = false;
            if constexpr (type == GGML_TYPE_Q3_K) {
                // On this lane, gate-fast specialization inflates regs for the 5120 bucket.
                // Keep fast kernel only on observed-safe buckets and avoid 5120 cliff.
                use_gate_fast_kernel = (ncols_x == 6144) || (ncols_x > 8192);
            }

            if (use_gate && use_gate_fast_kernel) {
                if (trace_resources) {
                    kernel_trace = mmvq_collect_kernel_resource_trace<type, c_ncols_dst, true, small_k, true, true>(
                        block_dims, nbytes_shared, warp_size);
                }
                mul_mat_vec_q<type, c_ncols_dst, true, small_k, true, true><<<block_nums, block_dims, nbytes_shared, stream>>>
                    (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, q3k_padded_storage);
                log_timing(true);
                return;
            }

            if (trace_resources) {
                kernel_trace = mmvq_collect_kernel_resource_trace<type, c_ncols_dst, true, small_k, false, true>(
                    block_dims, nbytes_shared, warp_size);
            }
            mul_mat_vec_q<type, c_ncols_dst, true, small_k, false, true><<<block_nums, block_dims, nbytes_shared, stream>>>
                (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, q3k_padded_storage);
            log_timing(true);
            return;
        }
    } else if constexpr (c_ncols_dst <= MMVQ_FUSION_MAX_COLS) {
        // D145: multi-column fusion for plain MUL_MAT (MTP verify batches)
        if (has_fusion) {
            GGML_ASSERT(ids == nullptr);
            if (trace_resources) {
                kernel_trace = mmvq_collect_kernel_resource_trace<type, c_ncols_dst, true, small_k, false, true>(
                    block_dims, nbytes_shared, warp_size);
            }
            mul_mat_vec_q<type, c_ncols_dst, true, small_k, false, true><<<block_nums, block_dims, nbytes_shared, stream>>>
                (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, q3k_padded_storage);
            log_timing(true);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst <= MMVQ_FUSION_MAX_COLS");

    if (trace_resources) {
        kernel_trace = mmvq_collect_kernel_resource_trace<type, c_ncols_dst, false, small_k, false, true>(
            block_dims, nbytes_shared, warp_size);
    }
    mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, true><<<block_nums, block_dims, nbytes_shared, stream>>>
        (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, q3k_padded_storage);

    log_timing(false);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const bool q3k_padded_storage, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);

    mul_mat_vec_q_moe<type, rows_per_block><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride, q3k_padded_storage);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const bool q3k_padded_storage, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_ids = ids != nullptr;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        const bool is_qwen_hot_rdna4 =
                table_id == MMVQ_PARAMETERS_RDNA4 &&
                c_ncols_dst == 1 &&
                ggml_cuda_mmvq_is_qwen_hot_type(type);

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
            (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
            GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        if (is_qwen_hot_rdna4) {
            // RDNA4 Qwen-hot decode policy.
            // Q6_K's heavier vec_dot and fused FFN path are faster with one row per block.
            use = type != GGML_TYPE_Q6_K;
        }

        if (is_qwen_hot_rdna4 && ggml_cuda_trace_mmvq_small_k_enabled()) {
            GGML_LOG_INFO(
                "%s: type=%d/%s ncols_dst=%d ncols_x=%d blocks_per_row=%d nwarps=%d small_k=%d\n",
                __func__,
                (int) type,
                ggml_type_name(type),
                c_ncols_dst,
                ncols_x,
                blocks_per_row_x,
                nwarps,
                use);
        }

        return use;
    };

    GGML_ASSERT(fusion.epi_dst == nullptr || ncols_dst == 1);  // R172 K16

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, q3k_padded_storage, stream);
        return;
    }

#if defined(GGML_USE_HIP)
    // R224: weights under four bits times 1 to 4 tokens
    if constexpr (mvg_part<type>::size > 0) {
        static const bool enabled = [] {
            const char * env = std::getenv("GGML_ROCM_MMVQ_GRID");
            return env == nullptr || std::atoi(env) != 0;
        }();
        if (enabled && table_id == MMVQ_PARAMETERS_RDNA4 && warp_size == 32 && ncols_dst <= 4 && !has_ids && nchannels_dst == 1 && nsamples_dst == 1 &&
                stride_row_x == ncols_x / QK_K && !q3k_padded_storage && fusion.epi_dst == nullptr && fusion.gate_bias == nullptr &&
                (fusion.gate == nullptr || fusion.glu_op == GGML_GLU_OP_SWIGLU || fusion.glu_op == GGML_GLU_OP_GEGLU)) {
            const auto launch = [&](auto t) {
                ggml_cuda_mmvq_grid_launch<type, decltype(t)::value>(vx, fusion.gate, fusion.glu_op, fusion.x_bias, (const block_q8_1 *) vy, dst,
                        ncols_x, nrows_x, stride_col_y, stride_col_dst, stream);
            };
            switch (ncols_dst) {
                case 1: launch(std::integral_constant<int, 1>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 3: launch(std::integral_constant<int, 3>{}); break;
                case 4: launch(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
    }
#endif

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            // D147: short rows on RDNA4 -> one warp per row (see mul_mat_vec_q_warp_row)
            if constexpr (type != GGML_TYPE_Q3_K) {
                constexpr int qk  = ggml_cuda_type_traits<type>::qk;
                constexpr int qi  = ggml_cuda_type_traits<type>::qi;
                constexpr int vdr = get_vdr_mmvq(type);
                // R172: GGML_MMVQ_RDNA4_SHORT_ROWS=2 takes this kernel for rows of any length (experiment)
                const int short_rows = ggml_cuda_mmvq_rdna4_short_rows();
                // R172 K13: single-token MUL_MAT_ID (the MoE experts) takes it for any K, also with the gate/up GLU
                // fused: one warp per row keeps every lane busy where the 8-warp row block idled half of them
                // (q5_K gate 19.9 -> 10.3 us), +3.6% Qwen4 decode. GGML_MMVQ_RDNA4_WARP_ROW_ID=0 restores the old path.
                const bool warp_row_id = ggml_cuda_mmvq_rdna4_warp_row_id();
                const bool gate_only = fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                    (fusion.glu_op == GGML_GLU_OP_SWIGLU || fusion.glu_op == GGML_GLU_OP_GEGLU);
                const bool id_any_k = warp_row_id && has_ids && (!has_fusion || gate_only);
                // R172 K28: q4_K / q5_K rows, also with the fused gate/up GLU and the fused bias or residual ADD
                const int  kq_min_rows = ggml_cuda_mmvq_rdna4_kq_warp_row_min_rows();
                const bool kq_rows = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && !has_ids &&
                    kq_min_rows > 0 && nrows_x >= kq_min_rows && fusion.gate_bias == nullptr &&
                    (fusion.gate == nullptr || fusion.glu_op == GGML_GLU_OP_SWIGLU || fusion.glu_op == GGML_GLU_OP_GEGLU);
                const int blocks_per_row_x      = ncols_x / qk;
                const int blocks_per_iter_1warp = vdr * warp_size / qi;
                // R172 K16: the host took this launch for an epilogue after ggml_cuda_mmvq_warp_row_epilogue_ok
                if (fusion.epi_dst != nullptr) {
                    GGML_ASSERT(!has_fusion && nsamples_dst == 1);
                    GGML_ASSERT(table_id == MMVQ_PARAMETERS_RDNA4 && warp_size == 32 && blocks_per_iter_1warp > 0);
                    constexpr int nw = 8;
                    const dim3 block_nums((nrows_x + nw - 1) / nw, 1, 1);
                    const dim3 block_dims(warp_size, nw, 1);
                    if (fusion.moe_w != nullptr) {
                        GGML_ASSERT(has_ids && nchannels_dst >= 1 && nchannels_dst <= nw);
                        mul_mat_vec_q_warp_row_epi<type, nw, R172_EPI_MOE_SUM><<<dim3(nrows_x, 1, 1), dim3(warp_size, nchannels_dst, 1), 0, stream>>>(
                            vx, vy, ids, ncols_x, nrows_x, nchannels_dst, nchannels_y_fd, stride_row_x, stride_channel_x,
                            stride_channel_y, fusion.moe_w, fusion.moe_w_stride, nullptr, nullptr, fusion.epi_dst);
                    } else {
                        GGML_ASSERT(!has_ids && nchannels_dst == 1 && fusion.epi_gate != nullptr && fusion.epi_add != nullptr);
                        mul_mat_vec_q_warp_row_epi<type, nw, R172_EPI_GATE_ADD><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, nullptr, ncols_x, nrows_x, 1, nchannels_y_fd, stride_row_x, stride_channel_x,
                            stride_channel_y, nullptr, 0, fusion.epi_gate, fusion.epi_add, fusion.epi_dst);
                    }
                    break;
                }
                if (table_id == MMVQ_PARAMETERS_RDNA4 && warp_size == 32 && blocks_per_iter_1warp > 0 &&
                        (id_any_k || kq_rows || (short_rows != 0 && !has_fusion &&
                            (short_rows == 2 || blocks_per_row_x <= 2*blocks_per_iter_1warp)))) {
                    constexpr int nw = 8;
                    const dim3 block_nums((nrows_x + nw - 1) / nw, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nw, 1);
                    // the bias only on the K28 path; the others take no fusion or a gate alone
                    const float * x_bias = kq_rows ? (const float *) fusion.x_bias : nullptr;
                    if (fusion.gate != nullptr) {
                        mul_mat_vec_q_warp_row<type, nw, true><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst, fusion.gate, fusion.glu_op, x_bias);
                    } else {
                        mul_mat_vec_q_warp_row<type, nw><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst, nullptr, GGML_GLU_OP_SWIGLU, x_bias);
                    }
                    break;
                }
            }

            GGML_ASSERT(fusion.epi_dst == nullptr);  // R172 K16: epilogues exist only on the one-warp-per-row path

            bool use_small_k = should_use_small_k(c_ncols_dst);

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    q3k_padded_storage, stream);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    q3k_padded_storage, stream);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, q3k_padded_storage, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

    GGML_UNUSED(has_fusion);
}

static constexpr int MMVQ_SET_NWARPS = 8;

// what one thread adds to a row, like mul_mat_vec_q
template <ggml_type type>
static __device__ __forceinline__ float mmvq_set_dot(const void * vx, const block_q8_1 * y, const uint32_t ncols_x, const uint32_t row) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr*MMVQ_SET_NWARPS*warp_size / qi;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int tid              = warp_size*threadIdx.y + threadIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    const int kqs              = vdr*(tid % (qi/vdr));

    float sum = 0.0f;
#pragma unroll 2
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        sum += vec_dot_q_cuda(vx, &y[kbx*(qk/QK8_1)], row*blocks_per_row_x + kbx, kqs);
    }
    return sum;
}

__launch_bounds__(MMVQ_SET_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_set(const ggml_cuda_mmvq_set set, const block_q8_1 * y, const uint32_t ncols_x) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    int row = blockIdx.x;
    int m   = 0;
    while (row >= set.rows[m]) {
        row -= set.rows[m++];
    }

    float sum = set.type[m] == GGML_TYPE_Q8_0 ? mmvq_set_dot<GGML_TYPE_Q8_0>(set.x[m], y, ncols_x, row) :
                                                mmvq_set_dot<GGML_TYPE_Q6_K>(set.x[m], y, ncols_x, row);

    __shared__ float part[MMVQ_SET_NWARPS - 1][warp_size];
    if (threadIdx.y > 0) {
        part[threadIdx.y - 1][threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < MMVQ_SET_NWARPS - 1; ++l) {
        sum += part[l][threadIdx.x];
    }
    sum = warp_reduce_sum<warp_size>(sum);
    if (threadIdx.x == 0) {
        set.dst[m][row] = sum;
    }
}

// R234: 2 to 4 tokens. The body is that of mul_mat_vec_q for this type and number of tokens, for the same bits: with -ffast-math
// already a branch over the type inside of the kernel changed the order of the sums
template <ggml_type type, int ncols_dst>
__launch_bounds__(GGML_MMVQ_RDNA4_MC_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_set_rows(const ggml_cuda_mmvq_set set, const void * __restrict__ vy, const uint32_t ncols_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int nwarps = GGML_MMVQ_RDNA4_MC_NWARPS;
    constexpr int rows_per_cuda_block = GGML_CUDA_MMVQ_SET_ROWS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    int row0 = rows_per_cuda_block*blockIdx.x;
    int m    = 0;
    while (row0 >= set.rows[m]) {
        row0 -= set.rows[m++];
    }
    const void * vx = set.x[m];

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0*stride_row_x;

#pragma unroll 2
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                }
            }
        }
    }
    if (threadIdx.y > 0) {
        return;
    }

    float *   dst            = set.dst[m] + row0;
    const int stride_col_dst = set.step[m];

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
        }
        if (threadIdx.x < rows_per_cuda_block) {
            dst[j*stride_col_dst + threadIdx.x] = tmp[j][threadIdx.x];
        }
    }
}

static_assert(GGML_CUDA_MMVQ_SET_ROWS == GGML_MMVQ_RDNA4_MC_ROWS, "the rows of a block of mul_mat_vec_q");

bool ggml_cuda_mmvq_set_supported(const int device, const ggml_type type) {
    const auto & info = ggml_cuda_info().devices[device];
    return get_device_table_id(info.cc) == MMVQ_PARAMETERS_RDNA4 && info.warp_size == 32 &&
        (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K);
}

void ggml_cuda_mmvq_set_launch(const ggml_cuda_mmvq_set & set, const int n, const void * vy, const int ncols_x, const int n_tok, const int stride_y, cudaStream_t stream) {
    int blocks = 0;
    for (int m = 0; m < n; ++m) {
        blocks += set.rows[m];
    }
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (n_tok > 1) {
        const auto launch = [&](auto type, auto t) {
            mul_mat_vec_q_set_rows<decltype(type)::value, decltype(t)::value><<<dim3(blocks / GGML_CUDA_MMVQ_SET_ROWS, 1, 1), dim3(warp_size, GGML_MMVQ_RDNA4_MC_NWARPS, 1), 0, stream>>>(
                set, vy, ncols_x, ncols_x / ggml_blck_size(decltype(type)::value), stride_y);
        };
        const auto launch_type = [&](auto t) {
            if (set.type[0] == GGML_TYPE_Q8_0) {
                launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, t);
            } else {
                launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, t);
            }
        };
        switch (n_tok) {
            case 2: launch_type(std::integral_constant<int, 2>{}); break;
            case 3: launch_type(std::integral_constant<int, 3>{}); break;
            case 4: launch_type(std::integral_constant<int, 4>{}); break;
            default: GGML_ABORT("fatal error");
        }
        return;
    }
    mul_mat_vec_q_set<<<dim3(blocks, 1, 1), dim3(warp_size, MMVQ_SET_NWARPS, 1), 0, stream>>>(
        set, (const block_q8_1 *) vy, ncols_x);
}

#define GGML_CUDA_MMVQ_DEFINE_TYPED_DISPATCH(type_name)                                               \
    void ggml_cuda_mmvq_dispatch_type_##type_name(GGML_CUDA_MMVQ_TYPED_DISPATCH_ARGS) {              \
        mul_mat_vec_q_switch_ncols_dst<type_name>(                                                    \
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,                                    \
            stride_row_x, stride_col_y, stride_col_dst,                                               \
            nchannels_x, nchannels_y, nchannels_dst,                                                  \
            stride_channel_x, stride_channel_y, stride_channel_dst,                                   \
            nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, q3k_padded_storage, stream); \
    }

GGML_CUDA_MMVQ_TYPE_LIST(GGML_CUDA_MMVQ_DEFINE_TYPED_DISPATCH)

#undef GGML_CUDA_MMVQ_DEFINE_TYPED_DISPATCH
