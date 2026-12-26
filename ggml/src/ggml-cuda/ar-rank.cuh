#pragma once

#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

// p100-series: per-device two-GPU AllReduce for the meta backend's threaded dispatch (see ar-rank.cu)
struct ggml_cuda_ar_rank_ctx;

#if defined(GGML_USE_HIP)
// ar-rank.cu is not built for HIP (ggml-hip/CMakeLists.txt): its P2P stores and polls are PTX (st/ld.volatile.global, %globaltimer)
// and __ldcg. No context is created, so ggml_backend_ar_rank_create returns nullptr and the meta backend keeps its own AllReduce.
static inline ggml_cuda_ar_rank_ctx * ggml_cuda_ar_rank_init(int, int, size_t) { return nullptr; }
static inline int  ggml_cuda_ar_rank_wire() { return 0; }
static inline void ggml_cuda_ar_rank_free(ggml_cuda_ar_rank_ctx *) {}
static inline bool ggml_cuda_ar_rank_eligible(const ggml_cuda_ar_rank_ctx *, const ggml_tensor *) { return false; }
static inline void ggml_cuda_ar_rank_reduce(ggml_cuda_ar_rank_ctx *, int, cudaStream_t, ggml_tensor *) {
    GGML_ABORT("ar-rank AllReduce is CUDA-only");
}
static inline bool ggml_cuda_ar_rank_reduce_chunked(ggml_cuda_ar_rank_ctx *, int, cudaStream_t, cudaStream_t, ggml_tensor *, int,
                                                    const int64_t *, cudaEvent_t *) {
    GGML_ABORT("ar-rank AllReduce is CUDA-only");
}
#else
ggml_cuda_ar_rank_ctx * ggml_cuda_ar_rank_init(int dev0, int dev1, size_t max_bytes);
// GGML_CUDA_AR_WIRE: 16-bit wire for reductions above 1 MiB (2 = scaled fp16, 1 = bf16, 0 = off: default, exact)
int ggml_cuda_ar_rank_wire();
void                    ggml_cuda_ar_rank_free(ggml_cuda_ar_rank_ctx * c);
bool                    ggml_cuda_ar_rank_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void                    ggml_cuda_ar_rank_reduce(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, ggml_tensor * t);
bool                    ggml_cuda_ar_rank_reduce_chunked(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, cudaStream_t copy_stream,
                                                         ggml_tensor * t, int n_chunks, const int64_t * elem_off, cudaEvent_t * ev);
#endif // defined(GGML_USE_HIP)

// AllReduce + the RMS norm (and residual ADDs) that open the next subgraph; bit-identical to the separate kernels
struct ggml_cuda_ar_rank_norm_args {
    const float * res   = nullptr; // ADD before the norm: x = AR + res, stored to x_out
    float *       x_out = nullptr;
    const float * w     = nullptr; // MUL weight [ncols]
    const float * add2  = nullptr; // ADD after the MUL
    float *       y     = nullptr; // output of the last fused node
    float         eps   = 0.0f;
};
#if defined(GGML_USE_HIP)
static inline bool ggml_cuda_ar_rank_norm_eligible(const ggml_cuda_ar_rank_ctx *, const ggml_tensor *) { return false; }
static inline void ggml_cuda_ar_rank_reduce_norm(ggml_cuda_ar_rank_ctx *, int, cudaStream_t, ggml_tensor *, const ggml_cuda_ar_rank_norm_args &) {
    GGML_ABORT("ar-rank AllReduce is CUDA-only");
}
#else
bool ggml_cuda_ar_rank_norm_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void ggml_cuda_ar_rank_reduce_norm(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, ggml_tensor * t, const ggml_cuda_ar_rank_norm_args & a);
#endif // defined(GGML_USE_HIP)
