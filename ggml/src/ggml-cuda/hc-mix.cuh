#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

#if defined(GGML_USE_HIP)
// hc-mix.cu (the HC_MIX op, Pascal sm_60 kernels with 32-lane shuffle masks) is not built for HIP (ggml-hip/CMakeLists.txt):
// the op is reported unsupported, so the scheduler runs it on the CPU backend.
#ifndef GGML_CUDA_HC_MIX_HIP_STUBS
#define GGML_CUDA_HC_MIX_HIP_STUBS
static inline bool ggml_cuda_hc_mix_supported(const ggml_tensor *) { return false; }
static inline void ggml_cuda_op_hc_mix(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("HC_MIX is CUDA-only"); }
#endif // GGML_CUDA_HC_MIX_HIP_STUBS
#else
bool ggml_cuda_hc_mix_supported(const ggml_tensor * op);
void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif // defined(GGML_USE_HIP)
