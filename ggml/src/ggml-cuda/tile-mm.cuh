#pragma once

#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

#if defined(GGML_USE_HIP)
// tile-mm.cu and its ids helper mmid-bounds.cu are Pascal (sm_60) code and are not built for HIP (ggml-hip/CMakeLists.txt):
// "not handled", so MUL_MAT / MUL_MAT_ID keep the MMQ / MMVQ / hipBLAS route.
static inline bool ggml_cuda_tile_mm_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
static inline bool ggml_cuda_tile_mm_id_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                            ggml_tensor *, const ggml_tensor * = nullptr, ggml_tensor * = nullptr,
                                            const ggml_tensor * = nullptr) { return false; }
#else
// Fused quantized x f32 tile GEMM for Pascal at 9..80 columns (n-gram / draft verify batches, short prompts), in place of
// dequantize -> fp16 -> cuBLAS hgemm. Handles q6_K, q5_K, q4_K, q8_0 and q4_0. Returns false if it does not handle the shape. See tile-mm.cu.
bool ggml_cuda_tile_mm_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Grouped MUL_MAT_ID version (MoE prefill on Pascal, in place of MMQ's emulated-DP4A path): one launch over all experts, token lists
// sorted on the device. Returns false if it does not handle the shape.
// src0b / dstb: a second matrix on the same activations and ids (gate/up), run in the same launch (row-per-thread kernel only)
bool ggml_cuda_tile_mm_id_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                              ggml_tensor * dst, const ggml_tensor * src0b = nullptr, ggml_tensor * dstb = nullptr,
                              const ggml_tensor * glu_up = nullptr);
#endif // defined(GGML_USE_HIP)
