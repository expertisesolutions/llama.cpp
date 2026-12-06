#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// Expertise fork (P100): ggml-cuda.cu helpers and fusion state of the fork's fusions
#include <unordered_map>
#include <utility>

// true if a norm's ne[2]/ne[3] exceed the CUDA grid limit (the plain ops then run chunked)
bool ggml_cuda_norm_too_wide(const ggml_tensor * t);

// SSM_CONV nodes whose single-token CONCAT -> CPY -> SSM_CONV -> SILU chain was planned at the CONCAT
// (ggml_cuda_try_fuse); cleared at the start of every graph compute
std::unordered_map<const ggml_tensor *, std::pair<const ggml_tensor *, const ggml_tensor *>> & ggml_cuda_conv_decode_pending();

// computes one node as ggml_cuda_graph_evaluate_and_capture would without fusion
bool ggml_cuda_compute_forward_node(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);
