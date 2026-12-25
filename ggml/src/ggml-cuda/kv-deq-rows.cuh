#pragma once

#include "common.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

void ggml_cuda_op_kv_deq_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
