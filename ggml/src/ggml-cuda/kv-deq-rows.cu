#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "kv-deq-rows.cuh"
#include "convert.cuh"

#include <climits>

// one CUDA block per listed row, one thread per q4_0 block of the row
// the element expression is the one of dequantize_block_q4_0<half> in convert.cu: d*q + (-8*d), then ggml_cuda_cast<half>
template <typename idx_t>
static __global__ void k_kv_deq_rows(const char * __restrict__ src, half * __restrict__ dst, const idx_t * __restrict__ idxs,
        const int64_t nb_src, const int64_t nb_dst, const int64_t nblk, const int64_t n_rows) {
    const int64_t r = idxs[blockIdx.x];

    // an index outside the cache would write outside the copy: fail loudly, like the CPU assert
    if (r < 0 || r >= n_rows) {
        __trap();
        return;
    }

    // Only the first block for a repeated row may write it.
    for (unsigned int i = 0; i < blockIdx.x; ++i) {
        if (idxs[i] == r) { return; }
    }

    const block_q4_0 * x = (const block_q4_0 *) (src + r*nb_src);
    half             * y = (half *) ((char *) dst + r*nb_dst);

    for (int64_t ib = threadIdx.x; ib < nblk; ib += blockDim.x) {
        const float d  = __half2float(x[ib].d);
        const float dm = -8*d;

        const uint8_t * q = x[ib].qs;
        half          * yb = y + ib*QK4_0;

        for (int l = 0; l < QK4_0/2; ++l) {
            yb[l +  0] = ggml_cuda_cast<half>(d * (q[l] & 0xF) + dm);
            yb[l + 16] = ggml_cuda_cast<half>(d * (q[l] >>  4) + dm);
        }
    }
}

void ggml_cuda_op_kv_deq_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_Q4_0 && dst->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->ne[0] % QK4_0 == 0);
    GGML_ASSERT(ggml_is_contiguous(src1));

    const int64_t n = ggml_nelements(src1);
    const int64_t nblk = dst->ne[0] / QK4_0;
    // no rows or zero-width rows: nothing to write, and a launch with 0 blocks or 0 threads is invalid
    if (n == 0 || nblk == 0) {
        return;
    }
    GGML_ASSERT(n <= INT_MAX && nblk <= INT_MAX);

    const int nthreads = (int) std::min<int64_t>(nblk, 256);

    cudaStream_t stream = ctx.stream();

    if (src1->type == GGML_TYPE_I64) {
        k_kv_deq_rows<int64_t><<<n, nthreads, 0, stream>>>((const char *) src0->data, (half *) dst->data,
            (const int64_t *) src1->data, src0->nb[1], dst->nb[1], nblk, dst->ne[1]);
    } else {
        k_kv_deq_rows<int32_t><<<n, nthreads, 0, stream>>>((const char *) src0->data, (half *) dst->data,
            (const int32_t *) src1->data, src0->nb[1], dst->nb[1], nblk, dst->ne[1]);
    }
    CUDA_CHECK(cudaGetLastError());
}
