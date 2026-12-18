#include <cuda_fp16.h>
#include <math_constants.h>

extern "C" __global__ void square(const float *x, float *y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i];
}

// One block per (packed query row, query head), one lane per head element.
// Rows contain the block table offset and the inclusive causal position.
extern "C" __global__ void paged_gqa(
    const half *q, const half *k, const half *v, const unsigned *tables,
    const unsigned *rows, unsigned page_size, unsigned kv_heads, float *out
) {
    const unsigned dim = blockDim.x, lane = threadIdx.x;
    const unsigned row = blockIdx.x, head = blockIdx.y;
    const unsigned kv_head = head / (gridDim.y / kv_heads);
    const unsigned index = (row * gridDim.y + head) * dim + lane;
    const float query = __half2float(q[index]);
    const unsigned *pages = tables + rows[2 * row];
    const unsigned end = rows[2 * row + 1];
    __shared__ float dot[128];
    float maximum = -CUDART_INF_F, sum = 0.f, acc = 0.f;
    for (unsigned pos = 0; pos <= end; ++pos) {
        const unsigned slot = pages[pos / page_size] * page_size + pos % page_size;
        const unsigned at = (slot * kv_heads + kv_head) * dim + lane;
        dot[lane] = query * __half2float(k[at]);
        __syncthreads();
        for (unsigned stride = dim / 2; stride; stride /= 2) {
            if (lane < stride) dot[lane] += dot[lane + stride];
            __syncthreads();
        }
        // Online softmax avoids materializing scores or gathering the KV history.
        const float score = dot[0] * rsqrtf(float(dim));
        __syncthreads();
        const float next = fmaxf(maximum, score);
        const float scale = expf(maximum - next), weight = expf(score - next);
        acc = acc * scale + weight * __half2float(v[at]);
        sum = sum * scale + weight;
        maximum = next;
    }
    out[index] = acc / sum;
}
