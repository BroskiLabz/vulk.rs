#include <cuda_fp16.h>
#include <math_constants.h>

extern "C" __global__ void square(const float *x, float *y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i];
}

__device__ __forceinline__ half kv_element(const half *x, const half *, unsigned, unsigned at) {
    return x[at];
}

__device__ __forceinline__ half kv_element(const signed char *x, const half *scales,
                                            unsigned vector, unsigned at) {
    return __hmul(__int2half_rn(x[at]), scales[vector]);
}

// One block per (packed query row, query head). One warp reduces each dot
// product, with lanes covering corresponding elements of each 32-wide slice.
template <unsigned D, unsigned Tile = 1, typename Output, typename Storage>
__device__ void attend(const half *q, const Storage *k, const Storage *v, const unsigned *pages,
                       unsigned end, unsigned page_size, unsigned kv_heads, float inv_scale,
                       Output *out, const half *ks = nullptr, const half *vs = nullptr) {
    constexpr unsigned N = D / 32;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned warps = blockDim.x / 32;
    const unsigned head = blockIdx.y, kv_head = head / (gridDim.y / kv_heads);
    const unsigned index = (blockIdx.x * gridDim.y + head) * D + lane;
    float query[N], acc[N] = {};
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) query[i] = __half2float(q[index + 32*i]);

    float maximum = -CUDART_INF_F, sum = 0.f;
    // Stage independent history reads before the serial softmax updates.
    // Preserve reduction order and never read beyond the causal endpoint.
    for (unsigned base = warp; base <= end; base += Tile * warps) {
        half keys[Tile][N], values[Tile][N];
        #pragma unroll
        for (unsigned u = 0; u < Tile; ++u) {
            const unsigned pos = base + u * warps;
            if (pos <= end) {
                const unsigned slot = pages[pos / page_size] * page_size + pos % page_size;
                const unsigned vec = slot * kv_heads + kv_head;
                const unsigned at = vec * D + lane;
                #pragma unroll
                for (unsigned i = 0; i < N; ++i) {
                    keys[u][i] = kv_element(k, ks, vec, at + 32 * i);
                    values[u][i] = kv_element(v, vs, vec, at + 32 * i);
                }
            }
        }
        #pragma unroll
        for (unsigned u = 0; u < Tile; ++u) {
            if (base + u * warps > end) break;
            float products[N];
            #pragma unroll
            for (unsigned i = 0; i < N; ++i) products[i] = query[i] * __half2float(keys[u][i]);
            // Preserve the original pairwise reduction order for both head widths.
            #pragma unroll
            for (unsigned stride = N / 2; stride; stride /= 2)
                for (unsigned i = 0; i < stride; ++i) products[i] += products[i + stride];
            float dot = products[0];
            #pragma unroll
            for (unsigned stride = 16; stride; stride /= 2)
                dot += __shfl_down_sync(0xffffffff, dot, stride);
            const float score = __shfl_sync(0xffffffff, dot, 0) * inv_scale;
            const float next = fmaxf(maximum, score);
            const float scale = expf(maximum - next), weight = expf(score - next);
            #pragma unroll
            for (unsigned i = 0; i < N; ++i)
                acc[i] = acc[i] * scale + weight * __half2float(values[u][i]);
            sum = sum * scale + weight;
            maximum = next;
        }
    }
    if (warps > 1) {
        // Merge independent online softmax sums in a common exponential scale.
        __shared__ float maxima[8], sums[8], partial[8][D];
        if (lane == 0) {
            maxima[warp] = maximum;
            sums[warp] = sum;
        }
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) partial[warp][lane + 32*i] = acc[i];
        __syncthreads();
        if (warp != 0) return;
        for (unsigned w = 1; w < warps; ++w) maximum = fmaxf(maximum, maxima[w]);
        sum = 0.f;
        for (unsigned i = 0; i < N; ++i) acc[i] = 0.f;
        for (unsigned w = 0; w < warps; ++w) {
            const float scale = expf(maxima[w] - maximum);
            sum += sums[w] * scale;
            for (unsigned i = 0; i < N; ++i)
                acc[i] += partial[w][lane + 32*i] * scale;
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) out[index + 32*i] = acc[i] / sum;
}

extern "C" __global__ void paged_gqa(
    const half *q, const half *k, const half *v, const unsigned *tables,
    const unsigned *rows, unsigned page_size, unsigned kv_heads, unsigned dim, float *out
) {
    const unsigned *pages = tables + rows[2 * blockIdx.x];
    const unsigned end = rows[2 * blockIdx.x + 1];
    // Keep the runtime rsqrt rounding used by the original T4 kernel for D=128.
    const float inv_scale = rsqrtf(float(dim));
    if (dim == 64) attend<64>(q, k, v, pages, end, page_size, kv_heads, inv_scale, out);
    else attend<128>(q, k, v, pages, end, page_size, kv_heads, inv_scale, out);
}

// Packed workers use 16-token pages. Accumulate in float, round only on store.
extern "C" __global__ void paged_gqa_half(const half *q, const half *k, const half *v,
                                          const unsigned *tables, const unsigned *rows, unsigned,
                                          unsigned kv_heads, unsigned dim, half *out) {
    const unsigned *pages = tables + rows[2 * blockIdx.x];
    const unsigned end = rows[2 * blockIdx.x + 1];
    const float inv_scale = rsqrtf(float(dim));
    if (dim==64) attend<64,4>(q,k,v,pages,end,16,kv_heads,inv_scale,out);
    else attend<128,4>(q,k,v,pages,end,16,kv_heads,inv_scale,out);
}

extern "C" __global__ void paged_gqa_int8(const half *q, const signed char *k, const signed char *v,
        const half *ks, const half *vs, const unsigned *tables, const unsigned *rows,
        unsigned page_size, unsigned kv_heads, unsigned dim, float *out) {
    const unsigned *pages = tables + rows[2 * blockIdx.x];
    const unsigned end = rows[2 * blockIdx.x + 1];
    const float inv_scale = rsqrtf(float(dim));
    if (dim == 64) attend<64,1>(q,k,v,pages,end,page_size,kv_heads,inv_scale,out,ks,vs);
    else attend<128,1>(q,k,v,pages,end,page_size,kv_heads,inv_scale,out,ks,vs);
}

extern "C" __global__ void paged_gqa_int8_half(const half *q, const signed char *k, const signed char *v,
        const half *ks, const half *vs, const unsigned *tables, const unsigned *rows,
        unsigned page_size, unsigned kv_heads, unsigned dim, half *out) {
    const unsigned *pages = tables + rows[2 * blockIdx.x];
    const unsigned end = rows[2 * blockIdx.x + 1];
    const float inv_scale = rsqrtf(float(dim));
    if (dim == 64) attend<64,4>(q,k,v,pages,end,16,kv_heads,inv_scale,out,ks,vs);
    else attend<128,4>(q,k,v,pages,end,16,kv_heads,inv_scale,out,ks,vs);
}
