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

// One online softmax update. All 32 lanes execute in the same causal order.
template <unsigned N>
__device__ __forceinline__ void update_attention(const float *query, const half *keys,
        const half *values, float inv_scale, float *acc, float &maximum, float &sum) {
    float products[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) products[i] = query[i] * __half2float(keys[i]);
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
        acc[i] = acc[i] * scale + weight * __half2float(values[i]);
    sum = sum * scale + weight;
    maximum = next;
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
            update_attention<N>(query, keys[u], values[u], inv_scale, acc, maximum, sum);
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

// Four adjacent 64-wide prefill queries share each dequantized history row.
// The host checks a single contiguous sequence, a whole tile and 16-token pages.
// Each query keeps its own causal endpoint and FP32 softmax state.
extern "C" __global__ void paged_gqa_int8_prefill(const half *q, const signed char *k,
        const signed char *v, const half *ks, const half *vs, const unsigned *tables,
        const unsigned *rows, unsigned, unsigned kv_heads, unsigned, half *out) {
    const unsigned first = 4 * blockIdx.x;
    const unsigned *pages = tables + rows[2 * first];
    const unsigned end = rows[2 * first + 1];
    const unsigned kv = blockIdx.y / (gridDim.y / kv_heads);
    const unsigned at = (first * gridDim.y + blockIdx.y) * 64 + threadIdx.x;
    float queries[4][2], acc[4][2] = {}, sums[4] = {}, maxima[4];
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        maxima[r] = -CUDART_INF_F;
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            queries[r][i] = __half2float(q[at + r * gridDim.y * 64 + i * 32]);
    }
    for (unsigned pos = 0; pos <= end + 3; ++pos) {
        const unsigned slot = pages[pos / 16] * 16 + pos % 16;
        const unsigned vec = slot * kv_heads + kv;
        const unsigned base = vec * 64 + threadIdx.x;
        half keys[2], values[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            keys[i] = kv_element(k, ks, vec, base + i * 32);
            values[i] = kv_element(v, vs, vec, base + i * 32);
        }
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            if (pos <= end + r)
                update_attention<2>(queries[r], keys, values, 0.125f, acc[r], maxima[r], sums[r]);
    }
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r)
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            out[at + r * gridDim.y * 64 + i * 32] = acc[r][i] / sums[r];
}
