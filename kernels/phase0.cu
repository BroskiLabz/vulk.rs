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

template <unsigned N>
__device__ __forceinline__ float attention_dot(const float *query, const half *keys) {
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
    return dot;
}

// One online softmax update. All 32 lanes execute in the same causal order.
template <unsigned N>
__device__ __forceinline__ void update_attention(const float *query, const half *keys,
        const half *values, float inv_scale, float *acc, float &maximum, float &sum) {
    const float dot = attention_dot<N>(query, keys);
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

// Each block owns exactly the positions of one original decode warp.
// Keep the order of all eight reductions, even at partition boundaries.
template <unsigned D, bool Wide = false>
__device__ void ordered_parts(const half *q, const half *k, const half *v,
        const unsigned *pages, unsigned end, unsigned groups, float inv_scale, float *tmp) {
    constexpr unsigned W = D/32, T = 16;
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const unsigned head = blockIdx.y, index = (blockIdx.x * gridDim.y + head) * D;
    const unsigned group = head / (gridDim.y / groups), part = blockIdx.z;
    float query[W], sum = 0.f, acc = 0.f, maximum = -CUDART_INF_F;
    #pragma unroll
    for (unsigned i = 0; i < W; ++i) query[i] = __half2float(q[index + 32*i + lane]);

    // Alternate banks so the next iteration cannot overwrite unread scores.
    __shared__ float scores[2][T];
    unsigned bank = 0;
    for (unsigned base = part; base <= end; base += 8*T) {
        half values[T], keys[T/W][W];
#ifndef VULK_DECODE
        #pragma unroll
        for (unsigned i = 0; i < T; ++i) {
            const unsigned pos = min(base + 8*i, end);
            const unsigned at = ((pages[pos/16]*16 + pos%16)*groups + group)*D;
            values[i] = v[at + tid];
        }
        #pragma unroll
        for (unsigned i = 0; i < T/W; ++i) {
            const unsigned pos = min(base + 8*(warp + W*i), end);
            const unsigned at = ((pages[pos/16]*16 + pos%16)*groups + group)*D;
            #pragma unroll
            for (unsigned j = 0; j < W; ++j) keys[i][j] = k[at + lane + 32*j];
        }
#else
        // A round begins at slot 0..7. Consecutive samples eight apart
        // share one page, including a tail clamped to the last valid key.
        unsigned slots[T/2];
        // Each full round visits eight pages. Single-row uploads start at
        // offset zero. Keep the scalar path for tails and unaligned tables.
        const bool full = Wide && end - base >= 8*(T-1);
        const unsigned *page = pages + base/16;
        if (full && (reinterpret_cast<size_t>(page) & 15) == 0) {
            #pragma unroll
            for (unsigned i = 0; i < T/2; i += 4) {
                const uint4 ids = *reinterpret_cast<const uint4 *>(page+i);
                slots[i] = ids.x * 16;
                slots[i+1] = ids.y * 16;
                slots[i+2] = ids.z * 16;
                slots[i+3] = ids.w * 16;
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < T/2; ++i)
                slots[i] = pages[min(base/16 + i, end/16)] * 16;
        }
        #pragma unroll
        for (unsigned i = 0; i < T; ++i) {
            const unsigned pos = full ? base + 8*i : min(base + 8*i, end);
            const unsigned at = ((slots[i/2] + pos%16)*groups + group)*D;
            values[i] = v[at + tid];
        }
        #pragma unroll
        for (unsigned i = 0; i < T/W; ++i) {
            const unsigned pos = full ? base + 8*(warp + W*i) : min(base + 8*(warp + W*i), end);
            const unsigned at = ((slots[(warp + W*i)/2] + pos%16)*groups + group)*D;
            #pragma unroll
            for (unsigned j = 0; j < W; ++j) keys[i][j] = k[at + lane + 32*j];
        }
#endif
        #pragma unroll
        for (unsigned i = 0; i < T/W; ++i) {
            const float dot = attention_dot<W>(query, keys[i]);
            if (lane == 0) scores[bank][warp + W*i] = dot * inv_scale;
        }
        __syncthreads();
        const float score = lane < T && base + lane*8 <= end
            ? scores[bank][lane%T] : -CUDART_INF_F;
#ifdef VULK_DECODE
        // A masked tail contributes zero. Match the explicit rounding in prefill.
        if (__all_sync(0xffffffff, score <= maximum)) {
            const float b = expf(score - maximum);
            #pragma unroll
            for (unsigned j = 0; j < T; ++j) {
                const float weight = __shfl_sync(0xffffffff, b, j);
                acc += __fmul_rn(weight, __half2float(values[j]));
                sum += weight;
            }
        } else
#endif
        {
            float next = fmaxf(maximum, score);
            #pragma unroll
            for (unsigned d = 1; d < T; d *= 2)
                next = fmaxf(next, __shfl_up_sync(0xffffffff, next, d));
            const float prev = __shfl_up_sync(0xffffffff, next, 1);
            const float a = expf((lane ? prev : maximum) - next), b = expf(score - next);
            maximum = __shfl_sync(0xffffffff, next, T-1);
            #pragma unroll
            for (unsigned j = 0; j < T; ++j) {
                const float scale = __shfl_sync(0xffffffff, a, j);
                const float weight = __shfl_sync(0xffffffff, b, j);
                acc = acc * scale + weight * __half2float(values[j]);
                sum = sum * scale + weight;
            }
        }
        bank ^= 1;
    }
    float *record = tmp + ((blockIdx.x * gridDim.y + head)*8 + part)*(D+2);
    record[tid] = acc;
    if (tid == 0) {
        record[D] = maximum;
        record[D+1] = sum;
    }
}

extern "C" __global__ void paged_gqa_parts(const half *q, const half *k, const half *v,
        const unsigned *tables, const unsigned *rows, unsigned kv_heads, unsigned dim, float *tmp) {
    const unsigned *pages = tables + rows[2 * blockIdx.x];
    const unsigned end = rows[2 * blockIdx.x + 1];
    const float scale = rsqrtf(float(dim));
    if (dim == 64) ordered_parts<64>(q,k,v,pages,end,kv_heads,scale,tmp);
    else ordered_parts<128>(q,k,v,pages,end,kv_heads,scale,tmp);
}

extern "C" __global__ void paged_gqa_parts4(const half *q, const half *k, const half *v,
        const unsigned *tables, const unsigned *rows, unsigned kv_heads, unsigned dim, float *tmp) {
    ordered_parts<128, true>(q,k,v,tables+rows[0],rows[1],kv_heads,rsqrtf(float(dim)),tmp);
}

extern "C" __global__ void paged_gqa_merge(const float *tmp, unsigned parts, unsigned dim, half *out) {
    const unsigned head = blockIdx.x * gridDim.y + blockIdx.y, lane = threadIdx.x;
    const float *base = tmp + head * parts * (dim + 2);
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (unsigned p = 0; p < parts; ++p)
        maximum = fmaxf(maximum, base[p * (dim+2) + dim]);
    float acc[4] = {}, sum = 0.f;
    #pragma unroll
    for (unsigned p = 0; p < parts; ++p) {
        const float *part = base + p * (dim + 2);
        const float scale = expf(part[dim] - maximum);
        sum += part[dim+1] * scale;
        for (unsigned i = 0; i < dim; i += 32)
            acc[i/32] += part[i + lane] * scale;
    }
    for (unsigned i = 0; i < dim; i += 32)
        out[head * dim + i + lane] = __float2half_rn(acc[i/32] / sum);
}
