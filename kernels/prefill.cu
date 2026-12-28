// A lane owns adjacent half pairs so shared value reads can be vectorized.
template <bool Wide>
__device__ __forceinline__ unsigned value_channel(unsigned lane, unsigned i) {
#ifdef VULK_PREFILL
    if constexpr (Wide) return 4*lane + i;
    return 2*lane + i%2 + 64*(i/2);
#else
    return lane + 32*i;
#endif
}

// The original warp sums channels in descending strides D/2, ..., 1.
// Compute the even and odd subtrees independently, then combine them.
template<unsigned D, unsigned Step = 2>
__device__ __forceinline__ float dot_tree(const float *query, const half *key) {
    if constexpr (Step == D) {
        return *query * __half2float(*key);
    } else {
        return dot_tree<D, 2*Step>(query, key)
             + dot_tree<D, 2*Step>(query + Step/2, key + Step);
    }
}

// Eight query warps share a physical page. Lanes 0..15 and 16..31 each
// compute half a score for one key. They then own channels of the output.
template <unsigned D, bool Wide = false>
__device__ void prefill_tile(const half *q, const half *k, const half *v,
        const unsigned *pages, unsigned pos, unsigned first, unsigned count,
        unsigned groups, float inv_scale, half *out) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned head = blockIdx.y, group = head / (gridDim.y / groups);
    const unsigned row = min(warp, count-1);
    const unsigned index = ((first + row)*gridDim.y + head)*D;
    const unsigned end = pos + row, last = pos + count - 1;
    float query[D/2], acc[D/32] = {};
    #pragma unroll
    for (unsigned i = 0; i < D/2; ++i)
        query[i] = __half2float(q[index + 2*i + lane/16]);
    __shared__ __align__(4) half keys[16][D+2], values[16][D];
    float maximum = -CUDART_INF_F, sum = 0.f;
    for (unsigned base = 0; base <= last; base += 16) {
        const unsigned page = pages[base/16]*16;
        // Clamp reads from a partial page. Stale NaNs must never enter a masked update.
        #pragma unroll
        for (unsigned i = 0; i < 16*D; i += 256*2) {
            const unsigned at = i + threadIdx.x*2, r = at/D;
            const unsigned slot = page + min(r, last-base);
            const unsigned src = (slot*groups + group)*D + at%D;
            *reinterpret_cast<unsigned *>(&keys[r][at%D]) = *reinterpret_cast<const unsigned *>(k+src);
            *reinterpret_cast<unsigned *>(&values[r][at%D]) = *reinterpret_cast<const unsigned *>(v+src);
        }
        __syncthreads();
        const unsigned col = lane%16;
        float dot = dot_tree<D>(query, &keys[col][lane/16]);
        dot += __shfl_xor_sync(0xffffffff, dot, 16);
        const float score = base + col <= end ? dot * inv_scale : -CUDART_INF_F;
#ifdef VULK_PREFILL
        // On a complete page below the running maximum every scale is one.
        // Keep the reference product rounding even when the multiply by one
        // disappears. A contracted FMA here changes some FP16 results.
        if (base + 15 <= end && __all_sync(0xffffffff, score <= maximum)) {
            const float b = expf(score - maximum);
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                const float weight = __shfl_sync(0xffffffff, b, j);
                #pragma unroll
                for (unsigned i = 0; i < D/32; ++i)
                    acc[i] += __fmul_rn(weight, __half2float(values[j][value_channel<Wide>(lane, i)]));
                sum += weight;
            }
        } else
#endif
        {
            // Compute rescaling factors together and accumulate in causal order.
            float next = fmaxf(maximum, score);
            #pragma unroll
            for (unsigned d = 1; d < 16; d *= 2)
                next = fmaxf(next, __shfl_up_sync(0xffffffff, next, d, 16));
            const float prev = __shfl_up_sync(0xffffffff, next, 1, 16);
            const float a = expf((col ? prev : maximum) - next);
            const float b = expf(score - next);
            maximum = __shfl_sync(0xffffffff, next, 15);
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                if (base + j > end) break;
                const float scale = __shfl_sync(0xffffffff, a, j);
                const float weight = __shfl_sync(0xffffffff, b, j);
                #pragma unroll
                for (unsigned i = 0; i < D/32; ++i)
                    acc[i] = acc[i] * scale + weight * __half2float(values[j][value_channel<Wide>(lane, i)]);
                sum = sum * scale + weight;
            }
        }
        __syncthreads();
    }
    if (warp < count)
        for (unsigned i = 0; i < D/32; ++i)
            out[index + value_channel<Wide>(lane, i)] = __float2half_rn(acc[i] / sum);
}

template<bool Wide>
__device__ __forceinline__ void paged_tile(const half *q, const half *k, const half *v,
        const unsigned *tables, const unsigned *rows, const unsigned *tasks,
        unsigned groups, unsigned dim, half *out) {
    const unsigned task = tasks[blockIdx.x], first = task & 65535, count = task >> 16;
    const unsigned *pages = tables + rows[2*first];
    const unsigned pos = rows[2*first+1];
    const float scale = rsqrtf(float(dim));
    if (dim == 64) prefill_tile<64>(q,k,v,pages,pos,first,count,groups,scale,out);
    else prefill_tile<128, Wide>(q,k,v,pages,pos,first,count,groups,scale,out);
}

extern "C" __global__ void paged_gqa_tile(const half *q, const half *k, const half *v,
        const unsigned *tables, const unsigned *rows, const unsigned *tasks,
        unsigned groups, unsigned dim, half *out) {
    paged_tile<false>(q,k,v,tables,rows,tasks,groups,dim,out);
}

extern "C" __global__ void paged_gqa_tile4(const half *q, const half *k, const half *v,
        const unsigned *tables, const unsigned *rows, const unsigned *tasks,
        unsigned groups, unsigned dim, half *out) {
    paged_tile<true>(q,k,v,tables,rows,tasks,groups,dim,out);
}
