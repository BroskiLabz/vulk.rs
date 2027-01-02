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

template <unsigned D>
__device__ __forceinline__ void prefill_load_page(
        half (*keys)[D + 2], half (*values)[D],
        const half *k, const half *v, unsigned page, unsigned max_r,
        unsigned groups, unsigned group) {
    // Clamp reads from a partial page. Stale NaNs must never enter a masked update.
    #pragma unroll
    for (unsigned i = 0; i < 16 * D; i += 256 * 2) {
        const unsigned at = i + threadIdx.x * 2, r = at / D, col = at % D;
        const unsigned slot = page + min(r, max_r);
        const unsigned src = (slot * groups + group) * D + col;
        *reinterpret_cast<unsigned *>(&keys[r][col]) = *reinterpret_cast<const unsigned *>(k + src);
        *reinterpret_cast<unsigned *>(&values[r][col]) = *reinterpret_cast<const unsigned *>(v + src);
    }
}

#ifdef VULK_PREFILL
template <unsigned D>
__device__ __forceinline__ void prefill_load_regs(
        unsigned *kreg, unsigned *vreg,
        const half *k, const half *v, unsigned page, unsigned max_r,
        unsigned groups, unsigned group) {
    constexpr unsigned STEPS = (16 * D) / (256 * 2);
    #pragma unroll
    for (unsigned s = 0; s < STEPS; ++s) {
        const unsigned at = s * 512 + threadIdx.x * 2, r = at / D, col = at % D;
        const unsigned slot = page + min(r, max_r);
        const unsigned src = (slot * groups + group) * D + col;
        kreg[s] = *reinterpret_cast<const unsigned *>(k + src);
        vreg[s] = *reinterpret_cast<const unsigned *>(v + src);
    }
}

template <unsigned D>
__device__ __forceinline__ void prefill_store_regs(
        half (*keys)[D + 2], half (*values)[D],
        const unsigned *kreg, const unsigned *vreg) {
    constexpr unsigned STEPS = (16 * D) / (256 * 2);
    #pragma unroll
    for (unsigned s = 0; s < STEPS; ++s) {
        const unsigned at = s * 512 + threadIdx.x * 2, r = at / D, col = at % D;
        *reinterpret_cast<unsigned *>(&keys[r][col]) = kreg[s];
        *reinterpret_cast<unsigned *>(&values[r][col]) = vreg[s];
    }
}
#endif

template <unsigned D, bool Wide>
__device__ __forceinline__ void prefill_update_page(
        const float *query, const half (*keys)[D + 2], const half (*values)[D],
        unsigned base, unsigned end, unsigned lane, float inv_scale,
        float *acc, float &maximum, float &sum) {
    const unsigned col = lane % 16;
    float dot = dot_tree<D>(query, &keys[col][lane / 16]);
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
            for (unsigned i = 0; i < D / 32; ++i)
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
            for (unsigned i = 0; i < D / 32; ++i)
                acc[i] = acc[i] * scale + weight * __half2float(values[j][value_channel<Wide>(lane, i)]);
            sum = sum * scale + weight;
        }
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
    float maximum = -CUDART_INF_F, sum = 0.f;
#ifdef VULK_PREFILL
    // Double-buffer shared pages to cut block syncs from 2/page to 1/page and
    // overlap next-page global loads with compute. Iteration m reads only bank
    // `buf = m & 1` and writes page m+1 into `buf ^ 1`; the single barrier at
    // the end of iteration m completes both before bank `buf ^ 1` is read or
    // bank `buf` is reused by iteration m+1.
    constexpr unsigned STEPS = (16 * D) / (256 * 2);
    __shared__ __align__(4) half keys[2][16][D+2], values[2][16][D];
    unsigned buf = 0;
    prefill_load_page<D>(keys[0], values[0], k, v, pages[0]*16, last, groups, group);
    __syncthreads();
    for (unsigned base = 0; base <= last; base += 16) {
        const unsigned next_base = base + 16;
        unsigned kreg[STEPS], vreg[STEPS];
        if (next_base <= last) {
            prefill_load_regs<D>(kreg, vreg, k, v, pages[next_base/16]*16, last-next_base, groups, group);
        }
        prefill_update_page<D, Wide>(query, keys[buf], values[buf], base, end, lane, inv_scale, acc, maximum, sum);
        if (next_base <= last) {
            prefill_store_regs<D>(keys[buf ^ 1], values[buf ^ 1], kreg, vreg);
            __syncthreads();
        }
        buf ^= 1;
    }
#else
    __shared__ __align__(4) half keys[16][D+2], values[16][D];
    for (unsigned base = 0; base <= last; base += 16) {
        prefill_load_page<D>(keys, values, k, v, pages[base/16]*16, last-base, groups, group);
        __syncthreads();
        prefill_update_page<D, Wide>(query, keys, values, base, end, lane, inv_scale, acc, maximum, sum);
        __syncthreads();
    }
#endif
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

// SM75 helpers for paged Tensor Core prefill (D=128, 16-token pages, one head per block).
__device__ __forceinline__ unsigned flash_smem_addr(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ unsigned flash_swz(unsigned row, unsigned col8) {
    return col8 ^ (row & 7u);
}

__device__ __forceinline__ void flash_mma(float d[4], const unsigned a[2], unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}

__device__ __forceinline__ void flash_ldm_x2(unsigned &r0, unsigned &r1, const void *ptr) {
    const unsigned addr = flash_smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void flash_ldm_x2_trans(unsigned &r0, unsigned &r1, const void *ptr) {
    const unsigned addr = flash_smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ float flash_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <unsigned THR>
__device__ __forceinline__ void flash_load_page_coop(uint4 (*tile)[16], const half *src_base,
        unsigned page, unsigned max_r, unsigned groups, unsigned kv_head, unsigned tid) {
    #pragma unroll
    for (unsigned idx = tid; idx < 256u; idx += THR) {
        const unsigned r = idx >> 4;
        const unsigned col8 = idx & 15u;
        // Clamp past the last valid row so stale NaNs in partial pages never enter HMMA.
        const unsigned slot = page + min(r, max_r);
        const unsigned src = (slot * groups + kv_head) * 128u + col8 * 8u;
        tile[r][flash_swz(r, col8)] = *reinterpret_cast<const uint4 *>(src_base + src);
    }
}

__device__ __forceinline__ void flash_load_q_regs(unsigned q_reg[16][2], const half *q,
        unsigned base_q0, unsigned base_q1, unsigned t) {
    #pragma unroll
    for (unsigned ks = 0; ks < 16; ++ks) {
        const unsigned off = ks * 8u + t * 2u;
        q_reg[ks][0] = *reinterpret_cast<const unsigned *>(q + base_q0 + off);
        q_reg[ks][1] = *reinterpret_cast<const unsigned *>(q + base_q1 + off);
    }
}

__device__ __forceinline__ void flash_online_split(
        float acc[16][4], float m_max[2], float l_sum[2],
        float s[2][4], unsigned p_hi[2][2], unsigned p_lo[2][2],
        unsigned base, unsigned end0, unsigned end1, unsigned t, float q_scale) {
    const unsigned c0 = base + 2u * t;
    const bool full_page = (base + 15u <= end0) && (base + 15u <= end1);
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const unsigned end_r = rh ? end1 : end0;
        const int o = rh * 2;
        const float x0 = (full_page || c0 <= end_r) ? s[0][o] * q_scale : -CUDART_INF_F;
        const float x1 = (full_page || c0 + 1u <= end_r) ? s[0][o + 1] * q_scale : -CUDART_INF_F;
        const float x2 = (full_page || c0 + 8u <= end_r) ? s[1][o] * q_scale : -CUDART_INF_F;
        const float x3 = (full_page || c0 + 9u <= end_r) ? s[1][o + 1] * q_scale : -CUDART_INF_F;
        float tm = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, 1));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, 2));
        const float prev = m_max[rh];
        const float nm = fmaxf(prev, tm);
        const float alpha = (nm == -CUDART_INF_F) ? 0.f : (prev == nm ? 1.f : flash_exp2(prev - nm));
        const float p0 = (x0 == -CUDART_INF_F) ? 0.f : flash_exp2(x0 - nm);
        const float p1 = (x1 == -CUDART_INF_F) ? 0.f : flash_exp2(x1 - nm);
        const float p2 = (x2 == -CUDART_INF_F) ? 0.f : flash_exp2(x2 - nm);
        const float p3 = (x3 == -CUDART_INF_F) ? 0.f : flash_exp2(x3 - nm);
        float ps = (p0 + p1) + (p2 + p3);
        ps += __shfl_xor_sync(0xffffffff, ps, 1);
        ps += __shfl_xor_sync(0xffffffff, ps, 2);
        l_sum[rh] = l_sum[rh] * alpha + ps;
        m_max[rh] = nm;
        if (alpha != 1.f) {
            #pragma unroll
            for (unsigned nt = 0; nt < 16; ++nt) {
                acc[nt][o] *= alpha;
                acc[nt][o + 1] *= alpha;
            }
        }
        const half2 h01 = __floats2half2_rn(p0, p1);
        const half2 h23 = __floats2half2_rn(p2, p3);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        const half2 l01 = __floats2half2_rn((p0 - f01.x) * 2048.f, (p1 - f01.y) * 2048.f);
        const half2 l23 = __floats2half2_rn((p2 - f23.x) * 2048.f, (p3 - f23.y) * 2048.f);
        p_hi[0][rh] = *reinterpret_cast<const unsigned *>(&h01);
        p_hi[1][rh] = *reinterpret_cast<const unsigned *>(&h23);
        p_lo[0][rh] = *reinterpret_cast<const unsigned *>(&l01);
        p_lo[1][rh] = *reinterpret_cast<const unsigned *>(&l23);
    }
}

// Two warps split KV pages across a 16-row query tile for one query head.
// Each warp owns a private 4 KiB XOR-swizzled page buffer, reused across K, V
// and the final two-pass FP32 merge (8 KiB total shared memory per block).
// Softmax weights P in [0, 1] are split into high + 2^11-scaled FP16 residual
// (|P - P_hi| <= 2^-11, so residual * 2048 stays in [-1, 1]) to preserve FP32
// mantissa precision across long contexts using only SM75 Tensor Cores.
extern "C" __global__ void paged_gqa_flash(const half *q, const half *k, const half *v,
        const unsigned *pages, const unsigned *rows, unsigned n,
        unsigned groups, unsigned dim, half *out) {
    if (dim != 128u) return;
    constexpr int WARPS = 2;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned head = blockIdx.y;
    const unsigned kv_head = head / (gridDim.y / groups);
    const unsigned first = blockIdx.x * 16u;
    if (first >= n) return;
    const unsigned count = min(16u, n - first);
    const unsigned pos = rows[2u * first + 1u];
    const unsigned *tbl = pages + rows[2u * first];
    const unsigned last = pos + count - 1u;
    const unsigned r0 = min(g, count - 1u);
    const unsigned r1 = min(g + 8u, count - 1u);
    const unsigned end0 = pos + r0;
    const unsigned end1 = pos + r1;
    const unsigned stride_q = gridDim.y * 128u;
    const float q_scale = rsqrtf(128.f) * 1.4426950408889634f;

    __shared__ __align__(16) uint4 kv_buf[WARPS][16][16];
    unsigned q_reg[16][2];
    flash_load_q_regs(
        q_reg,
        q,
        (first + r0) * stride_q + head * 128u,
        (first + r1) * stride_q + head * 128u,
        t);

    float acc[16][4];
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float m_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_sum[2] = {0.f, 0.f};

    uint4 (*tile)[16] = kv_buf[warp];
    const unsigned ld_r = lane & 15u;

    for (unsigned base = warp * 16u; base <= last; base += WARPS * 16u) {
        const unsigned page = tbl[base >> 4] * 16u;
        const unsigned max_r = min(15u, last - base);
        flash_load_page_coop<32>(tile, k, page, max_r, groups, kv_head, lane);
        __syncwarp();

        float s[2][4] = {};
        #pragma unroll
        for (unsigned ks = 0; ks < 16; ++ks) {
            unsigned b0, b1;
            flash_ldm_x2(b0, b1, &tile[ld_r][flash_swz(ld_r, ks)]);
            flash_mma(s[0], q_reg[ks], b0);
            flash_mma(s[1], q_reg[ks], b1);
        }

        __syncwarp();
        flash_load_page_coop<32>(tile, v, page, max_r, groups, kv_head, lane);

        unsigned p_hi[2][2], p_lo[2][2];
        flash_online_split(acc, m_max, l_sum, s, p_hi, p_lo, base, end0, end1, t, q_scale);

        __syncwarp();
        #pragma unroll
        for (unsigned nt = 0; nt < 16; ++nt) {
            unsigned v0, v1;
            flash_ldm_x2_trans(v0, v1, &tile[ld_r][flash_swz(ld_r, nt)]);
            float dlo[4] = {};
            flash_mma(dlo, p_lo[0], v0);
            flash_mma(dlo, p_lo[1], v1);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[nt][i] = fmaf(dlo[i], 1.f / 2048.f, acc[nt][i]);
            flash_mma(acc[nt], p_hi[0], v0);
            flash_mma(acc[nt], p_hi[1], v1);
        }
        __syncwarp();
    }

    __syncthreads();
    float *wmax = reinterpret_cast<float *>(kv_buf);
    float *wsum = wmax + WARPS * 16;
    if (t == 0) {
        wmax[warp * 16u + g] = m_max[0];
        wmax[warp * 16u + g + 8u] = m_max[1];
        wsum[warp * 16u + g] = l_sum[0];
        wsum[warp * 16u + g + 8u] = l_sum[1];
    }
    __syncthreads();
    float scale_w[2][WARPS];
    float inv_all[2];
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const unsigned r = g + 8u * rh;
        float mall = wmax[r];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) mall = fmaxf(mall, wmax[w * 16 + r]);
        float lall = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const float mw = wmax[w * 16 + r];
            const float sw = (mw == -CUDART_INF_F) ? 0.f : flash_exp2(mw - mall);
            scale_w[rh][w] = sw;
            lall += wsum[w * 16 + r] * sw;
        }
        inv_all[rh] = 1.f / lall;
    }
    __syncthreads();

    float *wout = reinterpret_cast<float *>(kv_buf);
    #pragma unroll
    for (unsigned pass = 0; pass < 2; ++pass) {
        const unsigned base_nt = pass * 8u;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned nt = base_nt + j;
            const unsigned col = j * 8u + t * 2u;
            wout[(warp * 16u + g) * 64u + col] = acc[nt][0];
            wout[(warp * 16u + g) * 64u + col + 1u] = acc[nt][1];
            wout[(warp * 16u + g + 8u) * 64u + col] = acc[nt][2];
            wout[(warp * 16u + g + 8u) * 64u + col + 1u] = acc[nt][3];
        }
        __syncthreads();
        for (unsigned j = warp; j < 8u; j += WARPS) {
            const unsigned col = j * 8u + t * 2u;
            const unsigned out_col = (base_nt + j) * 8u + t * 2u;
            if (g < count) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    const float sw = scale_w[0][w];
                    a0 += wout[(w * 16u + g) * 64u + col] * sw;
                    a1 += wout[(w * 16u + g) * 64u + col + 1u] * sw;
                }
                *reinterpret_cast<half2 *>(out + (first + g) * stride_q + head * 128u + out_col) =
                    __floats2half2_rn(a0 * inv_all[0], a1 * inv_all[0]);
            }
            if (g + 8u < count) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    const float sw = scale_w[1][w];
                    a0 += wout[(w * 16u + g + 8u) * 64u + col] * sw;
                    a1 += wout[(w * 16u + g + 8u) * 64u + col + 1u] * sw;
                }
                *reinterpret_cast<half2 *>(out + (first + g + 8u) * stride_q + head * 128u + out_col) =
                    __floats2half2_rn(a0 * inv_all[1], a1 * inv_all[1]);
            }
        }
        if (pass == 0) __syncthreads();
    }
}

// Four query heads share each staged K/V page across two KV splits (8 warps = 256 threads).
// Double-buffered 32 KiB static shared memory holds two K+V page pairs per split (1 barrier/page)
// and is reused for the fused two-pass FP32 merge (zero global scratch).
// A uniform outer loop keeps all 256 threads aligned at __syncthreads() (no named barriers).
// Preserves the exact split-P arithmetic of paged_gqa_flash while cutting logical KV staging 4x.
// Host checks enforce total_q % 4 == 0 and (total_q / groups) % 4 == 0 so a block never crosses
// a KV-head boundary.
extern "C" __global__ void paged_gqa_flash4(const half *q, const half *k, const half *v,
        const unsigned *pages, const unsigned *rows, unsigned n,
        unsigned groups, unsigned dim, half *out) {
    if (dim != 128u) return;
    constexpr unsigned G = 4u;
    constexpr unsigned S = 2u;
    constexpr unsigned GRP_THR = G * 32u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned h_off = warp & 3u;
    const unsigned s_id = warp >> 2;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned total_q = gridDim.y * G;
    const unsigned head = blockIdx.y * G + h_off;
    const unsigned kv_head = head / (total_q / groups);
    const unsigned first = blockIdx.x * 16u;
    if (first >= n) return;
    const unsigned count = min(16u, n - first);
    const unsigned pos = rows[2u * first + 1u];
    const unsigned *tbl = pages + rows[2u * first];
    const unsigned last = pos + count - 1u;
    const unsigned r0 = min(g, count - 1u);
    const unsigned r1 = min(g + 8u, count - 1u);
    const unsigned end0 = pos + r0;
    const unsigned end1 = pos + r1;
    const unsigned stride_q = total_q * 128u;
    const float q_scale = rsqrtf(128.f) * 1.4426950408889634f;

    __shared__ __align__(16) uint4 smem[S][2][2][16][16];
    unsigned q_reg[16][2];
    flash_load_q_regs(
        q_reg,
        q,
        (first + r0) * stride_q + head * 128u,
        (first + r1) * stride_q + head * 128u,
        t);

    float acc[16][4];
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float m_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_sum[2] = {0.f, 0.f};

    const unsigned ld_r = lane & 15u;
    const unsigned grp_tid = h_off * 32u + lane;
    const unsigned init_base = s_id * 16u;
    if (init_base <= last) {
        const unsigned page = tbl[init_base >> 4] * 16u;
        const unsigned max_r = min(15u, last - init_base);
        flash_load_page_coop<GRP_THR>(smem[s_id][0][0], k, page, max_r, groups, kv_head, grp_tid);
        flash_load_page_coop<GRP_THR>(smem[s_id][0][1], v, page, max_r, groups, kv_head, grp_tid);
    }
    __syncthreads();
    unsigned buf = 0u;
    for (unsigned iter_base = 0u; iter_base <= last; iter_base += S * 16u) {
        const unsigned base = iter_base + s_id * 16u;
        const unsigned next_base = base + S * 16u;
        if (next_base <= last) {
            const unsigned npage = tbl[next_base >> 4] * 16u;
            const unsigned nmax_r = min(15u, last - next_base);
            const unsigned nb = buf ^ 1u;
            flash_load_page_coop<GRP_THR>(smem[s_id][nb][0], k, npage, nmax_r, groups, kv_head, grp_tid);
            flash_load_page_coop<GRP_THR>(smem[s_id][nb][1], v, npage, nmax_r, groups, kv_head, grp_tid);
        }
        if (base <= last) {
            uint4 (*ktile)[16] = smem[s_id][buf][0];
            uint4 (*vtile)[16] = smem[s_id][buf][1];
            float s[2][4] = {};
            #pragma unroll
            for (unsigned ks = 0; ks < 16; ++ks) {
                unsigned b0, b1;
                flash_ldm_x2(b0, b1, &ktile[ld_r][flash_swz(ld_r, ks)]);
                flash_mma(s[0], q_reg[ks], b0);
                flash_mma(s[1], q_reg[ks], b1);
            }
            unsigned p_hi[2][2], p_lo[2][2];
            flash_online_split(acc, m_max, l_sum, s, p_hi, p_lo, base, end0, end1, t, q_scale);
            #pragma unroll
            for (unsigned nt = 0; nt < 16; ++nt) {
                unsigned v0, v1;
                flash_ldm_x2_trans(v0, v1, &vtile[ld_r][flash_swz(ld_r, nt)]);
                float dlo[4] = {};
                flash_mma(dlo, p_lo[0], v0);
                flash_mma(dlo, p_lo[1], v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[nt][i] = fmaf(dlo[i], 1.f / 2048.f, acc[nt][i]);
                flash_mma(acc[nt], p_hi[0], v0);
                flash_mma(acc[nt], p_hi[1], v1);
            }
        }
        buf ^= 1u;
        if (iter_base + S * 16u <= last) __syncthreads();
    }

    __syncthreads();
    float *wmax = reinterpret_cast<float *>(smem);
    float *wsum = wmax + G * S * 16u;
    if (t == 0) {
        wmax[(h_off * S + s_id) * 16u + g] = m_max[0];
        wmax[(h_off * S + s_id) * 16u + g + 8u] = m_max[1];
        wsum[(h_off * S + s_id) * 16u + g] = l_sum[0];
        wsum[(h_off * S + s_id) * 16u + g + 8u] = l_sum[1];
    }
    __syncthreads();
    float scale_w[2][S];
    float inv_all[2];
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const unsigned r = h_off * S * 16u + g + 8u * rh;
        float mall = wmax[r];
        #pragma unroll
        for (unsigned s = 1; s < S; ++s) mall = fmaxf(mall, wmax[r + s * 16u]);
        float lall = 0.f;
        #pragma unroll
        for (unsigned s = 0; s < S; ++s) {
            const float mw = wmax[r + s * 16u];
            const float sw = (mw == -CUDART_INF_F) ? 0.f : flash_exp2(mw - mall);
            scale_w[rh][s] = sw;
            lall += wsum[r + s * 16u] * sw;
        }
        inv_all[rh] = 1.f / lall;
    }
    __syncthreads();

    float *wout = reinterpret_cast<float *>(smem);
    #pragma unroll
    for (unsigned pass = 0; pass < 2; ++pass) {
        const unsigned base_nt = pass * 8u;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned nt = base_nt + j;
            const unsigned col = j * 8u + t * 2u;
            wout[(warp * 16u + g) * 64u + col] = acc[nt][0];
            wout[(warp * 16u + g) * 64u + col + 1u] = acc[nt][1];
            wout[(warp * 16u + g + 8u) * 64u + col] = acc[nt][2];
            wout[(warp * 16u + g + 8u) * 64u + col + 1u] = acc[nt][3];
        }
        __syncthreads();
        for (unsigned j = s_id; j < 8u; j += S) {
            const unsigned col = j * 8u + t * 2u;
            const unsigned out_col = (base_nt + j) * 8u + t * 2u;
            if (g < count) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (unsigned s = 0; s < S; ++s) {
                    const unsigned b = ((s * G + h_off) * 16u + g) * 64u + col;
                    a0 += wout[b] * scale_w[0][s];
                    a1 += wout[b + 1u] * scale_w[0][s];
                }
                *reinterpret_cast<half2 *>(out + (first + g) * stride_q + head * 128u + out_col) =
                    __floats2half2_rn(a0 * inv_all[0], a1 * inv_all[0]);
            }
            if (g + 8u < count) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (unsigned s = 0; s < S; ++s) {
                    const unsigned b = ((s * G + h_off) * 16u + g + 8u) * 64u + col;
                    a0 += wout[b] * scale_w[1][s];
                    a1 += wout[b + 1u] * scale_w[1][s];
                }
                *reinterpret_cast<half2 *>(out + (first + g + 8u) * stride_q + head * 128u + out_col) =
                    __floats2half2_rn(a0 * inv_all[1], a1 * inv_all[1]);
            }
        }
        if (pass == 0) __syncthreads();
    }
}
