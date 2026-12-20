// Gather RoPE by absolute position, or hidden states by score row.
extern "C" __global__ void gather_rows(const half *src, const unsigned *indices,
                                        unsigned stride, unsigned width, half *dst) {
    const unsigned row = blockIdx.x;
    const unsigned from = indices[(row + 1) * stride - 1];
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        dst[row * width + i] = src[from * width + i];
}

extern "C" __global__ void scatter_kv(const half *k, const half *v, const unsigned *slots,
                                       unsigned width, half *keys, half *values) {
    const unsigned row = blockIdx.x, slot = slots[row];
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        keys[slot * width + i] = k[row * width + i];
        values[slot * width + i] = v[row * width + i];
    }
}

// One block per KV head. Compare the magnitudes as binary16 encodings so
// nonfinite inputs poison the scale and reach the sampler's invalid-row check.
__device__ void store_kv_pair(half a, half b, unsigned head, signed char *codes, half *scales) {
    const unsigned i = threadIdx.x, width = blockDim.x;
    unsigned peak = max(__half_as_ushort(a) & 0x7fffu, __half_as_ushort(b) & 0x7fffu);
    #pragma unroll
    for (unsigned d = 16; d; d /= 2) peak = max(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (width == 64) {
        __shared__ unsigned peaks[2];
        if (i % 32 == 0) peaks[i / 32] = peak;
        __syncthreads();
        peak = max(peaks[0], peaks[1]);
    }
    // 515.5 is the largest half scale whose product with 127 rounds to finite half.
    const float h = __half2float(__ushort_as_half(peak));
    const half scale = __float2half_rn(peak >= 0x7c00 ? CUDART_NAN_F :
        (peak == 0 ? 1.f : fminf(515.5f, fmaxf(0x1p-24f, h / 127.f))));
    if (i == 0) scales[head] = scale;
    const unsigned at = head * (2 * width) + i;
    const float s = __half2float(scale);
    codes[at] = max(-127, min(127, __float2int_rn(__half2float(a) / s)));
    codes[at + width] = max(-127, min(127, __float2int_rn(__half2float(b) / s)));
}

extern "C" __global__ void quantize_scatter_kv(const half *k, const half *v,
        const unsigned *slots, unsigned width, signed char *keys, signed char *values,
        half *ks, half *vs) {
    const unsigned groups = gridDim.y / 2, group = blockIdx.y % groups;
    const bool key = blockIdx.y < groups;
    const half *src = key ? k : v;
    const unsigned at = blockIdx.x * width + group * 2 * blockDim.x + threadIdx.x;
    store_kv_pair(src[at], src[at + blockDim.x], slots[blockIdx.x] * groups + group,
                  key ? keys : values, key ? ks : vs);
}

extern "C" __global__ void reconstruct_kv(const signed char *codes, const half *scales, half *out) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    out[at] = __hmul(__int2half_rn(codes[at]), scales[blockIdx.x]);
}
