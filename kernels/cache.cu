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
