// The packed GEMM writes [tokens, Q | K | V]. Each block owns one head.
// Keep bias and each product rounded to half, exactly as in the split kernels.
__device__ void store_kv_pair(half a, half b, unsigned head, half *dst, half *) {
    const unsigned at = head * (2 * blockDim.x) + threadIdx.x;
    dst[at] = a;
    dst[at + blockDim.x] = b;
}

template <typename T>
__device__ void store_qkv(const half *input, const half *bias, const half *angles,
                          const unsigned *slots, unsigned heads, unsigned groups,
                          half *queries, T *keys, T *values, half *ks, half *vs) {
    const unsigned row = blockIdx.x, head = blockIdx.y, i = threadIdx.x;
    const unsigned half_dim = blockDim.x, dim = 2 * half_dim;
    const unsigned column = head * dim + i;
    const unsigned at = row * gridDim.y * dim + column;
    const half a = __hadd(input[at], bias[column]);
    const half b = __hadd(input[at + half_dim], bias[column + half_dim]);
    const unsigned slot = slots[row];
    const unsigned offset = row * dim + i;
    if (head >= heads + groups) {
        store_kv_pair(a, b, slot * groups + head - heads - groups, values, vs);
        return;
    }
    const half c = angles[offset], s = angles[offset + half_dim];
    const half x = __hsub(__hmul_rn(a, c), __hmul_rn(b, s));
    const half y = __hadd(__hmul_rn(b, c), __hmul_rn(a, s));
    if (head < heads) store_kv_pair(x, y, row * heads + head, queries, nullptr);
    else store_kv_pair(x, y, slot * groups + head - heads, keys, ks);
}

extern "C" __global__ void qkv_store(const half *input, const half *bias, const half *angles,
                                     const unsigned *slots, unsigned heads, unsigned groups,
                                     half *queries, half *keys, half *values) {
    store_qkv(input, bias, angles, slots, heads, groups, queries, keys, values, nullptr, nullptr);
}

extern "C" __global__ void qkv_store_int8(const half *input, const half *bias, const half *angles,
        const unsigned *slots, unsigned heads, unsigned groups, half *queries,
        signed char *keys, signed char *values, half *ks, half *vs) {
    store_qkv(input, bias, angles, slots, heads, groups, queries, keys, values, ks, vs);
}

extern "C" __global__ void gate_up(const half *both, unsigned width, half *out) {
    const unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const unsigned at = blockIdx.x * (2 * width) + i;
    const float g = __half2float(both[at]);
    out[blockIdx.x * width + i] = __hmul(__float2half_rn(g / (1.f + expf(-g))), both[at + width]);
}
