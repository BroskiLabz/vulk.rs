// The packed GEMM writes [tokens, Q | K | V]. Each block owns one head.
// Keep bias and each product rounded to half, exactly as in the split kernels.
extern "C" __global__ void qkv_store(const half *input, const half *bias, const half *angles,
                                     const unsigned *slots, unsigned heads, unsigned groups,
                                     half *queries, half *keys, half *values) {
    const unsigned row = blockIdx.x, head = blockIdx.y, i = threadIdx.x;
    const unsigned half_dim = blockDim.x, dim = 2 * half_dim;
    const unsigned column = head * dim + i;
    const unsigned at = row * gridDim.y * dim + column;
    const half a = __hadd(input[at], bias[column]);
    const half b = __hadd(input[at + half_dim], bias[column + half_dim]);
    const unsigned slot = slots[row];
    const unsigned offset = row * dim + i;
    if (head >= heads + groups) {
        const unsigned to = (slot * groups + head - heads - groups) * dim + i;
        values[to] = a;
        values[to + half_dim] = b;
        return;
    }
    half *dst = head < heads ? queries + row * heads * dim + column
                             : keys + (slot * groups + head - heads) * dim + i;
    const half c = angles[offset], s = angles[offset + half_dim];
    dst[0] = __hsub(__hmul_rn(a, c), __hmul_rn(b, s));
    dst[half_dim] = __hadd(__hmul_rn(b, c), __hmul_rn(a, s));
}

extern "C" __global__ void gate_up(const half *both, unsigned width, half *out) {
    const unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const unsigned at = blockIdx.x * (2 * width) + i;
    const float g = __half2float(both[at]);
    out[blockIdx.x * width + i] = __hmul(__float2half_rn(g / (1.f + expf(-g))), both[at + width]);
}
