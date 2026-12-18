#include <cuda_fp16.h>

extern "C" __global__ void embedding(const unsigned *ids, const half *weights,
                                     unsigned vocab, unsigned width, half *out) {
    const unsigned row = blockIdx.x;
    if (ids[row] >= vocab) return;
    const size_t offset = size_t(ids[row]) * width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        out[row * width + i] = weights[offset + i];
}

// One block per token. Round the normalized activation before scaling, like Qwen2.
static __device__ void normalize(const half *x, const half *weight, unsigned width,
                                 float epsilon, half *out) {
    __shared__ float sums[256];
    const unsigned lane = threadIdx.x, start = blockIdx.x * width;
    float total = 0.f;
    for (unsigned i = lane; i < width; i += blockDim.x) {
        const float value = __half2float(x[start + i]);
        total += value * value;
    }
    sums[lane] = total;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(sums[0] / width + epsilon);
    for (unsigned i = lane; i < width; i += blockDim.x)
        out[start + i] = __hmul(__float2half_rn(__half2float(x[start + i]) * scale), weight[i]);
}

extern "C" __global__ void rms_norm(const half *x, const half *weight, unsigned width,
                                    float epsilon, half *out) {
    normalize(x, weight, width, epsilon, out);
}

extern "C" __global__ void residual_norm(half *x, const half *y, const half *weight, unsigned width,
                                         float epsilon, half *out) {
    const unsigned start = blockIdx.x * width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        x[start + i] = __hadd(x[start + i], y[start + i]);
    normalize(x, weight, width, epsilon, out);
}

// The addend is either one bias row or a full residual.
extern "C" __global__ void add_rows(half *x, const half *y, unsigned width, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = __hadd(x[i], y[i % width]);
}

// A block owns a head. Each thread rotates a pair across the two halves.
extern "C" __global__ void rotary(half *x, const half *table) {
    const unsigned lane = threadIdx.x, half_dim = blockDim.x;
    const unsigned pair = (blockIdx.x * gridDim.y + blockIdx.y) * 2 * half_dim + lane;
    const unsigned offset = blockIdx.x * 2 * half_dim + lane;
    const half a = x[pair], b = x[pair + half_dim];
    const half c = table[offset], s = table[offset + half_dim];
    x[pair] = __hsub(__hmul_rn(a, c), __hmul_rn(b, s));
    x[pair + half_dim] = __hadd(__hmul_rn(b, c), __hmul_rn(a, s));
}

extern "C" __global__ void swiglu(half *gate, const half *up, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = __half2float(gate[i]);
        const half silu = __float2half_rn(g / (1.f + expf(-g)));
        gate[i] = __hmul(silu, up[i]);
    }
}

extern "C" __global__ void cast_half(const float *x, half *out, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(x[i]);
}
