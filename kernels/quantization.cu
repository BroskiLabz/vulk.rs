// Signed, low-nibble-first INT4. Match host FP16 reconstruction before FP32 GEMM.
template<unsigned Bits>
__device__ __forceinline__ half unpack_weight(unsigned word, half scale) {
    constexpr unsigned sign = 1u << (Bits - 1);
    const int q = int((word & (2 * sign - 1)) ^ sign) - int(sign);
    return __hmul_rn(__int2half_rn(q), scale);
}

// FP16 has unit spacing at 1024. Flipping the sign bit of each two's
// complement code biases it by 2^(Bits-1), so subtracting the same bias
// recovers both signed values exactly before rounding the scale product.
template<unsigned Bits>
__device__ __forceinline__ unsigned weight_pair(unsigned codes, unsigned scale) {
    constexpr unsigned bias = (0x6400u + (1u << (Bits - 1))) * 0x10001u;
    const unsigned pair = Bits == 8 ? __byte_perm(codes, 0, 0x4140)
                                    : (codes & 15) | ((codes & 0xf0) << 12);
    unsigned q, w;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(q) : "r"(pair ^ bias), "r"(bias));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(w) : "r"(q), "r"(scale));
    return w;
}

template<unsigned Bits>
__device__ __forceinline__ uint4 weight_fragment(const unsigned char *data, unsigned offset, half s) {
    const auto words = Bits == 8 ? reinterpret_cast<const uint2 *>(data)[offset]
        : make_uint2(reinterpret_cast<const unsigned *>(data)[offset], 0);
    const unsigned scale = __half_as_ushort(s) * 0x10001u;
    unsigned w[4];
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned word = (k * Bits < 16) ? words.x : words.y;
        w[k] = weight_pair<Bits>(word >> ((k * Bits * 2) % 32), scale);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

extern "C" __global__ void dequantize(const unsigned char *data, const half *scales,
                                      unsigned bits, unsigned shift, unsigned width,
                                      unsigned count, half *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (width % 8 == 0) {
        if (i >= count / 8) return;
        unsigned group = (8 * i) >> shift;
        if (width & ((1u << shift) - 1)) {
            const unsigned row = (8 * i) / width;
            group = row * (1 + ((width - 1) >> shift)) + ((8 * i - row * width) >> shift);
        }
        reinterpret_cast<uint4 *>(out)[i] = bits == 8
            ? weight_fragment<8>(data, i, scales[group])
            : weight_fragment<4>(data, i, scales[group]);
        return;
    }
    if (i >= count) return;
    const unsigned row = i / width, col = i % width;
    const half scale = scales[row * (1 + ((width - 1) >> shift)) + (col >> shift)];
    if (bits == 8) {
        out[i] = unpack_weight<8>(data[i], scale);
    } else {
        const unsigned byte = data[row * ((width + 1) / 2) + col / 2];
        out[i] = unpack_weight<4>(byte >> (4 * (col % 2)), scale);
    }
}

// One warp owns a row. Each lane loads four codes, then reuses those
// reconstructed weights across the current tile without writing to scratch.
template<unsigned Bits, unsigned Tile>
__device__ __forceinline__ void packed_dot(const unsigned char *data, const half *scales,
                                          unsigned shift, unsigned rows, unsigned width, unsigned tokens,
                                          const half *x, half *out) {
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32, first = blockIdx.y * Tile;
    float acc[Tile] = {};
    for (unsigned col = lane * 4; col < width; col += 128) {
        const unsigned offset = (row * width + col) / 4;
        const unsigned word = Bits == 8 ? reinterpret_cast<const unsigned *>(data)[offset]
                                        : reinterpret_cast<const unsigned short *>(data)[offset];
        const unsigned group = row * (1 + ((width - 1) >> shift)) + (col >> shift);
        const unsigned scale = __half_as_ushort(scales[group]) * 0x10001u;
        const unsigned pairs[] = {weight_pair<Bits>(word, scale),
                                  weight_pair<Bits>(word >> (2 * Bits), scale)};
        #pragma unroll
        for (unsigned t = 0; t < Tile; ++t) {
            if (first + t >= tokens) continue;
            const half *a = x + (first + t) * width + col;
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                const half w = __ushort_as_half(pairs[k / 2] >> ((k % 2) * 16));
                acc[t] = fmaf(__half2float(a[k]), __half2float(w), acc[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < Tile; ++t) {
        #pragma unroll
        for (unsigned stride = 16; stride; stride /= 2)
            acc[t] += __shfl_down_sync(0xffffffff, acc[t], stride);
        if (!lane && first + t < tokens)
            out[(first + t) * rows + row] = __float2half_rn(acc[t]);
    }
}

extern "C" __global__ void quantized_product(const unsigned char *data, const half *scales,
                                             unsigned bits, unsigned shift, unsigned rows, unsigned width,
                                             unsigned tokens, const half *x, half *out) {
    if (tokens == 1) {
        if (bits == 8) packed_dot<8, 1>(data, scales, shift, rows, width, tokens, x, out);
        else packed_dot<4, 1>(data, scales, shift, rows, width, tokens, x, out);
    } else {
        if (bits == 8) packed_dot<8, 4>(data, scales, shift, rows, width, tokens, x, out);
        else packed_dot<4, 4>(data, scales, shift, rows, width, tokens, x, out);
    }
}

__device__ __forceinline__ uint4 activation_fragment(const half *x) {
    if (!(reinterpret_cast<unsigned long long>(x) & 15))
        return *reinterpret_cast<const uint4 *>(x);
    // A sliced device view can start at any half, including an odd offset.
    unsigned pairs[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        pairs[i] = __half_as_ushort(x[2 * i]) | (static_cast<unsigned>(__half_as_ushort(x[2 * i + 1])) << 16);
    return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// Each warp covers 32 columns at a time, split into eight contiguous
// elements per lane. Applying the same K permutation to both operands lets
// us use four Turing m16n8k8 instructions without reshuffling the checkpoint.
template<unsigned Bits, unsigned Tiles>
__device__ __forceinline__ void packed_mma(const unsigned char *data, const half *scales,
                                          unsigned shift, unsigned rows, unsigned width,
                                          unsigned tokens, const half *x, half *out) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = min(blockIdx.x * 8 + lane / 4, rows - 1);
    const unsigned first = blockIdx.y * 32 + lane / 4;
    const unsigned groups = 1 + ((width - 1) >> shift);
    float acc[Tiles][4] = {};
    for (unsigned col = warp * 32 + (lane % 4) * 8; col < width; col += 128) {
        const unsigned offset = (row * width + col) / 8;
        const uint4 weights = weight_fragment<Bits>(data, offset, scales[row * groups + (col >> shift)]);
        const unsigned w[] = {weights.x, weights.y, weights.z, weights.w};
        #pragma unroll
        for (unsigned t = 0; t < Tiles; ++t) {
            const unsigned token = first + 16 * t;
            const uint4 a = activation_fragment(x + min(token, tokens - 1) * width + col);
            const uint4 b = activation_fragment(x + min(token + 8, tokens - 1) * width + col);
            const unsigned lo[] = {a.x, a.y, a.z, a.w};
            const unsigned hi[] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                    : "r"(lo[k]), "r"(hi[k]), "r"(w[k]));
        }
    }
    // All warps contribute partial sums. Each then writes one of the four
    // MMA accumulator coordinates, including when its K partition was empty.
    __shared__ float sums[4][Tiles][4][32];
    #pragma unroll
    for (unsigned t = 0; t < Tiles; ++t) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            sums[warp][t][i][lane] = acc[t][i];
    }
    __syncthreads();
    const unsigned n = blockIdx.x * 8 + (lane % 4) * 2 + warp % 2;
    #pragma unroll
    for (unsigned t = 0; t < Tiles; ++t) {
        const unsigned m = first + 16 * t + (warp / 2) * 8;
        float sum = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            sum += sums[i][t][warp][lane];
        if (m < tokens && n < rows)
            out[m * rows + n] = __float2half_rn(sum);
    }
}

extern "C" __global__ void quantized_gemm(const unsigned char *data, const half *scales,
                                          unsigned bits, unsigned shift, unsigned rows,
                                          unsigned width, unsigned tokens, const half *x, half *out) {
    if (tokens <= 16) {
        if (bits == 8) packed_mma<8, 1>(data, scales, shift, rows, width, tokens, x, out);
        else packed_mma<4, 1>(data, scales, shift, rows, width, tokens, x, out);
    } else {
        if (bits == 8) packed_mma<8, 2>(data, scales, shift, rows, width, tokens, x, out);
        else packed_mma<4, 2>(data, scales, shift, rows, width, tokens, x, out);
    }
}
