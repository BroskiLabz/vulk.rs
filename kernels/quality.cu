// Test-only teacher-forced metrics. Reuse the sampler's stable score ordering.
extern "C" __global__ void quality_rows(const half *ref, const half *candidate,
        const unsigned *labels, unsigned vocab, double *out) {
    const unsigned t = threadIdx.x, row = blockIdx.x;
    ref += size_t(row) * vocab;
    candidate += size_t(row) * vocab;
    Rank x = 0, y = 0;
    for (unsigned i = t; i < vocab; i += 256) {
        x = max(x, pack_score(__half2float(ref[i]), i));
        y = max(y, pack_score(__half2float(candidate[i]), i));
    }
    __shared__ double a, b, parts[6][256];
    __shared__ unsigned first;
    x = best_in_block(x);
    if (!t) {
        a = rank_value(x);
        first = (unsigned)x;
    }
    __syncthreads();
    y = best_in_block(y);
    if (!t) b = rank_value(y);
    __syncthreads();

    double sums[6] = {};
    for (unsigned i = t; i < vocab; i += 256) {
        const double p = __half2float(ref[i]), q = __half2float(candidate[i]);
        const double u = p - a, v = q - b, e = exp(u);
        sums[0] += e;
        sums[1] += exp(v);
        sums[2] += e * (u - v);
        sums[3] += p * p;
        sums[4] += p * q;
        sums[5] += q * q;
    }
    for (int j = 0; j < 6; ++j) parts[j][t] = sums[j];
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (t < stride)
            for (int j = 0; j < 6; ++j) parts[j][t] += parts[j][t + stride];
        __syncthreads();
    }
    if (!t) {
        const unsigned id = labels[row];
        const double z = log(parts[0][0]), w = log(parts[1][0]);
        out += row * 5;
        out[0] = a - __half2float(ref[id]) + z;
        out[1] = b - __half2float(candidate[id]) + w;
        out[2] = first == (unsigned)y;
        out[3] = parts[4][0] / sqrt(parts[3][0] * parts[5][0]);
        out[4] = parts[2][0] / parts[0][0] + w - z;
    }
}
