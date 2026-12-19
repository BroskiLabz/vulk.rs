// One block owns one ranked row. Q is dense in token-ID order because
// target and draft truncation can retain different IDs in different orders.
static __device__ double residual(Rank key, double peak, double temp, double norm,
                                  const double *q) {
    if (!key) return 0.;
    return fmax(mass(key, peak, temp) / norm - q[~(unsigned)key], 0.);
}

static __device__ unsigned verify_sample(const Rank *keys, const unsigned *meta, double *q,
                                        unsigned vocab, double *sums, unsigned retained,
                                        double peak, double temp, double norm, unsigned chosen) {
    if (!meta[0]) return chosen;
    const unsigned lane = threadIdx.x, id = meta[1];
    q += size_t(meta[0] - 1) * vocab;
    if (id == ~0u) {
        for (unsigned i = lane; i < vocab; i += 256) q[i] = 0.;
        __syncthreads();
        for (unsigned i = lane; i < retained; i += 256) {
            const Rank key = keys[i];
            if (key) q[~(unsigned)key] = mass(key, peak, temp) / norm;
        }
        return chosen;
    }
    // Each retained ID appears at most once. The missing-ID sentinel
    // represents zero target probability, including filtered-out proposals.
    __shared__ unsigned match;
    if (!lane) match = ~0u;
    __syncthreads();
    for (unsigned i = lane; i < retained; i += 256) {
        if (~(unsigned)keys[i] == id) match = i;
    }
    __syncthreads();
    const double draft = q[id];
    if (!(draft > 0.) || !isfinite(draft)) return ~0u;
    if (match != ~0u && __uint_as_float(meta[2]) * draft < mass(keys[match], peak, temp) / norm)
        return match;

    // On rejection sample from normalized max(P-Q,0). Keep the chosen
    // target rank so the public log probability is still computed under P.
    const unsigned span = (retained + 255) / 256;
    const unsigned start = lane * span, end = min(start + span, retained);
    double sum = 0.;
    for (unsigned i = start; i < end; ++i) sum += residual(keys[i], peak, temp, norm, q);
    sums[lane] = sum;
    __syncthreads();
    if (!lane) {
        double total = 0.;
        for (unsigned i = 0; i < 256; ++i) total += sums[i];
        const double threshold = __uint_as_float(meta[3]) * total;
        double acc = 0.;
        unsigned segment = 0;
        while (segment < 255 && acc + sums[segment] <= threshold) acc += sums[segment++];
        match = ~0u;
        for (unsigned i = segment * span; i < min((segment + 1) * span, retained); ++i) {
            acc += residual(keys[i], peak, temp, norm, q);
            if (acc > threshold) {
                match = i;
                break;
            }
        }
    }
    __syncthreads();
    return match;
}
