// Rows use 12 words: temperature, k, p, repetition, frequency, presence,
// uniform draw, alternatives, history offset, prompt, generated, banned counts.
using Rank = unsigned long long;
static __device__ float rank_value(Rank key) {
    unsigned hi = key >> 32;
    return __uint_as_float(hi & 0x80000000u ? hi ^ 0x80000000u : ~hi);
}

extern "C" __global__ void token_counts(const unsigned *params, const unsigned *history,
                                        unsigned *counts, unsigned pitch) {
    const unsigned row = blockIdx.x;
    const unsigned *p = params + 12 * row;
    unsigned *out = counts + row * pitch;
    for (unsigned i = threadIdx.x; i < p[9] + p[10] + p[11]; i += 256) {
        unsigned *slot = out + history[p[8] + i];
        if (i < p[9])
            atomicOr(slot, 1u << 16);
        else if (i < p[9] + p[10])
            atomicAdd(slot, 1u);
        else
            atomicOr(slot, 1u << 17);
    }
}

// Each tile sorts in shared memory. A zero key sorts behind every finite logit.
extern "C" __global__ void rank_tiles(const half *logits, const unsigned char *legal,
                                      const unsigned *params, const unsigned *counts,
                                      unsigned vocab, unsigned pitch, Rank *keys, unsigned *bad) {
    __shared__ Rank tile[256];
    unsigned r = blockIdx.y, t = threadIdx.x, i = blockIdx.x * 256 + t;
    const unsigned *p = params + r * 12;
    unsigned flags = counts[r * pitch + i], n = flags & 65535u;
    Rank key = 0;
    if (i < vocab && legal[i] && !(flags & (1u << 17))) {
        float x = __half2float(logits[r * vocab + i]);
        float penalty = __uint_as_float(p[3]);
        if (flags) x = x > 0 ? x / penalty : x * penalty;
        if (n) x -= __fadd_rn(__fmul_rn(__uint_as_float(p[4]), (float)n), __uint_as_float(p[5]));
        if (!isfinite(x)) atomicExch(bad + r, 1u);
        unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
        bits = x < 0 ? ~bits : bits ^ 0x80000000u;
        key = ((Rank)bits << 32) | ~i;
    }
    tile[t] = key;
    __syncthreads();
    for (unsigned size = 2; size <= 256; size *= 2) {
        for (unsigned d = size / 2; d; d /= 2) {
            unsigned other = t ^ d;
            if (t < other) {
                Rank a = tile[t], b = tile[other];
                if ((t & size) ? a > b : a < b) {
                    tile[t] = b;
                    tile[other] = a;
                }
            }
            __syncthreads();
        }
    }
    keys[r * pitch + i] = tile[t];
}

// Find the partition of the two runs before each requested output rank.
// Truncating a run to k is exact since no lower element can enter the global top k.
extern "C" __global__ void merge_ranks(const Rank *input, Rank *output, const unsigned *params,
                                       unsigned pitch, unsigned width, unsigned stride) {
    const unsigned r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    const unsigned base = (j / stride) * 2 * width, k = j % stride;
    const unsigned keep = params[12 * r + 1];
    if (base >= pitch || k >= keep || base + k >= pitch) return;
    const Rank *a = input + r * pitch + base;
    unsigned na = min(min(width, pitch - base), keep);
    unsigned nb = pitch - base > width ? min(min(width, pitch - base - width), keep) : 0;
    unsigned lo = k > nb ? k - nb : 0, hi = min(k, na);
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (a[mid] >= a[width + k - mid - 1])
            lo = mid + 1;
        else
            hi = mid;
    }
    Rank left = lo < na ? a[lo] : 0, right = k - lo < nb ? a[width + k - lo] : 0;
    output[r * pitch + base + k] = left > right ? left : right;
}

static __device__ double mass(Rank key, double peak, double temp) {
    return key ? exp(((double)rank_value(key) - peak) / temp) : 0.;
}

// Each thread owns a consecutive part of the distribution. Only the two
// threshold-crossing segments require a second pass.
extern "C" __global__ void sample_ranked(const Rank *keys, const unsigned *params,
                                         const unsigned *bad, unsigned pitch, unsigned *results,
                                         unsigned words) {
    const unsigned t = threadIdx.x, r = blockIdx.x;
    keys += r * pitch;
    const unsigned *p = params + 12 * r;
    unsigned *out = results + words * r;
    if (bad[r] || !keys[0]) {
        if (!t) out[0] = ~0u;
        return;
    }
    const unsigned k = p[1], span = (k + 255) / 256, start = t * span, end = min(k, start + span);
    double temp = __uint_as_float(p[0]), peak = rank_value(keys[0]);
    __shared__ double sums[256], denom;
    __shared__ unsigned chosen, retained;
    double local = 0.;
    for (unsigned i = start; i < end; i++)
        local += mass(keys[i], peak, temp);
    sums[t] = local;
    __syncthreads();
    if (!t) {
        double total = 0.;
        for (unsigned i = 0; i < 256; i++)
            total += sums[i];
        retained = k;
        denom = total;
        for (int phase = 0; phase < 2; phase++) {
            double threshold = denom * __uint_as_float(p[phase ? 6 : 2]);
            if (!phase && p[2] == __float_as_uint(1.f)) continue;
            double acc = 0.;
            unsigned segment = 0;
            while (segment < 255 &&
                   (phase ? acc + sums[segment] <= threshold : acc + sums[segment] < threshold))
                acc += sums[segment++];
            unsigned i = segment * span;
            for (; i < min(retained, (segment + 1) * span); i++) {
                acc += mass(keys[i], peak, temp);
                if (phase ? acc > threshold : acc >= threshold) break;
            }
            if (!phase) {
                retained = min(i + 1, k);
                denom = acc;
            } else
                chosen = min(i, retained - 1);
        }
    }
    __syncthreads();
    if (t <= p[7]) {
        unsigned i = t ? t - 1 : chosen;
        Rank key = i < retained ? keys[i] : 0;
        out[2 * t] = ~(unsigned)key;
        out[2 * t + 1] = __float_as_uint(
            key ? (float)(((double)rank_value(key) - peak) / temp - log(denom)) : 0.f);
    }
}
