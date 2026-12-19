// Rows use 12 words: temperature, k, p, repetition, frequency, presence,
// uniform draw, alternatives, history offset, prompt, generated, banned counts.
using Rank = unsigned long long;
static __device__ Rank pack_score(float x, unsigned id) {
    unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
    bits = x < 0 ? ~bits : bits ^ 0x80000000u;
    return ((Rank)bits << 32) | ~id;
}

// Zero denotes a masked entry. All ones propagates a nonfinite legal score.
static __device__ Rank best_in_block(Rank x) {
    __shared__ Rank winners[8];
    const unsigned t = threadIdx.x;
    for (unsigned d = 16; d; d >>= 1) x = max(x, __shfl_down_sync(0xffffffff, x, d));
    if ((t & 31) == 0) winners[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < 8 ? winners[t] : 0;
        for (unsigned d = 16; d; d >>= 1) x = max(x, __shfl_down_sync(0xffffffff, x, d));
    }
    return x;
}

extern "C" __global__ void greedy_tiles(const half *logits, const unsigned char *legal,
                                        unsigned vocab, Rank *tiles) {
    Rank winner = 0;
    for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < vocab; i += gridDim.x * 256) {
        if (legal[i]) {
            float x = __half2float(logits[size_t(blockIdx.y) * vocab + i]);
            winner = isfinite(x) ? max(winner, pack_score(x, i)) : ~0ull;
        }
    }
    winner = best_in_block(winner);
    if (!threadIdx.x) tiles[blockIdx.y * gridDim.x + blockIdx.x] = winner;
}

extern "C" __global__ void greedy_finish(const Rank *tiles, unsigned count, unsigned *out) {
    Rank x = threadIdx.x < count ? tiles[blockIdx.x * count + threadIdx.x] : 0;
    x = best_in_block(x);
    if (!threadIdx.x) out[blockIdx.x] = x == ~0ull ? ~0u : ~(unsigned)x;
}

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
        key = pack_score(x,i);
    }
    if (p[1] == 1) {
        key = best_in_block(key);
        if (!t) keys[r * pitch + i] = key;
        return;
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

static __device__ unsigned verify_sample(const Rank *, const unsigned *, double *, unsigned,
                                         double *, unsigned, double, double, double, unsigned);

// Each thread owns a consecutive part of the distribution. Only the two
// threshold-crossing segments require a second pass.
template <bool Speculative>
static __device__ void sample_row(const Rank *keys, const unsigned *params,
                                         const unsigned *bad, unsigned pitch, unsigned *results,
                                         unsigned words, const unsigned *meta, double *q, unsigned vocab) {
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
    unsigned selected = chosen;
    if (Speculative) {
        selected = verify_sample(keys, meta + 4 * r, q, vocab, sums, retained, peak, temp, denom, chosen);
    }
    if (t <= p[7]) {
        unsigned i = t ? t - 1 : selected;
        Rank key = i < retained ? keys[i] : 0;
        out[2 * t] = ~(unsigned)key;
        if (words > 1)
            out[2 * t + 1] = __float_as_uint(
                key ? (float)(((double)rank_value(key) - peak) / temp - log(denom)) : 0.f);
    }
}

extern "C" __global__ void sample_ranked(const Rank *keys, const unsigned *params,
                                         const unsigned *bad, unsigned pitch, unsigned *results,
                                         unsigned words) {
    sample_row<false>(keys, params, bad, pitch, results, words, nullptr, nullptr, 0);
}

extern "C" __global__ void sample_speculative(const Rank *keys, const unsigned *params,
                                              const unsigned *bad, unsigned pitch, unsigned *results,
                                              unsigned words, const unsigned *meta, double *q, unsigned vocab) {
    sample_row<true>(keys, params, bad, pitch, results, words, meta, q, vocab);
}
