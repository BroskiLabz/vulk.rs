#include <cuda_fp16.h>
#include <math_constants.h>

// One block per score row. Ignore holes in the tokenizer and padded embedding rows.
// A nonfinite legal score invalidates just this row. Its sentinel is outside the vocabulary.
extern "C" __global__ void greedy(const half *logits, const unsigned char *legal,
                                  unsigned count, unsigned *result) {
    logits += size_t(blockIdx.x) * count;
    result += blockIdx.x;
    __shared__ float scores[256];
    __shared__ unsigned ids[256];
    const unsigned lane = threadIdx.x;
    float best = -CUDART_INF_F;
    unsigned id = count;
    bool invalid = false;
    for (unsigned i = lane; i < count; i += blockDim.x) {
        if (!legal[i]) continue;
        const float score = __half2float(logits[i]);
        invalid |= !isfinite(score);
        if (score > best) {
            id = i;
            best = score;
        }
    }
    scores[lane] = best;
    ids[lane] = id;
    if (__syncthreads_or(invalid)) {
        if (lane == 0) *result = count;
        return;
    }
    for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) {
            const unsigned j = lane + stride;
            if (scores[j] > scores[lane] ||
                (scores[j] == scores[lane] && ids[j] < ids[lane])) {
                scores[lane] = scores[j];
                ids[lane] = ids[j];
            }
        }
        __syncthreads();
    }
    if (lane == 0) *result = ids[0];
}
