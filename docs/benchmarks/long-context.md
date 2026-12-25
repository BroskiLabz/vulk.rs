# Why Vulk slows down on long prompts

This diagnosis covers Phase 9.1. [Phase 9.2](../phase-9.2.md) tests the proposed changes against this baseline.

**The first priority is the FP16 attention kernel used while reading the prompt.**
At 2,048 input tokens it consumed 84% of the wait for first text on Qwen2.5
0.5B and 77% on 3B. At 3,968 tokens those shares rose to 91% and 87%.
Decoding has a separate problem as the stored history grows. Replacing both
paths with the same kernel would risk losing Vulk's short-request advantage.

## Where the curves cross

We repeated the [single-T4 comparison](llama-cpp.md) with **32 output
tokens in every timed generation** in this table. Each row uses a single
client and the same prompts across modes. Times are median milliseconds to
the first nonempty streamed event. Stream rates exclude the first token.
These runs have profiling disabled.

| Model | Input | Vulk first ms | llama.cpp first ms | Vulk stream tokens/s | llama.cpp stream tokens/s |
|---|---:|---:|---:|---:|---:|
| 0.5B | 128 | 12.6 | 20.9 | 173.1 | 135.7 |
| 0.5B | 512 | 80.6 | 37.8 | 160.9 | 133.2 |
| 0.5B | 1,024 | 247.0 | 68.1 | 147.7 | 130.1 |
| 0.5B | 2,048 | 854.8 | 144.5 | 126.2 | 129.1 |
| 0.5B | 3,968 | 2,961.1 | 307.0 | 100.2 | 127.2 |
| 3B | 128 | 54.0 | 64.7 | 36.4 | 37.3 |
| 3B | 512 | 319.3 | 168.5 | 34.6 | 37.2 |
| 3B | 1,024 | 876.0 | 337.3 | 32.5 | 37.1 |
| 3B | 2,048 | 2,771.9 | 697.3 | 29.2 | 36.9 |
| 3B | 3,968 | 9,101.8 | 1,439.9 | 24.7 | 36.3 |

Both models lose their first-text advantage between 128 and 512 input
tokens. Throughput also depends on how long the answer is. At 512 input
tokens, 0.5B makes up the initial delay by streaming faster. Both servers
finish at about 118 output tokens/s for the 32-token response. On 3B the
stream is already slightly slower at 128. The exact crossover depends on
the workload.

## What the GPU spent time doing

These are **separate profiled runs**. [CUDA events](../../src/cuda/timing.rs)
measure consecutive stream intervals across all layers. For every single-client
trial we verified exactly one direct step per 128 prompt tokens and 31
replays of the decode graph. Consequently the individually timed
[attention stage](../../src/model/qwen2.rs#L799-L822) is entirely prompt
work. The first-text times in this table come from those same runs.

| Model | Input | First ms | Attention ms | Share | Projection groups ms |
|---|---:|---:|---:|---:|---:|
| 0.5B | 128 | 13 | 3 | 24% | 6 |
| 0.5B | 512 | 79 | 45 | 57% | 25 |
| 0.5B | 1,024 | 239 | 173 | 73% | 50 |
| 0.5B | 2,048 | 821 | 690 | 84% | 99 |
| 0.5B | 3,968 | 2,832 | 2,563 | 91% | 191 |
| 3B | 128 | 55 | 11 | 20% | 38 |
| 3B | 512 | 320 | 155 | 48% | 150 |
| 3B | 1,024 | 889 | 569 | 64% | 295 |
| 3B | 2,048 | 2,781 | 2,151 | 77% | 582 |
| 3B | 3,968 | 8,974 | 7,773 | 87% | 1,115 |

Projection groups include QKV, output, gate/up with activation, and down
with residual. The other time includes normalization, position encoding,
KV writes, scoring, sampling, transfers and host work. A stream interval
can include gaps between launches. GPU wait overlaps execution and must
not be added to the GPU totals.

When input doubled from 1,024 to 2,048, projection time grew about 2× and
attention grew **3.98× on 0.5B and 3.78× on 3B**. At 2,048 the sum of
median tokenization, planning and commit counters across the whole request
was below 2 ms on both models. No preemptions, replayed prompt tokens or
prefix hits occurred. This rules out those costs as primary explanations
for the single-client delay in these trials.

## Why the implementation behaves this way

1. **Every prompt query scans its causal history.** The
   [FP16 dispatch](../../src/cuda/ops.rs#L133-L181) launches a block for each
   query row and query head. A normal 128-row prompt chunk gets one
   32-thread warp per block. [The kernel](../../kernels/phase0.cu#L19-L106)
   stages four history positions, then updates a running maximum, softmax
   denominator and value accumulator serially for each position. Every
   dot product includes a warp reduction. This avoids materializing the full
   score matrix, but the four-position loop only stages loads for one query.
2. **There is little explicit reuse between queries.** Each neighboring
   row and each query head mapped to the same KV head independently requests
   much of the same data. There are seven query heads per KV head for
   [0.5B](../../tests/fixtures/0.5B.json) and eight for [3B](../../tests/fixtures/3B.json).
   The existing [four-query path](../../kernels/phase0.cu#L151-L189)
   only applies to INT8 KV with 64-wide heads and a restricted
   [single-sequence layout](../../src/cuda/packed.rs#L108-L119).
   The measurements identify the expensive stage. They do not separate
   cache traffic, instruction throughput and dependency stalls. Hardware
   caches may satisfy repeated reads.
3. **Chunking limits scheduling work per turn.** It preserves the full
   causal history. Reading 2,048 input tokens requires 2,098,176 query-key
   pairs per head per layer, whether scheduled in 8 or 16 chunks.
   Doubling the [prompt chunk](../../src/engine.rs#L57-L81) to 256 reduced
   first-text time from 855 to 797 ms and from 2,772 to 2,434 ms in
   unprofiled trials. Halving the step count left most of the time intact.
4. **The fast decode path cannot hide prompt work.** The
   [graph lookup](../../src/cuda/graph.rs#L19-L32) requires all rows to
   be scored, a power-of-two row count up to 32 and nonzero positions.
   The [forward pass](../../src/model/qwen2.rs#L630-L651) already skips
   vocabulary projection for unscored chunks. Graphs accelerate subsequent
   tokens while long prefills keep using ordinary launches. Turning off
   llama.cpp's Flash Attention increased its 2,048-token first-text time
   from 145 to 276 ms and from 697 to 939 ms. Both still beat Vulk. This
   toggle tests a different backend and cannot by itself explain Vulk's gap.

### Concurrent requests

The [scheduler](../../src/engine/scheduler.rs#L648-L744) puts active
decoders first and can fill the remaining 256-position budget with prompt
rows. On this [split decision](../../src/batch.rs#L75-L77), a mixed
step with more than 32 rows or an early position can lose the eight-warp
path even for a long-history decode row. A streaming client can also wait
for the entire mixed step to finish. These are reasons to benchmark mixed
latency separately. We did not time each individual row.

For eight simultaneous 768-token prompts, profiled 3B recorded a median
35 direct steps and 22 graph replays. Attention in direct steps alone took
2.74 s of 5.38 s per burst. For eight 128-token prompts it was 99 ms of
1.42 s. Mixed-step attention includes some decode, while graph intervals
hide other decode work. These shares use whole-burst wall time.

### Decoding after the prompt

With detailed profiling and graphs disabled, we subtracted the attention
time for one output from that for 32 outputs on each matching prompt and
divided by 31. Median estimates rose from **0.34 to 2.55 ms per token**
on 0.5B and **1.03 to 8.23 ms** on 3B between 128 and 2,048 input tokens.
These are diagnostic estimates. They include timing noise from separate
prefills. In ordinary service the corresponding 3B stream slowed from
36.4 to 29.2 tokens/s.

For a single long-history decode the kernel already splits the scan among
eight warps, but still has only 14 or 16 blocks per layer. More history
means more work per block. A full batch supplies many more independent
blocks, so a split across additional blocks may be worthwhile only for
small batches.

## Two experiments with different implications

### More parallelism in the existing kernel

We tested a disposable FP16 build with **one change**. For a batch of at
least 64 rows containing a position of 256 or later, it used eight warps
per block instead of one. This routes through the existing partial-softmax
merge. No production Rust or CUDA files were changed. The cutoff was
chosen to exclude every 128-in/128-out and shorter workload in the original
comparison. It has not been tuned.

| Model | Clients × input | Normal first ms | Experiment first ms | Reduction | llama.cpp first ms |
|---|---:|---:|---:|---:|---:|
| 0.5B | 1 × 2,048 | 855 | 648 | 24.1% | 145 |
| 0.5B | 1 × 3,968 | 2,961 | 2,218 | 25.1% | 307 |
| 0.5B | 8 × 768 | 723 | 587 | 18.9% | 349 |
| 3B | 1 × 2,048 | 2,772 | 2,097 | 24.4% | 697 |
| 3B | 1 × 3,968 | 9,102 | 6,448 | 29.2% | 1,440 |
| 3B | 8 × 768 | 2,599 | 2,253 | 13.3% | 1,611 |

**Short-prompt check.** With 128 input tokens and 32 outputs, the branch
cannot fire. Batched throughput stayed within 2.2% of the original build.
The table shows aggregate output tokens/s. The original benchmark used
64 outputs at these concurrency levels, so its percentages differ.

| Model | Clients | Normal | Experiment | llama.cpp | Experiment vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 0.5B | 8 | 938.7 | 953.0 | 757.9 | +25.7% |
| 0.5B | 32 | 1,724.0 | 1,761.4 | 1,230.7 | +43.1% |
| 3B | 8 | 187.4 | 187.3 | 182.1 | +2.8% |
| 3B | 32 | 360.8 | 360.4 | 335.8 | +7.3% |

**A short single-client result was unstable.** At 128 in and 32 out on 3B
the experimental build measured 32.8 vs 35.3 tokens/s, down 7.1% on an
unchanged path. We [repeated the original 3B single-client shapes](long-context/repeat.jsonl)
in two opposite build orders, reversing the order of the lengths too.
Each entry below covers three timed requests after a warm-up. Values
are original / experiment.

| Order | 128 → 128 tokens/s | Short median SM MHz | 2,048 → 64 tokens/s | Long GPU J/output |
|---|---:|---:|---:|---:|
| Experiment first, short first | 34.81 / 36.05 | 750 / 900 | 12.79 / 15.17 | 5.30 / 4.47 |
| Original first, long first | 33.11 / 31.66 | 675 / 630 | 12.98 / 15.09 | 5.27 / 4.50 |

The short difference changed sign and tracked clock differences. This is
insufficient evidence to claim either a regression or equivalence. On the
long case the experiment improved throughput by 16–19% and cut GPU energy
per output by about 15% in both orders. Stream speed stayed around 29
tokens/s. The gain came before first text.

**Numerical check.** The parallel reduction changes floating-point order.
We reran the existing Rust test on 78,430 next-token labels per model.
Held-out perplexity changed from 13.42394 to 13.42361 and from 8.16160
to 8.16163. Long-split perplexity changed from 12.44721 to 12.44657 and
from 7.66417 to 7.66462. The largest absolute percentage change was
0.00591%. These are comparisons of perplexity between the [original
log](t4/rustscore.log) and [experimental log](long-context/reduction.log).
Each individual test compares two copies of its own build. Its internal
top-1 agreement and cosine fields say nothing about cross-build agreement.
The counting prompts gave identical answers, so we still need natural
generation, logit and mixed-batch checks before enabling this change.

### Reusing work across queries

We timed the unmodified FP16 CUDA kernel separately against a dense
PyTorch efficient scaled dot-product attention control on the second T4.
Each case used the same randomly generated inputs, nontrivial page map,
two KV heads, suffix-aligned causal mask and 2,048 total positions.
The control includes page gathering, expanding KV heads and producing the
output layout. Numbers are **microseconds for one layer**.

| Head layout | Query rows | One warp | Eight warps | Gather + efficient attention |
|---|---:|---:|---:|---:|
| 14 × 64 | 128 | 3,216 | 2,438 | **226** |
| 16 × 128 | 128 | 5,935 | 4,057 | **345** |
| 14 × 64 | 1 | 536 | **78** | 189 |
| 16 × 128 | 1 | 868 | **121** | 233 |

The dense control was 14–17× faster for **one late prefill chunk**, but
about twice as slow as the current eight-warp decode. It uses extra
scratch memory and different arithmetic. Its latency cannot be multiplied
into a server speedup. The result supports pursuing a separate tiled
prefill path while keeping paged decode. Across 100 cases the largest
absolute deviation from the dense FP32 reference was 0.001132.

For a sense of the remaining work, even a hypothetical 10× reduction
in **all** prefill attention time leaves about 200 ms on 0.5B and 844 ms
on 3B at 2,048 tokens, holding other profiled costs fixed. Compare that
with llama.cpp's 145 ms and 697 ms. After improving attention, measure
the projection groups and launch gaps again.

## Recommended order

1. **Test a narrow FP16 dispatch first.** Keep the existing page format,
   kernels and fallback. Benchmark four and eight warps on eligible long
   prompt chunks. Put the decision near [packed dispatch](../../src/cuda/packed.rs#L108-L119)
   with explicit FP16, shape and history guards. Start with pure prefill.
   The experiment widened an entire mixed batch when one position qualified.
   A production change must account for the other requests in that batch.
2. **Build a tiled FP16 prefill kernel for both 64- and 128-wide heads.**
   Select contiguous query runs within a single sequence, resolve page
   addresses once per tile and reuse K/V across adjacent queries. Evaluate
   sharing across grouped heads and matrix multiply tiles. Keep each row's
   absolute causal endpoint, FP32 softmax state and the existing fallback
   for tails and unsupported layouts. Reuse the [Phase 9.1](../phase-9.1.md)
   checks and [FlashAttention tiling principle](https://arxiv.org/abs/2205.14135).
   Avoid globally expanding the KV cache as the control does.
3. **Keep small-batch long decode separate.** Test two or more history
   partitions per head across blocks, with stable merging of partial maxima,
   sums and weighted values as in [Flash-Decoding](https://pytorch.org/blog/flash-decoding/).
   Include the additional launch, scratch and merge in timings. Keep the
   current decode for short histories and busy batches. If launch shape
   changes with history, extend the [graph key](../../src/cuda/graph.rs#L13-L32)
   or use a guarded uncaptured path. Never replay a graph captured for
   a different partition count.
4. **Tune scheduling last.** Use the existing chunk and gap controls to
   try larger chunks only with sufficient decode slack. Check mixed arrivals,
   p95 first text and inter-token gaps. A global increase risks making
   active streams wait longer. Keep FP16 as the comparison point throughout.

### Proposed acceptance criteria

* Re-run the original four alternating server pairs on the same GPU. Keep
  every previously positive paired throughput ratio above 1.0. Compare to
  a contemporaneous unchanged Vulk as well. Investigate any short-workload
  slowdown above 2% and any p95 first-text or gap regression above 5%.
  Collect more pairs when the margin is small, especially 3B at eight clients.
* Require a repeatable first-text improvement at 2,048 and 3,968 tokens on
  both models. Include 8K and longer prompts, mixed lengths, GPU energy,
  scratch memory and available page capacity before setting a default.
* Run cross-build logits, held-out and long perplexity, ARC and natural
  continuations. Cover page boundaries, noncontiguous tables, chunk tails,
  mixed histories, cancellation, resumed requests and graph transitions.
  Keep INT8, balanced KV and multi-GPU behavior unchanged until tested.

## Evidence and limits

The [CSV](long-context/context.csv) reduces [240 measured bursts](long-context/context.jsonl)
with 1,320 requests, including one-output controls. We used the Phase 9.1
checkout, CUDA 12.8, one Kaggle T4 for all server runs, separate server
starts per configuration, one warm-up per shape, then three trials with
the middle length order reversed. First-text time is the median of three
burst medians. Throughput uses the median burst duration. All paired
prompt hashes, completion hashes and token counts were checked. These are
diagnostics on one machine. Mode order was fixed and GPU clocks varied.
Concurrent kernel and quality checks on the other T4 shared host resources.

The [kernel data](long-context/probe.csv) use nine timed graph replays of
16 calls per shape after warm-up. The isolated probe compiles the same
source in a smaller module. See [reproduction instructions](../../tools/bench/README.md#long-context-diagnosis).
