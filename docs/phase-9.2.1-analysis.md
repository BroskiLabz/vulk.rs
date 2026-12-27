# Phase 9.2.1 · Why three T4 targets remain open

**Keep Phase 10 on hold.** The strongest result is a repeatable improvement
in 3B prompt processing. The most important uncertainty is how much of
each generated token's time is spent scanning history versus reading
weights. The next measurement should separate those two costs inside
the single-row CUDA graph. In parallel, focus prefill experiments on
the final 15 chunks of the 3,968-token prompt.

This analysis uses the frozen [Phase 9.2.1 candidate](phase-9.2.1.md),
the [raw archive](phase-9.2.1/runs.zip) and the separate kernel profiles.
It introduces no engine changes or new GPU timings. I reproduced the
five release and confirmation tables from all 108 invocations and
checked the [legacy comparison](phase-9.2.1/legacy.csv). The [derived
pair table](phase-9.2.1/diagnosis.csv) makes the calculations below
inspectable. Times are in milliseconds unless indicated otherwise.

## 1. What failed and by how much

One client generates 32 tokens greedily with FP16 weights and KV.
First text is the first nonempty streaming event. The other 31 events
determine the rate. Both prompt lengths used the expected number of
direct prompt steps (16 and 31) and exactly 31 graph replays. The
[reducer](../tools/bench/recovery.py#L294-L329) checks fixed prompts and
responses against the 9.2 control. The [context checks](../tools/bench/context_summary.py#L12-L54)
reject changed counts, reuse, failures, preemptions and prompt replay.

| 3B measurement | Main run, 8 pairs | Fresh T4, 4 pairs | Required | Time to recover in main run |
|---|---:|---:|---:|---:|
| First text at 2,048 | 1,338.59 | 1,332.71 | ≤1,344.89 | 6.30 to spare |
| First text at 3,968 | 3,579.52 | 3,577.50 | ≤3,499.50 | **80.02 per prompt** |
| Stream at 2,048 | 33.156 tokens/s | 33.294 | ≥34 | **0.749 per step** |
| Stream at 3,968 | 30.567 tokens/s | 30.697 | ≥32 | **1.465 per step** |

The [historical ceilings](phase-9.2/context.csv) stay fixed. For streaming,
subtract the allowed step time from 1,000 divided by the reported rate.
The budgets are 29.412 and 31.250 ms. The reductions required are 2.48%
and 4.48% of today's step time. First text needs 2.24% less wall time.
For a complete 3,968 → 32 request this adds up to about **125 ms** to
recover across prompt and generation. Savings in one phase cannot
substitute for a failure in the other.

### Why the first screen looked better

The [three-trial screen](phase-9.2.1/screen.csv) cleared the two stream
floors by just 0.30 tokens/s each. It swept prompt lengths 128 through
3,968. In the sustained run each fresh process served 128 → 128 and
2,048 → 64 bursts before the context trials. The first-text time at
3,968 increased by 201 ms between screen and main run. The screen's
121 ms cushion could not absorb this. Building integration tests also
changed which same-source binary occupied the server path during early
screening. Only the two controlled runs have matching per-invocation
binary hashes throughout. Treat the screen as exploratory.

Three checks distinguish a persistent shortfall from bad luck.

- **Every main trial missed.** Among 24 timed requests at each length,
  zero cleared either stream floor and zero reached first text in time
  at 3,968. The fresh card had individual passes, including one request
  that cleared both 3,968 limits. Neither session's medians passed.
- **No single invocation explains the misses.** Dropping any one of the
  eight candidate invocations gives 3,566–3,593 ms at 3,968 and
  32.79–33.52 and 30.42–30.71 tokens/s respectively. The 2,048
  first-text median still passes in every such calculation. All runs
  remain in the official result.
- **The cost recurs across the stream.** Recomputing each request's mean
  gap after omitting its largest pause, then repeating the official
  median procedure, gives 33.22 and 30.59 tokens/s. Even removing the
  three slowest gaps per request only gives 33.28 and 30.64. This is a
  sensitivity check. The actual score uses every event.

### Order and temperature matter, with limited causal evidence

As the [9.1 replication](phase-9.1/t4-fp16.md) warned, adjacent
workloads can change the result. In the main run the following split
by relative order gives four candidate invocations per row.

| Candidate order | 2,048 first | 2,048 stream | 3,968 first | 3,968 stream | Earlier 2,048 → 64 step |
|---|---:|---:|---:|---:|---:|
| Before llama.cpp | 1,344.93 | 32.38 | 3,601.46 | 30.35 | 30.09 |
| After llama.cpp | 1,331.95 | 33.58 | 3,564.10 | 30.80 | 31.65 |

The earlier 64-output case moves in the opposite direction. The first
and third context trials also differ. At 3,968 their median first-text
times are 3,604 and 3,549 ms and step times are 32.99 and 32.32 ms.
The schedule changes both trial position and prompt. Only four of
six possible server permutations occur. This design balances both
pairwise orders but does not isolate a predecessor effect. The fresh
session did not reproduce the 3,968 order ranking.

The [power sampler](../tools/bench/compare.py#L340-L417) covers the
preceding throughput bursts. The [context loop](../tools/bench/recovery.py#L65-L86)
does not collect continuous clocks or power. A temperature immediately
before a trial cannot establish throttling during the trial. In the
next run, capture clock, temperature, power, performance-limit reasons
where exposed, and timestamps **during** warm-ups and target requests.
Use the same sampling cost on both builds. Keep the original schedule
for acceptance and rotate all six permutations with fixed prompts in
a separate diagnostic. Keep slow observations.

## 2. First text at 3,968 · optimize the expensive suffix

The main run improved first text in **8/8 pairs at each length**.
The paired median savings were 153 ms at 2,048 and 580 ms at 3,968.
These are medians of differences, so they differ from subtracting two
independent medians. At 3,968 the paired savings ranged from 545 to
640 ms. This is a real improvement with insufficient margin.

The [two profiled orders](phase-9.2.1/stages.csv) isolate the largest
remaining cost. CUDA event groups are medians measured separately.

| Candidate, 3B | Prompt attention | Four projection groups | First text | Attention share |
|---|---:|---:|---:|---:|
| 2,048 | 710–712 | 615–617 | 1,374–1,379 | about 52% |
| 3,968 | 2,385–2,390 | 1,172–1,175 | 3,647–3,655 | about 65% |

Input length rises 1.94×, the number of causal query/key pairs rises
3.75×, and measured attention rises about 3.36×. Attention explains
about 74% of the extra profiled wait. It already saved 533–633 ms
relative to 9.2. The [projection-only experiment](phase-9.2.1/ablation.csv)
did not establish a sustained advantage for cuBLAS algorithms 14 and 7.
On the two hottest 3,968 invocations, gate/up plus down took 1,007.1 ms
with the override and 1,004.2 ms with the default. Use default cuBLAS as
the next experimental baseline and retain the frozen candidate as a
control. Recheck quality after any dispatch change.

### Where another 80–155 ms could come from

The [Rust dispatch](../src/cuda/attention.rs#L4-L24) enables tiling
after the first two 128-row prompt chunks for a single fresh prompt.
Each [CUDA block](../kernels/prefill.cu#L19-L92) serves up to eight
queries from one head. It stages 16 keys and values and synchronizes
twice per page. The stable-maximum branch skips rescaling. Every valid
dot product and the ordered value updates still execute.

For this shape the 496 groups of eight queries reach pages 1, 1, 2, 2,
… 248, 248. Excluding the two untiled chunks leaves 61,480 page visits
per head per layer. The final 15 chunks alone account for 45,240
visits, or 73.6%. Summing the width-128 tile times for chunk endpoints
2,176 through 3,968 and multiplying by 36 layers gives **1,554 ms on
[shuffled pages](phase-9.2.1/shuffled.csv) and 1,560 ms on
[contiguous pages](phase-9.2.1/contiguous.csv)**. Both represent about
73% of tiled probe time. Page compaction is a weak first bet.

- A 5.2% cut to that isolated suffix would cover the main median gap
  if fully realized in the service. **Target 10%**, about 155 ms.
  This would put the main median near 3,424 ms and cover the slowest
  observed 3,629 ms confirmation invocation. These are estimates.
- First test a width-128 mapping that schedules the eight query heads
  sharing each KV head near one another for the same query tile. Keep
  each head's arithmetic private. Reorder independent blocks only.
  Measure L2 traffic and full prompt time. Block indices alone do not
  guarantee physical co-residency.
- If the dominant stalls are shared-memory barriers or dependency
  chains, separately test staging the next page while finishing the
  current page. Check register usage, spills, resident blocks and both
  synchronization points. Reject a faster final tile if the sum over
  all chunks regresses. The earlier lower-register wave and key
  repacking experiments had weak results.

Use an eligibility check on the measured 3B shape and long history,
initially at or above 2,048 previous positions. Keep the short path,
mixed tiles, 0.5B, causal last page, FP32 reduction tree and FP16 output
unchanged. Score every 128-row step. A suffix-only change leaves the
fragile 2,048 first-text pass dependent on the common path.

## 3. Streaming · separate the fixed cost and the history cost

[Batch upload](../src/cuda/packed.rs#L110-L130) sets the attention
plan. The [graph key](../src/cuda/graph.rs#L14-L34) includes row
count, split mode and partition count. Both target contexts replay the
same graph shape. The [forward pass](../src/model/qwen2.rs#L518-L655)
contains embedding, all 36 layers, gathering and the vocabulary
projection. A graph event measures that combined work. The individual
projection fields in the profile primarily describe direct prefill.
They cannot be used as per-layer decode measurements.

| Input | Allowed step | Main step | Profiled graph, 9.2.1 | Median service minus graph in paired requests |
|---|---:|---:|---:|---:|
| 2,048 | 29.412 | 30.161 | 31.52–33.03 | 0.111 |
| 3,968 | 31.250 | 32.715 | 32.81–33.92 | 0.110 |

Every one of the 12 candidate target requests in the [separate
profile](phase-9.2.1/stages.jsonl) exceeded its step budget inside
the graph alone. The residual is a difference of timing windows and
can include overlap. Even recovering its full magnitude would be
insufficient. The 3,968 graph comparison reverses with order, from
1.16 ms slower to 1.15 ms faster. Use these profiles to locate work,
not to claim a stable kernel speedup.

### Progress inside decode is much smaller than the prefill win

The main paired median reduction in step time was **0.048 ms at 2,048
(4/8 wins)** and **0.381 ms at 3,968 (7/8 wins)**. The fresh block
gave 0.133 ms (2/4) and 0.318 ms (3/4). In the separate 2,048 → 64
workload, the candidate's paired median step was **0.406 ms slower**
in the main run and **0.476 ms slower** in confirmation. Earlier
first text still lifted total main throughput 3.93%. The main p95 gap
grew from 32.00 to 33.37 ms, close to the 5% regression limit.
Any decode fix needs to help the longer generation too.

At 128 → 128 the candidate takes about 27.73 ms per streamed token.
That workload uses a different attention route and is a rough reference
for base cost. Within the same invocation, extending the target from
2,048 to 3,968 adds a median 2.46 ms per step. This motivates measuring
both history-dependent work and the dense work repeated at every length.

### How much can the scan recover?

The [ordered kernel](../kernels/phase0.cu#L198-L301) launches 16 heads
× eight logical partitions for one 3B row. Each partition advances
by 128 positions per round, issuing 16 samples eight positions apart.
The [second launch](../src/cuda/ops.rs#L173-L210) merges the eight
FP32 records in a fixed order. The probes use the actual 31 decode
endpoints at each length, including the current token.

| Shuffled page medians | Scan per layer | Merge per layer | Scan × 36 | Scan cut needed alone |
|---|---:|---:|---:|---:|
| 2,049–2,079 | 42.94 µs | 5.36 µs | 1.546 ms | 48.5% |
| 3,969–3,999 | 83.23 µs | 6.14 µs | 2.996 ms | 48.9% |

The contiguous equivalents are 46.08 and 86.45 µs for the scan.
Eliminating the entire merge would save only about 0.19 and 0.22 ms.
At the midpoint of each range the padded slots are about 5.4% and
2.8% of the valid history, respectively. A last-round-only fix has a
small addressable fraction. These are probe estimates, not a
subtraction from the captured graph.

**First scan experiment.** Keep eight partitions, the same dot-product
tree, ordered accumulation and merge. Separate complete 128-position
rounds from the one guarded tail. In full rounds, derive offsets from
the partition and paired page indices without repeated clamping. Check
compiled code first in case the compiler already did this. Then test
a separate two-query-head variant sharing loads for one KV head only
if counters show material read pressure. It halves independent blocks
if implemented naively. Reject it if lower parallelism outweighs reuse.
Test the whole graph for both lengths. The prior speculative loads,
larger rounds and separate score pass did not establish a reliable win.

### The common per-token budget

From the [pinned Qwen config](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/aa8e72537993ba99e69dfaafa59ed015b17504d1/config.json),
one FP16 traversal of the dense matrices represents 6.171 GB. Of
this, gate/up and down represent 4.870 GB, about 79%, and the
[tied output head](../src/model/qwen2.rs#L208-L239) represents 0.622 GB.
The estimate is twice the parameter count of
`36 × [2048 × 2560 + 2048² + 3 × 2048 × 11008] + 2048 × 151936`.
At a nominal 320 GB/s from the [T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/),
the streaming equivalent is 19.3 ms. The actual rate depends on cache,
access pattern and concurrent instructions. This calculation cannot
assign the rest of graph time to attention or prove a bandwidth limit.

Unique FP16 K and V payload across all layers at 2,064 and 3,984
positions is 76 and 147 MB respectively. The current grid requests
that vector data for eight query heads per KV head. The resulting
logical volume is much larger than the unique payload, but cache hits
can satisfy repeated requests. Measure DRAM bytes and L2 hits before
trading parallelism for sharing.

**First dense experiment.** Time one-row gate/up, down, output, QKV and
vocabulary operations with representative resident weights and in their
real sequence. Test a contiguous FP16 load layout that preserves the
existing FP32 accumulation order, one shape at a time. Check the
generated instructions and actual achieved bandwidth. The [prior
projection trials](phase-9.2.1/experiments.txt#L516-L620) show why an
isolated victory is insufficient. A wider reduction changed 39/22,016
gate/up outputs and 257/151,936 vocabulary outputs. Ordered variants
could look faster on the head alone without a repeatable HTTP gain.
Keep the full vocabulary, exact token ordering, FP16 KV and all sampling
semantics. Do not deploy a changed reduction on the strength of top-1
alone.

### A testable combined budget

Subtract the assumed fraction of the isolated scan time from the
measured step deficit. If these gains transfer additively, the
remainder has to come from work common to every step.

| Assumed scan reduction | Fixed saving still needed at 2,048 | Fixed saving still needed at 3,968 |
|---:|---:|---:|
| 0% | 0.749 ms | 1.465 ms |
| 20% | 0.440 ms | 0.866 ms |
| 25% | 0.363 ms | 0.716 ms |
| 30% | 0.285 ms | 0.566 ms |

**Aim to save 1.00 ms from common work plus 30% of the scan.**
One allocation is 0.75 ms over the 36 layers (20.8 µs per
layer) and 0.25 ms on the output head. Apply the hypothetical savings
to each archived candidate invocation, convert back to tokens/s and
take the median again. The resulting main rates would be **34.85 and
32.45**. The fresh block would give **35.00 and 32.60**. Only 6/8
and 8/8 main invocations would pass individually, and 3/4 at each
length in confirmation. This is a sizing exercise, not a prediction.
If the scan saves less, use the table to decide whether dense work can
plausibly cover the remaining time before funding a full run.

## 4. Protect the llama.cpp wins and model quality

The [paired comparison](phase-9.2.1/comparisons.csv) shows all seven
short-prompt leads in all eight pairs each. The smallest is 3B prose
at eight clients, +1.65% overall and +1.45% in its weaker order.
A loss of about 1.43% of current throughput would erase that order's
lead if llama.cpp held steady. The 2% regression allowance alone
cannot protect it.

For 3B at 2,048 → 64, the paired median total deficit versus
llama.cpp is 884 ms. About 639 ms comes before first text and 245 ms
from the 63 remaining gaps. Roughly 72% is prompt latency. With the
same 1,341 ms first text and streaming at 34 tokens/s throughout,
the request would take about 3,194 ms versus llama.cpp's observed
2,407 ms, or about 25% lower throughput. The current three targets
do not imply competitive parity. At 128 → 128, Vulk already reaches
first text about 6 ms earlier but loses about 141 ms over the stream.

### Decision sequence

1. **Measure a sustained single-row step.** Freeze the release server
   paths after test builds. Start with the same binaries and replay
   identical histories. Collect per-kernel evidence for the scan,
   merge, MLP, QKV, output and tied head. Use [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
   for occupancy, stalls and memory traffic when permitted. Otherwise
   use the [CUDA timeline](../src/cuda/timing.rs) in a separate direct
   replay of those states and time the ordinary graph independently.
   Profiled results never decide acceptance.
2. **Isolate each experiment.** Keep production paths unchanged outside
   the measured shape. For decode start with the existing one-row,
   eight-partition FP16 3B shape. The [graph key](../src/cuda/graph.rs#L14-L34)
   does not distinguish 2K and 4K. A new launch decision based on live
   history must work inside replay or have matching capture, lookup and
   fallback logic. Keep page counts, scratch capacity and public APIs
   fixed. Test crossing the threshold during an existing request.
3. **Reject numerical drift early.** Require exact synthetic FP16
   attention, fixed-input score and generated-ID checks against the
   frozen server. Keep the [quality gates](phase-9.2.1/quality.csv)
   per model, split and window at ≥99.9% top-1 and ≤0.1% absolute
   relative perplexity change. Investigate any departure from the
   current zero measured drift. Retest 128/256 chunks, 512 through
   16K decode windows, all 120 retrieval vectors, 512 ARC choices and
   54 boundary cases. The [earlier results](phase-9.2.md#why-decode-uses-eight-ordered-partitions)
   already disqualify reordered reductions and simply doubling chunk
   size. Track batched prose stability separately from deterministic
   single-client output.
4. **Require one combined winner.** Compare against 9.2.1 for incremental
   value, 9.2 for regressions and llama.cpp b13701 for competition. Keep
   the 9.1 historical thresholds. Repeat the eight paired comparisons
   and independent confirmation for borderline results. Require all eight
   context medians, all seven short wins in both orders, short regression
   limits of 2% for throughput and 5% for p95 first text and gap. Aim
   for less than 1% throughput loss on the fragile 3B batch shapes.
   Include 2,048 → 64, staggered arrivals and 8 × 768 → 32. Preserve the
   25% energy saving against 9.1, peak memory, prefix and pressure
   behavior, graph parity, sanitizers and integration suites.

The release decision remains open until those checks agree. No signal
in the available runs justifies reducing precision, changing the
historical ceilings or counting the best screen as a pass.
