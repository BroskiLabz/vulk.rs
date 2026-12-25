# Phase 9.2 · Why five T4 targets remain open

**Keep Phase 9.2 open.** Start with the 3B prompt kernel at 3,968 tokens. It has
the largest absolute shortfall, and the same kernel family accounts for most
of the other two first-text delays. For streaming, measure the 3B decode
graph separately. Both rate targets imply almost the same reduction in the
cost of additional history.

This is a reanalysis of the [Phase 9.2 measurements](phase-9.2.md) on one
Tesla T4. All proposed improvements below are experiments. No candidate has
been timed in this analysis.

## The five budgets

The target cases in the [context sweep](phase-9.2/context.csv) use one client
and 32 generated tokens. First text is the first nonempty streamed event. The remaining 31
tokens determine stream rate. The time limits are 50% of the Phase 9.1
median at 2,048 and 40% at 3,968. Keep those baselines fixed.

| Model and input | Measure | Phase 9.1 | Phase 9.2 | Target | Time to remove |
|---|---|---:|---:|---:|---:|
| 0.5B · 3,968 | First text | 2,778.43 ms | 1,188.50 ms | ≤1,111.37 ms | 77.13 ms (6.49%) |
| 3B · 2,048 | First text | 2,689.77 ms | 1,451.38 ms | ≤1,344.89 ms | 106.49 ms (7.34%) |
| 3B · 3,968 | First text | 8,748.76 ms | 4,007.27 ms | ≤3,499.50 ms | 507.76 ms (12.67%) |
| 3B · 2,048 | Stream, tokens/s | 28.77 | 33.33 | ≥34 | 0.596 ms/token (1.98%) |
| 3B · 3,968 | Stream, tokens/s | 25.33 | 30.72 | ≥32 | 1.303 ms/token (4.00%) |

The last column uses unrounded measurements and converts rate to time with
`1,000 / tokens_per_second`. All three ordinary trials missed each of the
five targets. Even the best 3B rates were 33.52 and 30.95. Three trials
establish the direction in this session but give weak estimates of variability.

Preserve the three passing cells. On 0.5B, first text at 2,048 was 384.02 ms
against a 402.19 ms limit. Streaming was 150.52 and 132.98 tokens/s against
140 and 125. The [energy reductions](phase-9.2/regression.csv) of 42.3% and
33.3% for the two models also passed the 25% goal on the separate 2,048 → 64 test.

## Why the prompt targets diverged

The [raw event runs](phase-9.2/after-ctx.jsonl) at these lengths show 16 or 31 direct
128-row prompt steps, then 31 graph replays. The fallback counts equal the
direct prompt steps. Decode ran inside the graph. This makes the separate
attention and projection intervals useful for prompt attribution. The first
token comes from scoring the final prompt chunk. Faster subsequent decode
cannot shorten that wait.

| Model and input | Profiled first text | Attention | Four projection groups | Attention time cut needed alone | Projection time cut needed alone |
|---|---:|---:|---:|---:|---:|
| 0.5B · 2,048 | 392 ms | 263 ms (67%) | 101 ms | Passed | Passed |
| 0.5B · 3,968 | 1,201 ms | 954 ms (79%) | 195 ms | 8.1% | 39.5% |
| 3B · 2,048 | 1,482 ms | 834 ms (56%) | 599 ms | 12.8% | 17.8% |
| 3B · 3,968 | 4,056 ms | 2,824 ms (70%) | 1,144 ms | 18.0% | 44.4% |

These are sensitivity estimates. Each divides the normal-run gap by a
separately profiled stage median, holding everything else fixed. CUDA event
intervals can include launch gaps. The groups cover QKV, attention output,
gate/up with activation and down with residual. The service medians decide
acceptance.

* **0.5B at 3,968.** Prompt length grew 1.94× from 2,048. The number of
  causal query/key pairs per head, `N(N+1)/2`, grew 3.75×. Attention time
  grew 3.62× and accounted for 85% of the additional profiled wait.
  Meanwhile the required reduction increased from 50% to 60%. The observed
  57.2% reduction left a real gap despite improving on the 2,048 result.
* **3B at 2,048.** Non-attention work dilutes the kernel win. Projections
  alone consumed 40% of profiled first-text time, compared with 26% on
  0.5B. The two MLP groups took 512 of those 599 ms. A 10% attention
  saving would still leave about 23 ms to find. This is the strongest
  case for measuring the MLP alongside attention.
* **3B at 3,968.** Attention grew 3.39× and accounted for 77% of the added
  wait. The projection groups grew 1.91×. Even saving 15% of attention
  leaves about 84 ms. At unchanged projection cost, attention needs about
  1.22× its current speed. The [3B model](../tests/fixtures/3B.json) runs
  36 layers and 16 heads of width 128, versus 24 layers and 14 heads of
  width 64 on [0.5B](../tests/fixtures/0.5B.json).

The median sum of tokenization, planning and commit across the **entire**
request was below 1.5 ms in all three missed cases. There were no prefix
hits, preemptions or replayed prompt tokens. Changing admission, HTTP or
prefix caching has little leverage on this particular test.

### Where to look in prefill

The [Rust dispatch](../src/cuda/attention.rs#L4-L34) groups up to eight
consecutive queries. The [CUDA tile](../kernels/prefill.cu#L15-L70) stages
each 16-position page for eight warps. It computes 16 scores in parallel
but still applies up to 16 sequential FP32 updates to each accumulator and
denominator. Each page has two block barriers. At width 128 the source also
holds 64 query floats per lane. These are real dependencies and storage
requirements. The dominant stall, register allocation, spills and actual
DRAM traffic remain unmeasured.

The [isolated probe](phase-9.2/probe.csv) for the **last 128 queries** of
a 2,048-token history improved from 3,683 to 1,321 µs at width 64 and
6,893 to 2,560 µs at width 128. A dense gather plus PyTorch attention
measured 290 and 446 µs. That control [expands KV across query heads](../tools/bench/attention_probe.py#L106-L123)
and uses different arithmetic. It shows room to investigate the algorithm.
It cannot establish a deployable speedup under the paged memory and
numerical constraints. The first 256 prompt positions represent only 1.57%
and 0.42% of causal pairs at the two lengths. Lowering the routing threshold
is a poor first experiment.

## Why both 3B stream rates missed

### What happened when quality was corrected

An earlier local sweep cleared **both** rate targets. The [rejected
decoder](phase-9.2/rejected-decode.jsonl) also changed four out of 1,024
3B top predictions. The [final decoder](phase-9.2/decode.jsonl) restored
all of them. The short speed-test completions matched across these builds,
so checking only the generated strings would have missed this regression.

| 3B input | Earlier rates by trial, tokens/s | Earlier median | Final median | Increase in ms/token |
|---:|---|---:|---:|---:|
| 512 | 36.22, 36.07, 36.11 | 36.11 | 35.88 | 0.18 |
| 1,024 | 35.42, 35.32, 35.36 | 35.36 | 35.05 | 0.25 |
| 2,048 | 34.61, 34.46, 34.61 | 34.61 | 33.33 | 1.11 |
| 3,968 | 32.65, 32.54, 32.73 | 32.65 | 30.72 | 1.93 |

The step up at 2,048 is consistent with the earlier design using 16
partitions on long histories. The exact cost of restoring order is unknown.
These sweeps ran at different times and lacked per-trial binary hashes.
I matched prompt hashes by trial, commands, 32 output events and 31 replays
between the earlier local diagnostic `target/reference/p92-after-ctx.jsonl` and
the [archived final sweep](phase-9.2/after-ctx.jsonl). The numerical metrics
in the local `p92-decode6.log` and `p92-decode8.log` match the rejected and
final quality records respectively. Only the archived final sweep counts
toward acceptance.

### Which work must get faster

For each profiled trial, divide the first-to-last event interval and the
device graph time by 31. The [graph capture](../src/cuda/graph.rs#L111-L132)
records the [model forward pass through vocabulary projection](../src/model/qwen2.rs#L559-L655).
[Metadata upload and graph launch](../src/model/qwen2.rs#L518-L547) have
separate timing marks. The replay number combines attention, projections,
normalization and other forward work.

| Input | Normal ms/token | Profiled ms/token | Graph ms/token | Median per-trial difference | Budget ms/token |
|---:|---:|---:|---:|---:|---:|
| 512 | 27.867 | 27.973 | 27.842 | 0.131 | — |
| 1,024 | 28.534 | 28.620 | 28.489 | 0.111 | — |
| 2,048 | 30.007 | 30.056 | 29.936 | 0.131 | 29.412 |
| 3,968 | 32.553 | 32.586 | 32.473 | 0.120 | 31.250 |

**Even the fastest profiled graph alone exceeded both budgets**, at 29.696
and 32.240 ms. The differences above are medians of within-trial differences.
They include overlap and measurement noise. All downloads together took
only 0.27 and 0.30 ms **per request**. The required savings over 31 tokens
are 18.46 and 40.38 ms. Readback optimization alone cannot close either gap.

**One common performance target emerges.** From 512 onward, the single-row
path uses the same eight logical partitions. Relative to 512, graph time
grew by 2.094 and 4.631 ms, or 1.36 and 1.34 µs per extra history position
per generated token. Dividing the two service deficits by these increments
gives **28.4% and 28.1%**. Reducing the growth above 512 by one third
would save roughly 0.70 and 1.54 ms respectively if the 512 cost held
steady. This is a design target. Clocks and other forward work can also
affect this slope. The 512 measurement already includes attention.

The large base cost matters. From model dimensions, one pass over FP16
QKV, output, MLP and tied vocabulary matrices represents about **6.17 GB**
of weights on 3B versus **0.99 GB** on 0.5B. The 3B MLP alone accounts for
4.87 GB. Actual memory traffic depends on reuse and kernel choice. If profiling
shows an opportunity in batch-one projections, saving 0.60 ms there plus
20% of the graph growth would save about 1.02 and 1.53 ms.

### Where to look in decode

[Ordered decode](../kernels/phase0.cu#L198-L288) assigns one block to
each row, query head and partition. For one 3B row this gives 128 blocks.
Each partition scans every eighth position and processes 16 positions per
round. A second kernel merges eight FP32 records per head in order.

* The [kernel probe](phase-9.2/probe.csv) measured 18.65, 66.44 and
  139.00 µs including merge at histories of 512, 2,048 and 4,096.
  The increase from 512 to 2,048 across 36 layers is about 1.72 ms,
  of the same order as the 2.09 ms increase in graph time. This makes
  the scan the leading suspect. The probe uses different timings and
  exact history lengths, so subtracting it from graph time would be unsafe.
* A **merge-only** fix would have to save 16.5 and 36.2 µs per layer.
  Its input size is constant across these lengths. The growing deficit
  makes a constant launch cost an unlikely full explanation. Time both
  kernels independently before considering fusion.
* Both prompts end on a 128-position boundary. In the next 31 steps,
  the last round visits `16 × min(step, 8)` slots per head for only
  `step` new positions. On average, 97.55 slots repeat a clamped read
  and contribute zero weight. That is about 4.5% and 2.4% of the slots
  visited. Skipping these reads safely is useful to test. The slot count
  alone provides little reason to expect a 28% reduction in history cost.

## What I would test, in order

### 1. Separate the GPU costs before changing the algorithms

Use [the existing probe](../tools/bench/attention_probe.py) and the
[service harness](../tools/bench/README.md#phase-92) on an idle T4. Record
clocks, temperature, power, memory and the exact binary. Sample actual
128-row chunks throughout prefill, then replay one-token steps from the
same prefetched KV and page mappings at positions 512, 1,024, 2,048
and 3,968, including the next 31 positions. Test shuffled pages and
contiguous pages. Use normal graph replay as the end-to-end control.

Measure parts, merge, QKV/output, gate/up, down and vocabulary projection
individually outside capture. Avoid subtracting two multi-second prefills
to estimate a sub-millisecond change. Where permitted, record register
count, local loads/stores, eligible warps, barrier stalls, DRAM and L2
traffic and shared-memory conflicts using the
[Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).
If hardware counters are unavailable, use CUDA event timing around repeated
isolated stages and compare one change at a time. Keep the cause provisional.

### 2. Preserve the 128-row projection shapes and improve prefill

* If register pressure is limiting active warps, compile separate width-64
  and width-128 entry points. At width 128 test four lanes per key in two
  eight-key waves. This would halve each lane's query storage to 32 floats.
  Reduce the four channel subsets in the original even/odd tree and keep
  the existing 16-position update order. Extra shuffles could erase the
  benefit. Check generated instructions and spills. Register limits and
  shared memory both constrain residency on
  [Turing](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html).
* If the update chain dominates, test a warp-wide path for full pages whose
  maximum never exceeds the existing finite maximum. All rescaling factors
  are then one. Measure how often this happens on real prompts first.
  Preserve multiply/add rounding, value order and the guarded tail.
  Reject any FP16 drift even if the algebra appears equivalent.
* If loads dominate, test paired half loads for values and scheduling
  adjacent query heads that share a KV head close together. Check actual
  traffic and barrier costs. Seven or eight query heads share each KV head,
  but the cache may already satisfy repeated reads. Avoid a dense KV copy.

Prioritize changes large enough to justify a service run. In the local
exploratory `target/reference/p92-loop2.csv`, the warm width-128 control
measurements at 2,048 were 2,235 and 2,212 µs. The best width-128 variant
took 2,171 µs, a gain of only about 2–3%. These one-off kernel results
have no matched service or quality checks.

**Decision point.** Aim for 12% less total prompt attention time on 0.5B
and 22% on 3B. Holding other costs fixed implies about 1,074 ms on 0.5B
at 3,968 and 1,268 / 3,386 ms on 3B. If 3B attention plateaus at 15%,
another 10% off the two MLP groups would save a combined 176 / 521 ms.
The latter clears the hardest budget by only 14 ms, less than observed
trial variation. Check [existing cuBLAS projections](../src/cuda.rs#L324-L385)
at fixed shapes before considering any alternate algorithm.

### 3. Reduce history cost without changing the eight reductions

For full rounds of [the partition scan](../kernels/phase0.cu#L214-L251),
positions `p` and `p+8` share a 16-token page. Test decoding eight page
indices once for 16 positions and reusing them for K and V. Inspect compiled
code first in case the compiler already removes this work. Keep a guarded
last round that never reads an uninitialized slot. Separately test staging
the next independent loads while updating the current accumulators. Compare
the register cost and elapsed time for each variant.

If the measured scan savings fall short, profile the single-row MLP and
vocabulary matrix operations against the 0.60 ms combined-path budget.
Keep changes within [eligible shapes](../src/model/qwen2/workspace.rs#L254-L266).
Any new launch selection depending on history must agree between
[packed upload](../src/cuda/packed.rs#L112-L124) and the
[graph key](../src/cuda/graph.rs#L16-L35). A graph captured for one
history must stay valid as the sequence grows. Prefer a device-side tail
check and the existing scratch allocation.

If the scan is limited by the small number of blocks, test additional
parallelism **only for independent dot products**. Several blocks can
produce ordered FP32 scores, then the original eight partitions can consume
them in order. This adds a kernel and scratch traffic. For one 3B row
at 4,096 positions, the scores alone need 256 KiB per layer, reusable
between layers. Bound by the actual available workspace, check the graph
at its maximum supported length, and discard the variant if parts plus
merge and extra traffic fail the end-to-end budget.

## What this buys against llama.cpp

I decomposed the separate [2,048 → 64 HTTP runs](phase-9.2/speed.jsonl)
within each of four server pairs, using the arithmetic mean of three
bursts per engine and then averaging the paired differences. Positive
milliseconds mean Vulk took longer. The last column retains the published
[median paired throughput comparison](phase-9.2/summary.csv).

| Model | Extra wait for first text | Extra time for remaining 63 tokens | Other burst time | Total extra time | Vulk throughput vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 0.5B | +226.84 ms | −54.21 ms | −0.31 ms | +172.32 ms | −21.8% |
| 3B | +750.63 ms | +192.74 ms | −0.32 ms | +943.05 ms | −28.4% |

0.5B already streams faster here. At unchanged streaming speed it needs
roughly **204 ms** to first text for equal mean completion time. On 3B,
even at **34 tokens/s**, the corresponding first-text budget is about
**541 ms**. These estimates subtract Vulk's post-first time and residual
overhead from llama.cpp's mean burst time. They assume unchanged conditions.
The two engines recorded different clocks, especially on 3B, and the target
sweep uses a shorter answer. Hitting all five goals would still leave a
substantial long-prompt gap. Recheck 8 × 768 → 32 as well, where the
throughput deficits were 13.7% and 20.0%.

## Conditions for closing Phase 9.2

1. **Keep the numerical contract.** The [256 versus 128 experiment](phase-9.2/rejected-256.jsonl)
   achieved only 99.7204% and 99.8358% held-out top-1 agreement. The
   [reordered decoder](phase-9.2/rejected-decode.jsonl) changed four of
   1,024 predictions on 3B despite tiny perplexity changes. Keep 128 as
   default, eight ordered partitions, FP16 weights and KV, FP32 reductions,
   full history and the reference fallback. Require exact synthetic FP16
   attention equality, ≥99.9% top-1 and ≤0.1% absolute relative perplexity
   change per model and split. Recheck all 512 ARC choices and the
   [40 logit boundaries](phase-9.2/boundaries.csv) through 32,768.
2. **Close a quality coverage gap.** Current [decode scoring](../src/model/qwen2/tests/quality.rs#L218-L234)
   achieved 2,048/2,048 matches but only samples windows starting at 512
   and 2,048. Add single-token scoring from 3,968 through 4,094 on the
   4,096-token documents, plus independent longer documents at 8K and 16K.
   The [long-window smoke runs](phase-9.2/windows.jsonl) measure completion
   and speed. They cannot establish prediction parity. Keep a fresh held-out
   set for final validation and test long-prompt retrieval and generation.
3. **Protect the seven wins.** Repeat the four 0.5B and three 3B winning
   [short profiles](phase-9.2/summary.csv) against the same llama.cpp b13701
   and the frozen 9.2 server. The 0.5B leads were 25.4%, 25.3%, 48.2% and
   27.1% for single, eight, 32 and eight prose clients. The 3B leads were
   3.0%, 9.9% and 4.2% for the three batched profiles. Single-client 3B
   trailed by 2.6%. Require positive paired leads on the seven wins and investigate
   any reversal. The weakest 3B eight-client pair led by just 2.74%.
   Retain the 2% throughput and 5% p95 first-text and inter-event regression
   limits against Vulk. Track 3B at 32 clients separately. Its throughput
   lead already coexists with worse p95 first text, 1,616 vs 1,521 ms.
4. **Repeat the real workload.** Use at least four alternating warmed server
   pairs, three timed bursts per side, fixed prompt hashes and identical
   token counts. Report individual pairs, medians, clocks and uncertainty.
   Repeat borderline results in another session. Keep the original five
   thresholds and the three passes. Validate energy, peak memory and page
   capacity. Run fixed-arrival mixed traffic, graphs on/off, cancellation,
   prefix reuse, page pressure, poisoned tails, Compute Sanitizer and the
   [existing integration suites](phase-9.2/checks.csv) before promotion.

### Verification of this analysis

The checkout matched all 141 [recorded file hashes](phase-9.2/tested.sha256).
Running the [summary](../tools/bench/summarize.py) and
[regression](../tools/bench/regression.py) reducers in a temporary directory
reproduced nine CSVs byte for byte. The graph index partially parsed both
CUDA files, so I checked the relevant kernel bodies and the raw trial data
directly. The remaining uncertainty is which GPU instructions dominate
under load and how much each proposed change would save.
