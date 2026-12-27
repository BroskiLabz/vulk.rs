# Phase 9.2.1 · Long-context recovery on T4

**Release held.** The candidate recovered two of the five missed medians
in the main comparison. It kept the three previously passing 0.5B
metrics and all seven short-prompt leads over llama.cpp. Three 3B limits
failed in every invocation of the main run and in the median of the
independent confirmation. Keep Phase 9.2 available and leave Phase 10
on hold.

The [follow-up analysis](phase-9.2.1-analysis.md) separates the three
remaining deficits and sizes the next experiments using both sessions.

## Sustained comparison

The [eight-pair results](phase-9.2.1/targets.csv) use the same Tesla T4,
FP16 checkpoints, 128-row chunk and fixed 32-token generation for both
Vulk builds. The ceilings come from Phase 9.1. The 9.2 columns below
come from the new run on the same card. See the [individual
invocations](phase-9.2.1/invocations.csv) for the run order and counters.

| Model | Input | 9.2 first, ms | Candidate, ms | Ceiling, ms | 9.2 stream, tokens/s | Candidate, tokens/s | Floor, tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 394.71 | 327.58 | 402.19 | 149.22 | 152.07 | 140 |
| 0.5B | 3,968 | 1,216.77 | 960.32 | 1,111.37 | 132.00 | 136.74 | 125 |
| 3B | 2,048 | 1,500.13 | 1,338.59 | 1,344.89 | 32.90 | **33.16** | 34 |
| 3B | 3,968 | 4,180.08 | **3,579.52** | 3,499.50 | 30.22 | **30.57** | 32 |

First text improved by 17.0% and 21.1% for 0.5B and 10.8% and 14.4%
for 3B. The 3B model still needs **80.02 ms** less time to first text
at 3,968 and **0.749 and 1.465 ms** less per streamed token at 2,048
and 3,968 respectively. Its best invocation medians were 3,563.06 ms
and 33.69 and 31.03 tokens/s for those three metrics. The 2,048 first-text
median passed by 6.30 ms, but three of eight invocations missed it.

### Independent confirmation

A [four-pair block](phase-9.2.1/confirm-targets.csv) on a fresh T4
reproduced the same three 3B misses. The 2,048 first-text median was
1,332.71 ms, with three of four invocations passing. At 3,968 it was
3,577.50 ms. Streaming measured 33.29 and 30.70 tokens/s. The
[throughput comparison](phase-9.2.1/confirm-comparisons.csv) also kept
3B single-client short throughput within 2% of 9.2. Hashes of all
three executables, the 3B GGUF, prompt schedules and fixed-context
responses matched the original run. The two sessions are reported
separately.

The first candidate invocation on the fresh card reached 3,456.47 ms
at 3,968. The other three took 3,575–3,629 ms. The final sample just
before the first context warm-up was 69 °C at 975 MHz, versus 76–82 °C
at 600–870 MHz later. These snapshots show different operating
conditions. They cannot isolate heat, power limits or other host
effects as the cause.

### Method

Each of four model and concurrency groups used eight triples of fresh
servers, for 96 invocations. Seed 921 balanced the two relative orders
against each control within each block of four. Block two reversed
the order for each prompt schedule. GPU 1 was idle. The harness used
a three-second pause, a warm-up and three measured bursts per workload.
Single-client context trials followed 128 → 128 and 2,048 → 64 traffic
and a one-token warm-up per context length. Prompt hashes, token counts,
graph counters and fixed-context response hashes were checked before
computing the medians.

For context, take the median of three trials and then the median of
eight invocations. For throughput, take the median of three burst
rates per invocation and the median of eight within-pair ratios.
The [comparison table](phase-9.2.1/comparisons.csv) also includes the
aggregate-duration alternative, both orders, both blocks, each pair
and a descriptive 95% interval from 2,000 resamples of whole pairs
within each order. Eight observations on one card limit precision.
Tail latency uses the median of the per-invocation p95s. NVML measured
energy across the timed bursts and sampled memory, clocks, temperature
and power every 100 ms during those workloads.

At 2,048 → 64 the candidate used 0.788 and 3.544 J per output token
for 0.5B and 3B. Both cleared the 25% saving requirement against 9.1
(46.4% and 33.5% saved). Savings were 8.3% and 3.3% against the fresh
9.2 control and 7.3% and 0.3% against the archived 0.850 and 3.555 J.

### HTTP throughput and pauses

The table shows the median paired change in output tokens per second.
All seven previous short-prompt leads held in both run orders. The
smallest lead in either order was 1.45% for batched 3B prose. At 128
input tokens the largest throughput loss against 9.2 was 0.48%, and
the largest p95 increases were 0.81% for first text and 0.78% for a
gap. These pass the 2% throughput and 5% latency checks.

| Clients × input → output | 0.5B vs 9.2 | 0.5B vs llama.cpp | 3B vs 9.2 | 3B vs llama.cpp |
|---|---:|---:|---:|---:|
| 1 × 128 → 128 | +0.27% | +29.55% | +0.12% | −3.75% |
| 8 × 128 → 64 | −0.48% | +24.72% | −0.02% | +1.98% |
| 32 × 128 → 64 | −0.31% | +49.03% | −0.12% | +9.43% |
| 8 × 128 → 64 prose | −0.03% | +23.65% | +0.07% | +1.65% |
| 1 × 2,048 → 64 | +10.35% | −14.04% | +3.93% | −26.86% |
| 8 × 768 → 32 | +10.82% | −9.58% | +4.94% | −15.60% |

Longer prompts still favor llama.cpp. On 3B at 2,048 → 64 the p95
gap increased 4.28% against 9.2 despite higher throughput. Peak sampled
GPU memory above baseline matched 9.2 at 1,645 and 7,405 MiB. llama.cpp
peaked at 1,629 and 7,353 MiB respectively.

The [staggered arrivals](phase-9.2.1/arrivals.csv) start one 768-token
request, then seven 128-token requests spaced 10 ms apart. Each
generates 32 tokens. Measured send times were within 0.4 ms of the
schedule. Each cell shows 9.2 → candidate in milliseconds. The first
column of timings pools requests by cohort. The other two summarize
each request's longest inter-event pause.

| Model | Input | Requests per build | p95 first text | Median worst pause | Worst pause |
|---|---:|---:|---:|---:|---:|
| 0.5B | 128 | 168 | 95.52 → 84.41 | 18.34 → 17.31 | 28.22 → 25.95 |
| 0.5B | 768 | 24 | 129.18 → 119.25 | 18.19 → 17.20 | 18.65 → 17.95 |
| 3B | 128 | 168 | 664.55 → 646.86 | 90.05 → 88.85 | 116.18 → 109.13 |
| 3B | 768 | 24 | 587.22 → 569.43 | 89.58 → 88.61 | 91.55 → 91.48 |

## What still limits 3B

The [CUDA event tables](phase-9.2.1/stages.csv) and [48 profiled
requests](phase-9.2.1/stages.jsonl) cover both orders on the second T4.
Both servers ran the single-client warm-up and traffic sequence before
the two target lengths, followed by 512 and 1,024. Each range below
spans the two order-specific medians. Event instrumentation, clocks
and the different run order affect these diagnostics. The unprofiled
results above remain the acceptance measurements.

| Input | 9.2 prompt attention, ms | Candidate attention, ms | 9.2 graph, ms/step | Candidate graph, ms/step | Streaming budget, ms/step |
|---|---:|---:|---:|---:|---:|
| 512 | 87–88 | 82–85 | 27.74–28.02 | 28.44–29.85 | — |
| 1,024 | 246–252 | 211–213 | 28.40–28.52 | 28.53–29.04 | — |
| 2,048 | 849–876 | 710–712 | 30.09–31.56 | 31.52–33.03 | 29.412 |
| 3,968 | 2,923–3,017 | 2,385–2,390 | 32.76–33.95 | 32.81–33.92 | 31.250 |

**First text.** At 3,968 prompt attention saved 533–633 ms and still
accounted for about 65% of the wait. The four projection groups
combined took 1,172–1,175 ms on the candidate versus 1,151–1,158 ms
on 9.2. The 80 ms service gap would require roughly 3.4% less attention time
if everything else held steady. Aim for at least 7% to cover the
slower profiled trials. Keep chunk size and reduction order fixed.

**Projection check.** A [separate comparison](phase-9.2.1/ablation.csv)
disabled only the explicit cuBLAS selection. It ran default, candidate,
candidate, default with the same warm-up, inputs and detailed timing.
In the [raw records](phase-9.2.1/ablation.jsonl), `standard` is the
default-algorithm build (`15205b33…`) and `control` is the frozen
candidate. Output hashes matched. At 3,968 the combined gate/up and down
times were 974.0, 986.9, 1,007.1 and 1,004.2 ms in that order.
At 2,048 they were 506.3, 515.1, 524.5 and 526.1 ms. The first
invocation had a cooler GPU. The two hottest invocations differed
by under 0.3% at 3,968. There is no repeatable service win attributable
to the explicit algorithms. They remain in this unpromoted candidate
to preserve its identity. Start the next trial with default cuBLAS.

**Streaming.** At 3,968 the candidate graph was 1.16 ms slower with
9.2 first and 1.15 ms faster with the candidate first. The median
clock at the end of the request was 720 versus 900 MHz in the first
order and 765 MHz for both in the reverse order. The graph exceeded
the entire step budget in both orders at both target lengths. The
corresponding difference between profiled service and graph medians
was only 0.11–0.12 ms per step. Even removing that difference would
leave a miss.

In the [shuffled probe](phase-9.2.1/shuffled.csv) the median width-128
merge took 5.36 and 6.14 µs per layer. Across 36 layers that is about
0.19 and 0.22 ms. Eliminating it alone cannot recover the measured
deficits. The scan itself took 42.94 and 83.23 µs per layer. Closing
the gaps with scan work alone would require roughly 48–49% less time.
These are estimates from isolated probes, not a breakdown of the
captured graph. The next experiment should measure single-row
projection traffic alongside the scan under sustained load. Require
exact outputs from the independent control before another full run.

## Initial single-client screen

All eight thresholds passed together in this three-trial screen.
The two 3B streaming margins were both under 1%. This sweep covered
128 through 3,968 positions with less preceding load. Its 9.2
columns use the archived results. The subsequent sustained comparison
above determines the release decision.

The [recorded requests](phase-9.2.1/screen.jsonl) use 32 greedy output tokens
and a fresh prompt with no prefix reuse. First text is the first nonempty
SSE event. The stream rate is 31 divided by seconds from first to last
text. Each request at 2,048 or 3,968 input tokens must record 16 or 31
direct steps respectively and exactly 31 graph replays. Profiled runs
remain separate. First-text ceilings use the original [9.1
control](phase-9.2/context.csv) multiplied by 0.50 and 0.40 respectively.

| Model | Input | 9.2 first text, ms | Candidate, ms | Ceiling, ms | 9.2 stream, tokens/s | Candidate, tokens/s | Floor, tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 384.02 | 315.72 | 402.19 | 150.52 | 154.74 | 140 |
| 0.5B | 3,968 | 1,188.50 | 931.64 | 1,111.37 | 132.98 | 139.49 | 125 |
| 3B | 2,048 | 1,451.38 | 1,270.76 | 1,344.89 | 33.33 | 34.30 | 34 |
| 3B | 3,968 | 4,007.27 | 3,378.24 | 3,499.50 | 30.72 | 32.30 | 32 |

## What changed

- [Prefill](../kernels/prefill.cu) assigns lanes adjacent value channels.
  For a full page whose scores leave the running maximum unchanged, every
  previous contribution has scale one. A warp vote skips the prefix maximum
  and rescaling. Explicitly rounding the weight × value product prevents
  contraction from changing FP16 results. Partial pages retain the causal
  loop and the 128-row default.
- [Decode](../kernels/phase0.cu) keeps the eight logical partitions, original
  per-partition order and merge. Two successive samples eight positions
  apart share one 16-position page lookup. The last page and slot are
  clamped. Masked scores have zero weight. The same warp vote avoids
  rescaling on stable maxima. No additional global scratch, graph shape,
  cache layout or host synchronization is needed.
- [Rust dispatch](../src/cuda/attention.rs) selects cuBLAS tensor algorithms
  14 and 7 for the dense gate/up and down projections on a Tesla T4 with
  128 tiled rows and the two exact 3B dimensions. The [checked
  call](../src/cuda.rs) uses FP32 accumulation, FP16 output and retains
  all device pointer guards. Unsupported algorithms fall back to the
  default. Other errors propagate. Untiled short prompts, single-row
  decode, quantized paths and other devices keep their projection path.

## Experiments and limitations

See [the trial medians](phase-9.2.1/screen.csv), [isolated CUDA
experiments](phase-9.2.1/experiments.txt) and [release
fingerprints](phase-9.2.1/final.sha256). The two A/A invocations of
the 9.2 server differed by about 3.6% in 3B first text at 3,968.
A single favorable invocation can therefore mislead, as the [9.1
replication](phase-9.1/t4-fp16.md) also showed.

| Screen | Change or observation |
|---|---|
| aa1, aa2 | Same 9.2 build, fresh servers on GPU 0. |
| pre1 | Stable maximum in prefill. A contracted multiply-add had failed the exact comparison at both widths. |
| pre2 | Paired value reads. Repacking keys added work with no consistent benefit. |
| pre3 | Selected MLP algorithms. The first screen to meet both 3B first-text limits. |
| pre4, v40 | Shared page indices on GPU 1 and GPU 0 respectively. The second card ran much slower. |
| pre5 | Experimental single-row projection. A wide reduction changed 39 of 22,016 synthetic outputs. An order-preserving version made little difference to HTTP throughput. Neither ships. |
| final | Added stable-maximum decode to v40. No custom projection kernel. |

Parallel score production, a 32-key round and speculative loads of the
next round did not justify their extra storage or instructions. The
page-index change alone left 3B about 0.91 and 1.39 ms per step over
budget in v40. In a follow-up experiment the stable-maximum branch
reduced a representative 3,985-position scan plus merge from roughly
107 to 88 microseconds. Kernel timings are diagnostic. Experimental
screens could overlap validation on the other device.

The [shuffled](phase-9.2.1/shuffled.csv) and
[contiguous](phase-9.2.1/contiguous.csv) probes cover both head widths,
all 31 prompt chunks up to 3,968 and every causal endpoint in
2,049–2,079 and 3,969–3,999. They check direct execution, replay and
exact agreement with the original attention kernels, including poisoned
unused slots. Maximum absolute error against FP32 was below 0.001.

## Numerical and model quality

The [teacher-forced runs](phase-9.2.1/quality.csv) measured 158,648
predictions per model, counting the same labels at two fixed prefill
chunk sizes. Every split had 100% top-1 agreement, zero relative
perplexity change and zero measured KL divergence. The reference disables
the packed fast path, including the tuned MLP algorithms. The 3,968
window has 127 valid next labels per document. Separate disjoint
validation articles supply the 8K and 16K windows.

All [54 FP16 boundary comparisons](phase-9.2.1/boundaries.csv) passed
against the Transformers fixtures. The two Qwen models each passed 20
positions through 32,768 and SmolLM2 passed 14 through 8,192. Peak
absolute logit error was 0.13184 (limit 0.55) and peak relative L2
was 0.01252 (limit 0.025).

| Model | ARC Easy | ARC Challenge | Beginning | Middle | End | Same batched prose as 9.2 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 82/128 | 58/128 | 6/20 | 12/20 | 18/20 | 30/32 |
| 3B | 117/128 | 97/128 | 14/20 | 16/20 | 17/20 | 28/32 |

All 512 [ARC choices](phase-9.2.1/answers.csv) matched the archived
9.2 answers. The [individual responses](phase-9.2.1/answers.jsonl)
include hashes of 64-token prose continuations. Six of the 64 batched
continuations differed. These requests can be scheduled in different
batch shapes. The fixed-shape tests above control for this difference.

During the initial screen, building Rust integration tests replaced
the release executable with a second artifact from the same source.
The first ARC check used that artifact (`8657ab43…`) and matched all
512 choices, with nine differing prose continuations. The table uses
the fresh-session repeat on the exact HTTP benchmark binary
(`7ca53897…`). The [fingerprints](phase-9.2.1/final.sha256) identify
the executable used throughout all 96 comparison and 12 confirmation
invocations.

In the separate eight-pair comparison every fixed single-client output
matched the control. Batched prose matched in 180/192 and 176/192
cases for 0.5B and 3B. Across three repeats per prompt, the two
blocks had 29 and 30 stable prompts out of 32 on 0.5B and 28 and 28
on 3B. The corresponding 9.2 counts were 30 and 28, then 27 and 26.
Identical batched text is not guaranteed even on the same binary.

The three retrieval columns measure correct next digits on a held-out
4,096-token document. Each test processes the prefix once per model
copy and overwrites the suffix for each question. All 120 full logit
vectors matched their unoptimized counterparts. The model's ability
to retrieve an early fact remains a limitation, especially for 0.5B.

## Integration checks

All 15 [legacy engine checks](phase-9.2.1/legacy.csv) passed on the fresh
T4 with four alternating pairs. The largest median throughput loss was
1.16% and the largest p95 increase was 2.18%, within the 3% and 5%
limits. The original harness labels the baseline `9` and the candidate
`9.1`. Here they mean the 9.2 and 9.2.1 [integration-test
executables](phase-9.2.1/legacy-binaries.json). These measurements use
engine drain timing with 12 generated IDs. Only the HTTP comparisons
above measure the leads over llama.cpp.

The [check counts](phase-9.2.1/checks.csv) overlap across suites. All
164 tests in the release GPU suite passed both before and after the
final decode change. The [test log](phase-9.2.1/checks.txt) separates
these runs from the targeted tests. Local
validation covered formatting, Clippy with warnings denied, Rustdoc,
45 default and 124 all-feature tests, Ruff, ShellCheck and 86 Python
tests. The [benchmark tests](../tools/bench/test_recovery.py) reproduce
the five original misses, rebuild all five comparison and confirmation
tables from the archived runs and reject missing, duplicated or reordered
results, changed settings, prompt mismatches and fixed-context text drift.

The final GPU checks covered graph replay across 511 → 512, mixed
windows, 8K and 16K runs, CPU and SmolLM2 parity, HTTP streaming,
cancellation and page reclamation. Two T4s ran the data-parallel,
pipeline and NCCL integration checks separately from timing.
Compute Sanitizer reported zero errors or hazards across memcheck,
racecheck, synccheck and initcheck on the attention test.

The [residency test](../tests/residency.rs) compared two 512-token
prompts with 12 outputs each at 68 pages and under 64-page pressure.
Replay and offload preserved generated IDs with the expected replay
or restore counters. Trusted repeats reused 240 of 256 and 256 of 257
positions. A different scope or no scope reused none. The workspace
test covers exactly 2,048 pages at 32,768 positions and automatic
sizing one byte either side of the boundary. The suite did not repeat
the earlier multi-hour soaks or quantization calibration sweeps.

## Reproduction and rollback

To check the [raw runs](phase-9.2.1/runs.zip) offline, use Python
3.11 or newer from the repository root. Each reduction writes the
tables and then exits with status 1 and `2 profiles need review`
because both 3B prompt lengths miss at least one limit. Use separate
commands so both reports run.

```bash
results=$(mktemp -d)
python3 -m zipfile -e docs/phase-9.2.1/runs.zip "$results"
python3 tools/bench/recovery.py reduce "$results"
python3 tools/bench/recovery.py reduce "$results" --models 3B --confirm single
python3 tools/reference/compare_results.py default docs/phase-9.2.1/legacy.csv --pairs 4
```

Follow the [T4 procedure](../tools/bench/README.md#phase-921). Keep a
frozen release build of `219a0efe21835fbe482e9d37eb0fee13c234a88787ceb9e557ff34f91f3728f8`
and the same verified model snapshots. The control was rebuilt locally on
Kaggle. The llama.cpp b13701 executable and both FP16 GGUF hashes match the
archived comparison. To roll back, drain the candidate and start that
frozen Vulk server with the original arguments. All model files and
on-disk formats are unchanged.
