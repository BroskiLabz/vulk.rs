# Phase 9.2 · Long-context attention on NVIDIA T4

**Vulk kept all seven short-prompt throughput wins over llama.cpp.**
At 2,048 input tokens, the new code delivered 71% more output tokens/s
on Qwen2.5 0.5B and 50% more on 3B than the Phase 9.1 control. llama.cpp
still finished these long requests faster. Prompt processing accounts
for most of the remaining difference.

## Did the changes meet the targets?

The [fixed-output runs](phase-9.2/context.csv) keep generation at 32
tokens. Each cell with an arrow compares Phase 9.1 with Phase 9.2.

| Model | Input | First text in ms | Reduction | Target | Stream tokens/s | Target |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 804 → 384 | 52.3% | 50% | 131.3 → 150.5 | 140 |
| 0.5B | 3,968 | 2,778 → 1,188 | 57.2% | 60% | 104.0 → 133.0 | 125 |
| 3B | 2,048 | 2,690 → 1,451 | 46.0% | 50% | 28.8 → 33.3 | 34 |
| 3B | 3,968 | 8,749 → 4,007 | 54.2% | 60% | 25.3 → 30.7 | 32 |

Both 0.5B stream rates passed. Three first-text targets and the two 3B
stream targets remain open. With 3,968 input tokens, 3B needs another
508 ms off the median to hit 60%. The instrumented run spent 2,824 ms
in attention and 1,144 ms in the four projection groups. Even a doubling of decode speed would
leave the wait for the first token unchanged.

The [energy comparison](phase-9.2/regression.csv) uses the original
2,048-input, 64-output workload. Energy fell from 1.472 to 0.850 J per
output token on 0.5B and 5.328 to 3.555 on 3B. Both reductions (42.3%
and 33.3%) exceeded the 25% goal. llama.cpp used 0.664 and 2.558 J
respectively. Peak GPU memory above idle rose 2–14 MiB relative to
the old server across the tested profiles, including graph captures.

## Head-to-head repeat

The [full results](phase-9.2/summary.csv) include server startup, host
memory, GPU clocks, latency percentiles and stream rates. The table shows
aggregate output tokens/s and the median paired throughput difference.

| Model | Clients × input → output | Vulk | llama.cpp | Difference |
|---|---|---:|---:|---:|
| 0.5B | 1 × 128 → 128 | 172.1 | 137.4 | +25.4% |
| 0.5B | 8 × 128 → 64 | 1,083.4 | 857.8 | +25.3% |
| 0.5B | 32 × 128 → 64 | 2,324.1 | 1,568.4 | +48.2% |
| 0.5B | 8 × 128 → 64 prose | 1,086.7 | 860.9 | +27.1% |
| 0.5B | 1 × 2,048 → 64 | 80.8 | 103.0 | −21.8% |
| 0.5B | 8 × 768 → 32 | 280.3 | 324.7 | −13.7% |
| 3B | 1 × 128 → 128 | 36.1 | 37.1 | −2.6% |
| 3B | 8 × 128 → 64 | 219.1 | 212.6 | +3.0% |
| 3B | 32 × 128 → 64 | 485.9 | 446.5 | +9.9% |
| 3B | 8 × 128 → 64 prose | 222.9 | 213.8 | +4.2% |
| 3B | 1 × 2,048 → 64 | 19.1 | 26.7 | −28.4% |
| 3B | 8 × 768 → 32 | 62.6 | 78.0 | −20.0% |

Every earlier win held in all four pairs. The smallest margin was 2.7%
in one 3B eight-client pair. Throughput is only part of the tradeoff.
At 32 clients on 3B, p95 first text was 1,616 ms for Vulk and 1,521 ms
for llama.cpp. For eight 768-token prompts Vulk improved by 51.1% and
27.0% over the two Phase 9.1 controls but trailed llama.cpp in every pair.

## Short prompts and mixed traffic

The final server's [short cases](phase-9.2/regression.csv) lost at most
0.7% throughput against the contemporaneous control. The largest p95
first-text increase was 3.6%. The control did not record per-event gaps.

The earlier [short comparison](phase-9.2/short.csv) used four alternating
server pairs per model. Throughput changed by +0.2% and +0.05% at
8 and 32 clients respectively on 0.5B, and −0.5% and −1.6% on 3B.
At eight clients on 3B the first two pairs showed a 6.5% increase in
the p95 gap. With all four pairs it was 4.0% (31.45 to 32.72 ms).
All four cases were within the 2% throughput and 5% tail review limits.

[Two alternating pairs](phase-9.2/tails.csv) put 3B prose within 0.6%
of the earlier throughput and 0.9% of p95 first text. Single-client
0.5B p95 first text went from 13.3 to 12.5 ms. The mixed workload
still deserves attention.

* In the final mixed sweep, seven 128-token prompts and one 768-token
  prompt shared each burst. The p95 gap between text events fell from
  34.7 to 21.4 ms on 0.5B and 127.0 to 92.2 ms on 3B. On 3B the
  median of burst medians for first text fell from 340 to 329 ms.
* In a separate [earlier run](phase-9.2/tails.jsonl) before the decode
  correction, 3B throughput improved from 137 to 149 tokens/s. Across
  all 48 responses per build the median first text rose from 369 to 442 ms, while p95 fell from 875
  to 722 ms. Among the 42 short requests the median rose from 330 to
  389 ms. The six long requests improved from 871 to 664 ms. The
  client barrier synchronizes submissions, but request order inside
  the server can differ. The final run did not reproduce the increase in median wait.
  A fixed arrival order would help isolate scheduler effects before
  changing chunk or fairness policy.

## What changed

The [earlier diagnosis](benchmarks/long-context.md) showed that most of
the delay before the first token came from reading the prompt. For a
long history and few live requests, each decode step also left much of
the GPU idle. These cases need different parallelism.

* [Rust dispatch](../src/cuda/attention.rs) runs once per packed step.
  Both paths require optimized attention, FP16 weights and KV, 16-token
  pages, two KV heads and one of the tested Qwen shapes (14 × 64 or
  16 × 128). There is no new flag. CPU, SmolLM2, compressed KV, quantized
  weights and the reference implementation keep their previous kernels.
* [Prompt processing](../kernels/prefill.cu) shares each physical KV page
  across up to eight consecutive queries in the same sequence. At least
  64 rows and one absolute position of 256 or more are required. Tile
  descriptors stop at a gap or table change, including during mixed
  batches. Each row has its own causal cutoff. The warp computes 16 dot
  products concurrently, preserving the FP32 reduction tree and online
  softmax update order. Prefix maxima let the warp calculate the rescaling
  factors together. Partially filled pages never read an unused slot.
* [Decode](../kernels/phase0.cu) uses eight partitions when the shortest
  history has at least 512 tokens. It requires one to four separate
  sequences with one scored row each. Each block processes the exact
  positions of one original warp. Threads compute up to 16 dot products
  in parallel. A second launch merges all eight FP32 maxima, sums and
  weighted values in the original order. [CUDA graphs](../src/cuda/graph.rs)
  include partition count in their key and can capture up to three extra
  variants under the existing memory cap. Uncaptured shapes still work.
* The [packed upload](../src/cuda/packed.rs) appends descriptors to the
  existing row transfer. At 256 rows the reservation grows by 1 KiB on
  device and 1 KiB in pinned host memory per workspace. Decode temporarily
  uses up to 260 KiB of the existing gate buffer, before the MLP writes
  it. There are no per-layer allocations or extra KV copies. The tested
  page counts still fit, including exactly 2,048 pages at 32,768 tokens.
  An automatically sized pool near a page boundary could lose one page.

[Kernel measurements](phase-9.2/probe.csv) separate the changes from
projection cost and server overhead. With 128 query rows and 2,048
positions, the 64-wide kernel fell from 3,683 to 1,321 µs and the
128-wide kernel from 6,893 to 2,560 µs. At 8,192 positions, single-row
decode fell from 336 to 141 µs and 647 to 306 µs respectively, including
the merge. The probe also includes a dense gather plus PyTorch attention
control. Its temporary KV expansion does not match the serving memory
budget.

## Quality

[Teacher-forced scoring](phase-9.2/prefill.jsonl) compared two copies of
each model with the new path enabled on just one. At fixed chunk sizes
of 128 and 256, every prefill split had 100% top-1 agreement, unchanged
perplexity and zero measured KL divergence. Each size scored 78,430
labels per model. The second pass reuses the labels. This comparison
covers packed multi-row evaluation. We tested single-row decode separately.

The [default-chunk perplexities](phase-9.2/perplexity.csv) on held-out
documents were 13.42394 for 0.5B and 8.16160 for 3B. The corresponding
llama.cpp values were 13.43547 and 8.16551. These use fresh Vulk scores
and the previously saved llama.cpp negative log likelihoods for the same
binary, checkpoints and splits. We did not rerun the llama.cpp scorer.

### Why decode uses eight ordered partitions

The [first implementation](phase-9.2/rejected-decode.jsonl) increased
the partition count to 16 for very long histories. It also changed which
keys were reduced together. Comparing one-token steps against the old
decoder exposed a failure the prefill test missed. On 3B, four of 1,024
top predictions changed (99.6094% agreement). On 0.5B one changed
(99.9023%). Both perplexities changed by less than 0.02%.

The [final decoder](phase-9.2/decode.jsonl) reproduced all 2,048 top
predictions with zero measured perplexity change. On each of four
long documents it scored 128 consecutive one-token steps beginning at
positions 512 and 2,048. Both prefill and decode require at least 99.9%
top-1 agreement and at most 0.1% absolute relative change in perplexity.
The synthetic test additionally requires exact FP16 output equality
against the original attention kernels.

### Why the chunk size stays at 128

An [experiment](phase-9.2/rejected-256.jsonl) changed the candidate
to 256 rows while holding the reference at 128. It failed the 99.9%
top-1 gate on dev, held-out and long documents for both models. Held-out
agreement was 99.7204% on 0.5B and 99.8358% on 3B. Changing chunk size
also changes the projection matrix shapes. The follow-up holds chunk
size fixed on both sides so it isolates the effect of attention. The
default remains 128. The existing explicit 256 option is unchanged.

### End-to-end checks

* All [40 FP16 boundaries](phase-9.2/boundaries.csv) passed against
  Transformers on permuted physical pages through 32,768 tokens.
  Peak absolute logit error was 0.13184 (limit 0.55) and peak relative
  L2 was 0.01252 (limit 0.025).
* All 512 [ARC answers](phase-9.2/answers.csv) matched Phase 9.1.
  [Both servers](phase-9.2/quality.csv) scored 82/128 Easy and 58/128
  Challenge on 0.5B, then 117/128 and 97/128 on 3B. Individual choices
  differed on one question between Vulk and llama.cpp.
* Exact 64-token prose matches against Phase 9.1 were 29/32 and 31/32.
  Against llama.cpp they were 27/32 and 26/32. In the repeated
  throughput test, 30/32 prompts per model produced identical text
  across all three runs on Vulk. These prompts never reach either new
  attention threshold. Burst ordering and floating-point sensitivity
  limit conclusions from exact prose agreement. This sample does not
  measure long-form reasoning quality.
* [8K and 16K windows](phase-9.2/windows.jsonl) each ran twice with 32
  output tokens. Each reached the expected length and drained the page
  pool. 3B decode reached 24.0–24.4 tokens/s at 8K
  and 16.4–17.8 at 16K. The 0.5B rates were 102.8–103.6 and 74.3–74.4
  respectively. Two trials are insufficient for a latency guarantee.

## Verification and limits

The [recorded checks](phase-9.2/checks.csv) overlap. The local Rust suites
passed 45 default-feature and 122 all-feature tests. Formatting, strict
Clippy, rustdoc with
warnings denied, shellcheck, Ruff and whitespace checks passed. The
reference tools passed 58 Python tests. The initial Kaggle release suite
recorded 162 passing tests across the selected commands. After correcting
decode we repeated the affected single- and two-GPU tests. Additional
checks covered graph transitions, prefix reuse, cancellation, page
pressure, private transfer and mixed 512, 1,024 and 4,096-token windows.
Compute Sanitizer reported no errors in memcheck, initcheck or synccheck and no
racecheck hazards on the shuffled-page and poisoned-tail kernel test.

The [two-GPU suite](../tools/reference/check-dual.sh) passed transfer,
failure recovery, page pressure, backpressure, speculative parity and
deployment tests. HTTP and SSE checks covered both Qwen models, direct
execution, history and model speculation, INT8 KV offload, data parallelism,
pipeline parallelism and an NCCL pipeline with a draft model. SmolLM2
CPU INT8 KV reset and the six focused CUDA and offload tests also passed.
The long-window and mixed engine tests ran two rounds each. We skipped
multi-hour soaks and the full quantization calibration sweeps. Only
Tesla T4 GPUs were tested.

## Remaining work

Keep Phase 9.2 open for the first-text and 3B stream targets. On 3B
at 3,968 tokens, the remaining latency gap would require about an 18%
cut in the measured attention time if everything else stayed fixed.
The next experiment should profile KV loads and register use in prefill
separately from the reduction. For decode, 30.7 to 32 tokens/s requires
saving about 1.3 ms per step. Measure the cost of the extra merge launch
and the readback separately before changing the accumulation order.
Any change must repeat the fixed-shape quality and short-prompt checks.

## How to reproduce the measurements

Follow the [benchmark instructions](../tools/bench/README.md#phase-92).
The original [llama.cpp comparison](benchmarks/llama-cpp.md) describes the
prompt selection, token checks and measurement limits. The repeat used
the same Qwen2.5 Instruct checkpoints, FP16 KV, greedy generation and
llama.cpp b13701. The paired HTTP timings were on one Kaggle Tesla T4. Separate
validation on the second T4 shared the host. Power, clocks and host
scheduling varied. Energy is GPU board energy per generated token,
including prompt processing. It excludes host power and server startup.

The [speed](phase-9.2/speed.jsonl) and [prose](phase-9.2/prose.jsonl)
runs use four alternating server pairs with three timed bursts per pair
after warm-up. Each side of a pair starts a fresh server. Throughput is total
generated tokens divided by burst time, including prompt processing.
Reported leads are medians of [within-pair ratios](phase-9.2/pairs.csv).
The [contemporaneous Phase 9.1 control](phase-9.2/before.jsonl) uses
one server per model and profile with three bursts. The [extra short
comparison](phase-9.2/short.jsonl) alternates the old and new Rust servers.

The separate [before](phase-9.2/before-ctx.jsonl) and
[after](phase-9.2/after-ctx.jsonl) context sweeps fix output at 32 tokens
per request and reverse the middle trial's length order. Time to first
text is the median of three burst medians. Stream rate covers only the
31 tokens after first text. CUDA event timings come from separate runs
and include direct attention calls. Captured decode is recorded as a
graph. Tail statistics use nearest-rank p95 over individual requests or
gaps between nonempty events. Three single-client trials measure little
about tail behavior.

### Binary provenance

[Server hashes](phase-9.2/servers.sha256) identify the tested binaries.
The Phase 9.1 control is commit `ddd407f`. After the original Jupyter
connection expired, we rebuilt the server for the final compatibility
and two-GPU checks on a fresh pair of T4s. The [141 file checksums](phase-9.2/tested.sha256)
match the local checkout used for that rerun. After the two-GPU suite,
the release server matched the original benchmark binary by SHA-256.
The rerun provides integration evidence only. Timing and quality results
come from the original benchmark session.

All final head-to-head results and context sweeps use the same
`run/target/release/vulk-server`. The additional alternating Rust checks
were run before the final decode correction with `final/run`. The short
cases cannot enter either long-context kernel. The mixed case can
reach long decode and is reported separately as a diagnostic.
