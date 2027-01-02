# Integrated T4 validation for PR #11

**Hold merge and T4 rollout.** The 0.5B model passed 35 of 35 release
checks. The 3B model passed 24 of 32. [All 67 decisions](integrated-gates.csv)
include the measured value, limit, reference and workload. The private
offline run finished on January 2, 2027. The [earlier runs](validation.md)
used different source trees.

## Eight misses on 3B

| Input / output | Clients | Check | Observed | Required |
|---|---:|---|---:|---:|
| 2,048 / 32 | 1 | First visible text | 1,385.747 ms | <= 1,344.887 ms |
| 2,048 / 32 | 1 | Stream | 25.545 IDs/s | >= 34 |
| 3,968 / 32 | 1 | First visible text | 3,655.539 ms | <= 3,499.504 ms |
| 3,968 / 32 | 1 | Stream | 25.668 IDs/s | >= 32 |
| 2,048 / 64 | 1 | Energy per output ID | 4.006706 J | <= 3.996219 J |
| 128 / 64 | 8 | Throughput vs llama.cpp, all pairs | 0.988146 | > 1 |
| 128 / 64 | 8 | Candidate first | 0.989691 | > 1 |
| 128 / 64 | 8 | Reference first | 0.984992 | > 1 |

The last three rows describe one workload and its two order groups.
Energy exceeded its limit by 0.010487 J per ID (0.26%). All misses count.
The [release reducer](../../tools/bench/recovery.py) returned status 1 for
3B. Both same-source reductions and the 0.5B release reduction returned 0.
Completing collection did not clear the [review hold](https://github.com/BroskiLabz/vulk.rs/pull/11#issuecomment-8256813968).

## What prefill changed

The same-source experiment compared `VULK_T4_EXPERIMENT=baseline`
with the unset build. Unset enables optimized prefill on T4 and leaves
decode and both MLP experiments off. The separate release experiment
compared unset with Phase 9.2 (`219a0ef`), absolute targets and the
[pinned llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/8d72c26b8e9099e8e009ca94dad708e149171c0a).
The llama.cpp comparison here covers timing only.

| Model | Inputs | Baseline first ms | Unset first ms | Change | Unset stream IDs/s | Clock matches |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 405.81 | 337.47 | -16.84% | 143.98 | 18/24 |
| 0.5B | 3,968 | 1,262.35 | 1,000.01 | -20.78% | 127.03 | 20/24 |
| 3B | 2,048 | 1,537.62 | 1,388.13 | -9.72% | 25.45 | 5/24 |
| 3B | 3,968 | 4,275.49 | 3,654.15 | -14.53% | 25.98 | 0/24 |

First text is the first nonempty event. Stream rate covers the next
31 intervals. Percentage changes use the reported first-text medians.
Each model ran eight pairs per group and comparison with both orders
represented. Three trials per pair give 24 clock checks per length.

The T4 driver denied the 450 MHz lock request. Each server ran at least
35 seconds of conditioning and its normal warmups before measurement.
All pairs were retained. Clock matching required median SM frequencies
within 5%, equal median memory clocks and median temperatures within
5 C. For 3B at 2,048 inputs only one of five matches ran the reference
first. The 3B sample cannot isolate the prefill effect at fixed clocks.
The 0.5B changes also occurred without a wide launch.

## CUDA coverage and correctness

The integration kept the shared [NVRTC compiler](../../src/cuda/compiler.rs),
[kernel registry](../../src/cuda/ops.rs) and [CPU model checks](../../tools/reference/check-cpu-model.sh).
Direct launch counts for a 3,968-input request repeated across four
observations at each start. The table gives regular / wide counts per
observation for a single 128-row chunk.

| Model and build | Start 1,920 | Start 2,048 | Start 3,840 |
|---|---:|---:|---:|
| 0.5B, both | 24 / 0 | 24 / 0 | 24 / 0 |
| 3B, baseline | 36 / 0 | 36 / 0 | 36 / 0 |
| 3B, unset | 36 / 0 | 0 / 36 | 0 / 36 |

A cold 2,048-input prompt ends before the first eligible wide chunk.
The [dispatch rule](../../src/cuda/attention.rs) depends on its start.
Each build also logged 24 graph checks. Eight graph-enabled cases
replayed 11 times each. The other 16 reported zero replays.

* Passed 171 Rust reference tests and 11 HTTP checks on T4. The
  separate dual-device checks passed six tests and six HTTP checks.
  Suites overlap. The host checks also covered two NVRTC compilation
  tests, formatting, Clippy and CPU inference.
* Recorded 620 shuffled and 620 contiguous attention cases. Maximum
  errors were 0.0009701 and 0.0009713. Each build checked 54 FP16
  boundary cases and scored 158,648 positions per Qwen size with
  complete top-1 agreement and zero reported perplexity change.
* Matched all 96 same-schedule ID digests across builds, including
  24 at 4,093 inputs. Cold and reused schedules still differed on
  0.5B. [#14](https://github.com/BroskiLabz/vulk.rs/issues/14) remains open.
* Replayed 160 server records from the four comparisons. The 864
  parity rows group multiple responses. Single and context comparisons
  had no ID changes. All observed raw ID differences occurred in
  batched prose. Repeat runs of each binary also differed.

| Prose comparisons | 0.5B different / total | 3B different / total |
|---|---:|---:|
| Baseline vs unset | 15 / 192 | 11 / 192 |
| Baseline vs itself | 6 / 96 | 10 / 96 |
| Unset vs itself in that run | 7 / 96 | 5 / 96 |
| Phase 9.2 vs unset | 13 / 192 | 16 / 192 |
| Phase 9.2 vs itself | 4 / 96 | 12 / 96 |
| Unset vs itself in that run | 7 / 96 | 6 / 96 |

These repeats leave the cause unresolved. Capture the actual batch
membership and first differing logits on a fixed schedule before
attributing changes to a kernel. Raw responses and token IDs remain private.

## Five alternating engine pairs

Compared Phase 9.2 with unset. All 15 legacy checks passed and all
3,075 measured responses matched by raw ID after timing. The legacy
rolling p95 spans batches and retains up to 1,024 observations. It
includes warmup effects. The separate p95s below use one excluded
warmup and five measured trials **per batch**, then take the median
of five pair-level p95s. Each request generated 12 IDs.

| Model | Batch | Phase 9.2 first ms | Unset first ms | Phase 9.2 gap ms | Unset gap ms |
|---|---:|---:|---:|---:|---:|
| 0.5B | 1 | 8.360 | 8.322 | 6.182 | 6.172 |
| 0.5B | 8 | 23.801 | 23.663 | 9.236 | 9.166 |
| 0.5B | 32 | 93.945 | 93.889 | 17.075 | 17.212 |
| 3B | 1 | 43.452 | 43.369 | 37.312 | 36.805 |
| 3B | 8 | 142.277 | 141.016 | 52.424 | 52.510 |
| 3B | 32 | 591.344 | 591.062 | 104.533 | 103.300 |

## Serving under pressure

Per build, all 128 requests reached their full lengths across both
sizes and FP16 and INT8 KV. Zero capacity misses and zero early
length stops were recorded. The rows below show the unset FP16
results, eight requests per row. Each 64-page case preempted four
times. Offload uses additional host memory.

| Model | Pages / policy | Median ms | p95 gap ms | Replayed positions | Transfer ms |
|---|---|---:|---:|---:|---:|
| 0.5B | 68 / off | 157.12 | 6.43 | 0 | 0 |
| 0.5B | 64 / off | 283.08 | 6.26 | 2,048 | 0 |
| 0.5B | 64 / auto | 233.79 | 11.89 | 0 | 32.96 |
| 3B | 68 / off | 768.75 | 31.20 | 0 | 0 |
| 3B | 64 / off | 1,505.13 | 40.18 | 2,048 | 0 |
| 3B | 64 / auto | 1,432.51 | 46.91 | 0 | 66.74 |

Auto removed replay work and increased p95 gaps compared with 64
pages off. Trusted repeats skipped 240 of 256 and 256 of 257 input
positions. Cold, different-scope and unscoped requests skipped zero.
There was no common-checkpoint Strata run.

## Next checks

1. Repeat 3B on a host that permits clock locking and verify the
   achieved frequencies. Keep both orders, all raw IDs, per-pair
   results and telemetry. The [coverage check](../../tools/bench/telemetry.py)
   allows at most 300.1 ms between observations or at either edge
   of a measured window.
2. Profile decode on a fixed schedule. At 2,048 and 3,968, median
   [resident-history](../../src/model/qwen2/tests/decode_profile.rs)
   KV scans took 3.84 and 6.73 ms on unset. Gate/up took 13.48 and
   13.31 ms and down took 6.85 and 6.83 ms. Separate stage timings
   cannot predict an additive end-to-end saving.
3. Check tail latency alongside throughput. With 32 clients on 3B
   (128 inputs, 64 outputs), the paired throughput ratio vs llama.cpp
   was 1.0642. The p95 event gap was 110.63 vs 55.45 ms. Investigate
   batching and response delivery before changing the defaults.

The [five-build comparison](https://github.com/BroskiLabz/vulk.rs/issues/13)
and [16K serving work](https://github.com/BroskiLabz/vulk.rs/issues/2) remain
separate. This run excludes [#19](https://github.com/BroskiLabz/vulk.rs/issues/19).

## Reproduction records

Used Tesla T4 (SM75), driver 580.178.04, Rust 1.100.0, FP16 weights
and FP16 KV for the paired serving runs. The [benchmark protocol](../../tools/bench/README.md#verified-comparisons)
and [model checksums](../../tools/reference/SHA256SUMS) identify the inputs.
The private outputs include all per-pair logs, IDs and GPU traces.
An offline replay checked all 553 files, regenerated all four sets
of comparison, latency, arrival and parity tables, both release gate
tables and the ID and clock summaries. Only the three documentation files
changed after the validation run.

| Record | SHA-256 |
|---|---|
| PR head | `a16fb1a3e02b32e734b83e212ea70bf83b8fa4037799ca66b414317199d28e7e` |
| Main | `c7429c39dc27d930f953e392343db9b543961db3b5d07bcf97b35a75655647d4` |
| Resolved Git tree | `184806e043bff34bf9193a336c36bc68c9670fcbf6ce2e7e404d88045ac805d2` |
| Private timing tree | `62f9f3467c09dccf57a86b681087044862e26b5135aa5caa5d35358ded7c7afa` |
| Timing instrumentation | `db7d09cbbc638be19e19ae9d554477b2dcaa2bf357515ec69d6955104033ffb4` |
| 0.5B gates | `c56a8c8a47f46bc8366999481b1a1090063e6fdf20e7b476b42c7282a8fdfb35` |
| 3B gates | `aadf8106f6438b92ee3160bba9b6c054324a9655b22e9e8c3d5e70489b632eaa` |
| Private audit | `c2e2db5dd9810e049dd4279fee47b888feebef90ba50f7cc18b8c4485d44e7e8` |
| Output manifest | `99cea07133e71d611ec99d95f61dbb22313fe147f7ac580d1e0d629c1415984d` |
