# Phase 9 · Context length, compressed KV and host offload

Keep the 4,096-token default, FP16 weights, FP16 KV and offload disabled for
normal use. Increase the window for long prompts. A request must fit on
the device while it is running. Host offload helps when several requests
compete for the same pages. It cannot extend a model's position limit.
**INT8 KV remains experimental.** The 0.5B model missed the quality targets,
both Qwen models missed some short-prefix logit checks, and the two
smaller models missed the long-context throughput target.

## Configuration

Both binaries accept `--context` and `--kv-precision fp16|int8`. Choose
weight precision separately. The CPU backend owns one request and has no
offload queue. The server also accepts `--pages`, `--kv-offload` and
`--host-kv-mib`. The following example lets several 3B requests compete for
a 2,048-page FP16 pool on a T4.

```sh
bash tools/reference/cuda12.sh target/release/vulk-server \
    --model "$VULK_MODELS/3B" --context 32768 --pages 2048 \
    --kv-offload auto --host-kv-mib 1024
```

The model's declared limit, the requested context and the pool size all
constrain admission. Prompt length includes chat formatting. The engine
accepts at most 4,096 generated tokens per request. No prompt truncation
or position extrapolation occurs. Without an explicit page count, placement
budgets at least one full window and the loader sizes the pool from free
memory after loading weights. The default prefill chunk stays at 128 tokens.
The worker processes at most 256 positions per step, even for 32K inputs.

| Model | Max positions | KV heads × width | FP16 page | INT8 page with scales | Full window FP16 / INT8 | Saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 32,768 | 2 × 64 | 192 KiB | 99 KiB | 384 / 198 MiB | 48.44% |
| Qwen2.5 3B | 32,768 | 2 × 128 | 576 KiB | 292.5 KiB | 1,152 / 585 MiB | 49.22% |
| SmolLM2 135M | 8,192 | 3 × 64 | 360 KiB | 185.625 KiB | 180 / 92.8125 MiB | 48.44% |

Each [physical page](../src/model/cache.rs) holds 16 positions in all
resident layers. The totals exclude weights, workspace, draft, staging and
allocator overhead. Data replicas own separate pools. A pipeline reserves
the same page index on both stages, with each stage storing its own layers.
The draft cache stays FP16. The KV budget alone accommodates approximately
1.94× or 1.97× as many pages before whole-page rounding. Workload throughput
also depends on attention cost, prefill length and batch size.

## What moves and when

* [Compression](../kernels/cache.cu) uses independent signed codes from
  −127 to 127 per token, layer and head for post-RoPE keys and projected
  values. Divide the largest magnitude by 127 and store a binary16 scale.
  For nonzero inputs, bound the scale between the smallest positive half
  and 515.5 to keep reconstructed values finite. A zero vector uses scale 1.
  Round codes to nearest even using the stored scale. Nonfinite inputs
  propagate to the invalid-row check. [Attention](../kernels/phase0.cu)
  reads codes and scales directly and accumulates in FP32. Only the test
  oracle reconstructs a second dense GPU cache.
* [The scheduler](../src/engine/offload.rs) first protects pending decoder
  inputs. On a shortage it can preempt a request, drain survivors and
  resume paused work in order. Only private, committed KV is eligible.
  Published or shared prefix pages use the existing scoped replay path.
  A snapshot belongs to one request on one replica. It is discarded after
  restoration or cancellation. When the host budget is exhausted, the next
  victim replays. Existing snapshots stay intact.
* `off` uses replay. `always` attempts each eligible transfer. `auto` estimates
  both copy directions against observed prefill cost and the remaining
  streaming gap budget. It requires an estimated saving of at least 20%.
  The initial estimate assumes 1 GB/s plus 350 µs per direction. Host time
  in submit and completion updates the estimate. Mixed batches do not train
  the prefill estimate. These are estimates, so measure on the deployment
  workload before enabling the policy.
* The host budget covers saved payload and scales, split by bytes across
  replicas. It excludes allocator overhead and up to 4 MiB of pinned
  [staging](../src/cuda/residency.rs) per participating GPU. A dedicated
  transfer stream copies runs of consecutive pages. Larger transfers fence
  and reuse the staging buffer. The final chunk can overlap independent
  model work when `--overlap on`. A ticket pins the pages until completion.
  Both pipeline stages must finish. Request identity, committed length,
  page indices and generation counters must still match before publication.
  The last generated token remains pending.
* A recoverable, fenced transfer error can fall back to replay. Real CUDA
  driver errors, failed fences and stale ownership stop the worker. Tests
  inject recoverable errors at submission and completion. They also fail
  the second stage after submitting a real CUDA copy on the first. Hardware
  faults were not induced.

The server exposes `vulk_kv_` metrics for payload, scales, page and draft
bytes, GPU capacity, host capacity and usage, pinned storage, in-flight pages,
saved requests, copy counts and bytes, failures, fallbacks and overlaps.
`vulk_kv_transfer_seconds_total` measures host time in transfer operations.
An overlap counts a model step with an outstanding ticket. It does not measure
the duration of concurrent DMA. Compare `vulk_replayed_tokens_total`, time
to first text and visible gaps for the same arrival schedule.


## Numerical checks on Tesla T4

The [boundary results](phase-9/boundaries.csv) use the same fixed token
sequence on both paths. The Rust engine maps logical pages through a
permutation. Transformers uses contiguous history and the same chunk
boundaries. Each comparison covers the entire vocabulary after the
indicated number of positions. The limits are 0.55 maximum absolute logit
error and 0.025 relative L2 error. Both must pass.

| Model | FP16 passes | INT8 passes | Max INT8 absolute / relative L2 | INT8 misses |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5 0.5B | 20/20 | 15/20 | 0.4354 / 0.04944 | 15, 16, 17, 129, 255 |
| Qwen2.5 3B | 20/20 | 18/20 | 0.4082 / 0.02940 | 15, 16 |
| SmolLM2 | 14/14 | 14/14 | 0.4531 / 0.01801 | None |

All misses were relative errors. Every 4K–32K boundary passed where
supported. Both Qwen INT8 runs returned a failing status, and the quality
check retains those limits. Separate checks help locate the discrepancy.

* Rust and CUDA produced equal codes and scales for both widths, including
  zero, subnormal, extreme and tie cases. Direct compressed attention and
  attention over a separately reconstructed cache agreed in half precision.
* For identical projections over 32,768 positions, the independent
  [PyTorch attention reference](../tools/reference/kv_quality.py) and
  [CUDA test](../src/cuda/packed.rs) differed by at most 5.97 × 10⁻⁷
  in FP32. This includes both head widths and both warp configurations.
  The tiled output equaled the FP32 path rounded to half.
* In a diagnostic on Qwen 0.5B at position 15, separating bias addition in
  PyTorch and doing attention in FP32 changed the INT8 reference by 0.05086
  relative L2. This is consistent with sensitivity to rounding across layers.
  It does not establish that rounding explains every difference.
* The real SmolLM2 CPU check measured 0.00307 relative L2 between INT8 and
  FP16 logits for five input tokens with an 8K compressed allocation. It also
  verified exact reuse after resetting the request.


## Model quality with FP16 weights

The [quality table](phase-9/quality.csv) compares FP16 KV against the
independent INT8 KV implementation in Transformers. It uses the frozen
Phase 8.1 WikiText-2 raw splits with 51,150 held-out and 16,380 long-document
next-token predictions per model. These measure the compression scheme.
The separate CUDA comparisons above test the Rust implementation.

Each cell shows relative perplexity change, top-1 agreement and mean logit
cosine. Limits are at most +1%, at least 98% and at least 0.999 on both splits.

| Model | Held-out | Long documents | Corpus and retrieval |
| --- | --- | --- | --- |
| Qwen2.5 0.5B | +3.070% / 92.14% / 0.995225 | +4.181% / 92.15% / 0.994861 | Miss |
| Qwen2.5 3B | +0.018% / 98.53% / 0.999745 | +0.100% / 98.72% / 0.999813 | Pass |
| SmolLM2 | +0.005% / 98.70% / 0.999881 | +0.071% / 98.82% / 0.999903 | Pass |

The [retrieval test](phase-9/retrieval.csv) inserts 20 single-digit answers
at each of three locations in a document. Counts below are correct answers
out of 60, FP16 followed by INT8. Degradation must stay within two percentage
points per length. This sample can only distinguish changes in steps of
1.67 points. SmolLM2's unchanged score reflects low absolute accuracy.

| Model | 4K | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 36 → 40 | 33 → 26 | 28 → 31 | 32 → 32 |
| Qwen2.5 3B | 50 → 52 | 50 → 51 | 47 → 46 | 51 → 51 |
| SmolLM2 | 11 → 11 | 8 → 8 | — | — |

The quality numbers above apply only to FP16 weights.

## Combined weight and KV errors

The [combined comparison](phase-9/combined.csv) uses a single FP16
Transformers baseline for both KV modes. It measures the effect of the
selected weights and KV together. In contrast, the boundary checks
compare each implementation with a reference using the same KV format.

All 20 configurations ran on one T4 with shuffled pages and the same
tokens at 11 positions, immediately around 16, 128 and 256, plus 4,095
and 4,096. Each cell gives **worst relative L2 / relative L2 at 4,096 /
matching top tokens out of 11**. The FP16 row includes ordinary
implementation differences. These are full-vocabulary comparisons at
selected positions, too few to infer corpus accuracy.

| Model | Weights | FP16 KV | INT8 KV |
| --- | --- | --- | --- |
| 0.5B | fp16 | 0.01252 / 0.00381 / 10 | 0.22161 / 0.15656 / 11 |
| 0.5B | packed-int8-g32 | 0.04406 / 0.01906 / 10 | 0.19900 / 0.16035 / 11 |
| 0.5B | packed-int4-g32 | 0.58733 / 0.40841 / 3 | 0.52278 / 0.40765 / 7 |
| 3B | fp16 | 0.01204 / 0.00600 / 10 | 0.16863 / 0.06115 / 8 |
| 3B | packed-int8-g32 | 0.06614 / 0.06614 / 10 | 0.18091 / 0.09555 / 8 |
| 3B | packed-int4-g32 | 0.47902 / 0.47902 / 5 | 0.47854 / 0.47854 / 4 |
| 3B | mixed-int4-int8 | 0.39836 / 0.39836 / 7 | 0.39716 / 0.39716 / 6 |
| SmolLM2 | fp16 | 0.00257 / 0.00120 / 11 | 0.01758 / 0.00211 / 11 |
| SmolLM2 | packed-int8-g32 | 0.01412 / 0.00443 / 11 | 0.02530 / 0.00543 / 11 |
| SmolLM2 | packed-int4-g32 | 0.18421 / 0.18421 / 2 | 0.18422 / 0.18422 / 2 |

At 4,096 positions, changing only KV increased the 0.5B FP16-weight error
from 0.00381 to 0.15656. For 3B calibrated INT8 weights the error rose
from 0.06614 to 0.09555. The mixed and uniform INT4 configurations had
substantial error even with FP16 KV. None of these observations justify
promoting a combined configuration.

## Default FP16 performance

The [paired runs](phase-9/default.csv) used the same
[benchmark](../tests/execution.rs), release configuration and device for
the Phase 8.1 and Phase 9 sources. Each batch generated 12 tokens per
request. Rates are median output tokens per second over five timed trials
after one warm-up. Latencies are the engine's rolling p95 for time to first
token and inter-token delay in milliseconds across batch sizes. All
requests finished, including the separate 4,094 + 2 check after timing.

Each cell shows the median of the first three runs per version, **8.1 → 9**.
Pair 2 reversed the order. Other jobs used the second GPU on the same
host. The targets allow at most a 3% drop in throughput and 5% increase
in p95 latency.

| Model | Batch 1 | Batch 8 | Batch 32 | First p95 | Inter-token p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 168.34 → 165.64 | 1084.37 → 1063.44 | 2289.21 → 2224.85 | 83.44 → 87.42 | 15.43 → 16.00 |
| 3B | 34.97 → 34.77 | 211.46 → 211.31 | 435.32 → 435.39 | 479.95 → 476.21 | 84.89 → 84.07 |
| SmolLM2 | 372.59 → 373.59 | 2155.59 → 2157.76 | 4704.60 → 4712.18 | 42.91 → 42.38 | 7.49 → 7.51 |

In those three runs the largest median throughput decline was 2.81% and the largest p95
increase was 4.76%, both on 0.5B. Individual runs varied. In pair 3 the
0.5B batch-8 rate fell 6.51% and the 3B first-token p95 increased 5.40%.
The medians meet the limits with little margin on 0.5B.

Two further pairs ran after all other GPU tasks stopped. Pair 4 measured
Phase 8.1 first. At batch 32, throughput fell 3.20% for 0.5B and 3.40%
for 3B. On 3B the p95 first-token and inter-token latencies rose 5.87%
and 6.00%. Pair 5 reversed the order. The same throughput comparisons
were +1.08% and −0.39%, with 3B p95 changes of −0.40% and −1.64%.
With GPU utilization at least 95%, the T4 SM clock sampled once per second
in the last pair ranged from 660 to 1,335 MHz. Clocks were not fixed.
These data do not isolate the cause of the variation.

Across all five pairs, the median **within-pair** change for each
model and batch was within the targets. The largest median drop was
0.91% and the largest median p95 rise was 0.20%. Individual runs exceeded
both limits. A deployment requiring those bounds on every run needs
validation under controlled clocks and host load.

## KV capacity and speed

The [window sweep](phase-9/windows.csv) measures request submission
through the final step, including prefill. Each window includes 32 output
tokens. The table uses the second of two rounds. Rates are output tokens
per second for one request with FP16 weights and optimized execution.
The CSV includes both rounds, rolling latencies and compatibility runs
with batches of 4, 16 and 32. Every submitted request finished with the
expected output length, with no rejections, cancellations or failures.

| Model | Window | FP16 KV | INT8 KV | Change |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 128 | 149.99 | 136.49 | −9.0% |
| 0.5B | 512 | 119.17 | 108.49 | −9.0% |
| 0.5B | 2,048 | 29.76 | 22.85 | −23.2% |
| 0.5B | 4,096 | 9.40 | 6.78 | −27.9% |
| 0.5B | 8,192 | 2.58 | 1.81 | −29.8% |
| 3B | 4,096 | 2.97 | 2.89 | −2.7% |
| SmolLM2 | 4,096 | 12.01 | 8.64 | −28.1% |

INT8 KV missed the 10% long-context throughput limit on 0.5B and SmolLM2.
At 8,192 positions the 0.5B trial took 12.42 s with FP16 and 17.69 s
with INT8. First-token latency accounted for most of both times. The
single 4K comparison on 3B does not establish performance at 32K.

With a fixed 25 MiB KV budget on 0.5B, 133 FP16 pages or 258 INT8 pages
fit, a **1.94× increase** against a target of 1.8×. That holds four or
eight full 512-token histories. With eight simultaneous requests, output
rate rose from 290.61 to 300.05 tokens/s. The rolling p95 inter-token
latency increased from 31.44 to 45.90 ms. Both configurations completed
all requests without replay. These two rounds give a small workload
comparison and cannot establish a general throughput gain.

## Offload under pressure

The [pressure test](../tests/residency.rs) submits the same two 512-token
prompts together to Qwen 0.5B with 64 pages. One request samples with a
fixed seed. The other uses greedy decoding. Five rounds per policy gave
ten completions and five preemptions, with zero failures, rejections,
cancellations or unfinished requests. Outputs matched across policies for
each KV format. The time column is the upper median of four rounds after
warm-up. Replay and gap metrics include all five rounds.

| KV | Policy | Time for both requests (ms) | Replayed positions | Visible gap p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| FP16 | Off | 363.01 | 2,560 | 6.46 |
| FP16 | Always | 292.75 | 0 | 12.31 |
| FP16 | Auto | 291.66 | 0 | 12.66 |
| INT8 | Off | 425.50 | 2,560 | 6.88 |
| INT8 | Always | 332.51 | 0 | 15.76 |
| INT8 | Auto | 332.39 | 0 | 16.15 |

Automatic offload saved 19.7% with FP16 KV and 21.9% with INT8 KV.
It eliminated replay in this case and exceeded the 20% replay reduction
target. The p95 gap grew by 6.20 and 9.27 ms respectively. Keep offload
disabled for workloads with tighter gap requirements until measured on
the intended deployment. Each enabled policy restored five snapshots and
returned the full host budget. This small test had no transfer overlap.

## Sustained load on two Tesla T4s

All eleven final runs completed 390 cumulative minutes of requested load.
The ten Rust profiles completed **154,225 requests** with 32,212 deliberate
cancellations, 28,121 successful restores and no unexpected failures,
rejections or unfinished requests. Counts include each profile’s initial rounds
and exclude the separate HTTP process. Some profiles ran concurrently
on the same GPU. Use the timing sweeps for performance comparisons.

| Profile | Minutes | Completed | Cancelled | Restored |
| --- | ---: | ---: | ---: | ---: |
| Qwen 0.5B FP16, 8K and 16K | 30 | 62 | 31 | 0 |
| Qwen 0.5B FP16, 32K | 30 | 10 | 10 | 0 |
| Qwen 0.5B INT8 KV, 8K and 16K | 60 | 86 | 43 | 0 |
| SmolLM2 INT8 KV, 8K | 30 | 131 | 131 | 0 |
| Synchronous forced offload | 30 | 19,892 | 4,973 | 4,833 |
| Automatic offload | 60 | 38,648 | 9,662 | 9,349 |
| CUDA graphs with offload | 30 | 20,120 | 5,030 | 4,828 |
| 3B target and 0.5B draft | 30 | 8,360 | 2,090 | 1,977 |
| Data parallel, 63 MiB host budget | 30 | 51,896 | 6,487 | 5,168 |
| Two-stage pipeline | 30 | 15,020 | 3,755 | 1,966 |

The last six profiles used INT8 KV on the target with FP16 weights.
Successful offloads and restores matched by count and bytes. No transfer
failed. Automatic policy selected replay 313 times for 72,704 positions.
It recorded 682 model steps with outstanding transfers. The graph profile
replayed 55,330 graphs and the model draft proposed 91,960 tokens.

[Long-window tests](../tests/long_context.rs) sampled free VRAM after
each round. It stayed constant. The six [residency profiles](../tests/residency.rs)
sampled per-process GPU memory and RSS roughly once a minute after four
rounds. Maximum sampled growth was 0 MiB on each GPU and 19 MiB in host
RSS, within the 64 MiB limit. These samples cannot detect transient peaks
between observations.

The eleventh profile used a loopback server with 20 pages, INT8 KV and
forced offload for 30 minutes. It completed 4,367 HTTP rounds. Including
the initial checks, the server counted 4,368 cancellations and 14 restores.
RSS grew from 593,688 to 598,076 KiB. The server ended with no host KV
in use. The initial failed run and its follow-up are described below.

## Streaming and reproducibility

An initial HTTP pressure run failed when eight simultaneous requests
with 64 repetitions of `" hello"` produced different last tokens. A
diagnostic repeated the burst 45 times per configuration. Variations also
occurred with offload disabled and an 80-page pool large enough to avoid
preemption. Two candidate scores on the eighth token were just 0.055 log
probability units apart in one response. Network timing changes how the
engine groups rows. Greedy choices can change when rounding shifts a
close score. This limits reproducibility across arrival schedules.

* The [Rust regression](../tests/residency.rs) keeps that prompt, fixes
  admission order and compares each ticket's IDs, text and finish reason
  across four bursts per transfer mode. Both modes restored private pages
  without replay. All 64 requests completed and all pages were reclaimed.
* The [HTTP test](../tools/reference/serving.py) uses a repeated counting
  sequence with the same prompt and output lengths. Every stream must
  return exactly `2, 3, 4,`, a length finish and usage of 64 input and eight
  output tokens. Agreement between streams alone cannot pass this test.

## Regression and safety checks

* On the host, 44 default-feature tests and 116 all-feature tests passed.
  The dedicated model-family run passed four tests with the local SmolLM2
  checkpoint. These sets overlap. The Python suite passed 42 tests on
  both the host and Kaggle. Rustfmt, Clippy with warnings denied,
  rustdoc, Ruff, ShellCheck on the KV runner
  and the whitespace check passed.
* On T4, the single-device regression jobs passed 115 library tests and 39
  integration and binary tests. The CPU reference suite passed ten tests
  each for the legacy and calibrated weights. CUDA layer checks covered
  both formats and the 3B mixed recipe. The calibrated generation matrix
  passed 25 single-device and 24 distributed configurations including
  repeated controls.
* Six two-device Rust tests passed, including pipeline failure handling.
  Six loopback HTTP checks covered both Qwen sizes with data replicas,
  a pipeline and an NCCL pipeline with a draft model. Additional smoke
  checks exercised the CPU and CUDA CLIs, history and automatic speculation,
  shared-prefix isolation and cancellation during private transfers.
* Compute Sanitizer ran memcheck with full leak checking, racecheck,
  initcheck and synccheck on four focused cases. These covered quantized
  attention, paged transfers, long-history penalties and failure on a
  second stage. They reported zero errors, hazards and leaked bytes.
* The [Phase 8.1 coverage method](phase-8.1.md#verification) recorded
  **8,452 of 8,754 executable Rust lines (96.55%)**. The server build
  changed its executable path during the dual-device suite. Each raw
  profile was matched to its exact build ID before merging. The count
  excludes test code, Python and CUDA. The module declarations in
  `src/lib.rs` have no executable lines.
* Independent ECC code and security reviews were completed. The experimental
  quality checks have separate results above and remain failing on Qwen.

## Reproduction

Start with the [T4 environment](../README.md#reproduce-the-checks-on-a-t4)
and [three pinned checkpoints](../README.md#reproduce-the-phase-8-checks).
Keep the virtual environment active, set `VULK_MODELS` and use a fresh
reference directory. Run each group separately from the repository root.

```sh
export VULK_REFERENCE="$work/kv"
bash tools/reference/check-kv.sh

# Two devices, all four Compute Sanitizer tools and timing sweeps
CUDA_VISIBLE_DEVICES=0,1 VULK_DUAL=1 VULK_SANITIZE=1 VULK_BENCH=1 \
    bash tools/reference/check-kv.sh

# Eleven profiles, 6.5 hours of requested load if run serially
CUDA_VISIBLE_DEVICES=0,1 VULK_DUAL=1 VULK_KV_SOAK=1 \
    bash tools/reference/check-kv.sh

# Downloads the frozen corpus, generates fixtures and checks promotion
VULK_KV_QUALITY=1 bash tools/reference/check-kv.sh
```

For the combined comparison, install the [Phase 8.1 artifacts](phase-8.1.md#reproduction)
and set `VULK_PACKED=1` on the quality command. The quality group exits
nonzero on the current Qwen INT8 results. It retains the original limits
and prints the failed boundaries and corpus decisions. The other groups
run independently. The default script passed end to end. The longer
runs used individual invocations of the underlying tests so independent
jobs could share the T4s.

For individual measurements, use the same build on an otherwise idle T4.
`VULK_LONG_CONTEXT` includes 32 generated tokens. The selected model
directory must contain the matching artifacts for packed weights.

```bash
export CUDA_VISIBLE_DEVICES=0
source tools/reference/cuda12.sh
tests=(cargo test --locked --release --all-features)
flags=(--ignored --nocapture --test-threads=1)
"${tests[@]}" --test execution phase9_default_latency -- "${flags[@]}"
"${tests[@]}" --test residency phase9_pressure -- "${flags[@]}"

window() {
    VULK_LONG_MODEL="$1" VULK_LONG_CONTEXT="$2" VULK_LONG_BATCH="$3" \
        VULK_WEIGHT_PRECISION="$4" VULK_KV_PRECISION="$5" \
        "${tests[@]}" --test long_context phase9_long_latency -- "${flags[@]}"
}
for kv in fp16 int8; do
    window 0.5B 128,512,2048,4096,8192 1 fp16 "$kv"
    VULK_LONG_KV_MIB=25 window 0.5B 512 8 fp16 "$kv"
    window 3B 4096 1 fp16 "$kv"
    window SmolLM2 4096 1 fp16 "$kv"
done
window 0.5B 128 4 int8 int8
window 0.5B 128 16 packed-int4-g32 int8
window 0.5B 128 32 fp16 int8
```
