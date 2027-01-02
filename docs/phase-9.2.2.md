# Phase 9.2.2 · T4 long-context attention

**Release held.** All seven protected short-prompt throughput leads
over llama.cpp b13701 survived the main run in both relative orders.
The new kernels passed numerical checks. They did not deliver the
required sustained 3B performance. Keep Phase 9.2 available for rollout
and leave Phase 10 on hold.

The three open [9.2.1 targets](phase-9.2.1-analysis.md) are 3B first text
at 3,968 tokens (at most 3,499.50 ms) and streaming at 2,048 and 3,968
(at least 34 and 32 tokens/s). The other five limits, both run orders
for seven short-prompt leads over llama.cpp, energy and latency checks
remain in force.

The later [five-build comparison](phase-9.2.2/t4-prefill.md) selected
prefill alone for the T4 default. The tables below describe the original
candidate with all three changes enabled.

For the later default, see the [two-model validation and 3B repeat](phase-9.2.2/validation.md).

## Main run

All 96 [server invocations](phase-9.2.2/runs.zip) used the same 70 W
Tesla T4, GPU 0, with GPU 1 idle. Each model and workload group has
eight comparisons. Seed 921 rotates the three servers and reverses
the order for each cohort in the second half. The same pinned models,
FP16 weights and KV, client counts, prompts and generation limits apply.
The normal Vulk servers processed 128 → 128 and 2,048 → 64 traffic
before the two warm-ups and three measured trials at each length.
The [context table](phase-9.2.2/targets.csv) uses invocation medians.
The first nonempty text event ends first-text timing. The following
31 intervals determine the stream rate.

| Model | Input | 9.2 first ms | Candidate ms | Ceiling ms | 9.2 tokens/s | Candidate tokens/s | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 398.01 | 330.94 | 402.19 | 146.72 | 149.13 | 140 |
| 0.5B | 3,968 | 1,231.39 | 982.32 | 1,111.37 | 129.23 | 133.17 | 125 |
| 3B | 2,048 | 1,513.14 | **1,360.42** | 1,344.89 | 28.52 | **27.76** | 34 |
| 3B | 3,968 | 4,235.82 | **3,621.93** | 3,499.50 | 28.10 | **27.13** | 32 |

On 3B, prompt processing saved 153 and 614 ms versus 9.2. Even the
previously passing 2,048 first-text target missed by 15.54 ms. The
3,968 gap was 122.42 ms. The stream needs another 6.61 and 5.62 ms
per step on this card. Neither the control nor the candidate reproduced
the previous session's 3B streaming rates.

In the [per-invocation data](phase-9.2.2/invocations.csv), the median
of the candidate's sampled post-first-text SM clocks was 555 and 626 MHz,
versus 611 and 716 MHz for 9.2. The software power-cap flag was common
to both. Samples are classified approximately using client first-text
time and 100 ms polling. These observations show the cards' operating
conditions. They cannot establish which kernel caused a clock change.
No timing sample was excluded.

### Second T4

GPU 1 repeated four pairs for each 3B workload group after the main
run and legacy checks. GPU 0 was idle. This used another physical T4
in the same Kaggle session. The binaries, prompts and limits were
unchanged. The two GPUs' results are kept separate.

| 3B input | First text, ms | Required | Stream, tokens/s | Required |
|---|---:|---:|---:|---:|
| 2,048 | 1,333.37 | ≤1,344.89 | 31.56 | ≥34 |
| 3,968 | 3,545.33 | ≤3,499.50 | 30.22 | ≥32 |

The [second card](phase-9.2.2/confirm-single-targets.csv) reproduced
the original three misses. Even here, 3,968 first text needs 45.83 ms
less, and the stream needs 2.28 and 1.84 ms less per token. The
[single-client comparisons](phase-9.2.2/confirm-single-comparisons.csv)
show energy at 3.892 J/output for 2,048 → 64, a 27.0% saving from 9.1.
The 128 → 128 throughput comparison against 9.2 ranged from 0.77×
to 1.22× across pairs, with a 0.895× median. P95 first text and
gap increased by 14.1% and 10.8% on that workload. The 2,048 → 64
p95 gap increased by 7.7%. The historical limits still apply.

The [batched confirmation](phase-9.2.2/confirm-multi-comparisons.csv)
passed its throughput and p95 checks. The 3B leads over llama.cpp were
2.40% at eight clients, 9.07% at 32 clients and 1.34% on eight-client
prose. All three held in both orders. The [second arrival
trace](phase-9.2.2/confirm-multi-arrivals.csv) uses the same offsets.
The second card did not repeat the 0.5B suite.

### Throughput and efficiency

The [paired comparisons](phase-9.2.2/comparisons.csv) use median ratios
of per-invocation throughput. Positive values favor the candidate.

| Clients × input → output | 0.5B vs 9.2 | 0.5B vs llama.cpp | 3B vs 9.2 | 3B vs llama.cpp |
|---|---:|---:|---:|---:|
| 1 × 128 → 128 | −0.28% | +31.57% | −2.05% | −27.65% |
| 8 × 128 → 64 | −0.08% | +24.26% | +0.19% | +2.17% |
| 32 × 128 → 64 | −0.92% | +49.36% | +0.71% | +7.38% |
| 8 × 128 → 64 prose | +0.03% | +23.48% | −0.54% | +1.00% |
| 1 × 2,048 → 64 | +9.38% | −13.02% | +3.78% | −37.66% |
| 8 × 768 → 32 | +10.59% | −9.09% | +2.48% | −15.61% |

The 3B short single-client ratio was 0.979528 against a minimum 0.98.
That shape never selects the new kernels. Its result is a release
failure even though the difference cannot be attributed to those
kernels. All main p95 first-text and inter-event gap limits passed
against 9.2. At 2,048 → 64, 0.5B used 0.800 J/output and 3B used
4.225 J/output. The reductions from 9.1 were 45.7% and 20.7%.
Only 0.5B reached 25%. Peak sampled memory above baseline matched
the 9.2 control at 1,645 and 7,405 MiB. The [staggered arrival
results](phase-9.2.2/arrivals.csv) retain every request.

## What changed

The [Rust dispatch](../src/cuda/attention.rs) uses the existing optimized
FP16 route on a T4 with 16 query heads, two KV heads and width 128.
It checks the shape once per packed upload. The kernels reuse the page
table, the existing Qwen workspace and the original FP32 reduction order.
No new model format, allocation per layer, dependency or server flag
is required.

* A single sequence with 128 prompt rows and at least 2,048 previous
  tokens uses [four adjacent value channels per lane](../kernels/prefill.cu).
  That covers the last 15 chunks of a fresh 3,968-token prompt. The
  previous positions and attention mask still come from the packed rows.
* A single [eight-part decode](../kernels/phase0.cu) reads the eight
  physical page IDs for a complete round in two aligned groups of four.
  The last sample is 120 positions beyond the first. Short tails retain
  clamped loads and unaligned tables use scalar IDs. The ordered merge
  is unchanged. The existing 512-token transition selects the graph.
  Crossing 2,048 or 3,968 needs no recapture or extra graph key.
* Other shapes and precisions use their previous attention dispatch.
  In detailed direct profiles, partitioned attention has two event
  intervals, the scan and the merge. The context reports sum them.
  Ordinary graph timing still measures the entire forward pass.

## Diagnostics

The [resident-history test](../src/model/qwen2/tests/decode_profile.rs)
alternates direct and graph execution on identical inputs and shuffled
KV pages. It asserts bit-identical finite logits at all 62 positions.
It synchronizes scoreless prefill before reusing pinned host input.
The [event medians](phase-9.2.2/profile.csv) cover 31 steps per length.
These are separate diagnostic runs. Event overhead, power and clocks
can differ. Adding direct stage medians does not reconstruct replay time.

| 3B step, ms | Input | Scan | Merge | Gate/up | Down | Gather/head | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9.2.1 path | 2,048 | 2.515 | 0.382 | 13.110 | 6.734 | 2.443 | 28.795 |
| 9.2.1 path | 3,968 | 4.692 | 0.405 | 13.149 | 6.771 | 2.447 | 30.947 |
| Candidate | 2,048 | 2.892 | 0.439 | 13.300 | 6.828 | 2.461 | 29.565 |
| Candidate | 3,968 | 5.440 | 0.454 | 13.477 | 6.842 | 2.481 | 32.508 |

The scan grew by 2.55 ms between candidate windows. Dense MLP work
took about 20 ms at both lengths. The replay budgets for the entire
step, including service overhead, are 29.41 and 31.25 ms. A history
optimization leaves most of that fixed cost intact.

The [paired screen](phase-9.2.2/screen.csv) ran on GPU 1 during other
validation on GPU 0. In the first four invocations the candidate ran
first and last. Against 9.2.1, first-text medians went from 1,383.91
to 1,364.90 ms and from 3,654.15 to 3,626.46 ms. Streaming went from
30.50 to 29.34 and from 28.50 to 28.16 tokens/s. In the second block,
default cuBLAS ran first and last. It had no consistent advantage over
the existing algorithm selection. Decode uses the same cuBLAS path in
both. The power-cap flag was set throughout the sampled requests.
The screen is too small and variable to establish an incremental win.

The isolated vocabulary kernel reduced a 3.85–3.95 ms microbenchmark
to 2.64 ms. In the actual layer sequence it raised gather/head time
from about 2.44 to 2.67 ms. It was removed. Grouped heads, alternative
tile sizes, extra key/value staging, lookahead loads and a separate
score pass also failed to show enough benefit to replace the selected
paths.

## Accuracy and integration

Local verification passed 45 default and 125 all-feature Rust tests,
91 Python tests, Clippy with warnings denied, Rustdoc, formatting,
Ruff and ShellCheck. These counts overlap. The [archive replay
test](../tools/bench/test_recovery.py) checks the original 9.2.1 tables
and all three 9.2.2 reductions, including their expected release failures.
Passing that test means the failure is reproducible.

* All 24 [quality rows](phase-9.2.2/quality.csv) reproduce the previous
  values, covering 317,296 scored positions across models and settings.
  Both 128- and 256-row prefill, decode at 512 and 2,048, and windows at
  3,968, 8,192 and 16,384 have 100% top-1 agreement and zero measured
  perplexity change against their matched reference. The thresholds
  remain 99.9% and 0.1% per row.
* All 120 retrieval logit vectors matched. Beginning, middle and end
  accuracy was 6/20, 12/20 and 18/20 on 0.5B and 14/20, 16/20 and
  17/20 on 3B. Early retrieval is still weak on the smaller model.
  The [54 FP16 boundary results](phase-9.2.2/boundaries.csv) up to 32K
  for Qwen and 8K for SmolLM2 exactly reproduce 9.2.1.
* All 512 [ARC answers](phase-9.2.2/answers.csv) match 9.2.1. Both
  engines scored 82/128 and 58/128 on 0.5B and 117/128 and 97/128 on
  3B for Easy and Challenge. Batched prose hashes matched 9.2.1 in
  30/32 and 29/32 cases for Vulk. See the [individual answers and
  hashes](phase-9.2.2/answers.jsonl).
* The [transition test](../tests/long_context.rs) compares each cold,
  cached and mixed schedule against its own unoptimized direct result on
  both models. It retains cross-schedule equality at 509 and 2,045.
  At 4,093, the 0.5B cold and prefix-hit generations differ from the
  fifth token onward on both the frozen control and the candidate with
  graphs disabled. The last prefill has 125 versus 13 rows. This is
  an existing reproducibility limit across schedules. The tests do not
  establish a unique cause.
* The [GPU checks](phase-9.2.2/checks.txt) include 165 passing release
  tests, six focused CUDA checks, SmolLM2 CPU parity, three pressure
  and transfer tests, mixed windows, cancellation and reclamation,
  [8K and 16K serving](phase-9.2.2/windows.jsonl), HTTP streaming,
  INT8 offload and dual-T4 data, pipeline and NCCL execution. Six
  dual-device Rust tests and six HTTP/SSE checks passed. Suite counts
  overlap. Compute Sanitizer memcheck, racecheck, synccheck and initcheck
  reported no errors or hazards on the focused attention test.
* The [shuffled](phase-9.2.2/shuffled.csv) and
  [contiguous](phase-9.2.2/contiguous.csv) sweeps produced 620 rows
  apiece. They check exact FP16 reference and replay equality plus a
  separate FP32 comparison. The largest absolute FP32 difference was
  0.0009713 against a 0.005 limit. The final 15 prefill chunks summed
  over 36 layers took 1,493 and 1,495 ms in these isolated probes.
* All 15 [legacy checks](phase-9.2.2/legacy.csv) passed over four
  alternating pairs. The historical labels `9` and `9.1` denote 9.2
  and this candidate. A shared build directory initially supplied two
  identical executables. That pair was discarded before timing. The
  control was rebuilt in an isolated directory and the [test binary
  hashes](phase-9.2.2/legacy-binaries.json) verified.

## Decision

The comparison with 9.2 includes work from both 9.2.1 and 9.2.2.
The small 9.2.1 screen cannot establish a reliable incremental speedup.
Neither physical card cleared the three original gates. The gap on the
faster card still exceeds a millisecond per token at both lengths.
Prioritize sustained single-row MLP throughput and energy per step
alongside the KV scan. Require a repeatable paired improvement on
the same card before adopting a kernel change. Retain exact accumulation,
the 128-row chunk, fixed workload order and all current thresholds.

## Reproduction

The [benchmark procedure](../tools/bench/README.md#phase-922) covers
the resident-history profile, sanitizer commands and telemetry format.
The [server hashes](phase-9.2.2/servers.sha256) cover the timed builds
and the two ablation controls. The [diagnostic archive](phase-9.2.2/diagnostics.zip)
contains the stage events, kernel trials and screens. It is separate
from the scored runs. To reproduce the tables locally, run each reduction
individually. A missed gate causes a nonzero exit after writing the CSVs.

```bash
results=$(mktemp -d)
python3 -m zipfile -e docs/phase-9.2.2/runs.zip "$results"
python3 tools/bench/recovery.py reduce "$results"
python3 tools/bench/recovery.py reduce "$results" --models 3B --confirm single
python3 tools/bench/recovery.py reduce "$results" --models 3B --confirm multi
python3 tools/reference/compare_results.py default docs/phase-9.2.2/legacy.csv --pairs 4
```

The archived run selected the candidate automatically at `7c9247a`.
To select the same three paths now, build with
`VULK_T4_EXPERIMENT=prefill,decode,mlp`. The T4 default keeps the original
decode and cuBLAS selection. For the exact historical control, use the
frozen Phase 9.2 server built from
`219a0efe21835fbe482e9d37eb0fee13c234a88787ceb9e557ff34f91f3728f8`.
Drain in-flight requests before switching. Checkpoints and on-disk
formats are unchanged.
