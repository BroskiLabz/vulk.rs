# Phase 8.1 · Calibrated weight quantization on T4

**Keep FP16 as the default for target and draft.** Qwen2.5 3B with
group-32 GPTQ INT8 was the only uniform recipe to clear both numerical
thresholds on the original and expanded samples. Its weight payload fell
42.14%. At batch 32 it delivered 294.83 output IDs/s, up from 152.16 with
Phase 8 INT8. FP16 still led at 434.44 IDs/s. All compressed modes remain
opt-in and experimental. KV was FP16 throughout.

## What changed

* The existing Rust loader, CPU and CUDA decoders, placement planner and
  server share [precision and layout](../src/model/quantization.rs).
  Existing `fp16`, `int8` and `int4` choices keep their meaning. The last
  two run the Phase 8 round-to-nearest (RTN) converter at load with a
  default group of 128. Uniform modes also accept `-g64` and `-g32`.
* `packed-int8-g32` and `packed-int4-g32` consume offline projections
  alongside the original BF16 files. The artifact records the method.
  No calibration runs inside the server. The target and draft can use
  different formats. A common `--quant-group-size` must agree with any
  explicit suffixes.
* `mixed-int4-int8` uses the [fixed 3B assignment](../tools/reference/mixed-3b.json).
  Of 252 projection matrices, 208 use INT8 and 44 use INT4. A matrix count
  overstates the share of INT8 coefficients because shapes differ. Total
  storage including non-projection tensors is 7.97 bits per parameter.
  This mode has its own report and never counts as a uniform INT4 success.

## Quality

Each pair shows **relative perplexity change / top-1 agreement** against
FP16. Lower change and higher agreement are better. INT8 needs ≤1% and
≥98%. INT4 needs ≤5% and ≥90%. The separate mixed row uses the INT4 limits
for comparison. Decisions use unrounded numbers. The original 16 passages
remain a separate check with 680 scored positions per Qwen checkpoint and
874 for SmolLM2.

| Model | Weights | Method | Original RTN-128 | Selected group 32 | Result |
| --- | --- | --- | ---: | ---: | --- |
| 0.5B | int8 | awq | -0.09% / 97.50% | -0.39% / 97.50% | miss |
| 0.5B | int4 | sequential | +35.94% / 65.59% | +18.87% / 75.88% | miss |
| 3B | int8 | gptq | +0.84% / 97.79% | -0.10% / 98.38% | pass |
| 3B | int4 | awq | +116.54% / 61.18% | +9.95% / 83.82% | miss |
| 3B | mixed | awq | — | +5.47% / 88.97% | miss |
| SmolLM2 | int8 | awq | +0.01% / 96.11% | -0.11% / 97.94% | miss |
| SmolLM2 | int4 | awq | +71.30% / 58.01% | +30.79% / 68.31% | miss |

**New evaluation.** Each model has 51,150 scored positions across 50
articles and a separate 16,380 positions across four 4,096-token articles.
The result column applies to the 50 articles. The [numerical results](phase-8.1/quality.csv)
also include absolute perplexity, top-5 overlap, KL divergence, cosine
similarity and maximum layer and attention relative L2. CSV changes and
agreements are fractions. Each task score covers the same 12 probes per
model and mode, independent of the text split.

| Model | Weights | Held-out RTN-128 | Held-out selected | Long selected | Probes | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0.5B | int8 | -0.37% / 98.07% | -0.22% / 98.71% | -0.08% / 98.94% | 4/12 | pass |
| 0.5B | int4 | +39.31% / 71.18% | +9.97% / 81.73% | +11.73% / 82.81% | 1/12 | miss |
| 3B | int8 | +0.01% / 98.82% | -0.02% / 99.16% | +0.07% / 99.20% | 11/12 | pass |
| 3B | int4 | +43.53% / 75.98% | +4.36% / 87.82% | +4.17% / 88.44% | 11/12 | miss |
| 3B | mixed | — | +0.80% / 93.03% | +0.84% / 93.41% | 11/12 | pass |
| SmolLM2 | int8 | +0.21% / 97.58% | +0.13% / 98.51% | +0.05% / 98.49% | 0/12 | pass |
| SmolLM2 | int4 | +51.19% / 67.05% | +15.51% / 79.01% | +17.71% / 78.80% | 0/12 | miss |

The [scorer](../tools/reference/evaluation.py) compares each model with
its own FP16 outputs. It checks the output head before reusing cached
hidden states, computes full-vocabulary logits in blocks of 128 positions,
and samples attention and residual outputs every 64 tokens. Reports
include 1,000 paired document bootstrap draws and disagreement counts by
FP16 top-two logit margin. On 3B INT8, 404 of 429 held-out disagreements
had a gap below 0.1. None had a gap of 1 or more. On 3B INT4, 419
disagreements had a gap of at least 1. This loss is already present in the
independent reconstructed model before running a Rust projection.

The functional checks cover language, facts, math, programming, two
languages beyond English, formatting, repetition, multi-turn recall and
retrieval through a long prompt. FP16 scored 5/12 on 0.5B, 11/12 on 3B
and 0/12 on SmolLM2. One miss changes the score by 8.33 percentage points.
Both 0.5B recipes miss the proposed task-loss limits of 1 point for INT8
and 3 points for INT4. The 3B modes matched the FP16 total. The SmolLM2
floor gives no evidence of preserved task ability. These probes cannot
establish population-level accuracy to a one-point margin.

## Calibration and selection

[Corpus preparation](../tools/reference/corpus.py) checks the archive hash
and chooses articles in digest order from the pinned
[WikiText-2 raw archive](https://huggingface.co/datasets/ggml-org/ci/tree/927b3642933080f1b0e811e2f916e14c292992f9).
The text comes from Wikipedia contributors via
[WikiText](https://huggingface.co/datasets/Salesforce/wikitext), CC BY-SA 3.0.
Duplicate titles and changed manifests fail validation. Training data
provides 128 documents, with the first 128 tokens of each used for
calibration (16,384 tokens). Validation provides 20 documents of up to
512 tokens (10,220 scored positions). Only the evaluator scores test
articles. The long documents are removed from the 50-article test set.
The original passages and task cases are excluded from fitting.

[Candidate screening](../tools/reference/candidates.py) fits one decoder
layer at a time and resets the model between trials. It records activation
maxima, channel variances, outliers, weight error, projection output error
and the effect of quantizing each projection family in isolation. For 3B
INT4, layer 32's attention output had the largest sampled projection error
(17.4% relative L2). Across all layers, isolating the MLP gate caused the
largest top-1 loss (83.8% agreement). The corresponding most sensitive
families on 0.5B and SmolLM2 were the MLP down projections.

The [105 development trials](phase-8.1/candidates.csv) include different
group sizes, recipe variants and mixed experiments. Only symmetric uniform
formats enter the uniform ranking. Compare memory eligibility first, then
the two quality limits. Minimize the worse of relative perplexity increase
and disagreement, each divided by its allowed limit. Break ties by recipe
order, bytes, then KL. Mixed trials spend spare bytes in descending order
of squared projection error per extra byte. Only the measured 3B AWQ
assignment ships. Screening time in the CSV includes development scoring
and depends on concurrent work.

* RTN-128 on 3B INT4 lost substantial accuracy. Reducing the group to 32
  reached 80.53% top-1 on development. Clipping reached 82.04% and
  activation-weighted clipping reached 85.69%. Asymmetric group-32
  quantization reached 85.97% with 5.24% higher perplexity. That path
  needs zero points and missed both thresholds. The production format
  has no zero points. The asymmetric candidate is evaluation-only.
* [AWQ](https://arxiv.org/abs/2306.00978) motivated searching shared
  channel scales for Q/K/V and gate/up fan-outs. Fold the reciprocal
  into the preceding RMSNorm, preserve biases and recompute activations
  for weighted clipping. Reject a pre-quantization layer transform with
  relative L2 ≥1%. The selected 3B INT4 recipe reached 86.93% agreement
  and +4.12% perplexity on development.
* [GPTQ](https://arxiv.org/abs/2210.17323) motivated damped second-order
  compensation within each group. Local blocks bound memory and discard
  cross-group curvature. Sequential replay feeds quantized upstream
  outputs to later layers. It won on 0.5B INT4. Block GPTQ won on 3B INT8.
* A [GPTAQ](https://proceedings.mlr.press/v267/li25dn.html)-inspired
  blockwise ridge correction against clean activations hurt every model.
  On 3B INT4 it fell to 46.13% agreement. This simplified experiment
  does not measure the full paper algorithm. [AutoRound](https://arxiv.org/abs/2309.05516)
  would add iterative optimization of rounding. It was reviewed and
  remains unmeasured here.

### Implementation comparisons

The official Qwen2.5 Instruct configurations for 0.5B
([GPTQ INT8](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8/blob/main/config.json),
[GPTQ INT4](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/blob/main/config.json),
[AWQ](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/blob/main/config.json))
and 3B
([GPTQ INT8](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8/blob/main/config.json),
[GPTQ INT4](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4/blob/main/config.json),
[AWQ](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-AWQ/blob/main/config.json))
use groups of 128. Their GPTQ configurations use symmetric codes, 1%
damping, sequential processing and no activation-order permutation.
Their 4-bit AWQ configurations include zero points. These files informed
the comparisons. No published model scores or third-party packed weights
are substituted for measurements of vulk.rs.

[llama.cpp's importance matrix](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md)
and [quantizers](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)
informed the activation and symmetric/affine comparisons.
[ExLlamaV2 conversion](https://github.com/turboderp-org/exllamav2/blob/master/doc/convert.md)
informed measuring quality per byte before fixing an assignment.
[mistral.rs](https://github.com/EricLBuehler/mistral.rs/blob/master/mistralrs-core/src/pipeline/normal.rs)
illustrates the distinction between in-situ conversion and reusable
quantized checkpoints. [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/quantization/mode.py)
separates weight and KV precision. This implementation likewise leaves
KV layout independent of weight precision.

## Storage and loading

A [vulk-v1 sidecar](../src/model/weights/artifact.rs) is a safetensors file.
Keep the BF16 checkpoint and its original config. The seven metadata
keys are `format`, `revision`, `bits` (`4`, `8` or `4+8`), `group`, `recipe`,
`source_sha256` and `calibration_sha256`. The source digest covers the
original shards in filename order. Rust checks the actual parsed config
and the shard digest against the pinned revision. Uniform calibration
digests identify the offline input and must be lowercase SHA-256 hex.
The evaluator recomputes that digest. The fixed mixed profile also
requires the exact full-calibration digest at load. These checks do
not authenticate a producer. Use artifacts from a trusted export.

For a projection with R outputs and K inputs, store `.codes` as a
row-major U8 tensor of shape [R, ceil(K × bits / 8)] and `.scales` as
FP16 [R, ceil(K / group)]. Codes are two's complement with signed range
±7 or ±127. The even column goes into the low nibble, and unused high
nibbles are zero. Reject the most negative code, invalid padding,
nonpositive or nonfinite scales and scales whose extreme products overflow
FP16. AWQ also supplies the folded FP16 layer norms. Biases, embeddings,
the tied output projection and final norm come from the original checkpoint.
The loader validates the full tensor inventory and byte ranges, then reads
one projection or fused group at a time. Checked allocation sizes and the
fixed assignment also drive per-stage and replica accounting. Reconstruction
scratch holds at most the largest needed projection per stage.

## CUDA and performance

[Turing-capable CUTLASS paths](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/functionality.md)
and [Marlin](https://github.com/IST-DASLab/marlin) informed the kernel
comparison. The original Marlin kernel requires SM 8.0 or newer. The T4
provides SM 7.5. [vLLM's AWQ dispatch](https://docs.vllm.ai/en/v0.10.1/api/vllm/model_executor/layers/quantization/awq.html)
also switches between packed multiplication and reconstruction. We measured
the crossover on the T4 using the actual layer shapes.

[Dispatch](../src/cuda/quantization.rs) uses the same decision for kernel
selection and fallback counters. The [kernels](../kernels/quantization.cu)
unpack signed pairs and round the scaled products to FP16. FP32 partial
sums accumulate across K. One warp per output row handles a single token.
For 2–32 tokens and widths divisible by 32, four warps use Turing
`mma.sync.m16n8k8`, share partial sums and write disjoint output positions.
The warp dot product also handles widths divisible by four through eight
tokens when the Tensor Core path cannot run. Other shapes and direct mode
use vectorized reconstruction where possible, scalar tails otherwise and
cuBLAS. A separate handle disables
[reduced-precision reductions](https://docs.nvidia.com/cuda/archive/12.8.0/cublas/index.html#gemm-algorithms-numerical-behavior)
for reconstructed projections. Applying this setting to all GEMMs changed
FP16 layer and replay results. Restoring the original handle for FP16
resolved both regressions without changing tolerances.

### Projection timings

These are sums of four median CUDA event durations for one 3B layer at
32 input rows in microseconds. Each projection has three warmups and
nine measured calls. Each sum covers QKV, attention output, gate/up and
down projection. Unpack time is included in expanded time. These numbers
come from the dispatch sweep before fixing the 32-row cutoff.

| Format | Phase 8 expanded | Of which unpack | New expanded, group 32 | New packed, group 32 |
| --- | ---: | ---: | ---: | ---: |
| INT8 | 4,080.0 | 3,166.9 | 1,964.0 | 1,239.7 |
| INT4 | 3,277.8 | 2,370.7 | 1,831.4 | 1,202.4 |

Phase 8 dense FP16 took 934.7 µs. Unpacking accounted for 77.6% of
the INT8 and 72.3% of the INT4 expanded time. At 48 tokens some packed
paths were already slower. For example the original group-128 INT8 QKV
shape took 155.46 µs packed versus 145.41 µs expanded with the new kernels.
The fallback avoids applying the small-batch speedup assumption to prefill.

### End-to-end comparison

The [same release benchmark](../tests/execution.rs) ran on the same T4
with CUDA 12.8, optimized execution and one warmup plus five timed bursts.
The two rate columns are median output IDs/s including prefill at batches
**1 / 8 / 32**, with 12 output IDs per request. The ratio compares batch 32.
The p95 column reports rolling first-token / inter-token milliseconds.
The final two columns count resident weights and savings relative to FP16.
The [raw measurements](phase-8.1/performance.csv) include original p95
values, load time, scale bytes, scratch, workspace, replay and fallback
counts. One model was loaded at a time. A separate 4,094-token prompt
plus two output positions exercised the context boundary.

| Model | Weights | Phase 8 | Phase 8.1 | Ratio | p95 ms | MiB | Saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | fp16 | 169.29 / 1093.93 / 2329.10 | 168.82 / 1090.31 / 2308.19 | 0.991× | 83.1 / 15.3 | 942.29 | 0.00% |
| 0.5B | int8 | 166.75 / 523.98 / 1047.78 | 188.94 / 999.69 / 1848.75 | 1.764× | 113.8 / 20.0 | 622.37 | 33.95% |
| 0.5B | int4 | 180.96 / 545.03 / 1173.05 | 198.60 / 1055.94 / 1921.89 | 1.638× | 111.0 / 19.6 | 451.75 | 52.06% |
| 3B | fp16 | 35.03 / 212.29 / 437.44 | 34.90 / 211.94 / 434.44 | 0.993× | 477.2 / 84.5 | 5885.96 | 0.00% |
| 3B | int8 | 30.66 / 74.71 / 152.16 | 37.80 / 164.28 / 294.83 | 1.938× | 710.6 / 124.0 | 3405.34 | 42.14% |
| 3B | int4 | 34.02 / 80.74 / 175.48 | 39.86 / 180.35 / 314.48 | 1.792× | 676.2 / 117.8 | 2082.34 | 64.62% |
| 3B | mixed | — | 38.06 / 165.37 / 292.74 | — | 737.7 / 129.1 | 2932.34 | 50.18% |
| SmolLM2 | fp16 | 368.56 / 2115.50 / 4632.24 | 367.84 / 2110.92 / 4586.78 | 0.990× | 44.0 / 7.7 | 256.57 | 0.00% |
| SmolLM2 | int8 | 337.46 / 1373.71 / 2750.34 | 402.77 / 2217.62 / 4273.93 | 1.554× | 50.5 / 8.7 | 161.65 | 37.00% |
| SmolLM2 | int4 | 356.74 / 1430.29 / 3038.58 | 404.39 / 2388.32 / 4441.05 | 1.462× | 48.9 / 8.4 | 111.02 | 56.73% |

* **Memory passed** for every uniform recipe, including scales and FP16
  exceptions. Payload excludes KV, allocator overhead, CUDA graphs and
  workspace. The optimized scratch budgets for 0.5B, 3B and SmolLM2 are
  16.63, 86.00 and 3.38 MiB per full model. Mixed saves 50.18%.
* **Speed passed** for both 3B batch-32 improvements against the 1.5×
  target. Every uniform batch-1 comparison improved. The largest FP16
  throughput reduction was below 1% and the worst FP16 p95 increase was
  below 2%. These are single-session measurements. The 3B quantized
  throughputs still trail FP16 in this concurrent workload.
* **Startup** still reads and hashes the full originals. On 3B, load time
  moved from 60.22 to 41.26 s for INT8 and from 62.81 to 40.73 s for INT4.
  Calibration and offline export are excluded from these load times.

### Context and concurrency

The 3B context benchmark ran a single burst per shape with independent
synthetic prompts, EOS suppressed and graphs enabled. For a single request,
prefill includes the first output ID. Decode counts only the remaining IDs.
The concurrent column covers 32 submissions of 2,048 input and 128 output
IDs. Each run used 8,192 KV pages, reached a peak batch of 18 and recorded
no preemptions. At this cap the experiment cannot demonstrate an increase
in request capacity from the weight savings.

| Weights | 2,048 + 128 prefill / decode IDs/s | 3,840 + 256 prefill / decode IDs/s | 32 submissions, output IDs/s |
| --- | ---: | ---: | ---: |
| FP16 | 761.82 / 29.15 | 458.04 / 24.68 | 38.63 |
| INT8 | 622.32 / 35.62 | 402.80 / 29.33 | 34.80 |
| INT4 | 639.98 / 38.00 | 410.16 / 30.78 | 35.46 |
| Mixed | 623.90 / 36.35 | 403.82 / 29.91 | 34.48 |

Rolling latencies combine the 128, 512, 2,048 and 3,840-token single
requests with the long concurrent burst. The first-token numbers include
queuing. A sufficiently long prefill can dominate even with faster decode.

| Weights | First token p50 / p95 / p99 (seconds) | Inter-token p50 / p95 / p99 (ms) |
| --- | ---: | ---: |
| FP16 | 40.52 / 97.80 / 100.23 | 52.28 / 56.27 / 58.10 |
| INT8 | 45.15 / 108.53 / 111.24 | 58.46 / 65.71 / 66.06 |
| INT4 | 44.50 / 106.87 / 109.53 | 54.90 / 61.67 / 62.87 |
| Mixed | 45.71 / 109.76 / 112.47 | 57.25 / 63.63 / 64.89 |

## Verification

The single-device regression suite passed 132 tests. Six more two-device
Rust checks covered transfer and distributed execution. The generation
matrix ran 25 single-device and 24 dual-suite configurations, including
direct comparisons, graph replay, cancellation, prefix reuse, draft
models, replicated targets and split layers. Counts include repeated
controls across modes.

All nine packed HTTP checks and the six distributed FP16 HTTP checks
passed, including JSON, streaming, disconnect recovery and shutdown.
For measurement, a workspace-only rustc wrapper added
`-C instrument-coverage -C link-dead-code` to the all-features release
build. LLVM profiles were matched to binaries by build ID. Taking the
union of executed lines across binaries and excluding test-only modules
and functions, LLVM recorded 7,654 of 7,941 executable Rust source lines
(96.39%). The module declarations in `src/lib.rs` have no executable
lines. CUDA and Python code are outside this count.

### Reference reductions

With the original PyTorch reduction policy, the Phase 8 0.5B RTN INT8
first-layer error was 0.064453 against a 0.0625 limit. Restoring the old
cuBLAS handle for RTN met the limit but failed an exact FP32 projection
test. For 32 tokens, 19 outputs and width 11,008, it differed on 328 of
608 values at both tested output offsets. This also reproduced on larger
matrices. The runtime therefore keeps strict FP32 reductions for all
reconstructed projections.

The [PyTorch fixture generator](../tools/reference/quality.py) disables
reduced-precision FP16 GEMM reductions during quantized execution checks
and restores both global reduction settings even on failure. Regenerate
the fixtures with this version before comparing. That reduced the original
0.5B layer error to 0.053711 with the same prompt, weights and tolerance.
FP16 reference generation, development ranking, corpus scoring and
functional evaluation retain their original settings.
All 11 regenerated reports matched their saved scores and greedy IDs.
The smaller checkpoints also gained source and calibration hashes, which
matched their development records.

The independent CUDA parity run covered the three FP16, six selected
uniform and one mixed configurations. It checked first-layer states,
final hidden states and logits against Transformers, then exercised
optimized prefill and decode for packed weights. The 20 direct greedy
decisions matched their corresponding references. Compute Sanitizer
reported zero errors under memcheck, initcheck and synccheck, zero
reported racecheck hazards and zero leaked bytes for the packed projection
suite. Racecheck targeted `quantized_product`, `quantized_gemm` and
`dequantize`. These tests establish execution fidelity for the inputs
tested. They do not imply that compressed outputs equal FP16.

The portable CPU decoder passed all ten comparisons using the packed
reference directory, including FP16 controls. The largest absolute logit
error was 0.112305 and the largest relative L2 was 0.79%. The original
nine Phase 8 CPU comparisons also passed, with maxima of 0.123047 and
1.26%. These are short forward checks on IDs `[1, 10, 42]`.

### Sustained workloads

Each [engine profile](../tests/common/deployment.rs) checks idle page
accounting, replica health and deterministic greedy output. After warmup
it checks that reported free device memory stays within 64 MiB of the
initial lower bound. Draining must leave no live or reserved pages.

| Workload | Minutes | Completed | Cancelled | Committed IDs |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3B INT8 | 30 | 13,905 | 1,030 | 195,700 |
| Qwen 3B INT4 | 60 | 31,838 | 2,358 | 448,088 |
| Qwen 0.5B INT4 | 30 | 88,750 | 6,574 | 1,249,072 |
| SmolLM2 INT8 | 30 | 191,739 | 14,203 | 2,675,727 |
| Qwen 3B mixed | 30 | 14,742 | 1,092 | 207,480 |
| Qwen 3B INT4 with graphs | 30 | 15,607 | 1,156 | 219,652 |
| Qwen 3B INT4 with 0.5B INT8 draft | 30 | 19,310 | 1,430 | 271,768 |
| Qwen 3B INT4 with six KV pages | 30 | 4,914 | 702 | 70,200 |
| Qwen 3B INT4 with two replicas | 30 | 21,558 | 1,597 | 303,408 |
| Qwen 3B INT4 with two stages | 30 | 17,901 | 1,326 | 251,940 |

The ten engine workloads completed 420,264 requests, cancelled
31,468 and recorded zero failures. Six pages forced 2,106 preemptions.
The two replicas received 11,578 and 11,577 submissions. The pipeline
transferred 5,225,041,920 bytes and overlapped stage execution.
The draft proposed 242,446 IDs. The separate 30-minute 3B INT4 HTTP
test completed 2,405 rounds including JSON, SSE and cancellation.
Sampled server RSS peaked 136 KiB above its warm baseline.

## Reproduction

Start with the [pinned Kaggle setup](../README.md#reproduce-the-checks-on-a-t4),
including CUDA 12.8, the release toolchain and all three snapshots.
Allow additional disk space for packs and evaluation files. Use separate
output directories and avoid concurrent writers. In a fresh working
directory, set `work` and `VULK_MODELS` as in the README and run the
following from the repository root.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python tools/reference/quality.py "$VULK_MODELS" "$work/ref" --download
python tools/reference/corpus.py --output "$work/corpus"
python tools/reference/evaluation.py "$VULK_MODELS" "$work/corpus" "$work/previous"

args=("$VULK_MODELS" "$work/corpus" "$work/packs")
python tools/reference/candidates.py "${args[@]}"
# Include the extra error-compensation trial even for INT8 winners.
python tools/reference/candidates.py "${args[@]}" --stage matched --pack
python tools/reference/candidates.py "${args[@]}" --mixed

export VULK_REFERENCE="$work/final" VULK_MIXED_REFERENCE="$work/mixref"
python tools/reference/evaluation.py "$VULK_MODELS" "$work/corpus" "$VULK_REFERENCE" --packs "$work/packs"
python tools/reference/evaluation.py "$VULK_MODELS" "$work/corpus" "$VULK_MIXED_REFERENCE" --packs "$work/packs" --mixed
```

The default candidate run selects uniform recipes by development score.
The saved experimental screen also contains earlier INT8 promotion trials
from intermediate selections. Re-running the final ranking need not recreate
those rejected mixed trials. Compare the selected method and group with
the table. `--quick` uses shorter calibration inputs for smoke tests and
cannot reproduce these measurements. Keep development, historical,
uniform, mixed and RTN reports separate.

Install each generated file beside its matching checkpoint. This example
uses hard links on the same filesystem and fails if a destination already
exists. Use a fresh checkpoint directory for a different pack of the same
bit width. Original shards are never modified.

```bash
for size in 0.5B 3B SmolLM2; do
    for mode in int4 int8; do
        ln "$work/packs/$size-$mode.safetensors" "$VULK_MODELS/$size/vulk-$mode.safetensors"
    done
done
ln "$work/packs/3B-mixed.safetensors" "$VULK_MODELS/3B/vulk-mixed.safetensors"

export VULK_PACKED=1
CUDA_VISIBLE_DEVICES=0,1 VULK_DUAL=1 VULK_SANITIZE=1 VULK_BENCH=1 \
    VULK_QUANT_SOAK=1 bash tools/reference/check-quantized.sh
bash tools/reference/cuda12.sh cargo test --locked --release --all-features \
    --lib quantized_projection_profile -- --ignored --nocapture
bash tools/reference/cuda12.sh target/release/vulk-server \
    --model "$VULK_MODELS/3B" --weight-precision packed-int8-g32
```

The full packed run schedules six hours of load profiles if run serially,
including the additional half-hour six-page pressure case. On two devices,
independent single-GPU workloads can overlap. Keep memory drift checks
isolated on each device. For the legacy regression suite, unset
`VULK_PACKED` and `VULK_MIXED_REFERENCE` and point `VULK_REFERENCE` back
at the original reference directory before following the README.

