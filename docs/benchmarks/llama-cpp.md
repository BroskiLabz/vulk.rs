# vulk.rs vs llama.cpp on one NVIDIA T4

This report covers Phase 9.1. See [Phase 9.2](../phase-9.2.md) for the repeat with optimized long-context attention.

**Use vulk.rs for batches of short prompts. Favor llama.cpp for long inputs.**
The advantage depends on model size, prompt length and concurrency. Both engines
scored equally on the sampled questions. These results cover FP16 serving on
one Kaggle machine on 24 December 2026.

The [long-context investigation](long-context.md) breaks down the delay
by GPU operation and tests which changes are worth pursuing.

The main comparison covers **2,784 timed requests and 168,960 generated
tokens**. Within each workload the winner was consistent across four pairs.

* **Short prompts.** With 32 clients, Vulk delivered 51.5% more output
  tokens/s on 0.5B and 8.9% more on 3B. On natural prose with eight
  clients, its leads were 26.9% and 3.3%. With one 3B client llama.cpp
  finished a 128-token response about 123 ms sooner.
* **Long prompts.** For one client and 2,048 input tokens, llama.cpp
  delivered more than twice the throughput on both models. On 3B, the
  gap in median first-text time was 2.12 s out of a 2.61 s difference in
  median completion time. Even after first text, the median stream rate
  was 28.7 vs 37.0 tokens/s. On 0.5B, first-text time accounted for
  almost the entire gap.
* **Tail latency.** The 3B 32-client throughput win came with a tradeoff.
  Median completion fell by 607 ms, but p95 time to first text rose by
  163 ms. Applications with a strict first-response deadline should measure
  both.

## Speed and latency

All paired values are **Vulk / llama.cpp**. The workload shows model size
and concurrent clients × input tokens → output tokens per client. Positive
speed differences favor Vulk. Times are milliseconds.

| Workload | Output tokens/s | Vulk speed difference | Range across pairs | First p50 | First p95 | Finish p50 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B · 1 × 128 → 128 | 169.5 / 131.4 | +28.8% | +27.9% to +30.0% | 13 / 19 | 13 / 22 | 751 / 968 |
| 0.5B · 1 × 2048 → 64 | 47.4 / 100.6 | −52.9% | −53.1% to −52.8% | 850 / 148 | 857 / 151 | 1348 / 634 |
| 0.5B · 8 × 128 → 64 | 1083.7 / 860.8 | +25.8% | +24.9% to +26.8% | 56 / 82 | 82 / 88 | 459 / 586 |
| 0.5B · 32 × 128 → 64 | 2317.9 / 1530.4 | +51.5% | +51.3% to +52.2% | 170 / 200 | 327 / 321 | 819 / 1316 |
| 0.5B · 8 × 768 → 32 | 184.9 / 339.0 | −45.4% | −45.8% to −44.8% | 717 / 297 | 1162 / 477 | 1318 / 728 |
| 0.5B · 8 × 128 → 64 prose | 1085.5 / 854.9 | +26.9% | +25.3% to +27.1% | 56 / 82 | 82 / 86 | 459 / 590 |
| 3B · 1 × 128 → 128 | 35.7 / 37.0 | −3.6% | −4.1% to −2.9% | 55 / 61 | 56 / 63 | 3575 / 3452 |
| 3B · 1 × 2048 → 64 | 12.8 / 26.6 | −52.0% | −52.1% to −51.9% | 2819 / 697 | 2827 / 704 | 5014 / 2400 |
| 3B · 8 × 128 → 64 | 219.1 / 213.7 | +2.6% | +2.3% to +2.7% | 283 / 382 | 406 / 388 | 2286 / 2388 |
| 3B · 32 × 128 → 64 | 485.2 / 446.2 | +8.9% | +8.3% to +9.1% | 860 / 863 | 1626 / 1463 | 3944 / 4551 |
| 3B · 8 × 768 → 32 | 48.2 / 79.2 | −39.2% | −39.8% to −38.6% | 2671 / 1654 | 4280 / 2207 | 5007 / 3174 |
| 3B · 8 × 128 → 64 prose | 218.0 / 211.0 | +3.3% | +3.0% to +3.6% | 278 / 395 | 415 / 408 | 2297 / 2420 |

Output tokens/s counts all clients over the elapsed time of three bursts,
including prompt processing and scheduling. Rates are medians of four trials.
Differences use the median of the four paired ratios, before rounding.
First text is the first nonempty streamed event. Finish includes the final
stream marker. Stream rate divides output tokens after the first by elapsed
time between the first and last visible events. Latencies pool 12, 96 or
384 requests per engine and workload.
The nearest-rank p95 for a single client is the maximum of only 12 requests.

Startup is excluded. As a separate operational observation, 3B in the
32-slot fixed-length runs took about 25.4 s vs 2.8 s from launch to ready.
Filesystem caches, CUDA initialization and the loaders differ. This was
not a controlled cold-start test.

## GPU energy and memory

For 3B with 32 clients Vulk used 7.5% less GPU energy per output token and
52 MiB more VRAM. With one 2,048-token prompt its GPU energy cost per
output token more than doubled. Host memory was consistently lower for Vulk.
GPU memory was close for a single client and slightly higher for Vulk in
the batched profiles.

| Workload | GPU J/output token | Vulk energy difference | Peak VRAM MiB | Server RSS MiB | CPU cores |
|---|---:|---:|---:|---:|---:|
| 0.5B · 1 × 128 → 128 | 0.396 / 0.519 | −23.8% | 1169 / 1157 | 540 / 832 | 1.01 / 1.01 |
| 0.5B · 1 × 2048 → 64 | 1.436 / 0.677 | +112.3% | 1169 / 1161 | 540 / 833 | 1.00 / 1.27 |
| 0.5B · 8 × 128 → 64 | 0.063 / 0.078 | −19.5% | 1637 / 1553 | 591 / 976 | 1.04 / 1.23 |
| 0.5B · 32 × 128 → 64 | 0.029 / 0.044 | −33.3% | 1637 / 1583 | 594 / 1016 | 1.08 / 1.50 |
| 0.5B · 8 × 768 → 32 | 0.366 / 0.196 | +86.9% | 1637 / 1609 | 595 / 1058 | 1.01 / 1.72 |
| 0.5B · 8 × 128 → 64 prose | 0.063 / 0.078 | −19.7% | 1637 / 1555 | 592 / 975 | 1.05 / 1.22 |
| 3B · 1 × 128 → 128 | 1.934 / 1.841 | +5.1% | 6231 / 6233 | 518 / 1171 | 1.00 / 1.02 |
| 3B · 1 × 2048 → 64 | 5.300 / 2.569 | +106.3% | 6231 / 6243 | 518 / 1172 | 1.00 / 1.08 |
| 3B · 8 × 128 → 64 | 0.313 / 0.319 | −1.9% | 7391 / 7323 | 595 / 1323 | 1.01 / 1.09 |
| 3B · 32 × 128 → 64 | 0.141 / 0.152 | −7.5% | 7391 / 7339 | 596 / 1357 | 1.02 / 1.17 |
| 3B · 8 × 768 → 32 | 1.401 / 0.862 | +62.7% | 7391 / 7339 | 598 / 1369 | 1.00 / 1.20 |
| 3B · 8 × 128 → 64 prose | 0.312 / 0.321 | −2.7% | 7391 / 7323 | 596 / 1320 | 1.01 / 1.09 |

The NVML device energy counter covers the timed bursts, including prompt
work. It excludes host power. Lower is better. Energy differences compare
the two unrounded medians. Peaks are medians of per-trial maxima sampled
about every 100 ms. VRAM subtracts the pre-launch device baseline. Server
resident memory includes mapped pages. CPU cores are process CPU seconds
per wall second. Short-lived peaks can be missed. Peak temperatures reached
84 °C for Vulk and 83 °C for llama.cpp in the main tests. The trial CSV
includes clocks and utilization.

## What changes at a 256-token batch limit

The primary comparison lets each engine use its usual batching policy.
Vulk allows 256 positions per step with a 128-token prompt chunk per
request. llama.cpp lists defaults of 2,048 for the logical batch and 512
for the physical microbatch. For a separate check, we raised Vulk's prompt
chunk to 256 and set both llama.cpp limits to 256. These knobs bound
different schedulers. They do not force identical kernel shapes.

We replayed the first pair's inputs, with **one server start per engine
and profile**, three bursts each, Vulk first. These 600 timed requests
are excluded from the main results. Treat the differences as directional.

| Workload | Output tokens/s | Vulk speed difference | First p50 ms | GPU J/output token |
|---|---:|---:|---:|---:|
| 0.5B · 1 × 128 → 128 | 170.2 / 131.2 | +29.7% | 13 / 20 | 0.396 / 0.521 |
| 0.5B · 1 × 2048 → 64 | 49.6 / 98.4 | −49.6% | 788 / 158 | 1.364 / 0.677 |
| 0.5B · 8 × 128 → 64 | 1068.1 / 820.3 | +30.2% | 57 / 73 | 0.063 / 0.081 |
| 0.5B · 32 × 128 → 64 | 2282.6 / 983.4 | +132.1% | 177 / 307 | 0.030 / 0.060 |
| 0.5B · 8 × 768 → 32 | 181.5 / 262.3 | −30.8% | 676 / 355 | 0.373 / 0.249 |
| 3B · 1 × 128 → 128 | 35.9 / 36.8 | −2.6% | 55 / 63 | 1.921 / 1.840 |
| 3B · 1 × 2048 → 64 | 13.7 / 26.1 | −47.6% | 2490 / 747 | 4.938 / 2.616 |
| 3B · 8 × 128 → 64 | 219.7 / 208.3 | +5.4% | 282 / 302 | 0.311 / 0.327 |
| 3B · 32 × 128 → 64 | 487.6 / 415.5 | +17.4% | 873 / 902 | 0.141 / 0.162 |
| 3B · 8 × 768 → 32 | 48.1 / 67.6 | −28.9% | 2450 / 1464 | 1.400 / 0.999 |

Every throughput winner stayed the same. On the 3B 2,048-token prompt,
Vulk's first text arrived in 2.49 s, down from 2.82 s in the main run.
llama.cpp took 0.75 s under the same cap. The cap also slowed llama.cpp
substantially at 32 clients on 0.5B. The main comparison preserves its
stronger batched result.

## Engineering priorities

1. **Profile long prompts first.** Compare 128 and 256-token chunks with
   Vulk's stage timing enabled for diagnostic runs. Separate attention,
   projection, kernel launch and scheduler time. The 3B time-to-first-text
   gap survived the batch-limit check. These HTTP timings alone cannot
   identify a particular kernel as the cause.
2. **Measure long-context decode separately.** For 3B the stream after first
   text slows from 36.1 to 28.7 tokens/s between the short and long
   single-client cases. llama.cpp stays near 37. Hold output length constant
   in a follow-up sweep to isolate the effect of context length.
3. **Protect the batching gains.** Track 32-client throughput alongside p95
   first-text latency. Replay mixed prompt lengths and staggered arrivals
   before drawing conclusions about a live service.

## Output quality

| Qwen2.5 Instruct | ARC Easy, both | ARC Challenge, both | Total, both | Same letter | Identical prose | Held-out perplexity, Vulk / llama.cpp | Long perplexity, Vulk / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B | 82/128 | 58/128 | 54.69% | 254/256 | 24/32 | 13.4239 / 13.4355 | 12.4472 / 12.4542 |
| 3B | 117/128 | 97/128 | 83.59% | 256/256 | 25/32 | 8.1616 / 8.1655 | 7.6642 / 7.6671 |

* **Task accuracy.** From each [ARC test split](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453)
  we selected the first 128 four-choice questions ordered by SHA-256 of their
  ID. Both engines received the same rendered Qwen prompt, with no examples.
  The first generated token had to equal the answer letter after trimming
  whitespace. Scoring was case-sensitive, including one lowercase response from
  both 3B runs. These are subset results under this prompt and scoring rule.
* **Open-ended generation.** On 32 held-out WikiText-2 passages per model,
  we compared the complete text of each 64-token greedy continuation by SHA-256.
  In the separate quality run, 49 of 64 pairs matched exactly. A mismatch
  establishes a difference in wording, without identifying a better answer.
  No human preference or long-form instruction-following test was run.
* **Repeatability under load.** In the timed prose test each prefix ran
  three times. All three outputs were identical for 27/32 prefixes on Vulk
  vs 23/32 on llama.cpp for 0.5B, and 24/32 vs 25/32 for 3B. Across engines
  the text matched in 80/96 and 73/96 requests respectively. Temperature
  zero alone did not guarantee byte-for-byte reproducibility.
* **Next-token prediction.** We fed identical token IDs in chunks of 128,
  starting each document at position zero. The existing [Rust runtime test](../../src/model/qwen2/tests/quality.rs)
  and a [small llama.cpp scorer](../../tools/bench/score.cpp) evaluated every
  next-token label. Perplexity is the exponential of total negative log likelihood
  divided by label count. Lower is better. The held-out set contains 51,150 labels
  in 50 documents and the long set 16,380 in four disjoint documents.
  The differences here are below 0.09%. Precision, kernel and reduction
  differences can matter at this scale. There is no compelling quality winner.

The two additional scoring splits, development and project passages, bring the
total to 78,430 labels per model per engine. [Quality counts](t4/quality.csv)
and [perplexity by split](t4/perplexity.csv) include the underlying scores.

## How the comparison was run

* **Machine.** One Tesla T4, device 0, 15,360 MiB, driver 580.178.04, CUDA
  12.8, Ubuntu 24.04.4, Xeon host with a four-core CPU quota. Only one
  server ran at a time. GPU clocks were free to vary. Paired runs alternate
  which engine goes first, Vulk first in pairs 0 and 2, llama.cpp first in
  pairs 1 and 3. The range across four pairs describes this session only.
* **Builds.** Phase 9.1 `ddd407f`, Rust 1.100.0, locked release build with
  all features, and [llama.cpp b13701](https://github.com/ggml-org/llama.cpp/releases/tag/b13701)
  (`8d72c26b`, official Ubuntu CUDA 12.8 release). Both load the same pinned
  Qwen2.5 Instruct checkpoints. Vulk loads Safetensors in FP16 mode. The
  matching llama.cpp converter creates F16 GGUFs from those files. The GGUF
  loader reported 121 FP32 tensors for 0.5B and 181 for 3B alongside the
  FP16 tensors. KV is FP16 on both. We used GPU offload for all layers,
  Flash Attention on llama.cpp, Vulk's optimized
  execution path and no speculation.
* **Requests.** One local HTTP client harness streams `/v1/completions`
  over fresh connections. One active slot has 4,096 context positions.
  The batched configuration has 32 slots of 1,024 positions, including for
  eight clients. The harness compares llama.cpp token IDs against the checkpoint
  tokenizer, verifies both engines' usage counts, and checks that neither
  prompt-cache counter increases during timing.
* **Sampling.** A pilot exposed inherited GGUF repetition penalties even at
  temperature zero. We excluded the pilot and reran both servers with greedy
  sampling. The harness checks llama.cpp's live settings, including penalty 1,
  repetition window 0, top-p 1, min-p 0, temperature as the only sampler
  and backend sampling enabled.
* **Workload.** Each shape gets one untimed warm-up burst and three timed
  bursts per server start. A barrier releases all clients together, then the
  next burst waits for all completions. Fixed-length prompts combine a unique
  tag, [WikiText-2](../../tools/reference/corpus.py) excerpts and a counting
  suffix to avoid early stopping. All 1,200 fixed-length response pairs
  matched byte for byte. A separate prose run removes the tag and suffix,
  rotating 32 article excerpts through eight-client bursts.
* **Scope.** These are warm, closed bursts with no prefix reuse. Continuous
  arrivals, network transit, cold starts, quantized formats, CPU inference,
  multi-GPU serving and other model families require separate measurements.

## Audit and reproduce

See the [run instructions](../../tools/bench/README.md), [trial metrics](t4/pairs.csv),
[summary](t4/summary.csv) and [batch-limit check](t4/budget.csv). The raw
[fixed-length](t4/speed.jsonl), [prose](t4/prose.jsonl), [batch-limit](t4/budget.jsonl)
and [quality](t4/quality.jsonl) files include launch commands and client results.
The [Rust log](t4/rustscore.log) and llama.cpp losses for [0.5B](t4/llama-0.5B.nll)
and [3B](t4/llama-3B.nll) allow recalculation of perplexity.
