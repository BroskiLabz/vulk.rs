# T4 prefill and decode comparison

On one Tesla T4, prefill alone reduced time to first text and total
request time in all 24 matched comparisons. At 3,968 input tokens and
32 output tokens, first text arrived about 640 ms earlier. The stream
rate after first text improved in 12 of 24 comparisons.

The T4 default now selects B. Decode and the MLP overrides remain
experimental. See the [build settings](../../tools/bench/README.md#phase-922)
to reproduce each selection.

## Prefill alone versus the control

Times are milliseconds. Each cell shows the median for A followed by B.
The percentages use paired blocks, so they can differ from the ratio of
the displayed medians. Stream rate counts tokens per second after first text.

| Input | Output | First text A → B | Change | Total A → B | Change | Stream A → B | Change |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 32 | 1,611.29 → 1,449.70 | -10.05% | 2,978.16 → 2,826.40 | -5.19% | 22.64 → 22.53 | -0.19% |
| 2,048 | 128 | 1,621.65 → 1,457.09 | -10.15% | 7,398.74 → 7,203.56 | -2.87% | 21.98 → 22.11 | +0.86% |
| 2,048 | 256 | 1,611.00 → 1,446.47 | -10.23% | 12,931.68 → 12,756.79 | -1.35% | 22.53 → 22.56 | +0.14% |
| 3,968 | 32 | 4,454.88 → 3,815.02 | -14.40% | 5,762.07 → 5,132.27 | -10.79% | 23.52 → 23.46 | -0.23% |
| 3,968 | 128 | 4,449.53 → 3,806.84 | -14.48% | 10,003.09 → 9,377.60 | -6.23% | 22.89 → 22.84 | -0.31% |
| 3,968 | 256 | 4,441.27 → 3,803.43 | -14.31% | 15,486.28 → 14,784.10 | -4.06% | 23.09 → 23.22 | -0.04% |


## What each change contributed

Ranges span the six input and output combinations. Lower times and
higher stream rates are better. The last column counts the blocks in
which the candidate finished sooner, across all six combinations.

| Candidate vs control | First text | Stream rate | Total time | Faster total |
|---|---:|---:|---:|---:|
| B vs A, prefill | -14.48% to -10.05% | -0.31% to +0.86% | -10.79% to -1.35% | 24/24 |
| C vs A, MLP | -0.34% to +0.09% | -0.46% to +1.89% | -0.54% to +0.26% | 14/24 |
| D vs A, prefill + MLP | -14.36% to -9.84% | -0.80% to +0.71% | -10.65% to -1.34% | 24/24 |
| E vs A, all three | -14.24% to -9.43% | -5.37% to -1.87% | -9.90% to +0.43% | 16/24 |
| D vs B, add MLP | -0.24% to +0.21% | -0.57% to +0.89% | -0.38% to +0.32% | 13/24 |
| E vs D, add decode | -0.16% to +0.80% | -5.50% to -2.14% | +0.94% to +4.32% | 1/24 |


Adding decode to D slowed streaming in all 24 comparisons. Adding MLP
to B cut total time in 13 of 24, with changes under 0.4% in either
direction. The decode comparison covers the partition arithmetic and
wide page loads together.

## Method and limits

- On 2026-12-30, one Kaggle Tesla T4 ran a single HTTP client with
  Qwen2.5-3B-Instruct, FP16 weights and KV, a 4,352-token context and
  greedy sampling. The [original release gates](../phase-9.2.2.md)
  remain in force. This run did not test concurrency, KV pressure,
  prefix reuse or another serving engine.
- The measured tree was `7c9247a` plus the patch in `6a8d77a`.
  At that revision the unset variable selected A and `prefill` selected
  B. The benchmark predates the default change. A used Phase 9.2
  arithmetic on the patched tree. The historical release binaries
  were outside this comparison.
- All 34 correctness checks passed across five builds. Server hashes
  matched before and after timing. Four blocks ran in orders `ADBEC`,
  `CEBDA`, `EDACB`, `BCADE`. Each server invocation excluded ten warmups
  and measured three trials for each of six workloads. That gave 360
  timed requests, 200 warmups and 21,823 samples across 20 GPU traces.
- First text ends at the first nonempty event. Stream rate is
  `(output tokens - 1) / (last text time - first text time)`. Total time
  includes stream completion. For each workload and build, take the
  median of three trials per block, then the median across blocks.
  Changes use the median of the four within-block percentage changes.
  The 24 comparisons share one device and four blocks.
- All matched requests agreed on response text hashes and token counts.
  Checks ran after timing. Re-encoding the response text does not verify
  the original generated token IDs. Raw logs and telemetry remain private.

## SHA-256 records

| Artifact | SHA-256 |
|---|---|
| `pr11.patch` | `056ef8b9f771f6bf0b22e41dfbd09accbb8d01d3674e7f6f90660e3c2869e349` |
| `responses.jsonl` | `d64ee0a9888703d15f10c63a989601a60497cff1e07527b48fde5c322f9b639e` |
| `comparisons.csv` | `cb71186a8dcd4d45e66aaa3d074bdf1c221cb6a523faa0774ed20577befc0abf` |
| `SHA256SUMS` | `46ee9564311a3cc7860471d834397274f6544a7ded6726d6a49a0dc1626ff6a0` |
