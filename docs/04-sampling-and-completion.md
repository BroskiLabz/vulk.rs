# 04 · Sampling and completion

One model pass can produce several candidate IDs. Only the prefix that survives verification, stop checks and the final ownership check can reach the client. The engine must also decide which of the model’s **inputs** now have valid KV.

The position diagram aligns the inputs, target predictions and retained cache for one rejected proposal.

![At positions 100 through 103 the model scores a, p, q and r. It accepts p, corrects q to X, retains KV for a and p and uses X next.](04-sampling-and-completion.svg)

- The pending input `a` already belongs to the output. Do not emit it again.
- The model predicts `X` without processing it. Its KV slot is still empty logically.
- Invalidating two positions inside a page does not release that entire page.

## Select and score rows

A **logit** is a model score for a possible next token. Select hidden-state rows before the vocabulary projection, also called the LM head. Apply final normalization and score only the required positions.

| Work | Rows to score | State after success |
| --- | --- | --- |
| Unfinished prompt chunk | None unless prompt scores were requested | Advance prompt cursor and valid KV together. Publish verified full blocks. Return to the running set without sampling. |
| Last prompt chunk | Last prompt position | Sample the first output ID. It becomes pending if generation continues. |
| Ordinary decode | One pending input | Sample one successor and advance KV by one. |
| Verify `k` proposals | Pending input plus `k` draft inputs | Up to `k + 1` outputs, subject to stops and remaining capacity. |

At 151,936 vocabulary entries, 256 FP32 logit rows occupy 148.38 MiB. Three ordinary decodes and one finishing prompt need four rows, or 2.32 MiB. With four proposals per decoder, 16 rows occupy 9.27 MiB. Keep scores and sampling on the GPU. Transfer only IDs, accepted counts, status and any requested score data. See [llama.cpp’s per-position output flags](https://github.com/ggml-org/llama.cpp/blob/7de1119facdc7d8184594929e9182774beaf16c4/include/llama.h#L239-L264).

## Verify a proposed continuation

For ordinary decoding, choose the highest legal logit or sample from the filtered distribution. For draft verification, evaluate each position with the correct preceding tokens. Apply token masks and repetition penalties at each candidate prefix. For sampling, apply temperature and the configured top-k and top-p filters. Stop with an explicit error if no legal token remains.

**Greedy.** Accept successive proposals that match the target’s highest-scoring legal token. At the first mismatch, take the target’s choice and discard the remaining proposals. If all match and another output fits, take the target’s greedy bonus token.

**Sampled.** Let `P` be the filtered target distribution and `Q` the distribution that actually produced the proposal at this prefix. Both use the same token vocabulary. A deterministic history proposal has all its mass on one token.

1. Accept the proposed token `x` with probability `min(1, P(x) / Q(x))`.
2. On rejection, sample one correction from `max(P − Q, 0)` normalized over the vocabulary. Keep or reconstruct the full proposal distribution for this calculation. Stop checking that draft.
3. If every proposal passes and another output fits, sample one bonus token from the final target row. Apply the same stop rules to the bonus.

For two possible tokens with `P = [0.2, 0.8]` and `Q = [0.5, 0.5]`, the first token passes with probability 0.4. If it fails, the normalized residual is `[0, 1]`. [Leviathan et al., Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=3) gives the rule. [llama.cpp’s speculative loop](https://github.com/ggml-org/llama.cpp/blob/7de1119facdc7d8184594929e9182774beaf16c4/examples/speculative-simple/speculative-simple.cpp#L208-L310) illustrates how to batch the pending input with proposals and trim unused KV.

## Commit R17 once

| Absolute input position | Input | Target decision | Retain input KV? |
| ---: | --- | --- | --- |
| 100 | `a` | Accept `p` | Yes |
| 101 | `p` | Reject `q` and choose `X` | Yes |
| 102 | `q` | Ignore this row | No |
| 103 | `r` | Ignore this row | No |

The owner stages `p X` in the incremental detokenizer. It checks end tokens, length limits, partial UTF-8 and stop strings. Keep a suffix that may start a stop string. For a stop of `END`, hold `E` and `N` across updates. If `D` follows, suppress the matched bytes and discard later candidates. If the match fails, release the safe bytes in order. A stop can end inside a token. Keep the ID boundary and visible byte boundary separately.

Recheck request ownership, step ID, cancellation and every stage’s status. Publish retained IDs, their requested log probabilities, counters, sampler state, KV length and stop reason as one logical decision. Without a stop, R17 now has **102 valid positions**, two new output IDs and pending input `X`. Publish only complete, verified blocks. A duplicate or stale result changes nothing.

## Close or continue

An unfinished prompt resumes at its cursor. A continuing decode rejoins the running set with its last committed ID even when no text was visible. Bound each client’s output buffer. Cancel persistently stalled streams independently of the GPU batch.

On a normal finish, flush safe text and send the finish reason once. On cancellation or stage failure, suppress uncommitted output and discard provisional writes. Drop only this request’s references. Reuse a page after the last reader, writer and transfer completes and no remaining owner pins it.

---

[Previous · 03](03-gpu-execution.md) · [Architecture](architecture.md) · [Next · 05](05-cpu-gpu-overlap.md)
