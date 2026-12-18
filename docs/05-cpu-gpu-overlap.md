# 05 · Overlapping CPU and GPU work

The CPU can plan the next batch while the GPU runs the current one. A plan stays tentative until the scheduler knows which tokens survived, which requests are still live and which buffers it can safely use.

The timeline places CPU work above GPU work so the dependency between two launches is visible.

![The CPU prepares a plan while the GPU verifies drafts. The scheduler corrects the predicted length to 102 and launches X only after commit and buffer readiness.](05-cpu-gpu-overlap.svg)

- Tokenization and unrelated queue work can proceed during verification.
- A completion event makes a particular device operation safe to depend on. It cannot approve a token.
- A valid token commitment does not prove that every buffer is safe to overwrite.

## Validate the next launch

| While step N runs | Once the result arrives |
| --- | --- |
| Read arrivals, rank deadlines and estimate prompt costs. | Remove cancelled, finished or reassigned requests. Confirm the request and step IDs. |
| Prepare candidate sequences and graph shapes in available buffers. | Replace estimated lengths and pending IDs with committed values. Recompute page crossings, slot maps, score rows and graph shape. |
| Estimate device time and reserve capacity tentatively. | Recheck actual resource use, release excess reservations and wait for the specific events the launch needs. |

R17’s verification evaluates four inputs starting at position 100. An optimistic plan allows for 104 positions. The rejection in [section 04](04-sampling-and-completion.md) commits only 102. Replace the planned next position with **102** and feed **X**. Using 104 would make rejected history visible to attention. If R17 ended, remove its row entirely.

Record an event after the last relevant operation on each participating stream. A dependent GPU stream can wait on the recorded event. The CPU must observe completion before overwriting a host buffer still used by a transfer. If two streams read one page, protect it through both final reads. See the CUDA rules for [event recording](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) and [stream waits](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html).

## Decide how much work fits

A visible update starts the next gap budget. Suppose a stream allows 50 ms, 12 ms have elapsed and delivery needs 5 ms. The engine has **33 ms** for all outstanding work before delivery, including any device backlog.

Estimate the 95th percentile (p95) of remaining service from recent steps with similar context lengths, prompt chunks, graph shapes, device layout and draft widths. Use conservative small steps until the device has enough samples. A percentile estimate guides admission. It cannot guarantee a deadline.

| Illustrative candidate | Remaining service | Total gap | Decision |
| --- | ---: | ---: | --- |
| Decode, drafts and full chunk | 38 ms | 55 ms | Shrink optional work |
| Fewer drafts and smaller chunk | 30 ms | 47 ms | Eligible if every stream and stage fits |
| Plain decode alone exceeds 33 ms | Over 33 ms | Over 50 ms | Defer arrivals, prioritize due streams and record the miss |

## Measure useful work

Measure over the same wall-clock interval and offered workload. Report per-replica results and engine totals. Keep short prompts, long prompts and mixed arrivals separate. Include unfinished work in queue-age reporting.

| Metric | Exact observation |
| --- | --- |
| Throughput | Newly committed output IDs divided by elapsed seconds. Count accepted drafts, corrections and bonuses once. Exclude prompts, replay, rejected drafts and candidates beyond a stop. |
| First output | Time to first token (TTFT) in this design runs from arrival to first visible output. Report p95 and count requests with no visible output separately. |
| Streaming | Report p95 inter-token latency (ITL) on the commit timeline and p95 gaps between nonempty visible updates separately. A burst can hide a long pause. |
| Queue health | Admission wait percentiles, oldest unfinished age, rejected fraction and preemptions. |
| KV | Count live, idle reusable, in-flight only and free pages without double counting. Track prefix hits, reused positions and evictions. |
| Device | Launch gaps, memory bandwidth, replayed positions and graph padding. |
| Draft yield | Retained draft tokens divided by total drafting plus verification milliseconds. Compare end-to-end committed throughput at the same latency limits. |

Choose the highest committed throughput that meets **both** first-output and visible-gap targets. At fixed arrivals, a run that silently drops slow requests is invalid. Measure client receipt for client-visible claims. If only server flush time is available, identify it as a proxy.

---

[Previous · 04](04-sampling-and-completion.md) · [Architecture](architecture.md) · [Next · 06](06-distributed-execution.md)
