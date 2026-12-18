# 01 · Request intake

The router chooses one replica for a request. The replica’s scheduler decides when it can safely start. Keeping these decisions separate lets the router use fast estimates while the scheduler checks live cache state.

A routing flowchart follows R17 from raw messages to one local queue. The comparison shows why the larger cache hit can lose.

![Replica A can reuse 80 tokens but needs 80 ms. Replica B can reuse 48 and needs 32 ms. Only B receives R17.](01-request-intake.svg)

- Apply the model’s chat template before counting prompt tokens.
- Include assignments the worker has yet to report in its load.
- A cache estimate gives the router no right to read or retain a page.

## Before a request enters a queue

1. **Validate the request.** Assign a unique ID and record arrival time. Check the model, sampling options, stop rules and requested output limit. Reject unsupported combinations before reserving GPU memory.
2. **Build the exact input.** Resolve the tokenizer, model revision, adapter and cache isolation scope. Apply the template and special tokens once. Store the resulting token IDs. Check the prompt against the context limit and ensure a generation request has room to produce output.
3. **Filter replicas.** Check the allowed total length against the configured context limit. Reject unsupported lengths explicitly. At least one compatible replica must be able to fit that length on every stage when empty. Check feasibility without reserving all output pages. A busy replica can queue work.
4. **Bound queued work.** Check both request count and actual queued prompt tokens. Charge both as part of enqueue. A failed enqueue releases the charge. Transfer or release it exactly once when the request starts, expires or is cancelled.

## Route by expected first output

Estimate the remaining delay as **time until service + time to process uncached input and deliver the first result**. Include active context lengths, unfinished prompt work and new assignments. Use the same clock and cost units for every candidate. If estimates tie, a deterministic tie break is sufficient.

| R17 · 100 prompt tokens | Reusable tokens | Wait | Prefill and delivery | Predicted delay |
| --- | ---: | ---: | ---: | ---: |
| Replica A | 80 | 72 ms | 8 ms | **80 ms** |
| Replica B | 48 | 12 ms | 20 ms | **32 ms** |

B wins by 48 ms. Its index reports a 60-token match. Only three complete 16-token blocks count. The scheduler checks those pages again in [continuous batching](02-continuous-batching.md).

Charge the selected replica’s pending work before routing the next request in a burst. When the assignment appears in its queue, replace the pending estimate with actual work. If enqueue fails, undo the estimate before considering another replica. A retry requires proof that the first queue does not own the request.

## Failure checks

| Situation | Required result |
| --- | --- |
| B evicts one matched block before admission | Recompute the longest usable prefix and the new cost locally. Never read a stale page ID. |
| Compatible replicas are busy | Wait within the configured bounds. Return overload when no queue can accept the request. |
| Cancellation races with dequeue | Either remove the waiting entry or notify the owner. Release one queue charge and produce one terminal status. |

[NVIDIA Dynamo’s routing design](https://docs.nvidia.com/dynamo/dev/knowledge-base/concepts/system-architecture/kv-aware-routing) explains how prefix overlap and active load interact. The time estimates above illustrate the vulk.rs policy.

---

[Architecture](architecture.md) · [Next · 02](02-continuous-batching.md)
