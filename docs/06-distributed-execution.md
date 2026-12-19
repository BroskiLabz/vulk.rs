# 06 · Distributed execution

A deployment chooses how many complete replicas fit. The router then assigns each request to one replica. Two GPUs can serve independent streams or cooperate on each step of a single model.

The placement map contrasts the ownership and traffic of the two primary layouts. The lower row shows three optional ways to distribute work.

![Two full replicas have independent queues and caches. A layer split has one scheduler, two stage-local caches and a transfer of activations between GPUs.](06-distributed-execution.svg)

- Fit includes the working cache, graphs, transfer buffers, scratch space and a margin on each device.
- Independent replicas do not exchange activations during ordinary decoding.
- A split replica has one output decision, even when both stages wrote KV.

## Choose placement at startup

| Available capacity | Placement | Request ownership |
| --- | --- | --- |
| One GPU fits the working set | One complete replica | One local scheduler and KV pool |
| Two GPUs each fit | Data parallelism with two full replicas | Route R17 once. Each scheduler forms independent batches. |
| One complete replica requires both cards | Pipeline parallelism with consecutive layer groups | One scheduler coordinates both stages and commits after both succeed. |
| No supported layout fits | Reject the configuration with the per-device deficit | Do not accept work that cannot make progress. |

Check feasible layouts against each device’s actual free memory after setup. A supported, validated lower-precision weight format can change which layout fits. Recompute the budget before admitting requests. Adding the cards’ free bytes together misses per-stage limits and duplicated buffers.

## Carry R17 across a layer boundary

For the [36-layer example](03-gpu-execution.md), an illustrative split places layers 0–17 on GPU 0 and 18–35 on GPU 1. Balance measured stage time and peak memory. Equal layer counts are only a starting point. Each stage holds 288 KiB per 16-position KV block. A logical request position can map to different physical page IDs on the two cards.

1. The scheduler reserves capacity on both stages before launch. GPU 0 processes the packed inputs and sends intermediate hidden states, called **activations**, to GPU 1.
2. GPU 1 runs its layers and gathers the hidden rows that require scores. GPU 0 applies the final norm and projects those rows using its tied embedding. A later independent microbatch can use GPU 0 while GPU 1 finishes the first. A dependent token from R17 must wait.
3. Commit the same valid length on both stages. If either fails, discard the provisional range on both, protect in-flight buffers and terminate the affected stream once. Never publish one stage’s success in isolation.

With 2,048 FP16 hidden values, the boundary payload is **4 KiB per evaluated position**. R17’s four verification inputs send 16 KiB. Eight 256-position steps send 8 MiB in total. Phase 7 also returns 4 KiB for each selected score row and keeps a single output embedding. Both stages use matching physical page numbers in their separate pools. See [multi-GPU serving](../README.md#phase-7-multi-gpu-serving) for the Rust and CLI interfaces.

Probe and enable [peer access](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html) in each required direction. The [T4 interface](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/T4%20Product%20Brief.pdf#page=5) uses PCIe. Use NVLink where available. When direct access fails, stage through pinned host memory and fence both copies. A host buffer stays busy until the destination finishes reading it.

## Optional layouts

| Layout | What moves | Constraint |
| --- | --- | --- |
| Tensor parallelism | Devices multiply separate matrix shards and combine partial results through collectives such as all-reduce. | Repeated communication can dominate small decode steps. Include link time in the step forecast. |
| Expert parallelism | Route token activations to selected experts, then combine their weighted outputs in the original order. | Applies to mixture-of-experts models. Watch per-expert load and transfer contention. |
| Separate prefill and decode | Transfer prompt KV, the first pending ID and request state once to a decode replica. | A 2,048-position history at 36 KiB per position moves 72 MiB of KV before metadata. A fixed split can leave one pool idle. |

**Safe handoff.** Reserve compatible destination pages before sending data. Freeze further source generation. Transfer position mappings, KV, sampler state, committed IDs, stop state and output cursor together. Validate completion and transfer ownership once. Acknowledge the handoff before dropping source references. The first pending ID must not stream twice.

If transfer fails before ownership changes, discard the destination’s tentative pages after completion events. If acknowledgement is lost, resolve ownership before resuming either side. When ownership cannot be established, stop both copies and record one failure.

---

[Previous · 05](05-cpu-gpu-overlap.md) · [Architecture](architecture.md)
