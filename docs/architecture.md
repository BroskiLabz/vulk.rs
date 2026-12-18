# vulk.rs · Inference engine architecture

**Design specification** · [Full architecture diagram](../revised/Architecture.svg)

The Rust engine serves concurrent generation requests. Its objective is to **maximize committed output tokens per second while meeting first-output and streaming latency targets**. Count a token once, after verification and stop checks. Report rejections and the age of waiting work alongside throughput.

The first deployment targets one or two NVIDIA T4s. Other GPUs can use different kernels, data types and links. CPU and Apple silicon remain targets for the same request, scheduling and output contracts. The GPU chapter describes the first execution backend.

## Follow one request

The six chapters follow request **R17**. Its formatted prompt contains 100 tokens. The example uses 16 positions per cache block and a 256-position batch limit. These are illustrative settings. The timing examples use hypothetical values.

| Section | What the engine must decide | Standalone diagram |
| --- | --- | --- |
| [01 · Request intake](01-request-intake.md) | Which replica can deliver the first visible output soonest? | [Route R17](01-request-intake.svg) |
| [02 · Continuous batching](02-continuous-batching.md) | Which requests fit the next step, including their future cache needs? | [Reserve work](02-continuous-batching.svg) |
| [03 · GPU execution](03-gpu-execution.md) | Which kernel can access each request’s pages safely? | [Trace one layer](03-gpu-execution.svg) |
| [04 · Sampling and completion](04-sampling-and-completion.md) | Which tokens and cache positions survive verification and stops? | [Resolve a rejection](04-sampling-and-completion.svg) |
| [05 · Overlapping CPU and GPU work](05-cpu-gpu-overlap.md) | Which work can start before the previous result arrives? | [Validate a plan](05-cpu-gpu-overlap.svg) |
| [06 · Distributed execution](06-distributed-execution.md) | Do two GPUs serve separate requests or share one model? | [Place a replica](06-distributed-execution.svg) |

## State ownership

A **replica** is one complete serving instance. One scheduler owns its waiting queue, running set and logical key/value (KV) cache. The cache stores attention keys and values for positions the model has already processed. A **stage** executes a group of layers and owns the physical KV for those layers. A replica may span several stages.

| Boundary | Data crossing it | Authority |
| --- | --- | --- |
| Router to scheduler | Request ID, token IDs, model and adapter identity, cache scope, generation limits, arrival time and reply channel | The router selects one queue. Only its scheduler admits work. |
| Scheduler to workers | Step ID, request IDs, packed inputs, positions, sequence boundaries, block tables, writable slots, score rows and sampling rules | The scheduler reserves capacity. Each worker writes only its assigned slots. |
| Workers to scheduler | Stage status, candidate IDs, accepted lengths, requested scores and completion events | A result remains provisional until the owner validates it. |
| Scheduler to stream | Ordered committed IDs, safe text, counters and final status | One owner publishes each result once. A slow stream cannot hold the batch. |

## Three different lengths

**Prefill** processes the prompt. **Decode** feeds the most recently committed token back to the model. A sampled token can therefore belong to the answer before it has KV. A token may also produce no visible bytes yet.

| R17 after each event | Valid KV positions | Committed output IDs | Next input |
| --- | ---: | --- | --- |
| Three reusable blocks pinned | 48 | None | Prompt position 48 |
| First 32 new prompt positions | 80 | None | Prompt position 80 |
| Final 20 prompt positions and first sample | 100 | `a` | `a` at 100 |
| Accept `p` and correct `q` to `X` | 102 | `a p X` | `X` at 102 |

Positions start at zero. For this live, fully prefilled request with no eviction, the prompt length plus committed output count equals valid KV length plus one pending input. During replay, the cache can lag further behind. Never derive the next input from text already sent to the client.

## Acceptance checks

These are design checks for a future implementation. Each one has an observable failure condition.

| Inject this case | Expected outcome |
| --- | --- |
| 01 · Two arrivals see the same idle replica | The second routing decision sees the first pending assignment. Each ID occurs in at most one queue. |
| 02 · The last stage cannot reserve a page | Earlier stages release only their new reservations. Existing KV lengths and request age stay unchanged. |
| 03 · Change a neighboring request in a packed batch | R17’s logits match its isolated run within the chosen numeric tolerance. No writes cross its slot boundary. |
| 04 · Deliver the same successful step result twice | The second delivery adds zero tokens, changes no sampler state and sends no additional bytes. |
| 05 · One of two readers finishes | The page remains unavailable for reuse until the other reader finishes and all pins are gone. |
| 06 · A handoff acknowledgement is lost | The destination and source never generate concurrently for one ID. Release the source only after ownership is known. |

## Deployment inputs

Set model revision, tokenizer, context and output limits, queue bounds, latency targets, memory margin, page size and supported draft widths for each deployment. Validate the chosen combination at startup. The worked examples specify the arithmetic and expected behavior without fixing a checkpoint, CUDA library, network protocol or production latency target.
