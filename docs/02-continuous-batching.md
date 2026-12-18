# 02 · Continuous batching

Each replica rebuilds the batch after a step completes. Requests can join or finish independently. The scheduler can mix prompt chunks, ordinary decode inputs and speculative verification in one target-model pass.

A flowchart shows the work that competes for a step and the three checks that protect running requests.

![The scheduler combines waiting and active work, reserves target positions, KV and time, then packs or reduces the proposal.](02-continuous-batching.svg)

- Reserve a pending input plus the maximum selected draft width for each speculative decoder.
- An unused prompt position cannot substitute for a missing KV page.
- A retry needs a cheaper plan or newly available capacity.

## Find reusable work

Build the prefix index from model revision, adapter, tenant scope and exact token IDs. A block hash includes the previous block’s identity. A radix tree can represent the same ordered prefixes. Recheck and pin the longest contiguous match locally. A **pin** prevents eviction while the request depends on a page.

R17 matches 60 of its 100 tokens. Three complete blocks contribute 48. Recompute the other 52. A possible schedule processes 32 now and 20 later. The first step moves the prompt cursor to 80 without producing output. The second reaches 100 and samples `a`.

| Logical block | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| R17 physical page | 2 | 8 | 5 | 17 |
| Another matching request | 2 | 8 | 5 | 31 |

Share complete, verified pages. Append to a private tail. Copy a shared page before changing it. For a **64-token exact hit** with no retained logits, a block-aligned path can reuse 48 and recompute the final 16 to obtain scores. If the backend supports a finer boundary, reevaluate just the required suffix.

## Build a feasible step

1. Rank active decodes by the next visible-output deadline. Give the remaining budget to the oldest viable prompt chunks. Preserve wait age across skipped steps. Limit new admissions before decodes consume the entire sustained budget.
2. Pick a maximum draft width. Charge target positions, temporary writes, proposal time and any draft-model prefill and cache costs. A history-based proposer avoids a second set of weights.
3. Check each budget below. Pin hits and reserve writes across all stages. If any stage refuses, undo new pins and reservations on every stage. Keep existing live pages intact.
4. Confirm local ownership once. Obtain proposals up to the reserved width, then return unused slots. Pack the actual inputs. Attach request and step IDs, sequence offsets and lengths, positions, page tables, slot mappings, draft ranges, score rows and sampling rules.

| Budget | What must fit |
| --- | --- |
| Target positions | Sum of prompt chunk sizes and each decoder’s `1 + draft count`. Account for graph padding in runtime and workspace estimates. |
| KV capacity | Per-stage page demand for admitted prompts through completion, imminent decode growth, private copies and temporary writes. Count each shared page once. |
| Time | Add optional work only when predicted service through the next visible update fits the tightest active deadline. If plain decode alone would miss, run due decodes and record the miss. See [the timing example](05-cpu-gpu-overlap.md). |

With a 256-position budget, three plain decodes leave **253** prompt positions. Three decoders with four proposals each leave **241**. In the later verification step, R17 proposes only three. If the other two still propose four, the batch uses `4 + 5 + 5 + 241 = 255` positions. The spare position does not justify delaying dispatch.

## Keep future promises separate from writes

A physical page stores one logical block. Each page holds 16 positions in this example. For a private tail, appending `n` positions to a length `L` needs `ceil((L + n) / 16) − ceil(L / 16)` extra pages. R17 needs four new pages to grow from 48 to 100. The first 32 writes take two. Keep room for the remaining two without allocating them twice. At length 100, four verification inputs fit in the existing page at logical block 6.

Reserve for the remaining prompt once, then convert that reservation into physical pages as work runs. Grow output on demand with room for imminent page crossings. Check the permitted answer length at intake without allocating the full output at admission.

## Recover under pressure

Evict idle, unpinned pages first. Trim drafts and defer arrivals. If necessary, preempt a request with low replay cost per **exclusive page actually freed**. Skip victims that would release nothing. Preserve committed IDs, generation count, random generator state, text buffer, output cursor and wait age. Rebuild KV from retained inputs without sampling or sending them again. Stop replay immediately before the last pending ID. Feed that ID exactly once on the next decode.

If outstanding device work blocks reuse, wait for its completion event. Do not immediately preempt another request against the same unchanged shortage. Track the oldest unfinished request to detect starvation.

[llama.cpp’s server](https://github.com/ggml-org/llama.cpp/blob/7de1119facdc7d8184594929e9182774beaf16c4/tools/server/README-dev.md#L66-L74) illustrates mixed batches. [vLLM’s chunk scheduler](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill), [prefix cache](https://docs.vllm.ai/en/stable/design/prefix_caching/) and [deferred-free fix](https://github.com/vllm-project/vllm/pull/49675) cover separate parts of the policy.

---

[Previous · 01](01-request-intake.md) · [Architecture](architecture.md) · [Next · 03](03-gpu-execution.md)
