# 03 · GPU execution

Each model worker receives a packed step and reports its stage status. The final stage sends selected hidden states for scoring. Each layer writes keys and values into provisional slots. Only the owning scheduler can make them reusable.

The dataflow diagram follows R17 through one decoder layer. It separates the request’s logical positions from the GPU pages that store them.

![Packed inputs select a compatible execution path. Each layer writes its assigned positions and attends to its own history before forwarding hidden states.](03-gpu-execution.svg)

- A block table selects memory. An attention kernel decides how to read it.
- Input position 100 maps to offset 4 in logical block 6 for a 16-position page.
- A kernel can finish a write before the engine knows whether to keep it.

## Size each device at startup

1. Probe device features, supported types and memory. Check the checkpoint’s revision, dimensions, weight shards, quantization metadata and tokenizer compatibility. Validate any conversion.
2. Place the layers, optional drafter and persistent buffers. Share tied input and output weights on the same device. Budget another copy or a return transfer across stages.
3. Warm representative shapes. Account for retained graph allocations and the peak **additional** temporary workspace for mixed batches, verification and scoring. Include transfer buffers and a safety margin. Never subtract an allocation already excluded from measured free bytes.
4. Divide the usable bytes by the actual page size for this stage and round down. Recheck capacity after graph capture with final addresses. Reduce captures or supported shapes if their combined peak no longer fits. Fail startup if the minimum supported request cannot run.

### Worked memory budget

Use [Qwen2.5-3B-Instruct’s configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/config.json) for dimensions. Its checkpoint declares BF16. The example assumes a validated FP16 conversion for T4. FP16 stores each value in two bytes.

| Quantity | Calculation | Payload |
| --- | --- | ---: |
| Head width | 2,048 hidden values / 16 query heads | 128 values |
| KV per position | 2 tensors × 36 layers × 2 KV heads × 128 × 2 bytes | 36 KiB |
| One block across all layers | 16 × 36 KiB | 576 KiB |
| One 4,096-position history | 4,096 × 36 KiB | 144 MiB |
| R17’s three shared blocks | 3 × 576 KiB | 1,728 KiB saved per additional matching request in the same scope |

Suppose 8,192 MiB remains after persistent allocations. Reserve 768 MiB for peak temporary work and 512 MiB as margin. That leaves **6,912 MiB**, enough for **12,288** payload-only blocks. Include padding, scales and per-page metadata in the real divisor. A split replica computes a separate limit for each stage.

## Choose the execution path

Select a path for each operation. A **CUDA graph** records a repeatable sequence of GPU operations. Replaying it can reduce CPU launch work. A direct launch path keeps other shapes usable.

| Decision | Selection rule | Fallback |
| --- | --- | --- |
| Precision | T4 uses FP16 with FP32 accumulation where needed. Select BF16, FP8, INT8 or INT4 only for supported layouts, kernels and quality limits. Check weight and KV formats independently. | Use a validated conversion or reject the configuration. Storage support alone cannot prove native arithmetic support. |
| Attention | Check head size, data type, page layout, grouped queries, causal masking, cached prefill, decode and verification for the actual step. Use FlashAttention where compatible. | Dispatch a compatible paged kernel, including an SM75 FP16 path for T4. Reject a mode with no correct implementation. |
| Launch | Replay a captured CUDA graph only when the shape, buffers, backend and operation sequence match. Keep addresses stable and mask padded rows. | Launch the operations directly for uncommon or unsupported shapes. |

[NVIDIA’s device list](https://developer.nvidia.com/cuda/gpus) and [compute capability tables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) distinguish T4 arithmetic from newer hardware. The [Turing FlashAttention port](https://github.com/ssiu/flash-attention-turing#features) illustrates why the feature check matters. It lists grouped queries and causal masking but lacks KV cache support. [vLLM’s graph dispatch](https://docs.vllm.ai/en/stable/design/cuda_graphs/) also considers batch composition.

## Run a packed step

1. Look up embeddings. Use sequence offsets to recover each request’s rows. For absolute position `i`, read the page ID from `table[floor(i / block_size)]` and use slot `i mod block_size`. Check the owner, strides and bounds before any write.
2. Normalize the hidden states. Project queries (Q), keys (K) and values (V) together where supported. Apply rotary position encoding to queries and keys. Fuse it with cache writes when possible.
3. Read the pinned history and permitted new slots. At position 100, R17 cannot see position 101 or a neighbor’s data. Reuse each KV head across eight query heads in this example. Tile attention in fast on-chip memory to avoid a dense history copy and a full matrix of attention scores.
4. Project the attention output and add the residual. Normalize, combine gate and up projections, apply the gated activation, project down and add the residual. A mixture-of-experts model routes each token through its selected experts and combines weighted outputs.
5. Repeat for every local layer. Send intermediate activations to the next stage or selected rows to [sampling](04-sampling-and-completion.md). A failed stage invalidates the step’s provisional writes.

**Optional host cache.** Keep active decode pages on the GPU. Restore an inactive block only when waiting plus transfer takes less time than rebuilding it from IDs. Protect both source and destination until the transfer finishes. A cancellation can suppress output immediately while those bytes remain in use.

---

[Previous · 02](02-continuous-batching.md) · [Architecture](architecture.md) · [Next · 04](04-sampling-and-completion.md)
