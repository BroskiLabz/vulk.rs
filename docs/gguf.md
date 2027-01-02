# Single-file Qwen2.5 Instruct

**Experimental.** Stage 1 of [#15](https://github.com/BroskiLabz/vulk.rs/issues/15)
targets the two F16 conversions in the [benchmark recipe](../tools/bench/README.md#checkpoints-and-inputs).
The [offline T4 benchmark](benchmarks/gguf-stage1.md) found that GGUF cut
median paired load time by 37% for 0.5B and 54% for 3B. Steady-state HTTP
throughput stayed within 0.6% of the directory loader on the short fixture.
Tokenizer setup took longer for both sizes.

Both executables accept a regular file as the model path. The file supplies the
weights, model dimensions, vocabulary, merge order and chat-template identity.
Serving requires no sidecars, conversion, Python, llama.cpp or network access.

```sh
vulk-server --model ./0.5B.gguf --model-name qwen --device 0 \
  --parallelism single --context 4096 --max-active 1 \
  --weight-precision fp16 --kv-precision fp16 --speculation off
```

For one request, use the same file with the generation CLI. Replace the file
with the pinned single-file 3B conversion for the larger model.

```sh
vulk --model ./3B.gguf --backend cuda --prompt "What is 2 + 2?"
vulk --model ./0.5B.gguf --backend cpu --prompt "What is 2 + 2?"
```

## Compatibility

* Use little-endian GGUF v3 and the Qwen2.5 Instruct 0.5B or 3B layout. The
  reader expects tied embeddings, separate Q/K/V weights and biases, F16 or
  F32 tensors, split-half RoPE and the built-in plain-text chat profile.
  It checks tensor shapes and relative offsets before device allocation.
  A nonfinite value or overflow during FP16 conversion aborts loading.
* Both models have 151,936 embedding rows. The tokenizer omits unused padding
  rows and preserves the original added-token IDs. It uses NFC and byte-level
  BPE. Both 151645 and 151643 stop generation. Unknown templates are rejected.
  The runtime never evaluates template code supplied by the file.
* Use one device, FP16 weights, FP16 KV and speculation off. Quantized GGUF,
  packing flags, draft files, pipeline and data parallelism are unsupported.
  A separate `output.weight`, active sliding windows and scaled RoPE are
  unsupported. The context limit also respects the file's declared capacity.
* A shard from a split release cannot be used alone. Use the single-file
  conversion below. Directory-based SafeTensors models retain their existing
  options. The file path must refer to a regular file, not a symlink.
* Treat a checkpoint as immutable while it is in use. The loader holds the
  validated file open through upload. Replacing a path cannot redirect the
  reads, but changing the contents of an open file can invalidate the checks.
  The acceptance suite checks the exact hashes. The runtime validates the
  format and model profile without requiring these two file hashes.

## How loading works

1. [Config](../src/model/mod.rs) selects the directory or single-file adapter.
   [Placement](../src/distributed.rs) and the [generation plan](../src/generation.rs)
   validate the selected source before device discovery or CUDA initialization.
2. The [container reader](../src/model/gguf/reader.rs) limits the header to
   32 MiB, with at most 512 keys and 512 tensors. It checks minimum byte
   counts, UTF-8, named shapes, alignment and non-overlapping byte ranges.
   [The Qwen adapter](../src/model/gguf.rs) requires exactly 290 or 434
   tensors. GGML's contiguous dimension comes first. The reader reverses
   dimension metadata and leaves the matrix bytes in place.
3. [Tokenizer construction](../src/model/gguf/tokenizer.rs) checks all 256 byte
   symbols, merge endpoints, added IDs and the chat-template digest. It
   borrows the vocabulary and merges during serialization and shares one
   parsed tokenizer across the plan and the worker.
4. [Checkpoint reads](../src/model/weights.rs) convert one tensor at a time.
   Each 32 KiB block of direct F16 data gets a magnitude check. BF16 and F32
   are checked at conversion. Both paths report the tensor and first bad
   element. Both formats use the existing FP16 model, scheduler and kernels.

## Reproduce acceptance checks

Use the [pinned source snapshots](benchmarks/gguf-stage1.md#offline-acceptance),
[reference hashes](../tools/reference/SHA256SUMS) and
[converter revision](../tools/bench/README.md#L39-L44). Set `VULK_MODELS` to
the parent of the two SafeTensors directories. Set `VULK_GGUF` to a separate
root with one file per subdirectory. The parity tests require the exact hashes
below and reject extra files in the GGUF subdirectories.

| File relative to `VULK_GGUF` | SHA-256 |
|---|---|
| `0.5B/0.5B.gguf` | `8f60a482cd849947171b4233e9713de650e65b4819cf1da2e4a03e364d4cd7e5` |
| `3B/3B.gguf` | `3a6dd20ffb262948cfe7347836fee0055fd1f8363a93c5d9165252d82e9c20be` |

On a prepared host with the pinned toolchain, dependencies and models staged,
disable networking. Run the regression suite before the model checks.

```bash
set -euo pipefail
cargo fmt --all --check
cargo clippy --frozen --all-targets --all-features -- -D warnings
python -B -m unittest discover -s tools/bench -p test_gguf.py -v
cargo test --frozen
export CARGO_NET_OFFLINE=true CUDA_VISIBLE_DEVICES=0 RUST_TEST_THREADS=1
bash tools/reference/cuda12.sh cargo test --frozen --all-features
for name in gguf_offline_parity gguf_cpu_parity gguf_cuda_parity gguf_serving_parity \
    workload::gguf_boundary_parity workload::gguf_reload; do
  bash tools/reference/cuda12.sh cargo test --frozen --release --all-features --lib \
    "model::gguf::parity::$name" -- --ignored --exact --nocapture --test-threads=1
done
cargo build --frozen --release --all-features --bins
bash tools/reference/check-t4.sh
```

The offline test compares the FP16 bits of every weight, the full ID-to-token
mapping, legal-ID masks, both stop IDs, chat and Unicode tokenization, decoded
text and stream boundaries. The CPU test compares all 151,936 FP32 logits
after a two-token forward pass with FP16 weights in each format. The CUDA
test loads the directory and file in succession on one GPU. It checks FP16 logits,
greedy IDs, finish reasons and output text using identical short and 4,093-token
schedules. Two teacher-forced decode rows follow the long prefill. The serving
test covers both ordinary stopping and a separate three-token request with both
EOS IDs banned. That case reaches the window boundary even when ordinary
generation ends immediately. A different prefill schedule can change a
near-tied decision. [#14](https://github.com/BroskiLabz/vulk.rs/issues/14)
tracks that question separately.

The boundary test compares the two storage formats under each graph setting
and each prefix scope through 16,384 input IDs. It also cancels a partially
prefilled request while three peers finish. The reload test checks four
load/generate/drop cycles per model and records free device memory, resident
host memory and descriptor counts. Its bounds are smoke checks for growth.
They cannot rule out smaller or slower leaks.

Each parity test must emit a `GGUF_OK` line for each size. The CUDA and
serving tests print the matched output IDs and finish reasons. The standard
`tools/reference/check-t4.sh` suite runs separately with the original
directory snapshots and does not require converted files.

Finally start the server once per isolated GGUF path using the command above.
Check readiness and the [chat endpoint](../README.md#run-the-http-server)
with the matching model name. Record failures before collecting any timings.
