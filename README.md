# vulk.rs

Rust inference engine for concurrent text generation. [Architecture](docs/architecture.md) · [Diagram](Architecture.svg)

Phase 1 runs a complete Qwen2.5 Instruct prefill on a single NVIDIA T4.
The Rust library loads the 0.5B or 3B checkpoint once, processes one formatted
prompt and scores the next token. Python is only used to produce test references.

## Using the forward pass

Build with `--features cuda`. Create one [Qwen2](src/model/qwen2.rs) per worker.
`Qwen2::load(&gpu, dir)` validates the snapshot and reserves weights, scratch space
and a 256 MiB allowance for allocator and library overhead in its memory estimate.
The estimate excludes already allocated context memory. A failed load drops the
partially uploaded tensors.

Pass 1 to 256 token IDs to `model.forward(&ids)`, bounded by the checkpoint's
context limit. Use [Tokenizer](src/model/mod.rs) on an already formatted prompt.
The result borrows a single FP16 vocabulary row on the worker stream. Consume it
before reusing the workspace. Synchronize the stream when reading back scores or
reporting completion so deferred device errors propagate to the caller.
[The integration test](tests/forward.rs) shows loading, scoring and greedy selection.

The [workspace](src/model/qwen2/workspace.rs) holds one layer's temporary K/V,
sequential 16-token pages, causal row limits and precomputed split-half RoPE values.
All decoder layers reuse these buffers. No intermediate activations cross the host
boundary during normal execution. The final RMSNorm and tied vocabulary projection
run only on the last row. Each call starts at position zero. Persistent KV, chat
rendering and the autoregressive loop belong to Phase 2.

## Local checks

Install Rust through rustup. The repository pins Rust 1.100.0 and the dependency lockfile.
The default build runs on Apple silicon without CUDA, Python or checkpoint downloads.

```sh
cargo build --locked --release
cargo test --locked
cargo test --locked --all-features
cargo fmt --check
cargo clippy --locked --all-features --all-targets -- -D warnings
```

The all-features command also runs the host layout, capacity and RoPE tests.
Tests marked ignored need external files or a CUDA device. Run the suite below to include them.

## Reproduce the checks on a T4

Use a Linux x86-64 environment with rustup, uv, an NVIDIA T4 and a driver that can load
CUDA 12.8 PTX. On Kaggle, use a fresh directory under `/tmp` for build and model storage.
Allow space for about 7.2 GB of checkpoints plus the Python environment, Cargo and caches.
Run these commands from the checkout.

```sh
work=$(mktemp -d)
unset UV_SYSTEM_PYTHON
uv venv --python 3.11 "$work/venv"
source "$work/venv/bin/activate"
uv pip install --python "$work/venv/bin/python" -r tools/reference/requirements.txt
export VULK_MODELS="$work/models"
export VULK_REFERENCE="$work/reference"
export CUDA_VISIBLE_DEVICES=0
bash tools/reference/check-t4.sh --download
```

The script fetches the two [pinned revisions](tools/reference/generate.py), verifies the
[SHA-256 manifest](tools/reference/SHA256SUMS), generates reference outputs and compares
them with the checked-in samples. It selects the environment's CUDA 12.8 libraries even
on an image with CUDA 13 installed. It then runs every Rust test in release mode on one T4.
The device tests require the T4 and pinned libraries. A missing prerequisite fails the run.

For subsequent runs, keep the same environment and paths and omit `--download`.
Set `VULK_SANITIZE=1` to additionally run Compute Sanitizer on the GPU unit tests,
including both real decoder stacks, the synthetic checkpoint and the Phase 0 probes.
Racecheck targets the two kernels that access shared memory, `rms_norm` and
`paged_gqa`. Memcheck, synccheck and initcheck run without kernel filters.
The script expects `0.5B/` and `3B/` under `VULK_MODELS`, with regular checkpoint files.
Keep generated artifacts outside the repository. To run only the Rust model tests against
existing snapshots, use `cargo test --locked --release --test models -- --include-ignored`.

## What the checks establish

| Component | Contract |
| --- | --- |
| [Request](src/request.rs) | Each request has one active step. The R17 simulation keeps valid KV, committed IDs and visible bytes distinct. Stale, duplicate and cancelled results cannot publish twice. |
| [Tokenizer](src/model/mod.rs) | Already formatted prompts encode without added special tokens, padding or truncation. IDs and decoded strings match Transformers exactly across five inputs per model. |
| [Checkpoint](src/model/weights.rs) | Validate every tensor name, shape, type, byte range and shard assignment. Convert one tensor at a time. Reject nonfinite FP16. The tied output uses the embedding tensor. |
| [CUDA](src/cuda.rs) | Row-major projections use FP16 inputs and FP32 accumulation. Four exactly representable tests cover nonsquare matrices, decode and prefill. Both stream readers must finish before overwrite. |
| [Attention](kernels/phase0.cu) | Read pre-populated noncontiguous pages, enforce causal positions and keep requests separate. Compare each FP32 result with independent dense PyTorch attention. |
| [Decoder](src/model/qwen2/tests.rs) | Compare 16 intermediate tensors against eager Transformers, including the context entering the attention output projection. Changing token 16 must leave all earlier hidden states unchanged. |
| [Prefill](tests/forward.rs) | Compare all 151,936 logits and the greedy token for five prompts and nine lengths per model. Exercise invalid inputs, repeated tokens, alternating lengths and stable memory use. |

The reference checks converted weights against the BF16 originals with a maximum absolute
error of 2⁻²⁵, half one FP16 subnormal step. Rust checks all converted weights for finiteness
and compares sampled bias values bit for bit. The [JSON fixtures](tests/fixtures/reference)
include greedy IDs, activation samples and top logits for Phase 1. Full reference tensors
are generated under `VULK_REFERENCE`.

The host attention probe and device forward pass share a checked kernel launch.
The absolute error limit of `2e-5` applies to the seeded FP32 attention probes only.

| Qwen2.5 Instruct | Tensors read | Query / KV heads | Head width | Maximum attention error |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 290 | 14 / 2 | 64 | 4.77e-7 |
| 3B | 434 | 16 / 2 | 128 | 7.16e-7 |

## Phase 1 T4 baseline

The 2026-12-18 Kaggle run used driver 580.178.04, NVRTC 12.8, cuBLAS 12.8.4,
PyTorch 2.10.0+cu128 and Transformers 4.57.3. All 28 greedy IDs matched.
The multi-turn arithmetic prompt yielded token 21 (`6`) for both models.
All 18 tests passed in release mode with the CUDA feature enabled. Compute
Sanitizer reported zero errors, shared-memory hazards and leaked allocations
in the checks described above. Across the six instrumented test binaries, LLVM
recorded 995 of 1,026 Rust source lines executed (96.98%, excluding tests).

| Model | FP16 weights | Scratch | Load | Warm device memory delta | Sampled peak | 256-token prefill | Prompt tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 0.920 GiB | 7.39 MiB | 2.04 s | 962 MiB | 1,079 MiB | 53.04 ms | 4,827 |
| 3B | 5.748 GiB | 16.36 MiB | 16.64 s | 5,920 MiB | 6,039 MiB | 177.90 ms | 1,439 |

Load includes validation, conversion and upload from local storage after CUDA startup.
Scratch counts the tensor payloads. The warm delta uses free memory before load and
after warm-up. Peak is total device memory usage sampled every 50 ms with
`nvidia-smi`, including the CUDA context. Shorter spikes can escape sampling.
Latency averages five warm calls through stream completion, excluding tokenization
and readback. These are prefill measurements for a single prompt on a shared host.

The online attention kernel accumulates in FP32. The eager reference rounds
attention scores and probabilities to FP16. Across these pinned prompts the largest
absolute logit difference was 0.28345 and the largest relative L2 error was 2.47%.
The regression limits are 0.35 absolute and 3% relative L2 per row, with finite values
and exact top-token agreement required independently. The comparison divides the L2
norm of the difference by that of the reference. Intermediate tensors have separate
limits in the decoder test. Recalibrate on hardware before changing precision or models.
