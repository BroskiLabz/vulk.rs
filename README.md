# vulk.rs

Rust inference engine for concurrent text generation. [Architecture](docs/architecture.md) · [Diagram](Architecture.svg)

Phase 0 provides the model reader, request state transitions and CUDA validation path.
The Rust library can inspect Qwen2.5 weights and run individual GPU operations.
Full model execution starts in Phase 1. Only the Python reference generates text at this stage.

## Local checks

Install Rust through rustup. The repository pins Rust 1.100.0 and the dependency lockfile.
The default build runs on Apple silicon without CUDA, Python or checkpoint downloads.

```sh
cargo build --locked --release
cargo test --locked
cargo fmt --check
cargo clippy --locked --all-features --all-targets -- -D warnings
```

The two ignored model tests need external files. The CUDA feature adds a host layout test
and two T4 tests. Run the complete suite below to include them.

## Reproduce Phase 0 on a T4

Use a Linux x86-64 environment with rustup, uv, an NVIDIA T4 and a driver that can load
CUDA 12.8 PTX. On Kaggle, use a fresh directory under `/tmp` for build and model storage.
Allow space for about 7.2 GB of checkpoints plus the Python environment, Cargo and caches.
Run these commands from the checkout.

```sh
work=$(mktemp -d)
uv venv --python 3.11 "$work/venv"
source "$work/venv/bin/activate"
uv pip install -r tools/reference/requirements.txt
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

The reference checks converted weights against the BF16 originals with a maximum absolute
error of 2⁻²⁵, half one FP16 subnormal step. Rust checks all converted weights for finiteness
and compares sampled bias values bit for bit. The [JSON fixtures](tests/fixtures/reference)
include greedy IDs, activation samples and top logits for Phase 1. Full reference tensors
are generated under `VULK_REFERENCE`.

The paged attention kernel is a correctness probe with host transfers and a fixed launch
strategy. Its absolute error limit of `2e-5` applies to these seeded inputs only. The
measurements below are validation results for one T4, with no throughput claim.

| Qwen2.5 Instruct | Tensors read | Query / KV heads | Head width | Maximum attention error |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 290 | 14 / 2 | 64 | 4.77e-7 |
| 3B | 434 | 16 / 2 | 128 | 7.16e-7 |

On 2026-12-18, the Kaggle check used driver 580.178.04, NVRTC 12.8, cuBLAS 12.8.4,
PyTorch 2.10.0+cu128 and Transformers 4.57.3. NVIDIA Compute Sanitizer reported no
errors in memcheck, racecheck, synccheck or initcheck, and zero leaked device allocations.
