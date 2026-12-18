# vulk.rs

Rust inference engine for text generation. [Architecture](docs/architecture.md) · [Diagram](Architecture.svg)

Phase 3 serves concurrent greedy completions from Qwen2.5 Instruct 0.5B or 3B on
one NVIDIA T4. Each replica shares one model, a paged KV pool and reusable
scratch buffers. Python generates independent test references.

## Concurrent Rust API

Enable `--features cuda`. Create a [single Engine](src/engine.rs) on the thread
that owns the GPU. Clone its `Client` for producers. The engine rebuilds the
batch after each step, so a producer can submit another request while earlier
requests are still generating.

```rust
use std::{error::Error, path::Path};
use vulk::{cuda::Cuda, engine::{Engine, EngineConfig}, model::Message};

fn serve(dir: &Path) -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let mut engine = Engine::load(&gpu, dir, EngineConfig::default())?;
    let client = engine.client();
    let a = client.submit(&[Message::User("Count to ten.".into())], 32)?;
    let b = client.submit(&[Message::User("What is 3 + 3?".into())], 16)?;
    client.shutdown();
    engine.run()?;
    for response in [a, b] {
        let answer = response.text.iter().collect::<String>();
        let done = response.result.recv()??;
        println!("{} {:?} {answer}", response.id, done.finish);
    }
    Ok(())
}
```

The example bounds both answers below the default 64-update channel capacity.
For longer answers, drain each `Response::text` concurrently. A full channel
ends only that request with `GenerationError::Backpressure`. The separate
`result` channel carries a single terminal outcome. Call `response.cancel()`
or drop the response to cancel. The owner checks cancellation before scheduling
and again before commit. A failed GPU step closes the replica and resolves all
pending requests with errors. Recreate the worker before submitting more work.

Use `step()` for a manually driven loop. It runs at most one packed pass and
returns false when idle. `run()` waits for arrivals and exits once shutdown has
closed admission and all accepted work has drained. `metrics()` returns queue
depth, oldest age, physical page counts, replay and reuse counters, committed IDs,
and rolling latency distributions. Use `metrics.visible_gap.percentile(95)` for
the p95 between nonempty updates sent to the local channel.

### Batching and KV ownership

* The [scheduler](src/engine/scheduler.rs) starts with 32 active requests, a
  256-position step budget, 128-token prompt chunks, and queue limits of 128
  requests and 65,536 prompt tokens. All are configurable. Exhausting either
  queue limit returns `Overloaded`. One smaller request may pass a blocked
  queue head before the scheduler waits for that head to fit.
* The [pool](src/kv.rs) reserves the remaining prompt once, then allocates
  private 16-token pages as writes occur. It protects imminent decode crossings
  before admitting more prompts. With `pages: None`, the worker sizes the pool
  after weight upload, accounting for reusable buffers, a 512 MiB margin and
  the maximum useful capacity of the active set. An explicit page count can
  limit memory use. Each request must fit by itself, including its output budget.
* Prefix sharing is opt-in. Use `client.submit_scoped(ids, limit, scope)` with
  formatted token IDs and a trusted isolation scope. Each pool serves one loaded
  checkpoint and tokenizer. Only complete, committed prompt blocks can be shared.
  An exact page-aligned hit replays the final block to produce logits. The
  scheduler evicts idle leaves first. Under continued pressure it pauses requests,
  drains survivors, then rebuilds each paused history up to its last pending ID.
  Replay neither samples nor sends previous output again.
* [Packed rows](src/batch.rs) carry absolute positions and exclusive write slots.
  The [GPU worker](src/cuda/packed.rs) gathers RoPE rows, scatters keys and
  values, and gathers only the rows that need scores. All requests share the
  existing transformer layers and paged attention. The worker synchronizes its
  stream before the scheduler commits or reuses any page.
* Decodes get priority. With `gap_target` configured, the scheduler uses recent
  p95 service times grouped by decoder count, history length and chunk size to
  limit optional prefill. This is a best-effort latency target. The default
  leaves it unset. Measure both visible gaps and waiting time when tuning it.

## Generate text

Use a local checkpoint directory containing the files in the [manifest](tools/reference/SHA256SUMS).
The [T4 setup](#reproduce-the-checks-on-a-t4) below downloads both pinned snapshots.
Make CUDA 12.8 NVRTC, cuBLAS and the CUDA headers available to the process.

```sh
cargo run --release --locked --features cuda -- --model "$VULK_MODELS/0.5B" \
    --prompt "What is the capital of France?" --max-new-tokens 32
```

On Kaggle with the reference virtual environment active, prefix the command
with `bash tools/reference/cuda12.sh` to select its CUDA 12.8 libraries.

The single-prompt command writes only the generated text to stdout. Diagnostics
go to stderr. Omit `--prompt` for interactive chat. Enter one turn per line,
`/reset` to clear the conversation or `/quit` to exit. Each turn renders the full
history and starts a fresh request. The default budget is 128 new tokens.
Formatted prompt length plus budget must fit `--context` (default and maximum
4,096). The worker rejects overlong input without truncating it.

### Single-request Rust API and cache lifetime

Create a [Generator](src/generation.rs) with `Generator::load(&gpu, dir, capacity)`.
Use `generate` with [plain-text messages](src/model/chat.rs) or `generate_ids`
with a preformatted prompt. Chat accepts an optional system message followed by
alternating user and assistant messages ending in a user turn. Pass an
`AtomicBool` for cancellation and a callback returning `io::Result<()>` for text.

* Prefill appends up to 256 tokens per step. Only the final chunk projects logits.
  Decode consumes exactly the previous sampled ID. After a successful completion,
  valid KV length is prompt length plus committed output length minus one.
* Each layer retains post-RoPE keys and biased values in FP16 with 16-token pages.
  At 4,096 positions the [cache](src/model/cache.rs) uses 48 MiB for 0.5B and
  144 MiB for 3B. A new request resets the logical prefix to zero. Causal row
  bounds keep stale or provisional slots invisible.
* [Device argmax](kernels/sampling.cu) masks padded IDs, rejects nonfinite scores
  for legal tokens and resolves ties to the lowest ID. Only one ID crosses to the
  host per scored step. The committed IDs include a sampled EOS from
  `generation_config.json`. The text stream omits EOS and buffers split UTF-8.
* The worker checks cancellation before execution and before commit. The callback
  receives only committed text. A callback error ends the request. A GPU execution
  failure requires recreating the worker.

## Using the standalone forward pass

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
run only on the last row. Each standalone call starts at position zero.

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
on an image with CUDA 13 installed. It then runs the release correctness suite on one T4.
The device tests require the T4 and pinned libraries. A missing prerequisite fails the run.

For subsequent runs, keep the same environment and paths and omit `--download`.
Set `VULK_BENCH=1` to include fixed-input latency and concurrent generation
measurements. To repeat only the concurrent benchmark after setup, run
`bash tools/reference/cuda12.sh cargo test --release --locked --features cuda --test batching batching_latency -- --ignored --nocapture`.
Set `VULK_SANITIZE=1` to additionally run Compute Sanitizer on the GPU unit tests,
including both real decoder stacks, the synthetic checkpoint and the Phase 0 probes.
Racecheck targets `rms_norm`, `paged_gqa` and `greedy`. It exercises the two attention
head widths with a focused split-decode test and skips the long replay. Memcheck,
synccheck and initcheck include that replay and run without kernel filters.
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
| [Cached replay](src/model/qwen2/tests.rs) | Compare 13 boundaries through position count 513 with cached and uncached Transformers. Check every previous KV element for bitwise stability and compare three layers of stored keys and values with the reference. |
| [Generation](tests/generation.rs) | Match independent greedy continuations, EOS, byte counts and cache length. Exercise cancellation, callback failure, context boundaries and worker reuse. |
| [CLI](tests/cli.rs) | Check output and diagnostics in a subprocess, then follow-up chat, reset and exit. |
| [Paging](src/kv.rs) | Verify reservation rollback, shared ownership, eviction and page conservation over 10,000 randomized operations. |
| [Scheduler](src/engine/tests.rs) | Simulate arrivals, overload, replay, cancellation during execution, stalled streams, row failures, GPU failure and concurrent producers. |
| [Batching](tests/batching.rs) | Check staggered requests, real model output, prefix isolation, long contexts, constrained pools, shutdown and threaded submission. |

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

## Phase 3 T4 measurements

The 2026-12-18 Kaggle run passed all 47 correctness tests across 12 test
binaries. A second run with LLVM instrumentation passed the same tests and
covered 2,502 of 2,577 Rust source lines (97.09%, excluding tests).
Both models matched the independent greedy continuations, including
after forced preemption with six physical pages. Compute Sanitizer reported
zero errors, leaked allocations or shared-memory hazards in the checks above.

The [packed isolation test](src/model/qwen2/tests.rs) checks all 151,936
logits at lengths 17, 33 and 31 in one mixed step with noncontiguous pages.
Changing the neighboring request left every checked row unchanged. Compared
with independent Transformers runs, the largest absolute difference was
0.164062 and the largest relative L2 error was 1.54%.

The [burst benchmark](tests/batching.rs) starts 32 requests together, each
with the same 42-token prompt and a budget of 1, 4, 8 or 12 new tokens, in
rotation. All three modes committed the same 200 expected IDs. Fixed groups
wait for all eight members to finish. Continuous batching refills vacant slots
after each step, reducing the step count from 52 to 32. Each run uses a warm
worker on one T4, with prefix sharing off. Input IDs are already tokenized.
Time to first text includes waiting from the common arrival. Visible gaps
measure time between nonempty updates, observed at the callback or after
each packed step.

| Model | Mode | Output tokens/s | p95 first text (ms) | p95 visible gap (ms) |
| --- | --- | ---: | ---: | ---: |
| 0.5B | Sequential | 129.8 | 1,397 | 7.5 |
| 0.5B | Fixed groups | 452.9 | 357 | 10.3 |
| 0.5B | Continuous | 649.8 | 213 | 11.8 |
| 3B | Sequential | 31.8 | 5,718 | 29.9 |
| 3B | Fixed groups | 102.0 | 1,612 | 51.4 |
| 3B | Continuous | 149.4 | 951 | 50.4 |

For one request at a time, the packed path retained 93.4% (0.5B) and 99.9%
(3B) of the single-request generator's throughput over five warm 12-token
generations. A separate staggered run mixed seven prompts of 16 to 3,072
tokens with the optional 100 ms gap target enabled. Five visible gaps exceeded
the target on 0.5B and none on 3B. Timings vary with workload and host load.

## Phase 2 T4 measurements

The 2026-12-18 Kaggle run used one T4 per worker. All 31 correctness tests
passed across 11 test binaries. A second run with LLVM instrumentation exercised
1,392 of 1,445 Rust source lines (96.33%, excluding tests). Compute Sanitizer
reported zero errors, leaks and shared-memory hazards for the scope described
above. Both models matched the cached and uncached Transformers top token at
each replay boundary. The test checks
all 151,936 logits per row. Relative L2 error must stay within 2.5%. The absolute
limits are 0.55 against cached Transformers and 0.35 against full recomputation.
The largest observed absolute error was 0.308594 and the largest relative L2
error was 1.6523% across both comparisons.
The [generation test](tests/generation.rs) checks the exact continuation on
arithmetic, counting, code, multilingual text and geography, plus the last two IDs
after a 4,094-token prompt. All 48 expected IDs per model matched. With the
worker already loaded, processing a 4,095-token prompt and producing one ID
took 5.06 s (0.5B) and 10.87 s (3B) in a single run.

| Prompt + output | 0.5B prefill (ms) | 0.5B decode p50 / p95 (ms) | 3B prefill (ms) | 3B decode p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 16 + 32 | 6.76 | 6.98 / 9.74 | 32.20 | 28.98 / 29.57 |
| 128 + 64 | 14.74 | 6.66 / 6.78 | 61.75 | 29.38 / 30.10 |
| 256 + 128 | 32.79 | 7.09 / 7.25 | 136.73 | 33.98 / 38.07 |
| 512 + 128 | 105.70 | 7.81 / 8.00 | 344.13 | 32.38 / 33.61 |
| 1,024 + 128 | 369.54 | 9.26 / 9.43 | 959.09 | 33.96 / 34.36 |
| 2,048 + 128 | 1,388.60 | 12.09 / 12.28 | 3,105.70 | 38.50 / 38.92 |
| 3,072 + 256 | 3,077.19 | 15.12 / 17.35 | 6,532.40 | 43.35 / 43.97 |

The [benchmark](src/model/qwen2/tests.rs) replays fixed IDs through the model
three times after warm-up. Prefill is the median time to first logits. Decode
reports per-step percentiles across the remaining output positions. Timings
include stream synchronization and exclude sampling, tokenization and output.
At 128 + 64, recomputing each full prefix took 19.37 ms (0.5B) and 85.01 ms
(3B) per step at the median. Measurements can vary with host load.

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
