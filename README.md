# vulk.rs

[![Regression checks](https://github.com/BroskiLabz/vulk.rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BroskiLabz/vulk.rs/actions/workflows/ci.yml)

Rust inference engine for text generation. [Architecture](docs/architecture.md) · [Diagram](Architecture.svg)

Tesla T4 builds use [optimized prefill](docs/phase-9.2.2/t4-prefill.md) by default.
Decode and MLP changes remain [opt-in](tools/bench/README.md#phase-922).
The [Phase 9.2.2](docs/phase-9.2.2.md) release remains on hold.
[Phase 9.2.1](docs/phase-9.2.1.md) records the previous three long-context misses.
[Phase 9.2](docs/phase-9.2.md) covers the original long-context attention kernels.
The [Phase 9.1 comparison with llama.cpp](docs/benchmarks/llama-cpp.md) records the earlier baseline.

vulk.rs supports Qwen2.5 Instruct 0.5B and 3B and SmolLM2-135M-Instruct.
Run one request at a time on CPU or serve batches on one or two NVIDIA T4s.
Clients can share the Rust engine or connect over HTTP. Requests share model
weights and a paged KV pool. Each request owns its sampling and output state.
Python is used for independent validation and optional offline calibration.

## Run the HTTP server

Build the server with the pinned toolchain. Use one of the checkpoint directories
from the [T4 setup](#reproduce-the-checks-on-a-t4). When using system CUDA 12.8
libraries, run the binary directly. In the pinned Kaggle environment use

```sh
cargo build --locked --release --features server --bin vulk-server
bash tools/reference/cuda12.sh target/release/vulk-server \
  --model "$VULK_MODELS/0.5B" --model-name Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 --device 0 --max-active 32
```

The server logs readiness after loading the model. The default model name is
the checkpoint directory's last component. To stream a chat response, run

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Count to ten."}],"max_tokens":48,"temperature":0.8,"top_k":40,"top_p":0.9,"seed":42,"stream":true,"stream_options":{"include_usage":true}}'
```

Set `VULK_API_KEY` before starting to require `Authorization: Bearer <key>`
on every route, including metrics and health. The binary requires a key for
non-loopback binds. Use a trusted TLS terminator for external clients. The
listener itself speaks plain HTTP/1. Request bodies and keys are excluded from
the normal logs. HTTP requests cannot set prefix-sharing scopes.

### Text API

The API implements a text-only subset of OpenAI Chat Completions and Completions.
One request produces one choice. Unsupported fields are rejected. Tool calls,
images and structured outputs are outside this subset.

| Route | Behavior |
| --- | --- |
| `POST /v1/chat/completions` | Accept a model name and plain-text messages. An optional system message can precede alternating user and assistant messages ending in a user turn. |
| `POST /v1/completions` | Accept a model name and one nonempty string in `prompt`. Skip the chat template. |
| `GET /v1/models` | Return the single loaded model. |
| `GET /health` and `GET /ready` | Check HTTP liveness and worker admission respectively. |
| `GET /metrics` | Read Prometheus text counters, gauges and rolling p95 estimates without synchronizing the GPU. |

Use `stream: false` (default) for one JSON response. SSE uses a stable ID,
ordered text updates, a finish event and `[DONE]`. Chat streams start with
the assistant role. With `stream_options.include_usage`, the final usage
event has no choices. Midstream failures send an error object and end the
stream without a success marker. Before streaming, errors use 400 for
invalid inputs, 401 for authentication, 404 for model mismatch, 413 for body
size, 429 for overload, 503 for unavailable service and 500 for execution
errors. Clients must handle transport failures after partial delivery.

### Sampling and stops

The [request options](src/sampling.rs) apply to both endpoints. Generation
defaults to greedy with 128 new tokens. Set a positive temperature to sample.

| Setting | Semantics |
| --- | --- |
| `max_tokens`, `max_completion_tokens` or `max_new_tokens` | Supply one alias. The formatted prompt and positive budget must fit the configured context. |
| `temperature` | Zero selects the highest legal score with lower ID breaking ties. Sampling accepts 1e-6 through 2. |
| `top_k`, `top_p` | Optional positive vocabulary count followed by the smallest ranked prefix reaching the probability threshold in (0, 1]. Defaults keep the full distribution. |
| `repetition_penalty` | 0.01 through 100, default 1. Apply once to every token seen in the prompt or output. Divide positive scores and multiply negative scores. |
| `frequency_penalty`, `presence_penalty` | Each ranges from -2 to 2, default 0. Subtract frequency times the generated count and presence once for previously generated IDs. |
| `banned_tokens` | Up to 256 tokenizer IDs. Mask them alongside vocabulary holes before selection. |
| `seed` | Optional unsigned 64-bit seed. ChaCha8 draws depend on committed output positions. Model drafting also keys draws by proposal start, offset and purpose. Replay consumes no draws. Different floating-point logits can still change the selected IDs. |
| `stop` | One string or up to four nonempty strings of at most 256 bytes each. First completed match wins. Longest wins if multiple matches end together. |
| `logprobs` | Chat accepts a boolean and optional `top_logprobs` from 0 through 20. Raw completions accept an integer from 0 through 20. Limit the requested budget times one plus the alternative count to 8,192 records. |

Scores are log probabilities after filtering and renormalization. Greedy
scores use unit temperature. The SSE finish event carries requested scores.
The HTTP response excludes EOS and any token whose full bytes would expose
a suppressed stop. Usage counts all committed IDs including a terminating ID.
The [stop matcher](src/completion.rs) buffers possible stop prefixes and releases
unmatched text in order. Incomplete UTF-8 is reconciled on normal completion.

The original greedy kernel handles ordinary greedy batches. Other batches use
[ranked sampling](kernels/distribution.cu). Each score row has its own masks,
history and draw. The GPU builds counts from committed IDs, sorts tiles in
shared memory, merges only the required ranks, and selects from the exact
retained mass. Unrestricted top-p considers the full legal vocabulary. Only
IDs, status and compact score data return to the host. Two rank buffers and
a count buffer cost 20 bytes per padded vocabulary entry per active slot.
The worker accounts for this scratch space before sizing its KV pool.

### Resource limits and shutdown

The HTTP adapter bounds connections at 256, bodies at 1 MiB, pending admission
at 64 and concurrent blocking CPU operations at eight. Body intake has a
15-second deadline. A stalled socket write times out after 30 seconds. The
inference thread never waits for socket capacity. Closing a stream drops its
request handle. SIGINT or SIGTERM closes admission, drains accepted requests
for up to 30 seconds and cancels remaining work at a safe step boundary.
Already running GPU operations must finish before their buffers can be reused.

Engine counters use the `vulk_` prefix. Use rates of `vulk_output_tokens_total`
and `vulk_prompt_tokens_total` for throughput. Queue, first text, token and
visible-gap percentiles measure local delivery. The sample readback interval
also includes any outstanding forward work on the same CUDA stream. Measure
network receipt separately. The worker publishes snapshots at step boundaries
approximately every 100 ms and when idle.

## Context and KV storage

Both binaries default to a 4,096-token window and FP16 keys and values.
Use `--context` to request up to 32,768 tokens on Qwen2.5 or 8,192 on
SmolLM2. The model's own position limit also applies. The maximum generated
length stays at 4,096 tokens per request.

* `--kv-precision int8` halves the code storage and adds two scale bytes
  per key or value head. It works independently of weight precision.
  **Keep FP16 for quality-sensitive requests.** Compressed KV is experimental.
* `--kv-precision int8-balanced` is an experimental option for FP16 weights
  with a matching `vulk-kv.json` calibration profile. It keeps the first
  layer in FP16 and rescales paired Q/K channels before loading the model.
  See [Phase 9.1](docs/phase-9.1.md) for the Qwen 0.5B results and limits.
* The server accepts `--pages N` for a fixed pool of 16-token pages.
  One request must fit entirely on the GPU, including its generation budget.
* `--prefill-chunk` caps prompt positions per request per step. The default is
  128. A larger chunk can change floating-point rounding in projections.
  `--max-waiting-tokens` limits queued prompt tokens (default 65,536).
  `--gap-target-ms` sets a soft streaming deadline for scheduling and
  automatic offload. It is disabled by default. All three require positive values.
* The server can save preempted private histories with `--kv-offload auto
  --host-kv-mib 512`. Use `always` to try every eligible history. The budget
  covers saved KV across all replicas. Each stage also uses up to 4 MiB of
  pinned transfer storage. The default is `off`, with no host allocation for KV.

See [Phase 9 configuration and validation](docs/phase-9.md) for memory
sizes, accuracy, performance and reproduction commands.

## Model and weight precision selection

**Use FP16 for quality-sensitive work.** It remains the default for both
target and draft. All quantized modes are experimental. Only the offline
3B INT8 recipe met both numerical thresholds on both evaluation sets.
See [Phase 8.1 measurements and setup](docs/phase-8.1.md) and the
[original Phase 8 results](#phase-8-validation).

```sh
# A local single-request worker without a CUDA dependency.
cargo run --locked --release -- --backend cpu --model "$VULK_MODELS/SmolLM2" \
  --prompt "What is the capital of France?" --max-new-tokens 16

# Keep the target in FP16 and compress just the speculative draft.
bash tools/reference/cuda12.sh target/release/vulk-server \
  --model "$VULK_MODELS/3B" --speculation model --draft-model "$VULK_MODELS/0.5B" \
  --draft-weight-precision int8
```

Both binaries accept `--weight-precision`. The server accepts
`--draft-weight-precision` with a draft model. These are startup settings.
Use `int8` or `int4` for conversion at load, `packed-int8-g32` or
`packed-int4-g32` for the calibrated weights, or `mixed-int4-int8` for
the fixed Qwen 3B profile. Packed modes require the matching sidecar
beside the original weights. They fail if it is missing or incompatible.
The CLI defaults to CUDA when compiled with that feature and CPU otherwise.
Use `--backend cpu` to select the portable worker explicitly. It maintains a
single request's KV cache, reuses the loaded weights and workspace, and processes
prompt tokens sequentially. The server, CUDA graphs, continuous batching,
speculation and multi-GPU execution require CUDA.

* [Config](src/model/mod.rs) selects Qwen2 or the supported, bias-free
  SmolLM2 Llama profile. Use `Tokenizer::render_chat` for that checkpoint's
  default system message. The standalone `render_chat` retains Qwen defaults.
  Both use tied embeddings and checked BF16 safetensors. Other Llama variants,
  third-party packed formats and custom chat templates are unsupported.
* [CPU](src/cpu.rs) exposes `CpuModel::forward`. [CpuGenerator](src/generation.rs)
  exposes the same streaming and cancellation semantics as `Generator`, plus
  `generate_with` for seeded sampling, scores and stop strings. CUDA callers can
  use `Qwen2::load_with_precision` or `Generator::load_with_precision`.
  Existing constructors still use FP16. When constructing `ExecutionOptions`
  with a struct literal, set `precision` and `draft_precision` or inherit them
  with `..ExecutionOptions::optimized()` or `..Default::default()`.
* [Packing](src/model/quantization.rs) converts projections at load after
  rounding to FP16. Each output row uses independent groups of 128 columns
  by default. Select 32 or 64 using the suffix `-g32` or `-g64` on a
  uniform mode, or use `--quant-group-size 32|64|128` for both quantized
  models. The mixed profile always uses groups of 32.
  Divide the group absolute maximum by 127 or 7, store the scale in FP16,
  round codes to nearest with ties to even and clamp symmetrically. INT4
  puts the even column in the low nibble. Embeddings, norms, biases and KV
  remain FP16. The original files are unchanged.
* [CUDA projections](kernels/quantization.cu) unpack weights in registers
  and accumulate in FP32. Optimized execution uses Turing Tensor Cores for
  2–32 rows at widths divisible by 32 and a warp dot product for the
  remaining 1–8 row cases at widths divisible by four. Other shapes and direct execution reconstruct
  one projection into a reusable FP16 buffer for cuBLAS. The placement plan
  budgets this scratch separately on each stage. Less weight memory does
  not guarantee higher throughput.
* `/metrics` reports model and draft precision in `vulk_model_info`.
  `vulk_model_weight_bytes` includes `vulk_quantization_scale_bytes`.
  `vulk_workspace_bytes` includes `vulk_quantization_workspace_bytes`.
  Counts aggregate across loaded stages, drafts and replicas. Projection
  and fallback counters include graph replay. Conversion time measures
  host packing. Dequantization time only measures instrumented target
  fallback kernels under detailed profiling. Zero can mean no timing data.

## Phase 7 multi-GPU serving

Keep `--device 0` for one GPU. With two visible GPUs, choose independent
replicas for throughput or split the transformer when memory limits a
whole replica. Use the same server build and checkpoint as above.

```sh
export CUDA_VISIBLE_DEVICES=0,1
bash tools/reference/cuda12.sh target/release/vulk-server \
  --model "$VULK_MODELS/3B" --devices 0,1 --parallelism data --routing adaptive

# Alternative launch for the 36-layer model
bash tools/reference/cuda12.sh target/release/vulk-server \
  --model "$VULK_MODELS/3B" --devices 0,1 --parallelism pipeline --split-layer 18
```

[Placement](src/distributed.rs) uses process-visible CUDA ordinals in the
specified order. Startup records device identities, free memory, peer
capability and the selected placement. All owners must load before readiness.

| Selection | Behavior |
| --- | --- |
| `--parallelism auto` (default) | Use all selected GPUs that fit a complete replica. When neither fits, try one two-stage pipeline. |
| `single` | Require one device. |
| `data` | Require two complete replicas. Each owns weights, an optional draft, a queue, a scheduler, graphs and a KV pool. |
| `pipeline` | Require two devices and one nonempty layer group per device. `--split-layer N` starts the second stage at zero-based layer N. |

The planner includes FP16 weights, temporary storage, the sampler, a mandatory
draft, a minimum working cache and allocation margins on each GPU. By default
it budgets for at least one full context. An explicit `--pages` or Rust `EngineConfig.pages`
sets the physical pool size and can reduce admission capacity. Automatic
splitting maximizes common usable pages up to the active-context limit,
then favors even layer counts. Inspect stage times with `--profile summary`
and override the split for asymmetric hardware. The loader checks free
memory again after uploading weights. Explicit modes fail if they cannot fit.

### Request ownership

A Rust caller can pass the checkpoint, `EngineConfig`, `ExecutionOptions`,
`SpeculationConfig` and `Placement` to `PlacementPlan::new`, then call
`Deployment::launch(plan, Routing::Adaptive)`. Clone `deployment.client()`
for producers and call `deployment.join()` to close admission and drain.
`abort()` requests cancellation. Dropping an unjoined deployment aborts and
joins its threads. The original [Engine API](#concurrent-rust-api) remains
available for applications driving one worker directly.

The [router](src/engine/router.rs) assigns each request once and exposes its
owner in `Response.replica`. The adaptive policy estimates time to first token
using queued and active work, context, step times and scoped prefix matches.
A cache estimate never reserves pages. The scheduler checks the prefix and
capacity again at admission. Use `--routing round-robin` or `least-loaded`
for comparisons. Queue limits apply per replica. Model errors close the
affected owner. Other owners can accept new requests. The server keeps
`/ready` available while an owner remains open and never migrates a live stream.

### Pipeline traffic and failure handling

One scheduler reserves the same page numbers on both devices. Each stores
only its layers' KV. The [executor](src/engine/pipeline.rs) sends FP16 hidden
rows to stage 1 and receives only the rows requiring scores. Stage 0 owns the
tied embedding, final normalization, output projection, draft and sampler.
A 3B step transfers 4 KiB per input position plus 4 KiB per score. With
overlap enabled, batches with unscored prefill rows can run two independent
groups of sequences on different stages concurrently. Decode-only batches
stay packed to avoid reading the weights twice. Verification chains stay
together. A transfer or stage failure discards the step and quarantines
the entire replica.

`--transfer auto` uses bidirectional peer copies when supported and otherwise
reserves a pinned host buffer at startup. Force `host` or `peer` to test a
particular path. For `--transfer nccl`, build with `--features server,nccl`
and make `libnccl.so` available. Explicit modes never change transport after
a failure. NCCL completion events have a 30-second timeout after grouped
submission. A blocked driver call may still require process recovery.

Use `vulk_replicas_ready` and the bounded `vulk_replica_*` metrics to
compare owners. Aggregate percentiles pool each owner's recent observations.
`vulk_pipeline_transfer_bytes_total` counts both directions.
`vulk_pipeline_link_wait_seconds_total` includes outstanding producer work.
Use the [isolated link benchmark](tests/transfer.rs) to measure the link alone.
Profiling adds `vulk_device_stage0_seconds_total` and
`vulk_device_stage1_seconds_total`. Concurrent intervals can overlap.

## Phase 6 speculative decoding

Existing constructors and the server default to ordinary decoding. Select a
strategy at startup. For example, to verify a 0.5B draft with a 3B target

```sh
target/release/vulk-server --model "$VULK_MODELS/3B" \
    --speculation model --draft-model "$VULK_MODELS/0.5B" --max-draft-tokens 4
```

| Strategy | Behavior |
| --- | --- |
| `off` | Use the original allocation and scoring limits. |
| `history` | Search the request's committed prompt and output for the longest repeated suffix of three to eight IDs. Prefer the most recent match. |
| `model` | Load the supplied draft checkpoint on the same device. Generate proposals in batches of up to eight requests. |
| `auto` | Prefer a history match. Optionally use a draft model for unmatched, unseeded requests. Skip model allocation if the combined estimate exceeds free VRAM. |

Set `--max-draft-tokens` to 1, 2, 4 (default) or 8. The server rejects
draft settings in off mode and a model path in history mode. In Rust use
[Engine::load_speculative](src/engine.rs) with the existing engine config,
execution options and [SpeculationConfig](src/engine/speculation.rs).
The HTTP request schema stays the same.

**Resource limits.** The target reserves ordinary decode progress first.
Verification uses at most 64 extra score rows, bounded by the batch token
budget and remaining output length. A proposal can shrink to zero under
page pressure. Each [draft lane](src/engine/draft.rs) owns a private range
of pages for one context. Reassigning a lane resets its valid length.
The loader requires byte-identical tokenizer files, matching vocabulary
sizes, matching EOS settings and sufficient context. The combined memory
check includes both checkpoints, page pools, sampler workspaces, the saved
proposal distributions and 640 MiB of headroom. With automatic target pool
sizing it budgets at least one full target context and sizes the pool from
remaining memory after loading the draft. A forced model fails on a
preflight shortfall. Invalid checkpoints and CUDA failures propagate.

**Verification.** The target scores the pending input and every proposed
input with absolute causal positions. Each row includes only the preceding
candidate prefix in its penalties. Greedy verification keeps the matching
prefix, then the target correction or one bonus token. A history proposal
is deterministic, so comparing it with a target sample gives its exact
acceptance probability and the conditional correction on mismatch.
For sampled model drafts, the [CUDA verifier](kernels/verification.cu)
retains the filtered draft distribution Q by ID, accepts x with probability
`min(1, P(x)/Q(x))` and draws corrections from normalized `max(P-Q, 0)`.
The reported score always uses target P. Dense FP64 Q storage costs
`8 × lanes × width × vocab_size` bytes (up to 74.2 MiB for these models).
Only selected IDs and requested score data cross back to the host.

A single ticket commits the surviving IDs, visible text and target scores.
EOS, stop strings, cancellation and a full output channel are checked before
publication. A stream update can contain multiple tokens. The last committed
token stays pending, including a correction. Private excess pages return to
the pool after synchronization. Tail slots in a retained page become
inaccessible until overwritten. The draft catches up from committed history.
For model sampling use the same ownership, schedule, width, configuration and
seed when testing repeatability. Different proposal streams can yield different
IDs with the same target distribution.

**Scheduling and measurement.** Automatic selection tries ordinary decoding
and each allowed width twice per decoder-count, context and sampling-cost
bucket. It compares smoothed wall time per committed token, requires a 3%
improvement to switch to a wider option and periodically samples alternatives.
At eight or more decoders and for up to eight steps as that batch drains,
the scheduler uses ordinary decoding. Automatic draft catch-up across all
lanes must fit one batch token budget. A longer uncached suffix falls back
to target decoding. The scheduler also skips drafting during mixed
prefill and when requests are queued or paused. Automatic mode also keeps the ordinary
batch shape if any request uses a seed, token bans, log probabilities or
penalized greedy decoding. Changing the number of FP16 rows according to
timing can change a close decision. Fixed history and model modes still
support these features. With a visible-gap target, the
scheduler also checks service p95 against remaining slack before drafting.
This is an estimate. Monitor actual first-text and visible-gap p95.

The `vulk_draft_*` metrics include proposal and acceptance counts, corrections,
bonuses, terminal accepts, abandoned proposals, rollback rows, fallback
counts, widths, live and allocated draft pages, and drafting time.
`vulk_verification_seconds_total` covers whole target steps with proposals.
An accepted terminal ID can discard its own KV input, so rollback rows and
rejected proposals differ. Compare committed tokens per second, time to first
text and visible gaps against off mode for the intended workload.

## Phase 5 execution

`Engine::load` and `vulk-server` use the optimized path by default.
For a comparison on the same checkpoint, use `--execution direct` or call
`Engine::load_with` with `ExecutionOptions::default()`. The standalone
`vulk` command and `Qwen2::forward` retain the single-request path.

| Server setting | Effect |
| --- | --- |
| `--execution auto` | Pack projections, fuse decoder operations, tile paged attention, transfer compact sampling results, replay eligible graphs and prepare the next batch. |
| `--execution direct` | Use split projections, the FP32 attention output buffer, ordinary launches and serial planning. Both paths use the same scheduler, checked copies and completion event. |
| `--cuda-graphs on\|off` | Override graph capture independently of the execution preset. |
| `--overlap on\|off` | Control tentative CPU planning while waiting for the current result. |
| `--profile off\|summary\|detailed` | Default off. Summary records CUDA stage times. Detailed adds per-operation totals across layers on ordinary launches. A replay has a single graph interval. |

Rust callers can vary each optimization in [ExecutionOptions](src/engine/execution.rs)
without changing `EngineConfig`. The paths share the checkpoint validator,
model, KV pool, sampling contract and output handling. No checkpoint conversion
or additional runtime dependency is required.

* At load, [Qwen2](src/model/qwen2.rs) groups Q/K/V weights and biases and
  gate/up weights by layer. Only one weight layout resides on the device.
  The [fused kernels](kernels/fused.cu) apply bias, rotate Q/K and store K/V
  at the checked physical slots. The post-attention residual and RMSNorm
  share a launch. Ineligible projection layouts retain split operations.
* [Paged attention](kernels/phase0.cu) stages four history positions per warp
  iteration, accumulates in FP32 and writes FP16 directly. The general path uses
  eight warps for up to 32 packed rows when every position is at least 128.
  On the Qwen FP16 layouts, [long prefill](kernels/prefill.cu) shares each
  page across up to eight adjacent queries. For up to four long decode rows,
  eight history partitions merge in existing MLP scratch space. Each query
  retains its page table and absolute causal bound.
* [Sampling](src/cuda/distribution.rs) uses parallel reductions for greedy
  requests. The entire batch reads back one word per row when nobody needs
  logprobs. Otherwise the stride covers the largest requested alternatives
  plus the sampled token, with two words per entry. Vocabulary logits stay
  on the GPU during serving.
* [Graphs](src/cuda/graph.rs) cover embedding through the vocabulary projection.
  The worker warms and verifies finite, bit-identical replay logits at startup.
  Up to 12 graphs cover exact batches of 1, 2, 4, 8, 16 and 32 scored
  decode rows, including verification spans. Up to three additional graphs
  cover partitioned decode at sizes 1, 2 and 4. Graphs use no padding rows.
  Capture stops at a 128 MiB free-memory delta or
  512 MiB free-memory floor, sampled between captures. These are retention
  limits and transient allocations can be larger.
* One engine leases a private capture stream per `Cuda`. A second engine
  sharing the handle uses ordinary launches. A missing graph, an unsupported
  shape or a recoverable startup capture failure also uses ordinary launches.
  A failed live GPU step quarantines the replica. Retrying the same step
  could duplicate writes.
* [Pinned copies](src/cuda/timing.rs) and a completion event protect uploads
  and results. There is one GPU step in flight. A second CPU batch holds
  [tentative metadata](src/engine/planning.rs) without allocating pages,
  consuming draws or advancing tickets. The scheduler commits first, then
  rechecks owners, order, pending positions and full page tables before
  inserting the real IDs. Page crossings, changed membership or stale
  mappings cause ordinary planning.

Use `metrics.execution` or `/metrics` to track graph hits, ordinary launches,
retained graph memory, pinned bytes, workspace estimates, preview reuse,
planning, event wait and commit times. `vulk_graph_fallbacks_total` counts
all ordinary launches with graphs enabled, including prefill.
`vulk_overlapping_steps_total` counts steps whose completion event was still
pending after the CPU attempted a preview. Use `vulk_previews_reused_total`
to measure useful reuse. Profiling adds CUDA event overhead. Leave it off
when measuring throughput.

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

For per-request settings use `Engine::submit_with`, `Client::submit_with` or
`submit_ids_with(ids, config, scope)` with `sampling::GenerationConfig`.
`Client::submit_text` accepts a raw prompt. Existing methods keep greedy
defaults. Requested scores are in `Generation::logprobs`. The text field is
now a bounded `Text` receiver with blocking `recv` and `iter`, nonblocking
`try_recv` and `try_iter`, and async `next().await`. Use the async method
inside Tokio. Drain text before reading the terminal result.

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
  existing transformer layers and paged attention. The worker waits for the
  step completion event before the scheduler commits or reuses any page.
* Decodes get priority. With `gap_target` configured, the scheduler uses recent
  p95 service times grouped by decoder count, history length, sampling cost and chunk size to
  limit optional prefill. This is a best-effort latency target. The default
  leaves it unset. Measure both visible gaps and waiting time when tuning it.

## Generate text

Use a local checkpoint directory containing the files in the [Qwen manifest](tools/reference/SHA256SUMS)
or the [SmolLM2 manifest](tools/reference/model_snapshot.py).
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
The formatted prompt and generation budget must fit `--context` (default 4,096).
The worker rejects overlong input without truncating it.

### Single-request Rust API and cache lifetime

Create a [Generator](src/generation.rs) with `Generator::load(&gpu, dir, capacity)`.
Use `generate` with [plain-text messages](src/model/chat.rs) or `generate_ids`
with a preformatted prompt. Chat accepts an optional system message followed by
alternating user and assistant messages ending in a user turn. Pass an
`AtomicBool` for cancellation and a callback returning `io::Result<()>` for text.

* Prefill appends up to 256 tokens per step. Only the final chunk projects logits.
  Decode consumes exactly the previous sampled ID. After a successful completion,
  valid KV length is prompt length plus committed output length minus one.
* Each layer retains post-RoPE keys and projected values in 16-token pages.
  Use `Generator::load_with_kv` or `CpuGenerator::load_with_kv` to choose
  the storage precision. At 4,096 positions the default FP16 [cache](src/model/cache.rs) uses 48 MiB for 0.5B and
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
cargo fmt --all --check
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo check --locked --all-targets --features cuda
cargo check --locked --all-targets --features server
cargo check --locked --all-targets --features nccl
cargo run --locked --features server --bin vulk-server -- --help
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
```

The all-features command also runs the host layout, capacity and RoPE tests.
Ignored tests need external files, NVRTC or a CUDA device.

### Continuous integration

[Regression checks](.github/workflows/ci.yml) run on pull requests and pushes to
`main`. Linux runners check the Rust feature combinations and server CLI.
The `macos` job runs Clippy and the default tests on native Apple Silicon,
then builds the release CLI and runs its help command without a model.
The `cuda-compile` job runs on the same standard CPU runners. Reproduce it on
Linux x86-64 with Rust, Python 3.11 and pip by running

```sh
tools/reference/check-nvrtc.sh
```

The script installs only the pinned CUDA 12.8 NVRTC and runtime wheels into a
temporary directory. It uses the server's compiler and headers to build the
production bundle and the test bundle with `quality.cu`. Both must emit
`sm_75` PTX with the expected kernel names. Compiler errors point to the
original files under `kernels/`. No driver, GPU or model downloads are needed.
Module loading, launch arguments, numerical results and performance still
need the T4 checks below.

To reproduce the Python checks
on Linux x86-64 with Python 3.11, ShellCheck and actionlint installed, run

```sh
python3.11 -m venv .venv
. .venv/bin/activate
export PIP_CONSTRAINT=tools/reference/requirements-ci.txt
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch
grep -Ev '^(--|torch==|nvidia-)' tools/reference/requirements.txt > .venv/reference.txt
python -m pip install --only-binary=:all: -r .venv/reference.txt pytest ruff
unset PIP_CONSTRAINT
python -m pip check
ruff check tools/reference tools/bench
ruff format --check tools/reference tools/bench
shellcheck tools/reference/*.sh
OMP_NUM_THREADS=2 python -m pytest -q tools/reference tools/bench
actionlint
```

### Real CPU inference

The Linux `cpu-model` job runs ten release tests against the pinned
SmolLM2-135M-Instruct checkpoint. From the repository root, use the CPU
Python environment above and run

```sh
tools/reference/check-cpu-model.sh
```

On Apple Silicon, the [weekly and manual model workflow](.github/workflows/model-validation.yml)
runs the eight portable tests. To reproduce them with Python 3.11 in a virtual
environment, run

```sh
python3 -m pip install --only-binary=:all: "$(grep '^huggingface-hub==' tools/reference/requirements.txt)"
tools/reference/check-cpu-model.sh --portable
```

The script downloads about 270 MB into a temporary directory. Set
`VULK_MODELS` to a snapshot parent to reuse its `SmolLM2/` directory.
Every run verifies the six [pinned hashes](tools/reference/model_snapshot.py)
before loading the model. A missing directory triggers a download. An
incomplete or modified directory fails validation. Use a dedicated snapshot
with only the six pinned files and optional Hub `.cache` metadata. Only successful Linux
pushes to `main` populate the shared model cache.

Both suites cover tokenizer and checkpoint structure, finite logits,
INT8 KV reset, greedy token IDs, worker reuse, streaming and CLI output.
The full suite also checks packing and compares 49,152 logits on IDs
`[1, 10, 42]` in FP16, INT8 and INT4 against fresh eager Transformers CPU
references. Limits are 0.35 maximum absolute error and 3% relative L2.
The reference generator checks the [greedy fixture](tests/fixtures/reference/SmolLM2.json)
independently. Review the revision, IDs and decoded text together when
updating the model. Generated tensors are temporary and separate from T4 fixtures.

The workflow also validates the recorded Phase 9 and 9.1 CSVs. Dependency review
blocks new high and critical advisories on pull requests. Dependabot proposes
weekly version updates. Review changes to reference libraries and CUDA wheels
against the pinned models before merging.

The [security audit](.github/workflows/security.yml) runs on Mondays and on
manual dispatch. Cargo changes also trigger the Rust audit. Use
`cargo deny --locked check -W unmaintained advisories bans sources` to reproduce
it and `cargo deny --locked list` to inspect licenses. The Python audit checks
the installed CPU environment and direct CUDA pins against PyPI advisories.
Check the run summary and logs for affected versions or scanner failures.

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
The script also tests the real HTTP server over loopback with both checkpoints.
Set `VULK_BENCH=1` to include fixed-input latency, concurrent generation
and mixed sampling measurements. This also measures both execution presets
over loopback and runs the [paired engine benchmark](tests/execution.rs)
with one warmup and five timed trials for each configuration.

The [speculation integration suite](tests/speculation.rs) checks both
history targets, a 3B target with a 0.5B drafter, incompatible tokenizers,
all allowed widths, log probabilities, mixed sampling and cache reclamation.
The standard T4 suite also exercises loopback HTTP in all four modes.
`VULK_BENCH=1` adds paired repeated-text, chat and long-context runs.
`VULK_SPEC_SOAK=1` adds two 30-minute history runs, 60 minutes of model
drafting, 30 minutes of six-page pressure, 15 minutes of automatic selection
and 15 minutes of HTTP streaming and cancellation. These run serially on one
device in [check-t4.sh](tools/reference/check-t4.sh).

Set `VULK_SOAK=1` to add 30 minutes of sustained 0.5B inference.
`VULK_SOAK_SECONDS`, `VULK_SOAK_MODEL` and `VULK_SOAK_PAGES` override
duration, model directory name and the default 32-page pool.
`VULK_HTTP_SOAK_SECONDS=900` adds 15 minutes of loopback JSON, SSE and
disconnect checks with Linux server RSS sampling. For example, after setup

```sh
source tools/reference/cuda12.sh
for scenario in '0.5B 32 3600' '3B 32 1800' '0.5B 6 900'; do
    read -r model pages seconds <<< "$scenario"
    VULK_SOAK_MODEL="$model" VULK_SOAK_PAGES="$pages" VULK_SOAK_SECONDS="$seconds" \
        cargo test --release --locked --all-features --test serving serving_soak -- --ignored --nocapture
done
cargo build --locked --release --all-features --bin vulk-server
VULK_HTTP_SOAK_SECONDS=900 python tools/reference/serving.py
```

To repeat only the concurrent benchmark after setup, run
`bash tools/reference/cuda12.sh cargo test --release --locked --features cuda --test batching batching_latency -- --ignored --nocapture`.
Set `VULK_SANITIZE=1` to additionally run Compute Sanitizer on the GPU unit tests,
including both real decoder stacks, the synthetic checkpoint and the Phase 0 probes.
Racecheck targets both RMSNorm and attention kernels, both greedy paths,
`rank_tiles`, `sample_ranked` and `sample_speculative`. It exercises the two attention
head widths with a focused split-decode test and skips the long replay. Memcheck,
synccheck and initcheck include that replay and run without kernel filters.
The 100,032-draw distribution check runs in the correctness suite. Sanitizers
use the smaller deterministic residual and target-score check.
The script expects `0.5B/` and `3B/` under `VULK_MODELS`, with regular checkpoint files.
Keep generated artifacts outside the repository. To run only the Rust model tests against
existing snapshots, use `cargo test --locked --release --test models -- --include-ignored`.

### Reproduce the Phase 8 checks

For calibrated weights, use the [Phase 8.1 procedure](docs/phase-8.1.md#reproduction).

In the same environment, allow another 300 MB for SmolLM2 and extra
space for reference scores. The [runner](tools/reference/check-quantized.sh)
verifies hashes, measures quality, compares CPU and CUDA results with
independent references and exercises the server over loopback.

```sh
bash tools/reference/check-quantized.sh --download
# With two T4s and all three snapshots already present
CUDA_VISIBLE_DEVICES=0,1 VULK_DUAL=1 VULK_BENCH=1 VULK_SANITIZE=1 \
  VULK_QUANT_SOAK=1 bash tools/reference/check-quantized.sh
```

The full two-device run includes five and a half hours of sustained profiles when
run serially. `quality-<model>.json` in `$VULK_REFERENCE` contains the
revision, corpus digest, prompt, token IDs and per-precision measurements.
Check the `gate` field for quality. An experimental mode can pass all
implementation checks while falling short of the quality target.

### Reproduce the Phase 9 checks

With the three pinned snapshots and the same Python environment, run
`bash tools/reference/check-kv.sh`. See the [Phase 9 report](docs/phase-9.md#reproduction)
for the two-device, sustained-load, benchmark and numerical checks.
The optional INT8 KV promotion check currently fails on Qwen.

### Reproduce the two-T4 checks

With the same virtual environment and snapshots, expose both GPUs and run

```sh
CUDA_VISIBLE_DEVICES=0,1 tools/reference/check-dual.sh
```

The [dual suite](tools/reference/check-dual.sh) exercises both checkpoints,
reversed device order, uneven layer splits, speculative generation, cache
pressure, terminal errors, full HTTP/SSE checks and explicit NCCL. The
pinned environment supplies the optional NCCL runtime. Set `VULK_BENCH=1`
for transfer latency, model throughput and skewed routing measurements,
`VULK_SANITIZE=1` for focused device memory checks and `VULK_DUAL_SOAK=1`
for 4.5 hours of serial load across six engine workloads and HTTP. Run the
single-device suite separately to include the earlier phase regressions.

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

Additional Phase 4 checks compare [Rust and CUDA sampling](src/cuda/distribution.rs)
with an independent [PyTorch fixture](tools/reference/sampling.py). The
[loopback tests](tools/reference/serving.py) check JSON, SSE, usage, stops,
seeded scores, malformed requests, disconnect cleanup and concurrency.
[Serving tests](tests/serving.rs) exercise preemption, mixed decoding and device
memory stability.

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

## Phase 8 validation

The [quality evaluation](tools/reference/quality.py) scored every next
token in 16 fixed passages, with 680 decisions per Qwen model and 874
for SmolLM2. Eager Transformers used the same checkpoint before and after
independent NumPy packing and reconstruction. These numbers measure the
effect of weight conversion. Rust parity checks are separate. The small
sample does not estimate performance on a production workload.

| Model | FP16 perplexity | INT8 change | INT8 top-1 agreement | INT4 change | INT4 top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 11.915 | −0.09% | 97.50% | +35.94% | 65.59% |
| Qwen2.5 3B | 7.412 | +0.84% | 97.79% | +116.54% | 61.18% |
| SmolLM2 135M | 15.027 | +0.01% | 96.11% | +71.30% | 58.01% |

INT8 requires at most 1% higher perplexity and at least 98% agreement.
INT4 requires at most 5% higher perplexity and at least 90% agreement.
INT8 met the perplexity requirement on all three models. Neither mode
met both requirements on any model with 128-column groups.
For example, the 0.5B INT4 model picked `7` for the follow-up question
“And 3 + 3?” where FP16 picked `6`. The reconstructed Transformers model
made the same error.

### Correctness and stability

The two-T4 Kaggle run used CUDA 12.8 and the pinned snapshots.
The one-device regression suite passed 124 tests, and the two-device
suite passed six. Another nine distinct checks covered CPU reference
scores, packing, the SmolLM2 snapshot, CUDA intermediate tensors and
single- and dual-device generation. LLVM recorded 7,290 of 7,551
executable Rust source lines (96.54%, excluding tests). Coverage combines
the lines reached by each binary using profiles matched by build ID.

The [packing test](tests/quality.rs) checks codes, scales and reconstructed
FP16 values exactly, including odd row widths, ties and extreme values.
Across the nine CPU comparisons on IDs `[1, 10, 42]`, the largest absolute
logit error was 0.1221 and the largest relative L2 error was 1.16%.
The CPU and CUDA CLIs produced identical bytes within each precision on
the SmolLM2 capital-of-France prompt with an eight-token limit.

The CUDA comparison keeps the existing logit limits of 0.35 absolute and
3% relative L2 and requires an exact greedy ID at every step. The new
first-layer fixture allows 0.0625 absolute and 1.2% relative L2. Final
hidden-state limits are 0.35 and 0.6% for FP16, 0.625 and 0.75% for
quantized weights. These intermediate limits were calibrated on the
T4 fixtures. The original FP16 regression limits are unchanged. All 18
greedy decisions matched the respective reference. The largest absolute
logit error on CUDA was 0.1875, with relative L2 below 0.77%.

Compute Sanitizer reported zero errors or hazards for the packed projection
tests under memcheck, initcheck, synccheck and racecheck. Memcheck also
reported zero errors and leaks across the SmolLM2 generation matrix.

| Workload | Minutes | Completed | Cancelled | Committed IDs |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 INT8 | 30 | 123,201 | 9,126 | 1,716,841 |
| Qwen 3B INT8 | 30 | 7,452 | 552 | 104,880 |
| Qwen 3B INT4 | 60 | 15,854 | 1,174 | 223,128 |
| INT4 with CUDA graphs | 30 | 7,965 | 590 | 112,100 |
| INT4 with INT8 draft | 30 | 11,421 | 846 | 160,740 |
| INT4 with six KV pages | 30 | 2,982 | 426 | 42,600 |
| INT4 with two replicas | 30 | 11,448 | 848 | 161,120 |
| INT4 with two pipeline stages | 30 | 8,559 | 634 | 120,460 |

All eight engine profiles finished with zero failed requests, 188,882
completions and 14,196 deliberate cancellations. Each checked that free
device memory remained within 64 MiB of its post-warm-up baseline and
no live or reserved KV pages remained after draining.
The six-page workload triggered 1,278 preemptions. The draft proposed
115,056 IDs. The 30-minute 3B INT4 HTTP run completed 1,872 rounds of
JSON, streaming and cancellation checks. Peak sampled server RSS was
100 KiB above its post-warm-up baseline.

### Resident memory

These are model tensor payloads in MiB on a single T4. The last column
is additional reusable scratch in the optimized CUDA configuration for
either packed mode. The totals exclude KV, general workspace, graphs,
driver allocations and host-side staging.

| Model | FP16 | INT8 | INT4 | INT8 reduction | INT4 reduction | Reconstruction scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 942.29 | 606.37 | 435.75 | 35.65% | 53.76% | 16.63 |
| Qwen2.5 3B | 5,885.96 | 3,281.30 | 1,958.30 | 44.25% | 66.73% | 86.00 |
| SmolLM2 135M | 256.57 | 157.03 | 106.41 | 38.80% | 58.53% | 3.38 |

### Precision benchmarks

One T4, optimized execution, one warm-up and five measured bursts per
batch size, with 12 output IDs per request. Rates are median aggregate
output IDs/s including prompt processing. Load time includes packing
and engine initialization. Each configuration also passed a separate
4,094-token prompt with a two-token generation budget.

| Model | Weights | Load (s) | Batch 1 | Batch 8 | Batch 32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | FP16 | 4.23 | 162.19 | 1,043.08 | 2,167.05 |
| | INT8 | 7.91 | 156.12 | 475.34 | 987.99 |
| | INT4 | 8.34 | 172.05 | 516.23 | 1,129.09 |
| Qwen2.5 3B | FP16 | 20.73 | 34.43 | 205.35 | 406.26 |
| | INT8 | 55.80 | 28.43 | 72.03 | 148.09 |
| | INT4 | 61.54 | 33.06 | 78.56 | 172.27 |
| SmolLM2 135M | FP16 | 1.25 | 367.37 | 2,131.16 | 4,601.66 |
| | INT8 | 2.68 | 360.55 | 1,362.03 | 2,756.60 |
| | INT4 | 2.84 | 377.88 | 1,433.42 | 3,053.07 |

At batches of 8 and 32, FP16 was faster on every model. The packed paths
save memory at the cost of extra work during load and inference. At batch
32 the CUDA path reconstructs projections into scratch before cuBLAS.

### FP16 regression check

On the same T4, the [engine benchmark](tests/execution.rs) ran in Phase 7
(`e1eabac`), Phase 8, Phase 8, Phase 7 order. Each run used a warm-up and
five timed trials. Comparing each revision's mean of two median rates
across eight workloads, throughput changed by −1.60% to +0.31%.
The largest increases in the mean of the two rolling p95s were 1.85%
for first token and 2.65% for inter-token latency. All were within the
3% throughput and 5% latency regression budgets.

| Qwen2.5 | Execution | Active | Phase 7 IDs/s | Phase 8 IDs/s |
| --- | --- | ---: | ---: | ---: |
| 0.5B | Direct | 8 | 655.17 | 650.44 |
| 0.5B | Direct | 32 | 1,861.51 | 1,834.72 |
| 0.5B | Optimized | 8 | 799.80 | 789.28 |
| 0.5B | Optimized | 32 | 2,205.88 | 2,170.64 |
| 3B | Direct | 8 | 146.01 | 145.79 |
| 3B | Direct | 32 | 368.75 | 368.02 |
| 3B | Optimized | 8 | 156.24 | 155.74 |
| 3B | Optimized | 32 | 403.18 | 404.42 |

## Phase 7 two-T4 validation

Both Kaggle T4s exposed SM 7.5 and CUDA 12.8 libraries. CUDA reported no
peer access in either direction. Automatic transfers used pinned host memory.
Forced peer mode correctly failed preflight. The [transport test](tests/transfer.rs)
checked all 65,536 FP16 bit patterns in both directions, including short copies
and untouched guard elements. Independent data replicas sent no activations.

The instrumented release suite passed 117 tests across 19 binaries, including
the earlier single-GPU regressions. It also passed 12 HTTP and SSE runs across
both checkpoints. Rust line coverage reached 96.26% (6,332 of 6,578 lines),
excluding test code and CUDA kernels. A separate optimized build repeated
the six dual-GPU correctness tests and six dual-GPU HTTP and SSE runs.

### Throughput and routing

The [paired benchmark](tests/distributed.rs) used one warmup and five measured
bursts per configuration. Each burst submitted 128 requests with the same
42-token prompt, a 12-token output limit, no prefix sharing and up to 32
active requests per replica. Each GPU took 384 of 768 requests in the dual
run. Rates below are median generated token IDs per second with the range
across trials. The ratios describe this workload and include batching effects.

| Qwen2.5 | One T4 | Two independent T4s | Speedup |
| --- | ---: | ---: | ---: |
| 0.5B | 2,452 (2,442–2,463) | 4,675 (4,659–4,690) | 1.91× |
| 3B | 406 (399–414) | 860 (850–865) | 2.11× |

A second workload alternated 378-token and 42-token prompts, with 32 requests
and eight active slots per replica. Round-robin puts each length on a separate
card in this arrival order. The table reports rolling p95 time to first visible
text and p95 gaps between text updates in milliseconds at the worker channel.
The timing windows include warmup. Network and tokenization costs are excluded.

| Qwen2.5 | Round-robin first / gap | Least loaded first / gap | Adaptive first / gap |
| --- | ---: | ---: | ---: |
| 0.5B | 747 / 36.4 | 755 / 36.7 | 479 / 32.9 |
| 3B | 3,174 / 150.0 | 3,153 / 148.4 | 1,868 / 133.0 |

The [single-device regression check](tests/execution.rs) ran the same
benchmark in Phase 6, Phase 7, Phase 7, Phase 6 order on GPU 0. Comparing
the mean of each revision's two medians, Phase 7 throughput was 0.9–2.7%
lower across the eight combinations of checkpoint, execution preset and
active limit. This check measures the existing single-owner engine path.

### Pipeline tradeoffs

The profiled pipeline used 32 requests per burst, the same short prompt
and output limit, and equal layer counts. With overlap disabled it produced
2,228 IDs/s for 0.5B and 509 IDs/s for 3B. With prefill overlap enabled the
rates were 2,183 and 445 IDs/s. Use `--overlap off` for this short 3B workload.
Both checkpoints fit a single T4. Prefer two independent replicas for
throughput when both cards can hold the full working set.

Isolated one-way median times were 17.8 µs via pinned memory and 29.4 µs via
NCCL for 4 KiB, and 241.5 µs and 201.4 µs respectively for 1 MiB. The
[loopback harness](tools/reference/serving.py) passed JSON and SSE checks on
both models for data replicas, host-staged pipelines and NCCL pipelines with
model drafting.

### Sustained load

The six [engine runs](tests/distributed.rs) on Kaggle completed 245,162
requests and handled 18,485 intentional cancellations with zero failures.
Each round checked greedy token IDs and verified that all KV pages were
free or idle after draining. Within each run the sampled free memory on
each GPU stayed constant. The suite checks after warmup and then roughly
once a minute, so it does not measure transient peaks.

| Qwen2.5 workload | Minutes | Rounds | Completed | Cancelled | Committed IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B replicas | 30 | 16,910 | 114,134 | 8,454 | 1,606,328 |
| 3B replicas | 60 | 6,323 | 42,672 | 3,161 | 600,568 |
| 3B replicas, mixed lengths and prefix reuse | 30 | 2,763 | 18,642 | 1,381 | 262,368 |
| 3B pipeline | 60 | 5,280 | 35,640 | 2,640 | 501,600 |
| 3B pipeline with 0.5B draft | 30 | 4,348 | 29,349 | 2,174 | 413,060 |
| 3B pipeline with six KV pages and history drafting | 30 | 675 | 4,725 | 675 | 67,500 |

The mixed-length workload reused 3,418,944 cached positions. The 0.5B
draft proposed 295,664 tokens. Limiting the pipeline to six pages forced
2,025 preemptions.

The separate 30-minute [HTTP soak](tools/reference/serving.py) ran 8,930
rounds against two 0.5B replicas. Each round compared JSON and SSE output,
disconnected a stream, checked page reclamation and polled readiness.
Server RSS peaked at 800,608 KiB, 800 KiB above the warm baseline.

### Device diagnostics

Compute Sanitizer found no memory, leak, synchronization, initialization or
shared-memory race errors in the selected engine checks. The strict transfer
run with NCCL enabled reported eight CUDA 209 diagnostics during startup.
Initializing NCCL alone reproduced all eight. [NCCL 2.27.5 probes optional
kernels](https://github.com/NVIDIA/nccl/blob/v2.27.5-1/src/enqueue.cc#L23-L39)
and skips missing images. The dual script keeps CUDA API reporting enabled
for the host transfer and injected pipeline failure. Its separate NCCL pass
disables API reporting and checks memory accesses and leaks. Both passed.
A physical peer copy and a live device outage remain untested.

## Phase 6 T4 validation

The release correctness run on 2026-12-19 passed 88 tests in 17 binaries.
Loopback JSON and SSE checks passed in all four modes on both checkpoints.
The same 88 tests and eight HTTP combinations passed with LLVM instrumentation.
Combined coverage was 5,090 of 5,263 executable Rust source lines (96.71%,
excluding tests). This figure excludes CUDA kernel code.
Greedy output IDs and streamed text matched ordinary decoding for the
parity prompts at widths 1, 2, 4 and 8. Model sampling repeated the seeded
outputs for the same schedules. In the four-token top-k experiment the
CUDA verifier drew counts of 66,560, 0, 24,417 and 9,055 against target
weights `[exp(1), 0, 1, exp(-1)]`. The test requires zero draws from the
excluded ID and checks each count within five binomial standard deviations.
Compute Sanitizer reported zero errors, leaks and shared-memory hazards
in the selected checks described above.

### Sustained runs

These are separate Kaggle T4 workloads. The 3B history, model, pressure
and HTTP runs preceded the final automatic-mode and metrics changes.
The 0.5B history run used the updated idle snapshot. The automatic run
also included the draft catch-up limit. Counts are committed output IDs. The pressure run forced 600 preemptions.

| Strategy | Target | Minutes | Rounds | IDs | Cancellations |
| --- | --- | ---: | ---: | ---: | ---: |
| History | 0.5B | 30 | 6,005 | 954,396 | 1,501 |
| History | 3B | 30 | 4,962 | 385,706 | 1,240 |
| Model | 3B | 60 | 8,182 | 651,688 | 2,045 |
| Model with six target pages | 3B | 30 | 2,659 | 54,907 | 2,659 |
| Auto | 3B | 15 | 1,375 | 106,827 | 343 |

The 15-minute 0.5B history HTTP soak completed 4,444 rounds including
disconnects. Peak process RSS rose by 192 KiB from the warm baseline.
A subsequent HTTP stress check exposed a race between reading metrics
and the idle snapshot. The owner now publishes the idle snapshot even
under reader contention. The final HTTP test waits for both terminal
responses to appear in metrics before checking page reclamation.

### Throughput and latency

Measured on Kaggle using the [paired benchmark](tests/speculation.rs).
Each cell is median committed IDs/s across five timed trials after one
warmup, including prefill and decoding. The benchmark validates each
greedy sequence against the ordinary run. Repeated text uses 40 copies
of a three-word phrase with up to 128 new tokens. Chat asks for repeated
text with up to 32 new tokens. Long uses a 1,024-ID prompt with up to
256 new tokens. These deliberately repetitive prompts test reuse.
Results depend on prompt, device, concurrency and sampling settings.

| Target | Workload | Requests | Off | History | 0.5B draft | Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | Repeated | 1 | 167.76 | 770.06 | — | 780.07 |
| 0.5B | Repeated | 32 | 2654.87 | 3959.57 | — | 2697.88 |
| 0.5B | Chat | 1 | 153.16 | 181.77 | — | 179.32 |
| 0.5B | Long | 1 | 119.97 | 269.85 | — | 236.70 |
| 3B | Repeated | 1 | 19.80 | 135.93 | 74.40 | 124.11 |
| 3B | Repeated | 8 | 224.94 | 535.45 | 364.94 | 217.22 |
| 3B | Repeated | 32 | 541.20 | 873.41 | 233.69 | 534.57 |
| 3B | Chat | 1 | 23.27 | 73.97 | 67.41 | 85.06 |
| 3B | Long | 1 | 8.06 | 9.38 | 7.55 | 9.32 |

Auto used history alone on the 0.5B target. The 3B target also had the
0.5B draft available. Forced drafting at 32 simultaneous 3B requests
reduced throughput and increased the repeated-text p95 visible gap from
112 to 265 ms. Auto issued zero proposals at 8, 16 and 32 simultaneous
requests. With one long prompt, bounding cold draft work reduced the
3B auto gap from 280 ms in the initial run to 37.6 ms, versus 40.0 ms
with speculation off. The short 3B chat example still had a 63.6 ms
p95 gap in auto versus 45.6 ms with speculation off. Multiple tokens
can arrive together. Evaluate visible updates as well as aggregate throughput.

The original eight-request 3B run showed 10.5% higher p95 time to first
text and 6.0% higher p95 gap in auto mode despite zero proposals. An
additional check used the same repeated-text case, loading the two modes
in the order off, auto, auto, off, auto, off, off, auto. Across four runs
per mode the median of the individual p95 first-text times was 459.2 ms
off and 466.6 ms auto. Median p95 gaps were 35.5 and 36.0 ms, respectively.
The corresponding medians of each run's throughput were 214.02 and 212.78
IDs/s. The larger latency difference did not repeat consistently.

With speculation off, the optimized [Phase 5 benchmark](tests/execution.rs)
compared against a separate build of `82de3e9` on the same T4. At 8 and
32 active requests the 0.5B medians were 775.54 and 2129.12 IDs/s versus
776.15 and 2124.77. The 3B medians were 132.25 and 364.36 versus 135.93
and 363.72. Changes ranged from −2.7% to +0.2%.

## Phase 5 T4 measurements

On 2026-12-18 the release suite passed **69 correctness tests in 16 binaries**
on Kaggle, including the Phase 0–4 regressions. All 69 passed again under
LLVM instrumentation. Combined with the loopback server exercise, Rust line
coverage was 4,376 of 4,542 executable lines (96.35%, excluding tests).
Compute Sanitizer reported zero errors, leaked allocations and shared-memory
hazards in the checks described above. Its race check used the listed kernel
filters. The local debug run included 4,096 randomized comparisons between
serial and overlapped scheduling.

The [execution tests](tests/execution.rs) compared output IDs across five
configurations on each checkpoint. Each fully optimized run replayed 66 of
90 steps and used ordinary launches for 24. The [packed model checks](src/model/qwen2/tests.rs)
also compared the optimized decoder against the independent cached logits
and three layers of keys and values. Both models used the existing tolerances.

### Engine throughput

Each cell reports the median of five timed bursts after one warmup. Each
burst submitted 32 copies of the counting prompt and checked every generated
ID. With eight active slots, output lengths cycled through 1, 4, 8 and 12
for 200 committed IDs. With 32 slots, every request generated 12 IDs for
384 total. Compare across execution presets within a row. Loading, capture
and tokenization were outside the timed interval.

| Model | Active limit | Direct IDs/s | Optimized IDs/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 8 | 640.60 | 791.62 | +23.6% |
| 0.5B | 32 | 1,818.41 | 2,178.65 | +19.8% |
| 3B | 8 | 143.39 | 149.51 | +4.3% |
| 3B | 32 | 364.00 | 417.60 | +14.7% |

In a separate mixed sampling run at eight active requests, throughput rose
from 707.2 to 813.7 IDs/s on 0.5B and from 186.0 to 193.8 IDs/s on 3B
compared with the Phase 4 checkout at `3d3bb8a`. These single runs are
more sensitive to system load than the five-trial comparisons.

### Loopback clients

The [HTTP check](tools/reference/serving.py) used the same 200-ID workload,
with 32 concurrent clients and eight active slots. Values are medians of
five bursts. For latency, each burst first computed its own p95 from client
receipt times of nonempty text. Both presets ran on the same T4 and shared
host. Timing varies with host load. The 3B streaming gap changed little.

| Model | Execution | JSON IDs/s | SSE IDs/s | SSE first text p95 (ms) | SSE visible gap p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.5B | Direct | 622.9 | 651.0 | 234.41 | 12.99 |
| 0.5B | Auto | 814.3 | 805.7 | 187.32 | 11.56 |
| 3B | Direct | 150.4 | 146.3 | 1,031.87 | 69.72 |
| 3B | Auto | 163.6 | 157.8 | 942.14 | 69.21 |

### Sustained operation

The [soak tests](tests/serving.rs) completed all eight requests in each round.
Live and reserved pages returned to zero. Free GPU memory sampled between
rounds stayed at the warmup value. These samples cannot detect transient peaks.

| Model | Pages | Duration | Rounds | Committed IDs | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 32 | 60 min | 30,388 | 2,916,512 | 0 |
| 3B | 32 | 30 min | 3,636 | 341,439 | 0 |
| 0.5B | 6 | 15 min | 2,760 | 264,912 | 8,279 |

The hour-long run preceded pinned input staging and the exclusive capture
lease. The 3B run included those changes and preceded final validation
hardening. The six-page run, both correctness passes, sanitizer checks and
benchmarks used the final source. A separate 15-minute 0.5B HTTP run
completed 4,467 rounds of JSON, SSE and deliberate disconnects. Sampled
server RSS grew by 196 KiB from warmup, with no failed generation.

## Phase 4 T4 measurements

On 2026-12-18, the release suite on Kaggle passed 61 correctness tests in
15 test binaries, including the Phase 0–3 regressions. All 61 passed again
under LLVM instrumentation. Together with the server checks, this covered
3,597 of 3,723 executable Rust source lines (96.62%, excluding tests).
The three timing benchmarks and the sustained run are separate from the
correctness count. Compute Sanitizer reported no
errors, leaked allocations or shared-memory hazards in the probes described
above. Racecheck covered selected project kernels.

The 30-minute 0.5B [soak](tests/serving.rs) ran 12,758 rounds of eight
requests, generating 1,224,476 tokens. Every round returned all 32 KV pages
to the free or idle pool. After warm-up, free GPU memory sampled at the end
of each round stayed at 14,471,200,768 bytes. These samples do not measure
peak allocations during a step.

The table compares the [Phase 3 burst](tests/batching.rs) at `e7861f6`
with the same burst on Phase 4. Both runs used a warm T4, 32 requests, eight
active slots and 200 greedy output tokens. Each direct run used pretokenized
input. [HTTP measurements](tools/reference/serving.py) include fresh loopback
connections, JSON encoding, tokenization and reading all responses. Rates
are output tokens/s. Each HTTP column gives the median of three runs with
the release binary. Arrival order and batch composition vary across runs,
so a higher SSE result does not establish a speedup over direct calls.

| Model | Phase 3 direct | Phase 4 direct | JSON | SSE | SSE first text p95 (ms) | SSE visible gap p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 670.4 | 660.1 | 648.7 | 679.2 | 226.39 | 12.38 |
| 3B | 153.1 | 150.9 | 147.6 | 154.2 | 1,040.85 | 65.28 |

Both checkpoints returned matching JSON and streamed continuations, usage
and requested log probabilities. Disconnecting during generation released
the request's KV pages. A separate SIGINT check on 0.5B let an accepted
stream deliver its full response, usage and `[DONE]` before the process exited.

The [sampling benchmark](tests/serving.rs) used the same prompt with a
12-token budget per request, sweeping 1, 2, 4, 8, 16 and 32 active requests.
All 96 configurations produced visible text on every request. The table
shows tokens/s at 32 active requests. Mixed batches rotate through the
other seven configurations and a row combining penalties, filtering and
log probabilities.

| Sampling mode | 0.5B | 3B |
| --- | ---: | ---: |
| Greedy | 1,858.6 | 400.6 |
| Temperature 0.8 | 1,232.1 | 356.1 |
| Top-k 40 | 1,730.9 | 388.3 |
| Top-p 0.9 | 1,236.7 | 350.1 |
| Top-k 40 then top-p 0.9 | 1,744.0 | 386.6 |
| Greedy with penalties | 1,732.9 | 385.1 |
| Top-k 40 with five log probabilities | 1,718.0 | 383.5 |
| Mixed | 1,443.8 | 365.6 |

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
