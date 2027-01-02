# Stage 1 GGUF validation and timing

The question for [#15](https://github.com/BroskiLabz/vulk.rs/issues/15) is whether Vulk can load an isolated Qwen2.5 Instruct F16 file, preserve the directory model's behavior and keep serving costs within the existing FP16 budget. Both paths produce the same dense FP16 representation. A load-time saving would not by itself predict a decode speedup or a smaller KV cache.

## Offline T4 results for snapshot `68cde31553`

**All 19 build and correctness gates passed.** Both sizes loaded from an isolated F16 GGUF file and completed the 12 planned groups per size. The directory and GGUF engines produced identical IDs for matched schedules. GGUF shortened load time. Steady-state serving throughput changed by less than 0.6% on this short fixture. Six of the 408 performance checks crossed the regression thresholds below.

The source was based on [`219a0ef`](https://github.com/BroskiLabz/vulk.rs/commit/219a0efe21835fbe482e9d37eb0fee13c234a88787ceb9e557ff34f91f3728f8). The [current reducer](../../tools/bench/gguf_stage1.py) adds stricter evidence checks after the run. The Rust code and T4 test driver are unchanged from this snapshot. Recheck the integrated tree before shipping. This covers Stage 1 of [#15](https://github.com/BroskiLabz/vulk.rs/issues/15). The measurements do not cover quantized weights.

### Correctness and hardware

* Ran on one Tesla T4 with compute capability 7.5, driver 580.178.04, Rust 1.100.0 and Python 3.11.18. Networking was disabled. The worker retained 7,787 GPU samples and a trace per invocation. Clocks were under host control.
* Passed formatting, Clippy, reducer checks, 63 CPU regression tests, 143 all-feature tests and the full T4 reference suite with 183 Rust tests and eight HTTP suites. These test sets overlap.
* Checked weights, tokenizer behavior, CPU and CUDA parity, CLI, direct and automatic serving, boundary cases and four reload cycles per size. Both execution modes forced three output IDs after 4,093 input tokens. Trusted reuse skipped 4,080 positions on the repeat. This tests matched schedules across formats. The separate cold-versus-reuse question in [#14](https://github.com/BroskiLabz/vulk.rs/issues/14) remains open.

### Where time changed

Values show medians per format and the median of paired percentage changes. Each size used every permutation of the three servers twice. The comparison kept all 12 groups. Per-batch measurements excluded warmups and retained the rolling metric separately. Output comparisons ran after timing.

| Model | Measurement | Directory | GGUF | Paired change |
|---|---|---:|---:|---:|
| 0.5B | Engine load | 5.548 s | 3.459 s | -37.45% |
| 0.5B | Server startup | 7.850 s | 6.241 s | -21.00% |
| 0.5B | Config and tokenizer | 682.69 ms | 852.17 ms | +25.86% |
| 3B | Engine load | 24.717 s | 11.349 s | -54.10% |
| 3B | Server startup | 27.279 s | 13.805 s | -49.45% |
| 3B | Config and tokenizer | 669.73 ms | 853.77 ms | +28.75% |

File pages may have stayed in the OS cache. The tokenizer measurement overlaps engine load. The change in median encoding time was below 0.5% on each size. Profile tokenizer construction before changing the encoding path.

| Model | Concurrent clients | Directory IDs/s | GGUF IDs/s | Paired change |
|---|---:|---:|---:|---:|
| 0.5B | 1 | 166.502 | 166.453 | -0.055% |
| 0.5B | 8 | 988.626 | 987.450 | -0.085% |
| 0.5B | 32 | 2179.601 | 2180.515 | +0.013% |
| 3B | 1 | 34.680 | 34.596 | -0.316% |
| 3B | 8 | 196.116 | 195.743 | -0.176% |
| 3B | 32 | 422.144 | 419.704 | -0.544% |

### Four additional flags against llama.cpp

The two tokenizer timings above exceeded the 5% time threshold against the directory loader. Four other timings exceeded that threshold against [llama.cpp b13701](https://github.com/ggml-org/llama.cpp/tree/8d72c26b8e9099e8e009ca94dad708e149171c0a) serving the same F16 file.

| Model | Measurement | llama.cpp | Vulk GGUF | Paired change |
|---|---|---:|---:|---:|
| 0.5B | Server startup | 1.446 s | 6.241 s | +326.91% |
| 3B | Server startup | 2.896 s | 13.805 s | +375.93% |
| 3B | 1 client, p50 event gap | 26.49 ms | 28.05 ms | +5.61% |
| 3B | 32 clients, p95 event gap | 58.73 ms | 86.49 ms | +46.83% |

At 32 clients on 3B, Vulk GGUF delivered 419.70 IDs/s versus 360.40 for llama.cpp (+16.71% paired) with a longer p95 gap between streamed events. Measure the time spent in scheduling and flushing responses before attributing that gap to inference. The HTTP fixture used 42 input IDs and 12 outputs. The native llama.cpp ID probe ran separately. No matched Strata run was available.

### Capacity, replay and prefix reuse

For each model and format, all 288 admitted pressure requests reached their requested length. There were no capacity stops, failed, cancelled or rejected measured requests. Oversized admission probes were counted separately. The rows below cover GGUF. Counts are totals over 12 groups per size.

| Pool and policy | Requests | Preemptions | Replayed positions | 0.5B cost | 3B cost |
|---|---:|---:|---:|---:|---:|
| 68 pages, off | 96 | 0 | 0 | 0 | 0 |
| 64 pages, off | 96 | 48 | 24,576 | 2,573 ms replay | 11,713 ms replay |
| 64 pages, auto | 96 | 48 | 0 | 399 ms transfer | 768 ms transfer |

Auto added 64 MiB of host capacity. It removed replay work while preemptions remained. Transfer counters include submission and fencing and can overlap execution. For each model and format, trusted repeats skipped 240 of 256 and 256 of 257 positions per group. Cold, different-scope and unscoped controls skipped zero. The 16K test was single-stream.

### Reproduction records

* Source snapshot SHA-256 `68cde31553e49c7c805b107beb94063c14767fd03a4409acec0e06f103529536`, Git tree `df0cfe1f19fd1c40b61c353bb4bd44c9e91f837beb150fd3a16673dd3224b9b8`.
* F16 GGUF SHA-256 for 0.5B `8f60a482cd849947171b4233e9713de650e65b4819cf1da2e4a03e364d4cd7e5` and 3B `3a6dd20ffb262948cfe7347836fee0055fd1f8363a93c5d9165252d82e9c20be`.
* Private validation record SHA-256 `f210bcd9fea4056017a467731acab94c3205d7339a534eac0f069065d7598fc8`. The paired archive SHA-256 is `7675f01951f056d8bcca0dbae84c1c81f6c08c0194e348c988a168921e86cab4`.
* The offline replay verified all 43 output checksums and all 387 archived entries. It reproduced the summary and all 408 comparisons using the original reducer. No single omitted group changed a regression decision. These thresholds screen for follow-up work. They do not establish significance.

## Earlier evidence

**Earlier single-T4 run.** Snapshot `71e7d4a7d4edd047f7253ced2e3ed84aff02254d69d94556da85611a841a225d` on base `219a0efe21835fbe482e9d37eb0fee13c234a88787ceb9e557ff34f91f3728f8` passed 15 of 16 gates. The only failure was formatting in `src/generation.rs`. It checked 290 + 434 tensors, tokenizer IDs, CPU and CUDA logits, greedy generation, CLI and HTTP behavior. The directory T4 suite reported 174 Rust tests and eight HTTP suites. Both sizes produced only EOS (151645) on the 4,093-token fixture. That result left the following decode positions untested. Networking was enabled and there were no paired performance results. The new run has its own source hash, gates and schedule.

**CPU experiment.** On a private offline Kaggle CPU worker, the reader checked 8,388,607 values per trial from an in-memory slice. The previous reader converted, checked and pushed each word. A candidate extended the vector a block at a time and reduced the absolute FP16 bit patterns to detect nonfinite values. A second scan found the first bad index on failure. The harness used release optimization, two warmup pairs and twelve alternating measured pairs. It compared checksums after timing. A separate regression test round-tripped every finite FP16 bit pattern and checked invalid values around a 32 KiB block boundary.

| Input | Previous median ms | Block median ms | Paired time change | Previous first | Block first | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 12.030 | 4.277 | −64.27% | −62.00% | −66.86% | 12/12 |
| BF16 | 34.971 | 38.224 | +9.63% | +8.61% | +10.00% | 0/12 |
| F32 | 30.659 | 34.580 | +12.57% | +12.50% | +12.73% | 0/12 |

Only the F16 path kept the block check. BF16 and F32 kept the scalar conversion and range check. The input was synthetic, with values `((i % 512) - 250) / 512` cast to each storage type. The timer covered allocation, reading from memory, conversion and finite checks. It excluded file I/O, destruction, upload and inference. Each paired percentage is the median of per-pair changes. The two median milliseconds need not reproduce it. Snapshot SHA-256 was `063dd891a73ff256f22b135d8b0178f3aa42705cc7d5d2a3fb3bd8e479483456`. The raw timing log had SHA-256 `f9eb6d5ce496ab360d51b213f55022c35cd1beed686b22ae64e8cecd43274544`.

**Specialized reader and offline integration.** The second CPU worker used snapshot `68cde31553e49c7c805b107beb94063c14767fd03a4409acec0e06f103529536` and Git tree `df0cfe1f19fd1c40b61c353bb4bd44c9e91f837beb150fd3a16673dd3224b9b8`. The F16 probe measured 12.185 ms versus 4.435 ms. The median paired change was −63.63%, with −63.09% in AB and −66.24% in BA. All 12 pairs favored the specialized path. The scalar conversion cases also varied in this build (BF16 −15.96%, F32 −31.38%). They retain the original conversion algorithm, so the experiment cannot attribute those changes to a new conversion method. The timing log had SHA-256 `7fad127ac36bd5cc439e9a691621d80677edebe766b68d94737622532bf78aed`.

The offline CPU worker passed formatting, Clippy, 63 CPU regression tests, three scheduler and timing tests, and 11 Python reducer tests. It compared all 290 tensors for 0.5B and 434 for 3B, including F32 vectors converted to FP16. The tokenizer checks passed and all 151,936 CPU logits matched bit for bit per size on the two-token input. A separate CPU-only llama.cpp smoke check confirmed the public count fixture's 42 input IDs, 12 output IDs, streamed text digest and length finish for both sizes. All 20 retained output files matched the worker's checksum manifest. These results cover CPU behavior only.

## Offline acceptance

Use the [single-file setup](../gguf.md) with the same directory snapshots and [checksums](../../tools/reference/SHA256SUMS). The Qwen2.5 Instruct revisions are [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). Both GGUFs come from [the same conversion recipe](../../tools/bench/README.md#checkpoints-and-inputs). The reference server and converter are pinned to [llama.cpp b13701](https://github.com/ggml-org/llama.cpp/tree/8d72c26b8e9099e8e009ca94dad708e149171c0a).

| Priority | Gate | Failure condition |
|---|---|---|
| P0 | Offline environment | Wrong T4, toolchain, CUDA, archive, revision, source tree, lockfile, executable or model hash |
| P0 | Container and layout | Split, unsupported architecture or tensor, impossible count, duplicate, overflow, overlap, out-of-file span, invalid converted FP16 value |
| P0 | Tokenizer and weights | Any differing embedding row mapping, legal ID, stop ID, merge order, rendered chat, decode boundary or FP16 weight bit |
| P0 | CPU, CUDA, generation and serving | Any same-schedule logit, token, finish or text disagreement. Cover ordinary EOS and forced continuation at 4,093 |
| P0 | Regression and isolation | Style, tests, directory references, individual CLI runs, or HTTP and SSE checks in automatic and direct execution fail |
| P1 | Boundary and lifecycle | Graph coverage differs from the requested mode, cached positions cross a scope, cancellation affects peers, or reload exceeds a resource bound |
| P1 | Benchmark admission | Missing trial, extra warmup, unbalanced schedule, wrong IDs, failed transfer accounting, missing telemetry or mismatched budgets |

The offline job verifies the source bundle against the base tree before writing a disposable checkout. It also compares the ordered merges, added-token map, template digest and tensor spans against independent metadata. The new [boundary tests](../../src/model/gguf/parity/workload.rs) use 509, 2,045, 4,093, 8,192 and 16,384 input IDs. They compare formats at a fixed graph and prefix setting. A change of batch shape or cached prefix can itself affect rounding. The two extra [teacher-forced rows](../../src/model/gguf/parity.rs) test positions 4,093 and 4,094 even if the first sampled token is EOS.

Run the [correctness commands](../gguf.md#reproduce-acceptance-checks) before timing. Check both CLI backends and start the server with each file as the only entry in its model directory. Run [the HTTP client](../../tools/reference/serving.py) with speculation off for each execution mode. Stop on a failed gate. Inspect the structured outcome even if the notebook process exits normally, since it saves partial evidence on failure.

## Paired run

On an isolated T4 with the pinned CUDA 12.8 environment, Python 3.11 or later, the staged llama.cpp release and verified inputs, set `LLAMA_BIN` to the directory containing `llama-server` and `libllama.so`. Run from the repository root. The output directory must be new.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 CARGO_NET_OFFLINE=true OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
binary=$(cargo test --frozen --release --all-features --lib --no-run --message-format=json |
    python -c 'import json,sys
entries = [json.loads(line) for line in sys.stdin]
binary, = [r["executable"] for r in entries if r.get("executable") and
           r["target"]["name"] == "vulk" and r["profile"]["test"]]
print(binary)')
bash tools/reference/cuda12.sh python -B tools/bench/gguf_stage1.py \
    --binary "$binary" --llama "$LLAMA_BIN/llama-server" \
    --seed 156730 --output "$PWD/target/gguf-pairs"
```

[The runner](../../tools/bench/gguf_stage1.py) saves the schedule and binary hashes before launching any measured process. Each size gets two repetitions of all six permutations of directory Vulk, GGUF Vulk and llama.cpp. The engine comparison uses the relative order of the two Vulk entries. The HTTP comparison starts three separate servers in the full order, one at a time. Each contrast has six AB and six BA groups. The unit of replication is the group. Multiple requests within a group share GPU, process and cache state.

| Workload | Per format and group | What to read |
|---|---|---|
| Short engine requests | 1, 8 and 32 simultaneous requests, 12 greedy IDs each. One warmup and five measured trials per batch | Total IDs/s, first committed token, first text, end-to-end time, per-ID and visible gaps. Keep the original rolling p95 separately |
| Long engine requests | One stream, 128, 512, 2,048, 3,968, 8,192 and 16,384 input IDs with 32 outputs. One warmup and two measured trials per length | Synchronized prefill and decode positions/s, input-to-first-token rate, decode delivery rate and completion latency |
| KV pressure | Two streams, 512 inputs and 12 outputs, 68 pages off, 64 off, 64 auto. One warmup and four measured trials | Full completions, budget errors, preemptions, replayed positions, transfer bytes and time. Auto has an extra 64 MiB host budget |
| Trusted prefix | 256 and 257 inputs, cold, repeat, different scope, no scope | Actual skipped and prefilled position deltas. Each repeat can skip only whole 16-token blocks before the last input, giving 240 and 256 eligible positions |
| Loopback serving | Same short input, 1, 8 and 32 clients, 12 greedy IDs, matched FP16 KV and 1,024 positions per client. One warmup and five measured trials | Startup, aggregate throughput, time to first visible text, end-to-end latency and SSE event gaps |

Each timing window ends before output comparison. Raw Vulk IDs come from the engine tests. The HTTP comparison checks token counts, finish reasons and decoded-byte digests. The extra llama.cpp [native token-ID probe](https://github.com/ggml-org/llama.cpp/blob/8d72c26b8e9099e8e009ca94dad708e149171c0a/tools/server/server-context.cpp#L2407-L2413) runs outside the timed SSE path. An HTTP event can contain multiple tokens. The client does not infer per-token gaps from those events.

### Reading the results

* Use the median of `100 × (B/A − 1)` over all matched groups. B is Vulk GGUF. Report both order strata and the range of all leave-one-out medians. Flag sign reversals, decisions that depend on one group and the [existing thresholds](../../tools/reference/compare_results.py#L115-L122) of 3% lower throughput or 5% higher latency. These screens do not establish statistical significance.
* Keep cold process startup separate from in-process engine loading and steady-state service. File pages can remain in the OS cache. The engine timer includes graph initialization. The tokenizer probe includes config loading, which constructs the tokenizer for GGUF. Tokenizer cost overlaps the full engine-load measurement.
* Count admission rejections separately. A 1,024-input plus one-output probe exceeds a 64-page pool. Its rejection precedes execution. The scheduler has no dedicated capacity finish enum. A successful trial requires every admitted request to reach its requested length. A budget error, cancellation, shortfall or failed request stops the collection.
* Executor time includes host dispatch and synchronization. Mixed steps are tracked separately. Transfer time counts host submission and fencing, which can overlap compute. Do not add these counters together to reconstruct wall time.
* GPU traces include device UUID, clocks, utilization, memory, power and temperature. The reducer requires ordered samples with no gap over 1.5 seconds across the invocation, including its start and end. Even a valid 500 ms trace can miss a short trial. It cannot support a per-token energy claim for those windows. Clocks remain under host control.
* Replay checks the seeded schedule, output IDs, FP16 memory budgets, HTTP response digests and event times. It recomputes the metrics and GPU summaries from the raw files before aggregating pairs.

The private job retains `validation.json`, `RESULTS.md`, per-gate logs, output IDs, boundary and reload records, inventories and GPU traces. `paired-raw.zip` holds per-group results, trial timestamps, server load diagnostics, GPU samples and a checksum manifest. Summary and schedule files are also available separately. A partial archive is diagnostic evidence only.

### Why the 16K sweep is single-stream

With FP16 keys and values, each [KV page](../../src/model/cache.rs) stores 16 positions × 2 arrays × layers × KV heads × head width × 2 bytes. Reserving 16,384 inputs and 32 outputs takes 1,026 pages. The table assumes independent requests with no shared pages, no eviction and no host offload. It excludes weights, allocator overhead and workspace.

| Checkpoint | Bytes per page | 1 stream | 8 streams | 32 streams |
|---|---:|---:|---:|---:|
| 0.5B | 196,608 | 192.38 MiB | 1.50 GiB | 6.01 GiB |
| 3B | 589,824 | 577.13 MiB | 4.51 GiB | 18.04 GiB |

These are arithmetic bounds. Even the 3B KV alone for 32 such streams exceeds a 15 GiB T4. A 32-client test must measure queueing, partial residency and completion under pressure. Reporting only the speed of the requests that fit would reward dropping work.

## What other engines changed in the design

| Source | Decision for Vulk |
|---|---|
| [GGUF layout](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/docs/gguf.md#L347-L390), [Candle](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/quantized/gguf_file.rs#L477-L503) and [Strata's inspection tool](https://github.com/Niko1221/Strata/blob/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/src/artifact/gguf_reader.cpp#L29-L57) | Check minimum bytes before allocating tables. Sort computed tensor spans by absolute offset. Name both tensors on overlap. The spec allows alignments divisible by eight. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/8d72c26b8e9099e8e009ca94dad708e149171c0a/ggml/src/gguf.cpp#L616-L620) further requires powers of two. |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/docs/src/content/docs/guides/models/run-gguf.mdx#L54-L68) | Test the text-only file in isolation. Vulk accepts the pinned template identity and renders the supported turns itself. Unknown templates fail explicitly. |
| [llama-bench](https://github.com/ggml-org/llama.cpp/blob/8d72c26b8e9099e8e009ca94dad708e149171c0a/tools/llama-bench/README.md#L88-L94) and [AIPerf](https://github.com/ai-dynamo/aiperf/blob/9e90db48bdb5040230b0149987da0b8051b53396/docs/metrics-reference.md#L336-L363) | Separate prompt execution from generation and distinguish total request throughput from steady-state decode. Definitions differ across runners. |
| [SGLang](https://github.com/sgl-project/sglang/blob/840f25387ccf6702bd768ec6b4d1e2bb9d5c9652/benchmark/agentic-rollout/README.md#L77) and [vLLM](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/vllm/v1/core/kv_cache_utils.py#L806-L816) | Distinguish visible stream gaps from individual tokens. Verify reuse under the same trusted scope and zero reuse under a different or absent scope. |
| [Strata's protocol](https://github.com/Niko1221/Strata/blob/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/docs/BENCHMARK_PROTOCOL.md#L82-L106) and [cache accounting](https://github.com/Niko1221/Strata/blob/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/terminal/tools/strata_bench.py#L197-L212) | Save configuration, exclude warmups and distinguish fresh work from reused context. This run uses Vulk's own workload. It is not a Strata protocol result. |

## What would justify another optimization

1. If GGUF load time still dominates, separate file reads from conversion, graph capture and upload. Compare a reusable staging allocation against the current per-tensor allocation. [llama.cpp's loader](https://github.com/ggml-org/llama.cpp/blob/8d72c26b8e9099e8e009ca94dad708e149171c0a/src/llama-model-loader.cpp#L1752-L1778) distinguishes mapped, checked and asynchronous paths. Retain complete finite-value checks and bound peak memory in any new path.
2. If short-request throughput differs after load, first inspect graph replay counts, GPU clocks and order strata. Both formats dispatch the same FP16 kernels. Reproduce a persistent difference on another T4 before changing kernel defaults.
3. If 64-page latency regresses, compare replay-only steps, host transfer costs and visible tail gaps with the 68-page control. Compare the formats at identical budgets within each policy. Offload gets additional host memory. The full multi-client 16K and mixed-arrival sweep remains separate work under [#2](https://github.com/BroskiLabz/vulk.rs/issues/2).

[Strata](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf) has no verified shared Qwen2.5 Instruct F16 setup in this study. A head-to-head result needs identical checkpoint bytes, tokenization, precision, T4, memory budgets, cache state and arrivals. Compare full completions, capacity stops, p95 latency, replay cost and actual skipped positions before comparing throughput. No measured advantage over Strata follows from this experiment.

### Experiments that separate competing explanations

* **Pool pressure.** [PagedAttention](https://arxiv.org/abs/2309.06180) motivates checking how many live pages each request uses. Replay the same two requests at 64, 65, 66 and 68 pages. Each stream crosses from 32 to 33 pages at its first decode step. If preemptions disappear at 66 but p95 stays high, inspect compute and scheduling time before increasing the pool again.
* **Decode stalls.** [Sarathi-Serve](https://arxiv.org/abs/2403.02310) motivates changing prefill chunk size independently. Replay seven short requests and one long request with fixed arrivals, hold the position budget at 256 and vary chunks across 64, 128 and 256. Select the smallest p95 visible gap that preserves full completions and throughput. Reject any apparent gain that comes from early termination.
* **Reuse versus scheduling.** [SGLang's RadixAttention](https://arxiv.org/abs/2312.07104) motivates separating a cache hit from its scheduling benefit. Record actual skipped positions for exact repeats, a one-token change at a block boundary and a competing cold tenant. Compare queue delay and time to first text for that tenant. Zero reuse outside the trusted scope remains mandatory.
