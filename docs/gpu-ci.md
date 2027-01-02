# Kaggle T4 GPU CI Runbook

The [Kaggle workflow](../.github/workflows/gpu-kaggle.yml) runs only on manual dispatch. The seven existing PR checks stay in place. The `reference` job runs offline tests for the dispatcher, worker, verifier and paired benchmark.

Run a live smoke test and A/A calibration before using this workflow for release decisions. A successful notebook means the worker saved its results. Check the separate verification job for the verdict.

## One-time setup (when ready to enable)

1. Confirm that Kaggle allows internet and GPU access for the account and check its remaining quota.
   - Never run a GitHub self-hosted runner or reverse tunnel inside Kaggle.
2. In GitHub **Settings → Actions → Variables**, add repository variable `KAGGLE_KERNEL_SLUG` set to `<your-kaggle-username>/vulk-rs-t4-ci`.
3. In GitHub **Settings → Environments**, create:
   - `kaggle-t4-manual` with required reviewer approval and secret `KAGGLE_API_TOKEN`.
   - `kaggle-t4-scheduled` (only when enabling weekly cron) restricted to deployment branch `main`, with secret `KAGGLE_API_TOKEN`.
4. Keep the Kaggle token in the environment. The worker checks out public GitHub commits without credentials and verifies the full ID of each checkout. Use 64 lowercase hex digits for this repository, even if the form still says 40. SHA-1 repositories take 40. Both perf inputs must use the same format.

## First live verification checklist (Step 5.1)

Run `Kaggle T4 validation` manually with `profile: smoke` first and confirm:

- `kaggle==2.2.6` accepts `KAGGLE_API_TOKEN` without `kaggle.json`.
- `"machine_shape": "NvidiaTeslaT4"`, `"is_private": true`, `"enable_internet": true`, and `"kernel_type": "script"` land on SM `7.5` Tesla T4 hardware (not P100).
- Check which Rust toolchain the worker used. If `rustup` is absent, the worker checks the [Linux x86-64 installer digest](https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init.sha256) against a pinned value before running it.
- Free `/tmp` disk space (`>= 12 GiB` for `smoke`, `>= 25 GiB` for model profiles, `>= 28 GiB` for `perf` / `quant-kv`).
- Whether `compute-sanitizer` is preinstalled before relying on `profile: sanitize`.
- Real cold runtime for `smoke` and `correctness` (determines whether a private checksum-verified model dataset is worth adding later).

## Profiles and quota budget

| Profile | GPUs | Models | Purpose | Watchdog / API timeout |
|---|---:|---|---|---:|
| `smoke` | 1 | None | SM 7.5, CUDA 12.8, NVRTC compile tests, `synthetic_prefill_and_failed_load` | 1,200 s / 1,500 s |
| `correctness` | 1 | `0.5B`, `3B` | `tools/reference/check-t4.sh` default suite + loopback HTTP/SSE | 3,300 s / 3,600 s |
| `dual` | 2 | `0.5B`, `3B` | `tools/reference/check-dual.sh` default suite (transfer, NCCL, pipeline) | 2,400 s / 2,700 s |
| `perf` | 1 | `0.5B`, `3B`, `SmolLM2` | Counterbalanced AB/BA `paired.py` (`phase9_default_latency`, 4–12 even pairs) | 4,200 s / 4,500 s |
| `quant-kv` | 1 | `0.5B`, `3B`, `SmolLM2` | `check-quantized.sh` and `check-kv.sh` (without soak) | 3,600 s / 3,900 s |
| `sanitize` | 1 | `0.5B`, `3B` | `VULK_SANITIZE=1` (`memcheck`, `racecheck`, `synccheck`, `initcheck`) | 5,100 s / 5,400 s |
| `collect` | 0 | None | Recover output from a completed Kaggle version without re-running GPU | — |

Multi-hour soak runs remain excluded from automated schedules.

## Paired performance protocol

Use an even number of pairs from 4 through 12. For A/A, use the same full commit ID for both inputs and set `allow_identical`. The worker uses the workflow revision's benchmark and reducer for both disposable checkouts. It adds a read-only timing accessor in each one. The checkout hashes identify the engine revisions before instrumentation.

- Save the planned order and executable hashes before starting. Check the selected executable before and after every invocation, outside the timed interval. Replay requires the configured gap between the end of one invocation and the start of the next. This checks elapsed wall time. It cannot establish that the GPU was idle.
- Run the same three models and batches 1, 8 and 32 in each invocation. Each batch has one warmup and five measured trials. Stop the timer before reading and comparing all 12 generated IDs for every measured request. Use only the fixed public test prompt.
- Keep `default.csv` compatible with Phase 9, including the rolling p95. The new p95s use just the five timed trials of each batch. Each batch contributes `5 × batch` first-token observations and `55 × batch` inter-token gaps. The report also records median batch duration.
- Sample the selected GPU by UUID every 10 ms. Use only samples inside each timed interval. Require at least two samples, increasing timestamps and no gap over 30 ms, including either edge. A sample is a clock observation. The driver can repeat readings, and polling can affect latency. Check this overhead during A/A calibration.
- Retain every pair. Inspect the raw trial logs and GPU traces under `out/logs/paired/`, the schedule and binary hashes in `out/logs/paired-manifest.json`, and the per-trial and per-batch comparisons in `out/logs/paired-report.json`. The verifier rebuilds positive and inconclusive verdicts from these files. Checksums and replay catch inconsistencies but cannot authenticate a dishonest producer.
- Standalone `paired.py` still accepts existing execution binaries. That mode checks whole invocations per pair. Only `--timed-trials` with the shared test emits the evidence required by CI.

For smoke runs, the verifier checks the two Cargo summaries in `out/logs/` against the reported counts. Each required test command must pass at least one test and report zero failures. A missing log, a repeated check or a different check kind invalidates a claimed pass.

## Verdicts and recovery

| Result | Meaning |
|---|---|
| `PASS` (0) | Required checks, hardware, artifacts and applicable gates passed. |
| `FAIL` (1) | A check failed, the median paired throughput ratio fell below 0.97 or a rolling or batch p95 ratio exceeded 1.05. Ratios use candidate divided by baseline. |
| `INVALID` (1) | Missing or malformed samples, GPU mismatch or unequal generated IDs invalidate the comparison. A failed artifact check also exits 1. |
| `INCONCLUSIVE` (2) | A trial, pair or pooled comparison exceeded 10% SM drift. Divide the absolute difference in median clocks by the larger median. Keep the measurements and investigate the clock imbalance before interpreting performance. |

The dispatcher refuses to stack a second active session. It polls and collects the version returned by the push. After an interruption, dispatch `collect` with the original `kernel_version` and commit IDs to recover that run without launching a GPU job. Omitting the version selects the latest output.

## Enabling weekly automated `correctness`

Only after two consecutive clean live `correctness` runs (and A/A `perf` noise calibration with `baseline_sha == candidate_sha` and `allow_identical: true`), add a `schedule:` block (`cron: "17 3 * * 0"`, ~0.5–0.8 hrs/week) targeting a dedicated `scheduled-correctness` job using environment `kaggle-t4-scheduled`. Keep `perf`, `dual`, `quant-kv`, and `sanitize` manual/release-candidate.

## Local verification

```sh
ruff check tools/reference tools/bench tools/ci
ruff format --check tools/reference tools/bench tools/ci
shellcheck tools/reference/*.sh
python3 -m pytest -q tools/ci tools/reference/test_paired.py
```

Running the full `tools/reference` pytest suite also requires the CPU reference venv (PyTorch + Transformers), matching the `reference` job in [ci.yml](../.github/workflows/ci.yml).
