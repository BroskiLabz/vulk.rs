# Kaggle T4 GPU CI Runbook

Phase 5 adds manual, batch-kernel GPU validation and counterbalanced performance regression checks using free Kaggle `GPU T4 x2` sessions orchestrated from standard GitHub Actions runners. The seven existing PR checks on `Protect Main` remain unchanged; Kaggle jobs never run on pull requests or fork events.

## Current status

The workflow [gpu-kaggle.yml](../.github/workflows/gpu-kaggle.yml) is **ready but unconfigured**:

- `workflow_dispatch` only (no scheduled cron yet, so nothing fails while Kaggle is unconfigured).
- No `KAGGLE_API_TOKEN` secret or `kaggle-t4-*` GitHub Environments exist yet.
- Offline unit tests for the dispatcher, worker helpers, output verifier, and counterbalanced `paired.py` run in the existing `reference` CI job on every PR.

## One-time setup (when ready to enable)

1. Confirm your Kaggle account is phone-verified (required for `enable_internet: true`), has weekly GPU quota available (30 hrs/week baseline, resets Saturday 00:00 UTC), and aligns with Kaggle's Acceptable Use Policy for bounded batch ML/inference testing.
   - Never run a GitHub self-hosted runner or reverse tunnel inside Kaggle.
2. In GitHub **Settings → Actions → Variables**, add repository variable `KAGGLE_KERNEL_SLUG` set to `<your-kaggle-username>/vulk-rs-t4-ci`.
3. In GitHub **Settings → Environments**, create:
   - `kaggle-t4-manual` with required reviewer approval and secret `KAGGLE_API_TOKEN`.
   - `kaggle-t4-scheduled` (only when enabling weekly cron) restricted to deployment branch `main`, with secret `KAGGLE_API_TOKEN`.
4. Do **not** add `KAGGLE_API_TOKEN` as a repository-wide secret or pass any GitHub/Hugging Face tokens into Kaggle. The worker fetches public immutable 40-char commit SHAs from GitHub directly.

## First live verification checklist (Step 5.1)

Run `Kaggle T4 validation` manually with `profile: smoke` first and confirm:

- `kaggle==2.2.6` accepts `KAGGLE_API_TOKEN` without `kaggle.json`.
- `"machine_shape": "NvidiaTeslaT4"`, `"is_private": true`, `"enable_internet": true`, and `"kernel_type": "script"` land on SM `7.5` Tesla T4 hardware (not P100).
- Whether `rustup` is preinstalled on Kaggle's current base image (if missing, add a pinned/checksum-verified installer step in `tools/ci/kaggle_worker.py` rather than an unverified pipe-to-shell).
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

## Verdicts and recovery

- **`PASS` (exit 0)**: Checksums, schema, T4 SM 7.5 identity, CUDA 12.8 versions, non-zero cargo test counts, and profile checks passed.
- **`FAIL` / `INVALID` (exit 1)**: Test failure, performance regression (`throughput ratio < 0.97` or `p95 latency ratio > 1.05`), GPU UUID drift, or corrupted/tampered output artifact.
- **`INCONCLUSIVE` (exit 2)**: Median SM clock drifted more than 10% between baseline and candidate (power-cap/thermal skew). Review `hardware.csv` and `paired-report.json` before treating the run as either pass or regression.
- **Interrupted polling**: Re-run `workflow_dispatch` with `profile: collect` (and optional `kernel_version`) to download outputs without consuming extra GPU quota.
- **Preflight refusal**: If a previous batch session is still `QUEUED`/`RUNNING`, `kaggle_dispatch.py` refuses to stack a second session. Wait for completion or cancel it on Kaggle.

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
