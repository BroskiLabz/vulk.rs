"""Orchestrate secret-free Kaggle T4 batch runs from GitHub Actions. Stdlib only."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SHA_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*$")
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
SUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"')
FAILURE_RE = re.compile(r'Failure message: "(.*)"')

SECRET_KEY_PARTS = ("token", "secret", "password", "authorization", "cookie", "key")
SECRET_PATTERNS = (
    re.compile(r"\bKGAT_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"),
    re.compile(
        r"(?i)\b(KAGGLE_API_TOKEN|KAGGLE_KEY|GITHUB_TOKEN|HF_TOKEN)\s*[=:]\s*['\"]?[^\s'\"]+"
    ),
)

ACTIVE_STATUSES = frozenset({"QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEW_SCRIPT"})
IDLE_STATUSES = frozenset({"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"})
VALID_VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE", "INVALID"})

MAX_OUTPUT_FILES = 100
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
DEFAULT_REPO = "BroskiLabz/vulk.rs"
ACCELERATOR = "NvidiaTeslaT4"

PROFILES = {
    "smoke": {
        "api_timeout": 1500,
        "internal_timeout": 1200,
        "queue_timeout": 1200,
        "min_gpus": 1,
        "min_disk_gib": 12,
        "models": [],
        "required_checks": [
            "synthetic_prefill_and_failed_load",
            "cuda_compiler_tests",
        ],
    },
    "correctness": {
        "api_timeout": 3600,
        "internal_timeout": 3300,
        "queue_timeout": 1200,
        "min_gpus": 1,
        "min_disk_gib": 25,
        "models": ["0.5B", "3B"],
        "required_checks": ["check_t4"],
    },
    "dual": {
        "api_timeout": 2700,
        "internal_timeout": 2400,
        "queue_timeout": 1200,
        "min_gpus": 2,
        "min_disk_gib": 25,
        "models": ["0.5B", "3B"],
        "required_checks": ["check_dual"],
    },
    "perf": {
        "api_timeout": 4500,
        "internal_timeout": 4200,
        "queue_timeout": 1200,
        "min_gpus": 1,
        "min_disk_gib": 28,
        "models": ["0.5B", "3B", "SmolLM2"],
        "required_checks": ["paired_default_latency"],
    },
    "quant-kv": {
        "api_timeout": 3900,
        "internal_timeout": 3600,
        "queue_timeout": 1200,
        "min_gpus": 1,
        "min_disk_gib": 28,
        "models": ["0.5B", "3B", "SmolLM2"],
        "required_checks": ["check_quantized", "check_kv"],
    },
    "sanitize": {
        "api_timeout": 5400,
        "internal_timeout": 5100,
        "queue_timeout": 1200,
        "min_gpus": 1,
        "min_disk_gib": 25,
        "models": ["0.5B", "3B"],
        "required_checks": ["check_t4_sanitize"],
    },
    "collect": {
        "api_timeout": 0,
        "internal_timeout": 0,
        "queue_timeout": 0,
        "min_gpus": 0,
        "min_disk_gib": 0,
        "models": [],
        "required_checks": [],
    },
}


def redact_secrets(text: str) -> str:
    """Redact common credential tokens before logging or persisting summaries."""
    cleaned = text
    for pattern in SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _reject_non_finite(token: str):
    raise ValueError(f"non-finite JSON value: {token}")


def _loads_strict(text: str):
    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            _reject_non_finite(token)
        return value

    def distinct(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    return json.loads(
        text,
        parse_constant=_reject_non_finite,
        parse_float=finite,
        object_pairs_hook=distinct,
    )


def assert_no_secret_keys(obj) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            lowered = str(key).lower()
            if any(part in lowered for part in SECRET_KEY_PARTS):
                raise ValueError(f"refusing secret-like config key: {key}")
            assert_no_secret_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            assert_no_secret_keys(item)


def validate_config(
    *,
    profile: str,
    candidate_sha: str,
    baseline_sha: str,
    kernel_slug: str,
    pairs: int = 6,
    cooldown_seconds: float = 10.0,
    allow_identical: bool = False,
    kernel_version: int | None = None,
    repository: str = DEFAULT_REPO,
) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unsupported profile: {profile}")
    if not SLUG_RE.fullmatch(kernel_slug):
        raise ValueError(f"invalid Kaggle kernel slug: {kernel_slug!r}")
    if not REPO_RE.fullmatch(repository):
        raise ValueError(f"invalid repository: {repository!r}")
    if kernel_version is not None and not 1 <= kernel_version <= 99999:
        raise ValueError(f"invalid kernel_version: {kernel_version!r}")

    cand = candidate_sha
    base = baseline_sha
    if profile == "collect":
        if cand and not SHA_RE.fullmatch(cand):
            raise ValueError(f"invalid candidate SHA: {cand!r}")
        if base and not SHA_RE.fullmatch(base):
            raise ValueError(f"invalid baseline SHA: {base!r}")
    else:
        if not SHA_RE.fullmatch(cand):
            raise ValueError(
                "candidate_sha must be a full lowercase Git SHA (40 or 64 hex digits)"
            )

    if profile == "perf":
        if not SHA_RE.fullmatch(base) or len(base) != len(cand):
            raise ValueError(
                "perf requires a full baseline_sha in the same Git object format"
            )
        if base == cand and not allow_identical:
            raise ValueError(
                "baseline_sha and candidate_sha are identical; pass --allow-identical for A/A calibration"
            )
        if pairs < 4 or pairs > 12 or pairs % 2 != 0:
            raise ValueError("perf profile requires even --pairs between 4 and 12")
        if not math.isfinite(cooldown_seconds) or not 0.0 <= cooldown_seconds <= 120.0:
            raise ValueError("cooldown_seconds must be finite and in [0, 120]")
    elif base and not SHA_RE.fullmatch(base):
        raise ValueError(f"invalid baseline SHA: {base!r}")

    spec = PROFILES[profile]
    return {
        "schema_version": 1,
        "repository": repository,
        "profile": profile,
        "candidate_sha": cand or None,
        "baseline_sha": base or None,
        "kernel_slug": kernel_slug,
        "kernel_version": kernel_version,
        "pairs": pairs,
        "cooldown_seconds": float(cooldown_seconds),
        "allow_identical": bool(allow_identical),
        "seed": 921,
        "api_timeout": spec["api_timeout"],
        "internal_timeout": spec["internal_timeout"],
        "queue_timeout": spec["queue_timeout"],
        "min_gpus": spec["min_gpus"],
        "min_disk_gib": spec["min_disk_gib"],
        "models": list(spec["models"]),
        "required_checks": list(spec["required_checks"]),
    }


def verify_sha_in_repo(repository: str, sha: str, *, token: str | None = None) -> None:
    if not REPO_RE.fullmatch(repository) or not SHA_RE.fullmatch(sha):
        raise ValueError("invalid repository or SHA")
    url = f"https://api.github.com/repos/{repository}/commits/{sha}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "vulk-rs-kaggle-ci",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = _loads_strict(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise ValueError(
            f"commit {sha} not verifiable in {repository} (HTTP {error.code})"
        ) from error
    if payload.get("sha") != sha:
        raise ValueError(f"GitHub returned unexpected SHA for {sha}")


def render_bundle(
    cfg: dict, bundle_dir: Path, worker_source: Path | None = None
) -> Path:
    """Render kernel-metadata.json and secret-free kaggle_worker.py into bundle_dir."""
    assert_no_secret_keys(cfg)
    slug = cfg["kernel_slug"]
    if not SLUG_RE.fullmatch(slug):
        raise ValueError(f"invalid Kaggle kernel slug: {slug!r}")
    if cfg["profile"] == "collect":
        raise ValueError("collect profile cannot render a runnable kernel bundle")

    if worker_source is None:
        worker_source = Path(__file__).with_name("kaggle_worker.py")
    template = worker_source.read_text(encoding="utf-8")
    sentinel = "EMBEDDED_CONFIG = None"
    if template.count(sentinel) != 1:
        raise ValueError(
            "worker template must contain EMBEDDED_CONFIG sentinel exactly once"
        )

    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=True, allow_nan=False)
    replacement = f"EMBEDDED_CONFIG = json.loads({payload!r})"
    rendered = template.replace(sentinel, replacement, 1)
    if cfg["profile"] == "perf":
        tools = Path(__file__).resolve().parents[1]
        sources = {
            p.name: p.read_text(encoding="utf-8")
            for p in [
                tools / "ci/paired_latency.rs",
                tools / "reference/compare_results.py",
                tools / "reference/paired.py",
                tools / "reference/paired_windows.py",
            ]
        }
        rendered = rendered.replace(
            "PERF_SOURCES = {}", f"PERF_SOURCES = {sources!r}", 1
        )
    compile(rendered, "kaggle_worker.py", "exec")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": slug,
        "title": slug.split("/", 1)[1],
        "code_file": "kaggle_worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (bundle_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "kaggle_worker.py").write_text(rendered, encoding="utf-8")
    return bundle_dir


def parse_status_output(stdout: str) -> tuple[str, str]:
    """Parse `kaggle kernels status` output into (STATUS, failure_message)."""
    match = STATUS_RE.search(stdout)
    if not match:
        raise ValueError(
            f"unrecognized kaggle status output: {redact_secrets(stdout.strip())}"
        )
    status = match.group(1)
    if status not in ACTIVE_STATUSES and status not in IDLE_STATUSES:
        raise ValueError(f"unrecognized kaggle status enum: {status}")
    failure = FAILURE_RE.search(stdout)
    return status, redact_secrets(failure.group(1)) if failure else ""


def check_idle_status(*, returncode: int, stdout: str, stderr: str) -> None:
    """Reject pushes while a previous batch session is active or auth fails."""
    combined = f"{stdout}\n{stderr}"
    if returncode != 0:
        if "404" in combined or "not found" in combined.lower():
            return
        raise RuntimeError(
            f"preflight status check failed (exit {returncode}): {redact_secrets(combined.strip())}"
        )
    status, message = parse_status_output(stdout)
    if status in ACTIVE_STATUSES:
        raise RuntimeError(
            f"refusing push while Kaggle kernel has active session ({status}); "
            "wait or cancel it on Kaggle, or run profile=collect after completion"
        )
    if status not in IDLE_STATUSES:
        raise RuntimeError(f"unexpected preflight status {status}: {message}")


def _run_kaggle(args: list[str], *, kaggle_bin: str = "kaggle", timeout: int = 120):
    proc = subprocess.run(
        [kaggle_bin, *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def poll_kernel(
    slug: str,
    *,
    run_status=None,
    monotonic=time.monotonic,
    sleep=time.sleep,
    queue_timeout: float = 1200.0,
    exec_timeout: float = 3600.0,
    initial_interval: float = 15.0,
    max_interval: float = 60.0,
    max_transient_errors: int = 5,
) -> dict:
    if run_status is None:

        def run_status(s):
            return _run_kaggle(["kernels", "status", s], timeout=60)

    started = monotonic()
    running_at = None
    interval = initial_interval
    errors = 0
    polls = 0
    while True:
        polls += 1
        rc, out, err = run_status(slug)
        now = monotonic()
        if rc != 0:
            errors += 1
            if errors > max_transient_errors:
                return {
                    "status": "STATUS_ERROR",
                    "message": redact_secrets(f"{out}\n{err}".strip()),
                    "polls": polls,
                    "queue_seconds": (running_at or now) - started,
                    "exec_seconds": 0.0 if running_at is None else now - running_at,
                }
            sleep(min(interval, max_interval))
            interval = min(interval * 1.5, max_interval)
            continue

        errors = 0
        status, message = parse_status_output(out)
        if status == "QUEUED" or status == "NEW_SCRIPT":
            if now - started >= queue_timeout:
                return {
                    "status": "QUEUE_TIMEOUT",
                    "message": f"kernel stayed {status} past {queue_timeout:.0f}s",
                    "polls": polls,
                    "queue_seconds": now - started,
                    "exec_seconds": 0.0,
                }
        elif status == "RUNNING" or status == "CANCEL_REQUESTED":
            if running_at is None:
                running_at = now
            if now - running_at >= exec_timeout:
                return {
                    "status": "EXEC_TIMEOUT",
                    "message": f"kernel stayed {status} past {exec_timeout:.0f}s",
                    "polls": polls,
                    "queue_seconds": running_at - started,
                    "exec_seconds": now - running_at,
                }
        else:
            queue_s = (running_at or now) - started
            exec_s = 0.0 if running_at is None else now - running_at
            return {
                "status": status,
                "message": message,
                "polls": polls,
                "queue_seconds": queue_s,
                "exec_seconds": exec_s,
            }

        sleep(min(interval, max_interval))
        interval = min(interval * 1.25, max_interval)


def _safe_relative_path(raw: str) -> Path:
    if not raw or raw.startswith(("/", "\\", "-")) or "\\" in raw or "\x00" in raw:
        raise ValueError(f"unsafe path in SHA256SUMS: {raw!r}")
    path = Path(raw)
    if path.is_absolute() or any(part in ("..", "", ".") for part in path.parts):
        raise ValueError(f"unsafe path in SHA256SUMS: {raw!r}")
    return path


def _safe_md_cell(value: object) -> str:
    text = redact_secrets(str(value)).replace("\n", " ").replace("|", "\\|")
    return html.escape(text, quote=False)


def _render_summary(manifest: dict, results: dict, verified_files: int) -> str:
    lines = [
        f"### Kaggle T4 CI · `{_safe_md_cell(results['profile'])}` · **{results['status']}**",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Candidate SHA | `{_safe_md_cell(manifest['candidate_sha'])}` |",
        f"| Baseline SHA | `{_safe_md_cell(manifest.get('baseline_sha') or 'none')}` |",
        f"| GPU | {_safe_md_cell(manifest['gpu_name'])} ×{manifest['gpu_count']} (SM {manifest['compute_capability'][0]}.{manifest['compute_capability'][1]}) |",
        f"| Driver / NVRTC / cuBLAS | {_safe_md_cell(manifest.get('driver_version', 'unknown'))} / {manifest['nvrtc'][0]}.{manifest['nvrtc'][1]} / {manifest.get('cublas_major', 'n/a')} |",
        f"| Rustc | `{_safe_md_cell(manifest.get('rustc_version', 'unknown'))}` |",
        f"| Duration | {results['duration_seconds']:.1f}s |",
        f"| Verified files | {verified_files} |",
        "",
        "| Check | Kind | Status | Passed | Failed | Ignored | Duration |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for check in results["checks"]:
        lines.append(
            f"| `{_safe_md_cell(check['name'])}` "
            f"| {_safe_md_cell(check['kind'])} "
            f"| **{_safe_md_cell(check['status'])}** "
            f"| {check.get('passed', '-')} "
            f"| {check.get('failed', '-')} "
            f"| {check.get('ignored', '-')} "
            f"| {check.get('duration_seconds', 0.0):.1f}s |"
        )
    if telemetry := results.get("telemetry"):
        lines.extend(
            [
                "",
                f"Telemetry: `{_safe_md_cell(telemetry.get('status', 'n/a'))}`",
            ]
        )
        if "worst_clock_drift_ratio" in telemetry:
            lines.append(
                f"Worst paired SM drift {telemetry['worst_clock_drift_ratio']:.2%}"
            )
        if "clock_drift_ratio" in telemetry:
            lines.append(
                f"Pooled SM clock drift {telemetry['clock_drift_ratio'] * 100:.2f}% "
                f"(baseline {telemetry.get('baseline_median_sm_mhz')} MHz, "
                f"candidate {telemetry.get('candidate_median_sm_mhz')} MHz)"
            )
    return "\n".join(lines) + "\n"


def _verify_perf(root, cfg, manifest, results):
    # Never load Python from a result artifact or a candidate checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
    try:
        from paired import replay
    finally:
        sys.path.pop(0)

    def read(name):
        return (root / name).read_text(encoding="utf-8")

    run = _loads_strict(read("logs/paired-manifest.json"))
    if cfg["profile"] == "collect":
        cfg = validate_config(
            profile="perf",
            candidate_sha=manifest["candidate_sha"],
            baseline_sha=manifest["baseline_sha"],
            kernel_slug=cfg["kernel_slug"],
            pairs=run["pairs"],
            cooldown_seconds=run["cooldown_seconds"],
            allow_identical=run["allow_identical"],
        )
    required = {
        "baseline_label": "baseline",
        "candidate_label": "candidate",
        "timed_trials": True,
        "gpu_uuid": manifest["gpu_uuid"],
        "max_clock_drift": 0.10,
        **{k: cfg[k] for k in ("pairs", "seed", "cooldown_seconds", "allow_identical")},
    }
    if any(run.get(k) != v or type(run[k]) is not type(v) for k, v in required.items()):
        raise ValueError("paired settings disagree with dispatch")
    binaries = run["binaries"]
    if (
        set(binaries) != {"baseline", "candidate"}
        or not all(re.fullmatch("[a-f0-9]{64}", h) for h in binaries.values())
        or (not cfg["allow_identical"] and len(set(binaries.values())) != 2)
    ):
        raise ValueError("invalid paired binaries")
    report, table = replay(root / "logs/paired", run)
    saved = _loads_strict(read("logs/paired-report.json"))
    if (
        json.dumps(report, sort_keys=True, allow_nan=False)
        != json.dumps(saved, sort_keys=True, allow_nan=False)
        or report["verdict"] != results["status"]
        or report["telemetry"] != results.get("telemetry")
        or report["telemetry"]["uuids"] != [manifest["gpu_uuid"]]
        or read("default.csv") != table
    ):
        raise ValueError("paired replay disagrees with reported results")


def _check_duration(row):
    duration = row.get("duration_seconds")
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("invalid duration_seconds")


def _verify_smoke(root, check):
    from kaggle_worker import parse_cargo_test_counts

    name = check["name"]
    for field in ("passed", "failed", "ignored"):
        count = check.get(field)
        if type(count) is not int or count < 0:
            raise ValueError(f"invalid {field} count for {name}")
    if not check["passed"]:
        raise ValueError(f"cargo_test check {name} ran zero tests")
    if check["failed"]:
        raise ValueError(f"cargo_test check {name} reported failures")
    log = root / "logs" / f"{name}.log"
    if not log.is_file():
        raise ValueError(f"missing cargo test log for {name}")
    counts = parse_cargo_test_counts(log.read_text(encoding="utf-8"))
    if any(check[k] != v for k, v in counts.items()):
        raise ValueError(f"cargo test log disagrees with counts for {name}")


def verify_output_dir(root: Path, cfg: dict) -> dict:
    """Strictly verify downloaded untrusted Kaggle output bundle."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"output root must be a real directory: {root}")

    # The CLI preserves /kaggle/working/out as a subdirectory. Also accept
    # a directly supplied bundle, without ignoring siblings outside out/.
    if (root / "out").is_dir():
        if (root / "out").is_symlink() or set(root.iterdir()) != {root / "out"}:
            raise ValueError("unexpected sibling or symlink at output root")
        root = root / "out"

    actual_files: set[str] = set()
    total_bytes = 0
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            raise ValueError(f"unexpected symlink in output: {entry.relative_to(root)}")
        if entry.is_dir():
            continue
        if not entry.is_file():
            raise ValueError(f"non-regular file in output: {entry.relative_to(root)}")
        size = entry.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds size cap: {entry.relative_to(root)}")
        total_bytes += size
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError("total output exceeds size cap")
        rel = entry.relative_to(root).as_posix()
        actual_files.add(rel)
        if len(actual_files) > MAX_OUTPUT_FILES:
            raise ValueError("output exceeds file count cap")

    required_meta = {"SHA256SUMS", "manifest.json", "results.json"}
    if missing := required_meta - actual_files:
        raise ValueError(f"missing required output files: {sorted(missing)}")

    expected_hashes: dict[str, str] = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = SUM_LINE_RE.fullmatch(line)
        if not match:
            raise ValueError(f"malformed SHA256SUMS line: {line!r}")
        digest, raw_rel = match.groups()
        rel_path = _safe_relative_path(raw_rel)
        rel = rel_path.as_posix()
        if rel in expected_hashes:
            raise ValueError(f"duplicate entry in SHA256SUMS: {rel}")
        if rel == "SHA256SUMS":
            raise ValueError("SHA256SUMS must not list itself")
        expected_hashes[rel] = digest

    listed_plus_sums = set(expected_hashes) | {"SHA256SUMS"}
    if unlisted := actual_files - listed_plus_sums:
        raise ValueError(f"unlisted files in output: {sorted(unlisted)}")
    if missing_listed := set(expected_hashes) - actual_files:
        raise ValueError(
            f"files listed in SHA256SUMS missing: {sorted(missing_listed)}"
        )

    for rel, expected in sorted(expected_hashes.items()):
        actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch for {rel}")

    manifest = _loads_strict((root / "manifest.json").read_text(encoding="utf-8"))
    results = _loads_strict((root / "results.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(results, dict):
        raise TypeError("manifest.json and results.json must be JSON objects")
    if any(
        type(r.get("schema_version")) is not int or r["schema_version"] != 1
        for r in (manifest, results)
    ):
        raise ValueError("unsupported artifact schema_version")

    profile = cfg["profile"]
    if profile != "collect":
        if manifest.get("profile") != profile or results.get("profile") != profile:
            raise ValueError("profile mismatch in output artifacts")
        if manifest.get("candidate_sha") != cfg["candidate_sha"]:
            raise ValueError("candidate_sha mismatch in manifest")
        if manifest.get("baseline_sha") != cfg["baseline_sha"]:
            raise ValueError("baseline_sha mismatch in manifest")
        required_checks = PROFILES[profile]["required_checks"]
        min_gpus = PROFILES[profile]["min_gpus"]
    else:
        collected_profile = manifest.get("profile")
        if collected_profile not in PROFILES or collected_profile == "collect":
            raise ValueError(f"invalid collected profile: {collected_profile!r}")
        if results.get("profile") != collected_profile:
            raise ValueError("collected profile mismatch")
        for key in ("candidate_sha", "baseline_sha"):
            if cfg.get(key) and cfg[key] != manifest.get(key):
                raise ValueError(f"{key} mismatch in collected manifest")
        required_checks = PROFILES[collected_profile]["required_checks"]
        min_gpus = PROFILES[collected_profile]["min_gpus"]

    gpu_name = str(manifest.get("gpu_name", ""))
    if gpu_name not in ("Tesla T4", "NVIDIA Tesla T4"):
        raise ValueError(f"expected Tesla T4 hardware, observed {gpu_name!r}")
    if manifest.get("compute_capability") != [7, 5]:
        raise ValueError(
            f"expected compute_capability [7, 5], observed {manifest.get('compute_capability')!r}"
        )
    if type(manifest.get("gpu_count")) is not int or manifest["gpu_count"] < min_gpus:
        raise ValueError(f"expected at least {min_gpus} T4 GPU(s)")
    if manifest.get("nvrtc") != [12, 8]:
        raise ValueError(f"expected NVRTC [12, 8], observed {manifest.get('nvrtc')!r}")
    cublas = manifest.get("cublas_major")
    if type(cublas) is not int or cublas != 1208:
        raise ValueError(f"expected cuBLAS 1208x, observed {cublas!r}")

    status = results.get("status")
    if status not in VALID_VERDICTS:
        raise ValueError(f"invalid results status: {status!r}")
    _check_duration(results)
    expected_kind = {"smoke": "cargo_test", "perf": "benchmark"}.get(
        manifest["profile"], "script"
    )
    checks = results.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("results.checks must be a non-empty list")
    seen_names: set[str] = set()
    for check in checks:
        if not isinstance(check, dict) or not check.get("name"):
            raise ValueError("invalid check entry")
        name = check["name"]
        if name not in required_checks or name in seen_names:
            raise ValueError(f"unexpected or duplicate check: {name!r}")
        seen_names.add(name)
        _check_duration(check)
        cstatus = check.get("status")
        if cstatus not in VALID_VERDICTS:
            raise ValueError(f"invalid check status for {name}: {cstatus!r}")
        if cstatus == "PASS":
            if check.get("kind") != expected_kind:
                raise ValueError(f"unexpected kind for {name}")
            if expected_kind == "cargo_test":
                _verify_smoke(root, check)

    if status == "PASS":
        if missing_checks := set(required_checks) - seen_names:
            raise ValueError(f"missing required checks: {sorted(missing_checks)}")
        if any(check["status"] != "PASS" for check in checks):
            raise ValueError("results.status is PASS but a check did not pass")

    if manifest["profile"] == "perf" and status in ("PASS", "INCONCLUSIVE"):
        if (
            any(check["status"] != status for check in checks)
            or set(required_checks) != seen_names
        ):
            raise ValueError("perf checks disagree with results")
        _verify_perf(root, cfg, manifest, results)

    summary = _render_summary(manifest, results, len(expected_hashes))
    exit_code = 0 if status == "PASS" else 2 if status == "INCONCLUSIVE" else 1
    return {
        "status": status,
        "exit_code": exit_code,
        "summary_markdown": summary,
        "verified_files": len(expected_hashes),
        "manifest": manifest,
        "results": results,
    }


def _collect_outputs(slug: str, version: int | None, out_dir: Path) -> None:
    target = f"{slug}/{version}" if version else slug
    out_dir.mkdir(parents=True, exist_ok=True)
    rc, out, err = _run_kaggle(
        [
            "kernels",
            "output",
            target,
            "--file-pattern",
            r"^out/",
            "-p",
            str(out_dir),
            "-o",
            "-q",
            "--page-size",
            "200",
        ],
        timeout=300,
    )
    if rc != 0:
        raise RuntimeError(
            f"kaggle kernels output failed (exit {rc}): {redact_secrets((out + err).strip())}"
        )


def _fetch_logs(slug: str, version: int | None) -> str:
    target = f"{slug}/{version}" if version else slug
    rc, out, err = _run_kaggle(["kernels", "logs", target], timeout=120)
    text = out if rc == 0 else f"failed to fetch logs: {out}\n{err}"
    return redact_secrets(text[-32768:])


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--profile", required=True)
    p_val.add_argument("--candidate-sha", default="")
    p_val.add_argument("--baseline-sha", default="")
    p_val.add_argument("--kernel-slug", required=True)
    p_val.add_argument("--pairs", type=int, default=6)
    p_val.add_argument("--cooldown-seconds", type=float, default=10.0)
    p_val.add_argument("--allow-identical", action="store_true")
    p_val.add_argument("--kernel-version", type=int, default=None)
    p_val.add_argument("--repository", default=DEFAULT_REPO)
    p_val.add_argument("--verify-github", action="store_true")
    p_val.add_argument("--output", type=Path, required=True)

    p_run = sub.add_parser("execute")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--config", type=Path, required=True)
    p_ver.add_argument("--input", type=Path, required=True)
    p_ver.add_argument("--summary", type=Path, default=None)
    p_ver.add_argument("--report", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        cfg = validate_config(
            profile=args.profile,
            candidate_sha=args.candidate_sha,
            baseline_sha=args.baseline_sha,
            kernel_slug=args.kernel_slug,
            pairs=args.pairs,
            cooldown_seconds=args.cooldown_seconds,
            allow_identical=args.allow_identical,
            kernel_version=args.kernel_version,
            repository=args.repository,
        )
        if args.verify_github and cfg["profile"] != "collect":
            token = os.environ.get("GITHUB_TOKEN") or None
            verify_sha_in_repo(cfg["repository"], cfg["candidate_sha"], token=token)
            if cfg["baseline_sha"]:
                verify_sha_in_repo(cfg["repository"], cfg["baseline_sha"], token=token)
        _write_json(args.output, cfg)
        print(json.dumps(cfg, allow_nan=False))
        return 0

    if args.cmd == "execute":
        cfg = _loads_strict(args.config.read_text(encoding="utf-8"))
        slug = cfg["kernel_slug"]
        if cfg["profile"] == "collect":
            _collect_outputs(slug, cfg.get("kernel_version"), args.output)
            return 0

        rc, out, err = _run_kaggle(["kernels", "status", slug], timeout=60)
        check_idle_status(returncode=rc, stdout=out, stderr=err)

        with tempfile.TemporaryDirectory(prefix="vulk-kaggle-bundle-") as tmp:
            bundle = render_bundle(cfg, Path(tmp))
            push_rc, push_out, push_err = _run_kaggle(
                [
                    "kernels",
                    "push",
                    "-p",
                    str(bundle),
                    "-t",
                    str(cfg["api_timeout"]),
                    "--accelerator",
                    ACCELERATOR,
                ],
                timeout=120,
            )
            if push_rc != 0:
                raise RuntimeError(
                    f"kaggle kernels push failed (exit {push_rc}): "
                    f"{redact_secrets((push_out + push_err).strip())}"
                )
            print(redact_secrets(push_out.strip()), flush=True)
            version_match = re.search(
                r"^Kernel version (\d+) successfully pushed\.", push_out, re.MULTILINE
            )
            if not version_match:
                raise RuntimeError("Kaggle did not confirm a pushed version")
            version = int(version_match[1])

        outcome = poll_kernel(
            f"{slug}/{version}",
            queue_timeout=cfg["queue_timeout"],
            exec_timeout=cfg["api_timeout"],
        )
        print(json.dumps(outcome, allow_nan=False), flush=True)
        if outcome["status"] != "COMPLETE":
            logs = _fetch_logs(slug, version)
            print(f"::group::Kaggle logs ({outcome['status']})\n{logs}\n::endgroup::")
            return 1
        _collect_outputs(slug, version, args.output)
        return 0

    if args.cmd == "verify":
        cfg = _loads_strict(args.config.read_text(encoding="utf-8"))
        verdict = verify_output_dir(args.input, cfg)
        if args.summary:
            with args.summary.open("a", encoding="utf-8") as f:
                f.write(verdict["summary_markdown"])
        if args.report:
            _write_json(
                args.report,
                {
                    "status": verdict["status"],
                    "exit_code": verdict["exit_code"],
                    "verified_files": verdict["verified_files"],
                    "manifest": verdict["manifest"],
                    "results": verdict["results"],
                },
            )
        print(verdict["summary_markdown"])
        if verdict["status"] == "INCONCLUSIVE":
            print(
                "::warning::Kaggle T4 perf run marked INCONCLUSIVE due to hardware clock/power drift."
            )
        return verdict["exit_code"]

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
