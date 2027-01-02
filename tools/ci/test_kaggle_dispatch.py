"""Offline unit tests for Kaggle T4 dispatcher, worker helpers, and output verifier."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kaggle_dispatch as dispatch
import kaggle_worker as worker

SHA_A = "a" * 40
SHA_B = "b" * 40
SLUG = "example-owner/vulk-rs-t4-ci"


SMOKE_LOGS = {
    f"logs/{name}.log": f"test result: ok. {count} passed; 0 failed; 0 ignored;\n"
    for count, name in enumerate(dispatch.PROFILES["smoke"]["required_checks"], 1)
}


def _write_bundle(root: Path, *, manifest=None, results=None, extra_files=None):
    root.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = {
            "schema_version": 1,
            "profile": "smoke",
            "candidate_sha": SHA_A,
            "baseline_sha": None,
            "gpu_name": "Tesla T4",
            "gpu_count": 1,
            "compute_capability": [7, 5],
            "nvrtc": [12, 8],
            "cublas_major": 1208,
            "driver_version": "580.178.04",
            "rustc_version": "rustc 1.100.0",
        }
    if results is None:
        results = {
            "schema_version": 1,
            "profile": "smoke",
            "status": "PASS",
            "duration_seconds": 12.5,
            "checks": [
                {
                    "name": "synthetic_prefill_and_failed_load",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 1,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 3.2,
                },
                {
                    "name": "cuda_compiler_tests",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 2,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 1.8,
                },
            ],
        }
    files = {
        **SMOKE_LOGS,
        "manifest.json": json.dumps(manifest, indent=2) + "\n",
        "results.json": json.dumps(results, indent=2) + "\n",
    }
    if extra_files:
        files.update(extra_files)
    sums = []
    for rel, content in sorted(files.items()):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode() if isinstance(content, str) else content
        dest.write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def test_validate_config_enforces_strict_sha_slug_and_perf_rules():
    cfg = dispatch.validate_config(
        profile="smoke",
        candidate_sha=SHA_A,
        baseline_sha="",
        kernel_slug=SLUG,
        pairs=6,
        cooldown_seconds=10,
        allow_identical=False,
        kernel_version=None,
    )
    assert cfg["profile"] == "smoke"
    assert cfg["candidate_sha"] == SHA_A
    assert cfg["baseline_sha"] is None
    assert cfg["api_timeout"] == 1500
    assert cfg["internal_timeout"] == 1200

    perf = dispatch.validate_config(
        profile="perf",
        candidate_sha=SHA_B,
        baseline_sha=SHA_A,
        kernel_slug=SLUG,
        pairs=6,
        cooldown_seconds=15,
        allow_identical=False,
        kernel_version=None,
    )
    assert perf["baseline_sha"] == SHA_A
    assert perf["pairs"] == 6

    for bad_sha in ("main", "a" * 39, "A" * 40, f"{SHA_A};rm -rf /", f"{SHA_A}\n"):
        with pytest.raises(ValueError, match="SHA"):
            dispatch.validate_config(
                profile="smoke",
                candidate_sha=bad_sha,
                baseline_sha="",
                kernel_slug=SLUG,
                pairs=6,
                cooldown_seconds=10,
                allow_identical=False,
                kernel_version=None,
            )

    for bad_slug in ("owner", "../evil/slug", "owner/a/b", "owner/bad slug", ""):
        with pytest.raises(ValueError, match="slug"):
            dispatch.validate_config(
                profile="smoke",
                candidate_sha=SHA_A,
                baseline_sha="",
                kernel_slug=bad_slug,
                pairs=6,
                cooldown_seconds=10,
                allow_identical=False,
                kernel_version=None,
            )

    with pytest.raises(ValueError, match="baseline_sha"):
        dispatch.validate_config(
            profile="perf",
            candidate_sha=SHA_A,
            baseline_sha="",
            kernel_slug=SLUG,
            pairs=6,
            cooldown_seconds=10,
            allow_identical=False,
            kernel_version=None,
        )

    with pytest.raises(ValueError, match="identical"):
        dispatch.validate_config(
            profile="perf",
            candidate_sha=SHA_A,
            baseline_sha=SHA_A,
            kernel_slug=SLUG,
            pairs=6,
            cooldown_seconds=10,
            allow_identical=False,
            kernel_version=None,
        )

    aa = dispatch.validate_config(
        profile="perf",
        candidate_sha=SHA_A,
        baseline_sha=SHA_A,
        kernel_slug=SLUG,
        pairs=4,
        cooldown_seconds=10,
        allow_identical=True,
        kernel_version=None,
    )
    assert aa["allow_identical"] is True

    with pytest.raises(ValueError, match="even"):
        dispatch.validate_config(
            profile="perf",
            candidate_sha=SHA_B,
            baseline_sha=SHA_A,
            kernel_slug=SLUG,
            pairs=5,
            cooldown_seconds=10,
            allow_identical=False,
            kernel_version=None,
        )


def test_render_bundle_sets_t4_metadata_and_compiles_cleanly(tmp_path: Path):
    cfg = dispatch.validate_config(
        profile="correctness",
        candidate_sha=SHA_A,
        baseline_sha="",
        kernel_slug=SLUG,
        pairs=6,
        cooldown_seconds=10,
        allow_identical=False,
        kernel_version=None,
    )
    bundle = dispatch.render_bundle(cfg, tmp_path / "bundle")
    meta = json.loads((bundle / "kernel-metadata.json").read_text())
    assert meta["id"] == SLUG
    assert meta["code_file"] == "kaggle_worker.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == []
    assert meta["competition_sources"] == []
    assert meta["kernel_sources"] == []

    script = (bundle / "kaggle_worker.py").read_text()
    compile(script, "kaggle_worker.py", "exec")
    assert "EMBEDDED_CONFIG = None" not in script
    assert "KAGGLE_API_TOKEN" not in script

    bad_cfg = {**cfg, "kaggle_api_token": "should-fail"}
    with pytest.raises(ValueError, match="secret"):
        dispatch.render_bundle(bad_cfg, tmp_path / "bad")


def test_parse_status_and_preflight_orphan_guard():
    status, msg = dispatch.parse_status_output(
        f'{SLUG} has status "KernelWorkerStatus.COMPLETE"\n'
    )
    assert status == "COMPLETE"
    assert msg == ""

    status, msg = dispatch.parse_status_output(
        f'{SLUG} has status "KernelWorkerStatus.ERROR"\nFailure message: "OOM killed"\n'
    )
    assert status == "ERROR"
    assert msg == "OOM killed"

    with pytest.raises(ValueError, match="unrecognized"):
        dispatch.parse_status_output("unexpected output from CLI")

    for active in ("QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEW_SCRIPT"):
        with pytest.raises(RuntimeError, match="active"):
            dispatch.check_idle_status(
                returncode=0,
                stdout=f'{SLUG} has status "KernelWorkerStatus.{active}"\n',
                stderr="",
            )

    for idle in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
        dispatch.check_idle_status(
            returncode=0,
            stdout=f'{SLUG} has status "KernelWorkerStatus.{idle}"\n',
            stderr="",
        )

    # First-ever kernel push returns 404 / not found before slug exists.
    dispatch.check_idle_status(
        returncode=1, stdout="", stderr="404 Client Error: Not Found"
    )

    # Auth failures must never be mistaken for idle.
    with pytest.raises(RuntimeError, match="preflight"):
        dispatch.check_idle_status(returncode=1, stdout="", stderr="401 Unauthorized")


def test_poll_kernel_transitions_and_timeouts():
    responses = iter(
        [
            (0, f'{SLUG} has status "KernelWorkerStatus.QUEUED"\n', ""),
            (0, f'{SLUG} has status "KernelWorkerStatus.RUNNING"\n', ""),
            (0, f'{SLUG} has status "KernelWorkerStatus.COMPLETE"\n', ""),
        ]
    )
    clock = [0.0]

    def fake_run(_):
        return next(responses)

    def fake_sleep(seconds):
        clock[0] += seconds

    outcome = dispatch.poll_kernel(
        SLUG,
        run_status=fake_run,
        monotonic=lambda: clock[0],
        sleep=fake_sleep,
        queue_timeout=120,
        exec_timeout=600,
        initial_interval=10,
        max_interval=30,
    )
    assert outcome["status"] == "COMPLETE"
    assert outcome["polls"] == 3

    # Queue stall aborts before exec timeout.
    clock[0] = 0.0
    stalled = dispatch.poll_kernel(
        SLUG,
        run_status=lambda _: (
            0,
            f'{SLUG} has status "KernelWorkerStatus.QUEUED"\n',
            "",
        ),
        monotonic=lambda: clock[0],
        sleep=fake_sleep,
        queue_timeout=25,
        exec_timeout=600,
        initial_interval=10,
        max_interval=10,
    )
    assert stalled["status"] == "QUEUE_TIMEOUT"

    # Transient errors recover within bounded retry budget.
    transient = iter(
        [
            (1, "", "503 Service Unavailable"),
            (0, f'{SLUG} has status "KernelWorkerStatus.COMPLETE"\n', ""),
        ]
    )
    recovered = dispatch.poll_kernel(
        SLUG,
        run_status=lambda _: next(transient),
        monotonic=lambda: clock[0],
        sleep=fake_sleep,
        queue_timeout=60,
        exec_timeout=60,
        initial_interval=1,
        max_interval=2,
    )
    assert recovered["status"] == "COMPLETE"


def test_verify_output_dir_valid_and_negative_controls(tmp_path: Path):
    cfg = dispatch.validate_config(
        profile="smoke",
        candidate_sha=SHA_A,
        baseline_sha="",
        kernel_slug=SLUG,
        pairs=6,
        cooldown_seconds=10,
        allow_identical=False,
        kernel_version=None,
    )
    good = tmp_path / "good"
    _write_bundle(
        good, extra_files={"logs/smoke.log": "ok <script>alert(1)</script>\n"}
    )
    verdict = dispatch.verify_output_dir(good, cfg)
    assert verdict["exit_code"] == 0
    assert verdict["status"] == "PASS"
    assert "<script>" not in verdict["summary_markdown"]

    # Checksum mismatch
    tampered = tmp_path / "tampered"
    _write_bundle(tampered)
    (tampered / "results.json").write_text(
        (tampered / "results.json").read_text() + " "
    )
    with pytest.raises(ValueError, match="checksum"):
        dispatch.verify_output_dir(tampered, cfg)

    # Extra unlisted file
    extra = tmp_path / "extra"
    _write_bundle(extra)
    (extra / "sneaky.txt").write_text("hi")
    with pytest.raises(ValueError, match="unlisted"):
        dispatch.verify_output_dir(extra, cfg)

    # Traversal in SHA256SUMS
    traversal = tmp_path / "traversal"
    _write_bundle(traversal)
    (traversal / "SHA256SUMS").write_text(f"{'0' * 64}  ../outside\n")
    with pytest.raises(ValueError, match="unsafe path"):
        dispatch.verify_output_dir(traversal, cfg)

    # Symlink rejection
    linked = tmp_path / "symlink"
    _write_bundle(linked)
    (linked / "bad-link").symlink_to(good / "manifest.json")
    with pytest.raises(ValueError, match="symlink"):
        dispatch.verify_output_dir(linked, cfg)

    # NaN rejection
    nan_dir = tmp_path / "nan"
    _write_bundle(nan_dir)
    raw = (nan_dir / "results.json").read_text().replace("12.5", "NaN")
    (nan_dir / "results.json").write_text(raw)
    checksum = hashlib.sha256(raw.encode()).hexdigest()
    sums = (nan_dir / "SHA256SUMS").read_text().splitlines()
    sums = [
        f"{checksum}  results.json" if s.endswith("results.json") else s for s in sums
    ]
    (nan_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        dispatch.verify_output_dir(nan_dir, cfg)

    # Wrong GPU (e.g., P100 fallback)
    wrong_gpu = tmp_path / "p100"
    _write_bundle(
        wrong_gpu,
        manifest={
            "schema_version": 1,
            "profile": "smoke",
            "candidate_sha": SHA_A,
            "baseline_sha": None,
            "gpu_name": "Tesla P100-PCIE-16GB",
            "gpu_count": 1,
            "compute_capability": [6, 0],
            "nvrtc": [12, 8],
            "cublas_major": 1208,
            "driver_version": "580.178.04",
            "rustc_version": "rustc 1.100.0",
        },
    )
    with pytest.raises(ValueError, match="T4|compute"):
        dispatch.verify_output_dir(wrong_gpu, cfg)

    # Zero tests executed must fail even if status claims PASS
    zero_tests = tmp_path / "zero"
    _write_bundle(
        zero_tests,
        results={
            "schema_version": 1,
            "profile": "smoke",
            "status": "PASS",
            "duration_seconds": 1.0,
            "checks": [
                {
                    "name": "synthetic_prefill_and_failed_load",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 0,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 0.1,
                },
                {
                    "name": "cuda_compiler_tests",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 2,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 0.1,
                },
            ],
        },
    )
    with pytest.raises(ValueError, match="zero tests"):
        dispatch.verify_output_dir(zero_tests, cfg)

    # INCONCLUSIVE maps cleanly to exit code 2
    inconclusive = tmp_path / "inconclusive"
    _write_bundle(
        inconclusive,
        results={
            "schema_version": 1,
            "profile": "smoke",
            "status": "INCONCLUSIVE",
            "duration_seconds": 5.0,
            "checks": [
                {
                    "name": "synthetic_prefill_and_failed_load",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 1,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 2.0,
                },
                {
                    "name": "cuda_compiler_tests",
                    "kind": "cargo_test",
                    "status": "PASS",
                    "passed": 2,
                    "failed": 0,
                    "ignored": 0,
                    "duration_seconds": 1.0,
                },
            ],
        },
    )
    verdict_inc = dispatch.verify_output_dir(inconclusive, cfg)
    assert verdict_inc["exit_code"] == 2
    assert verdict_inc["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "target,key,value",
    [
        ("manifest", "schema_version", True),
        ("manifest", "gpu_count", True),
        ("manifest", "cublas_major", None),
        ("results", "duration_seconds", False),
        ("check", "kind", "script"),
        ("check", "passed", True),
        ("check", "failed", False),
        ("check", "passed", 2),
        ("check", "ignored", -1),
        ("check", "duration_seconds", -1),
        ("check", "duplicate", None),
        ("check", "name", "unrequested"),
        ("check", "missing_log", None),
    ],
)
def test_smoke_evidence(tmp_path, monkeypatch, target, key, value):
    cfg = dispatch.validate_config(
        profile="collect", candidate_sha="", baseline_sha="", kernel_slug=SLUG
    )
    _write_bundle(tmp_path)
    verified = dispatch.verify_output_dir(tmp_path, cfg)
    manifest, results = verified["manifest"], verified["results"]
    checks = results["checks"]
    if key == "duplicate":
        checks.append(checks[0].copy())
    elif key == "missing_log":
        monkeypatch.delitem(SMOKE_LOGS, f"logs/{checks[0]['name']}.log")
        (tmp_path / f"logs/{checks[0]['name']}.log").unlink()
    else:
        row = {"manifest": manifest, "results": results, "check": checks[0]}[target]
        row[key] = value
    _write_bundle(tmp_path, manifest=manifest, results=results)
    with pytest.raises(ValueError):
        dispatch.verify_output_dir(tmp_path, cfg)


def test_worker_helpers_and_roundtrip_bundle(tmp_path: Path):
    text = (
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 92 filtered out\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out\n"
    )
    assert worker.parse_cargo_test_counts(text) == {
        "passed": 3,
        "failed": 0,
        "ignored": 0,
    }
    with pytest.raises(ValueError, match="no cargo test summary"):
        worker.parse_cargo_test_counts("compiling foo\n")

    gpus = worker.parse_gpu_inventory(
        "GPU-1, Tesla T4, 7.5, 580.178.04, 15360\n"
        "GPU-2, Tesla T4, 7.5, 580.178.04, 15360\n"
    )
    assert len(gpus) == 2
    assert gpus[0]["compute_capability"] == [7, 5]
    with pytest.raises(ValueError, match="Tesla T4"):
        worker.parse_gpu_inventory(
            "GPU-1, Tesla P100-PCIE-16GB, 6.0, 580.178.04, 16384\n"
        )

    redacted = dispatch.redact_secrets(
        "tok=KGAT_abcdef1234567890 KAGGLE_API_TOKEN=secretval hf_xyz987654321 ghp_1234567890abcdef"
    )
    assert "KGAT_abcdef" not in redacted
    assert "secretval" not in redacted
    assert "hf_xyz987" not in redacted
    assert "ghp_123456" not in redacted

    assert worker.read_rust_channel(Path(__file__).resolve().parents[2]) == "1.100.0"

    for profile in ("smoke", "correctness", "dual", "perf", "quant-kv", "sanitize"):
        spec = dispatch.PROFILES[profile]
        assert spec["internal_timeout"] < spec["api_timeout"]
        assert spec["required_checks"]

    out_dir = tmp_path / "out"
    manifest = {
        "schema_version": 1,
        "profile": "smoke",
        "candidate_sha": SHA_A,
        "baseline_sha": None,
        "gpu_name": "Tesla T4",
        "gpu_count": 1,
        "compute_capability": [7, 5],
        "nvrtc": [12, 8],
        "cublas_major": 1208,
        "driver_version": "580.178.04",
        "rustc_version": "rustc 1.100.0",
    }
    results = {
        "schema_version": 1,
        "profile": "smoke",
        "status": "PASS",
        "duration_seconds": 10.0,
        "checks": [
            {
                "name": "synthetic_prefill_and_failed_load",
                "kind": "cargo_test",
                "status": "PASS",
                "passed": 1,
                "failed": 0,
                "ignored": 0,
                "duration_seconds": 2.0,
            },
            {
                "name": "cuda_compiler_tests",
                "kind": "cargo_test",
                "status": "PASS",
                "passed": 2,
                "failed": 0,
                "ignored": 0,
                "duration_seconds": 1.0,
            },
        ],
    }
    worker.write_outputs_with_checksums(out_dir, manifest, results, SMOKE_LOGS)
    cfg = dispatch.validate_config(
        profile="smoke",
        candidate_sha=SHA_A,
        baseline_sha="",
        kernel_slug=SLUG,
        pairs=6,
        cooldown_seconds=10,
        allow_identical=False,
        kernel_version=None,
    )
    assert dispatch.verify_output_dir(out_dir, cfg)["status"] == "PASS"


def test_cli_validate_and_verify_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "cfg.json"
    summary_path = tmp_path / "summary.md"
    report_path = tmp_path / "report.json"
    out_dir = tmp_path / "bundle-out"
    assert (
        dispatch.main(
            [
                "validate",
                "--profile",
                "smoke",
                "--candidate-sha",
                SHA_A,
                "--kernel-slug",
                SLUG,
                "--output",
                str(cfg_path),
            ]
        )
        == 0
    )
    _write_bundle(out_dir)
    assert (
        dispatch.main(
            [
                "verify",
                "--config",
                str(cfg_path),
                "--input",
                str(out_dir),
                "--summary",
                str(summary_path),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    assert "PASS" in summary_path.read_text(encoding="utf-8")
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "PASS"
