"""Offline perf contract from paired logs through the Actions verifier."""

import io
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import kaggle_dispatch as dispatch
import kaggle_worker as worker
import paired
from paired_windows import timed_trials

SLUG = "example-owner/test-perf"
START = 1_800_000_000_000_000_000


def _trial_log(begin, *, drift=False, wrong_id=False, slow=False):
    lines, samples = [], []
    at = begin
    for name in ("0.5B", "3B", "SmolLM2"):
        for batch in (1, 8, 32):
            for trial in range(1, 6):
                # A single skewed trial is invisible in both pooled distributions.
                first = name == "0.5B" and batch == trial == 1
                row = {
                    "model": name,
                    "batch": batch,
                    "trial": trial,
                    "start_ns": at,
                    "elapsed_ns": 100_000_000,
                    "ids": [[7 + int(first and wrong_id)] * 12] * batch,
                    "first_ns": [
                        batch * 1_000_000 + (60_000 if slow and batch == 1 else 0)
                    ]
                    * batch,
                    "itl_ns": [100_000] * (11 * batch),
                }
                lines.append("vulk_trial " + json.dumps(row))
                # This sample precedes the timer and must never influence the clock gate.
                for ms in (-10, 10, 30, 50, 70, 90):
                    mhz = 900 if drift and first else 1200
                    if ms < 0:
                        mhz = 300
                    stamp = datetime.fromtimestamp((at + ms * 1_000_000) / 1e9, UTC)
                    samples.append(
                        f"{stamp:%Y/%m/%d %H:%M:%S.%f}, GPU-A,Tesla T4,580,{mhz},5001,67,60,70,99,2048"
                    )
                at += 120_000_000
            lines.append(
                f"precision {name} fp16 batch={batch} median={batch * 120}.00 IDs/s"
            )
        lines.append(f"summary {name} fp16 rolling p95 first=Some(50ms) ITL=Some(1ms)")
    return "\n".join(lines) + "\n", "\n".join(samples) + "\n"


def test_measured_windows_require_continuous_ordered_coverage():
    log, clocks = _trial_log(START)
    samples = paired.parse_gpu_telemetry(paired.TELEMETRY_QUERY + "\n" + clocks)
    inv = {"started_ns": START - 1, "finished_ns": START + 6_000_000_000}
    lines = log.splitlines()
    trials = timed_trials(lines, samples, inv)
    assert len(trials) == 45
    assert len(trials["3B", 32, 5][1]) == 5
    # Leading gap, interior gap, trailing gap and repeated timestamps.
    for bad in (
        samples[4:],
        samples[:2] + samples[5:],
        samples[:-3],
        [samples[0], *samples],
    ):
        with pytest.raises(ValueError, match="coverage|timestamps"):
            timed_trials(lines, bad, inv)
    for bad in (lines[1:], [lines[1], *lines[1:]], [lines[0], *lines]):
        with pytest.raises(ValueError, match="trial"):
            timed_trials(bad, samples, inv)
    for key, value in (
        ("elapsed_ns", 0),
        ("itl_ns", []),
        ("first_ns", [0]),
        ("ids", [[True] * 12]),
    ):
        changed = json.loads(lines[0].split(" ", 1)[1])
        changed[key] = value
        with pytest.raises(ValueError):
            timed_trials(
                ["vulk_trial " + json.dumps(changed), *lines[1:]], samples, inv
            )


def _exercise(tmp_path, monkeypatch, case):
    cfg = dispatch.validate_config(
        profile="perf",
        candidate_sha="a" * 64,
        baseline_sha="b" * 64,
        kernel_slug=SLUG,
        pairs=4,
        cooldown_seconds=0,
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    script = dispatch.render_bundle(cfg, tmp_path / "bundle") / "kaggle_worker.py"
    assert "KAGGLE_API_TOKEN" not in script.read_text()
    env = runpy.run_path(str(script))
    assert env["EMBEDDED_CONFIG"] == cfg
    assert sorted(env["PERF_SOURCES"]) == [
        "compare_results.py",
        "paired.py",
        "paired_latency.rs",
        "paired_windows.py",
    ]
    index = 0
    order = [
        p
        for ab in paired.build_schedule("baseline", "candidate", 4, seed=921)
        for p in ab
    ]
    ticks = iter(
        START + 8_000_000_000 * i + delta
        for i in range(8)
        for delta in (0, 6_000_000_000)
    )
    monkeypatch.setattr(
        paired, "time", SimpleNamespace(time_ns=lambda: next(ticks), time=lambda: 0)
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A")

    class Monitor:
        def __init__(self, cmd, stdout, env):
            assert cmd[-2:] == ["-lms", "10"] and env["TZ"] == "UTC"
            self.file = stdout
            state["monitor"] = self

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self):
            return 0

    state = {}

    def fake_run(cmd, stdout, stderr, check):
        nonlocal index
        cand = order[index] == "candidate"
        assert Path(cmd[0]).parent.name == ("repo" if cand else "base")
        log, samples = _trial_log(
            START + index * 8_000_000_000,
            drift=case == "drift" and cand,
            wrong_id=case == "ids" and cand,
            slow=case == "b1" and cand,
        )
        state["monitor"].file.write(samples)
        stdout.write(log)
        index += 1

    monkeypatch.setattr(
        paired, "subprocess", SimpleNamespace(Popen=Monitor, run=fake_run, STDOUT=-2)
    )

    def prepare(dest):
        (dest / "tests").mkdir(parents=True)
        (dest / "src").mkdir()
        (dest / "src/engine.rs").write_text("")

    prepare(repo)

    def run(cmd, cwd, **kw):
        if cmd[0] == "cargo":
            binary = cwd / "bench"
            binary.write_bytes(cwd.name.encode())
            return 0, json.dumps(
                {
                    "reason": "compiler-artifact",
                    "target": {"name": "paired_latency"},
                    "executable": str(binary),
                }
            )
        assert "--timed-trials" in cmd
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-A"
        rc = paired.run(
            SimpleNamespace(
                baseline=Path(cmd[2]),
                candidate=Path(cmd[3]),
                output=Path(cmd[4]),
                baseline_label="baseline",
                candidate_label="candidate",
                pairs=4,
                timed_trials=True,
                seed=921,
            )
        )
        return (1 if case == "bad_exit" else rc), "synthetic offline run"

    monkeypatch.setattr(worker, "PERF_SOURCES", env["PERF_SOURCES"])
    monkeypatch.setattr(
        worker, "_fetch_repo", lambda url, sha, dst, deadline: prepare(dst)
    )
    monkeypatch.setattr(worker, "_run", run)
    checks, logs, overall, telemetry = worker._execute_profile(
        cfg, repo, tmp_path, Path("python"), {"CUDA_VISIBLE_DEVICES": "GPU-A"}, 100
    )
    assert index == 8
    manifest = {
        **cfg,
        "gpu_name": "Tesla T4",
        "gpu_count": 1,
        "gpu_uuid": "GPU-A",
        "compute_capability": [7, 5],
        "nvrtc": [12, 8],
        "cublas_major": 1208,
    }
    results = {
        "schema_version": 1,
        "profile": "perf",
        "status": overall,
        "duration_seconds": 6.5,
        "checks": checks,
        "telemetry": telemetry,
    }
    raw = tmp_path / "raw"
    worker.write_outputs_with_checksums(raw / "out", manifest, results, logs)
    return cfg, raw, dispatch.verify_output_dir(raw, cfg)


@pytest.mark.parametrize(
    "case,status",
    [
        ("steady", "PASS"),
        ("drift", "INCONCLUSIVE"),
        ("ids", "INVALID"),
        ("bad_exit", "FAIL"),
        ("b1", "FAIL"),
    ],
)
def test_perf_round_trip(tmp_path, monkeypatch, case, status):
    cfg, raw, verdict = _exercise(tmp_path, monkeypatch, case)
    assert verdict["status"] == status
    assert verdict["exit_code"] == {"PASS": 0, "INCONCLUSIVE": 2}.get(status, 1)
    telemetry = verdict["results"]["telemetry"]
    if case == "ids":
        assert "output ID mismatch" in telemetry["reason"]
        return
    assert telemetry["clock_drift_ratio"] == 0
    assert telemetry["worst_clock_drift_ratio"] == (0.25 if case == "drift" else 0)
    first = telemetry["pairs"][0]
    assert len(first["trials"]) == 45
    assert first["trials"][0]["baseline_samples"] == 5
    by_batch = first["batch_latency"]["baseline"]["3B"]
    assert [by_batch[str(n)]["p95_first_ms"] for n in (1, 8, 32)] == [1, 8, 32]
    assert by_batch["1"]["p95_itl_ms"] == 0.1
    table = (raw / "out/default.csv").read_text().splitlines()
    assert len(table) == 25 and table[1].endswith(",50.0,1.0")
    if case == "b1":
        report = json.loads((raw / "out/logs/paired-report.json").read_text())
        assert sorted(report["regressions"]) == [
            [model, "p95_first_ms_b1"] for model in ("0.5B", "3B", "SmolLM2")
        ]
    if case == "drift":
        # The verifier must independently reject a re-checksummed false pass.
        bundle = raw / "out"
        r = verdict["results"]
        r["status"] = r["checks"][0]["status"] = "PASS"
        r["telemetry"]["status"] = "VALID"
        files = {
            p.relative_to(bundle).as_posix(): p.read_text()
            for p in bundle.rglob("*")
            if p.is_file()
            and p.name not in {"SHA256SUMS", "manifest.json", "results.json"}
        }
        worker.write_outputs_with_checksums(bundle, verdict["manifest"], r, files)
        with pytest.raises(ValueError, match="paired replay"):
            dispatch.verify_output_dir(raw, cfg)
    if case == "steady":
        collect = dispatch.validate_config(
            profile="collect", candidate_sha="", baseline_sha="", kernel_slug=SLUG
        )
        assert dispatch.verify_output_dir(raw, collect)["status"] == "PASS"
        collect["candidate_sha"] = "c" * 64
        with pytest.raises(ValueError, match="candidate_sha"):
            dispatch.verify_output_dir(raw, collect)
        (raw / "extra").write_text("unexpected")
        with pytest.raises(ValueError, match="sibling"):
            dispatch.verify_output_dir(raw, cfg)


def test_replay_requires_elapsed_cooldown(tmp_path, monkeypatch):
    _, raw, _ = _exercise(tmp_path, monkeypatch, "steady")
    logs = raw / "out/logs"
    run = json.loads((logs / "paired-manifest.json").read_text())
    # Each synthetic invocation lasts six seconds, starting eight seconds apart.
    run["cooldown_seconds"] = 2.0
    paired.replay(logs / "paired", run)
    run["cooldown_seconds"] = 2.001
    with pytest.raises(ValueError, match="cooldown"):
        paired.replay(logs / "paired", run)


def test_pinned_installer_refuses_wrong_checksum(tmp_path, monkeypatch):
    runs = []
    monkeypatch.setattr(worker.shutil, "which", lambda *a, **kw: None)
    monkeypatch.setattr(
        worker.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"unverified")
    )
    monkeypatch.setattr(worker, "_run", lambda *a, **kw: runs.append(a))
    with pytest.raises(RuntimeError, match="checksum"):
        worker._ensure_rust("1.100.0", {"PATH": str(tmp_path)}, 1)
    assert not runs


def test_cli_pins_pushed_version(tmp_path, monkeypatch):
    cfg = dispatch.validate_config(
        profile="smoke", candidate_sha="a" * 64, baseline_sha="", kernel_slug=SLUG
    )
    f = tmp_path / "config.json"
    f.write_text(json.dumps(cfg))
    called = []

    def cli(cmd, **kwargs):
        called.append(cmd)
        action = cmd[1]
        assert action in ("push", "status", "output")
        if action == "push":
            return (
                0,
                "Kernel version 37 successfully pushed.  Please check progress at ...",
                "",
            )
        if action == "output":
            assert cmd[2] == SLUG + "/37" and "--file-pattern" in cmd
            return 0, "", ""
        return 0, 'example has status "KernelWorkerStatus.COMPLETE"', ""

    monkeypatch.setattr(dispatch, "_run_kaggle", cli)
    assert (
        dispatch.main(
            ["execute", "--config", str(f), "--output", str(tmp_path / "raw")]
        )
        == 0
    )
    assert [c[2] for c in called if c[1] == "status"] == [SLUG, SLUG + "/37"]


def test_aliased_headers_and_exact_clock_bound():
    def trace(sm):
        return paired.parse_gpu_telemetry(
            f"uuid, clocks.current.sm [MHz], memory.used [MiB]\nGPU-A, {sm}, 100\n"
        )

    phases = {"a": trace(1000), "b": trace(900)}
    assert paired.evaluate_telemetry(phases, "a", "b")["status"] == "VALID"
    phases["b"] = trace(899)
    assert paired.evaluate_telemetry(phases, "a", "b")["status"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="duplicate"):
        paired.parse_gpu_telemetry(
            "uuid, clocks.current.sm, clocks.sm, memory.used\nGPU-A, 900, 900, 12\n"
        )


def test_sha256_perf_and_mixed_formats():
    def validate(a, b):
        return dispatch.validate_config(
            profile="perf", baseline_sha=a, candidate_sha=b, kernel_slug=SLUG
        )

    assert validate("a" * 64, "b" * 64)["candidate_sha"] == "b" * 64
    for bad in (40, 41, 63, 65):
        with pytest.raises(ValueError):
            validate("a" * 64, "b" * bad)


@pytest.mark.parametrize("fmt", ["sha1", "sha256"])
def test_fetch_checks_out_requested_commit(tmp_path, fmt):
    import subprocess
    import time

    repo = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", f"--object-format={fmt}", repo], check=True)
    git = ["git", "-C", repo]
    for subject in ("selected", "newer"):
        subprocess.run(
            [
                *git,
                "-c",
                "user.name=ci",
                "-c",
                "user.email=ci@example.org",
                "commit",
                "-qm",
                subject,
                "--allow-empty",
            ],
            check=True,
        )
    sha = subprocess.check_output([*git, "rev-parse", "HEAD~1"], text=True).strip()
    dst = tmp_path / "copy"
    worker._fetch_repo(repo.as_uri(), sha, dst, time.monotonic() + 30)
    assert (
        subprocess.check_output(
            ["git", "-C", dst, "rev-parse", "HEAD"], text=True
        ).strip()
        == sha
    )


def test_fetch_refuses_wrong_checkout(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):
        return 0, "b" * 40 + "\n"

    monkeypatch.setattr(worker, "_run", fake_run)
    with pytest.raises(RuntimeError, match="checkout"):
        worker._fetch_repo("stub", "a" * 40, tmp_path / "repo", 10)


@pytest.mark.parametrize("text", ['{"v":1e999}', '{"v":0, "v":1}'])
def test_strict_artifact_json(text):
    with pytest.raises(ValueError):
        dispatch._loads_strict(text)


def test_worker_cli_preserves_inconclusive_artifacts(tmp_path, monkeypatch):
    # A completed notebook is needed to retrieve a failing test bundle.
    calls = []
    monkeypatch.setattr(worker, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(
        worker, "_run", lambda *a, **kw: (0, "GPU-A, Tesla T4, 7.5, 580, 15000\n")
    )
    monkeypatch.setattr(worker, "_fetch_repo", lambda *a: None)
    monkeypatch.setattr(worker, "read_rust_channel", lambda *a: "1.100.0")
    monkeypatch.setattr(worker, "_ensure_rust", lambda *a: "rustc")
    monkeypatch.setattr(worker, "_setup_venv", lambda *a: Path("python"))
    monkeypatch.setattr(worker, "_probe_cuda_versions", lambda *a: ([12, 8], 1208))
    monkeypatch.setattr(worker, "_cuda12_env", lambda *a: {})
    monkeypatch.setattr(worker, "_provision_models", lambda *a: None)

    def simulate(cfg, repo, root, py, env, deadline):
        calls.append(env["CUDA_VISIBLE_DEVICES"])
        return (
            [
                {
                    "name": "paired_default_latency",
                    "kind": "benchmark",
                    "status": "INCONCLUSIVE",
                }
            ],
            {"logs/raw.log": "kept"},
            "INCONCLUSIVE",
            None,
        )

    monkeypatch.setattr(worker, "_execute_profile", simulate)
    cfg = dispatch.validate_config(
        profile="perf", candidate_sha="a" * 64, baseline_sha="b" * 64, kernel_slug=SLUG
    )
    cfg["min_disk_gib"] = 0
    assert worker.run_worker(cfg) == 2
    assert calls == ["GPU-A"]
    assert (
        json.loads((tmp_path / "out/results.json").read_text())["status"]
        == "INCONCLUSIVE"
    )
    assert (tmp_path / "out/logs/raw.log").read_text() == "kept"
