"""Tests for counterbalanced paired benchmark execution and telemetry validation."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import paired
import pytest


def _sample_log(scale=1.0):
    lines = [
        f"precision {model} fp16 batch={b} median={100.0 * scale:.4f} IDs/s range=1..2"
        for model in ("0.5B", "3B", "SmolLM2")
        for b in (1, 8, 32)
    ]
    lines.extend(
        f"summary {model} fp16 load=1.0s rolling p95 first=Some({10.0 / scale:.4f}ms) ITL=Some({5.0 / scale:.4f}ms)"
        for model in ("0.5B", "3B", "SmolLM2")
    )
    return "\n".join(lines) + "\n"


def _gpu_csv(uuid, sm_clock, *, mem_mib=1024, power_limit="70.00"):
    header = (
        "timestamp, uuid, name, driver_version, clocks.sm, clocks.mem, "
        "temperature.gpu, power.draw, power.limit, utilization.gpu, memory.used"
    )
    rows = [
        f"2027/01/02 00:00:0{i}.000, {uuid}, Tesla T4, 580.178.04, {sm_clock}, 5001, 65, 55.0, {power_limit}, 98, {mem_mib}"
        for i in range(3)
    ]
    return "\n".join([header, *rows]) + "\n"


def test_build_schedule_is_balanced_and_deterministic():
    first = paired.build_schedule("base", "cand", 6, seed=921)
    second = paired.build_schedule("base", "cand", 6, seed=921)
    assert first == second
    assert len(first) == 6
    assert sum(order == ("base", "cand") for order in first) == 3
    assert sum(order == ("cand", "base") for order in first) == 3

    alternating = paired.build_schedule("9", "9.1", 5, seed=None)
    assert alternating == [
        ("9", "9.1"),
        ("9.1", "9"),
        ("9", "9.1"),
        ("9.1", "9"),
        ("9", "9.1"),
    ]
    with pytest.raises(ValueError, match="even"):
        paired.build_schedule("base", "cand", 5, seed=921)
    with pytest.raises(ValueError, match="distinct"):
        paired.build_schedule("same", "same", 4, seed=921)
    with pytest.raises(ValueError, match="at least three"):
        paired.build_schedule("base", "cand", 2, seed=921)


def test_parse_gpu_telemetry_handles_na_and_legacy_columns():
    text = (
        "timestamp, uuid, name, driver_version, clocks.sm, clocks.mem, "
        "temperature.gpu, power.draw, power.limit, utilization.gpu, memory.used\n"
        "2027/01/02 00:00:01.000, GPU-123, Tesla T4, 580.178.04, 1200, 5001, 64, 52.3, [N/A], 97, 1500\n"
        "2027/01/02 00:00:02.000, GPU-123, Tesla T4, 580.178.04, 1260, 5001, 66, 58.1, 70.00, 99, 1600\n"
    )
    samples = paired.parse_gpu_telemetry(text)
    assert len(samples) == 2
    assert samples[0]["uuid"] == "GPU-123"
    assert samples[0]["power_limit_w"] is None
    assert samples[1]["sm_mhz"] == 1260.0
    assert samples[1]["memory_mib"] == 1600.0

    with pytest.raises(ValueError, match="no telemetry"):
        paired.parse_gpu_telemetry(
            "timestamp, uuid, name, driver_version, clocks.sm, temperature.gpu, power.draw, utilization.gpu, memory.used\n"
        )


def test_evaluate_telemetry_flags_uuid_change_and_clock_drift():
    base_samples = paired.parse_gpu_telemetry(_gpu_csv("GPU-A", 1200, mem_mib=1000))
    cand_samples = paired.parse_gpu_telemetry(_gpu_csv("GPU-A", 1180, mem_mib=1020))
    ok = paired.evaluate_telemetry(
        {"base": base_samples, "cand": cand_samples},
        "base",
        "cand",
        max_clock_drift=0.10,
    )
    assert ok["status"] == "VALID"
    assert ok["uuids"] == ["GPU-A"]
    assert math.isclose(ok["clock_drift_ratio"], 20 / 1200)
    assert ok["vram_warning"] is False

    drift_samples = paired.parse_gpu_telemetry(_gpu_csv("GPU-A", 900, mem_mib=1200))
    inconclusive = paired.evaluate_telemetry(
        {"base": base_samples, "cand": drift_samples},
        "base",
        "cand",
        max_clock_drift=0.10,
    )
    assert inconclusive["status"] == "INCONCLUSIVE"
    assert inconclusive["vram_warning"] is True

    other_gpu = paired.parse_gpu_telemetry(_gpu_csv("GPU-B", 1200, mem_mib=1000))
    invalid = paired.evaluate_telemetry(
        {"base": base_samples, "cand": other_gpu},
        "base",
        "cand",
        max_clock_drift=0.10,
    )
    assert invalid["status"] == "INVALID"


def test_run_supports_allow_identical_and_writes_manifest(tmp_path: Path, monkeypatch):
    binary_a = tmp_path / "base-bin"
    binary_b = tmp_path / "cand-bin"
    binary_a.write_bytes(b"same-bytes")
    binary_b.write_bytes(b"same-bytes")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    args = SimpleNamespace(
        baseline=binary_a,
        candidate=binary_b,
        output=tmp_path / "out-reject",
        pairs=4,
        baseline_label="base",
        candidate_label="cand",
        seed=921,
        cooldown_seconds=0.0,
        max_clock_drift=0.10,
        allow_identical=False,
    )
    with pytest.raises(ValueError, match="identical binaries"):
        paired.run(args)

    class FakeMonitor:
        def __init__(self, stdout, uuid, sm_clock):
            self._stdout = stdout
            self._uuid = uuid
            self._sm_clock = sm_clock

        def poll(self):
            return None

        def terminate(self):
            self._stdout.write(_gpu_csv(self._uuid, self._sm_clock).split("\n", 1)[1])
            self._stdout.flush()

        def wait(self):
            return 0

    calls = []
    expected_phases = [
        phase
        for order in paired.build_schedule("base", "cand", 4, seed=921)
        for phase in order
    ]
    state = {"scale": 1.0, "clock_cand": 1200, "uuid_cand": "GPU-A"}

    def fake_popen(cmd, stdout, env):
        assert env["TZ"] == "UTC" and "noheader" in cmd[4]
        assert "clocks.mem" in cmd[3]
        is_cand = expected_phases[len(calls)] == "cand"
        clock = state["clock_cand"] if is_cand else 1200
        uuid = state["uuid_cand"] if is_cand else "GPU-A"
        return FakeMonitor(stdout, uuid, clock)

    def fake_run(cmd, stdout, stderr, check):
        if state.get("replace"):
            Path(cmd[0]).write_bytes(b"changed")
        calls.append(Path(cmd[0]).name)
        is_cand = Path(cmd[0]) == binary_b.resolve()
        stdout.write(_sample_log(state["scale"] if is_cand else 1.0))
        stdout.flush()

    monkeypatch.setattr(paired.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(paired.subprocess, "run", fake_run)
    monkeypatch.setattr(paired.time, "sleep", lambda _: None)

    args.output = tmp_path / "out-pass"
    args.allow_identical = True
    assert paired.run(args) == 0
    assert len(calls) == 8
    assert (args.output / "report.json").is_file()
    assert (args.output / "manifest.json").is_file()
    assert (args.output / "default.csv").is_file()

    # Regression yields exit code 1.
    state.update(scale=0.90, clock_cand=1200, uuid_cand="GPU-A")
    calls.clear()
    args.output = tmp_path / "out-reg"
    assert paired.run(args) == 1

    # Severe clock drift yields exit code 2 (INCONCLUSIVE).
    state.update(scale=1.0, clock_cand=800, uuid_cand="GPU-A")
    calls.clear()
    args.output = tmp_path / "out-clock"
    assert paired.run(args) == 2

    # Changed GPU UUID yields exit code 1 (INVALID).
    state.update(scale=1.0, clock_cand=1200, uuid_cand="GPU-B")
    calls.clear()
    args.output = tmp_path / "out-uuid"
    assert paired.run(args) == 1

    # Replacing a binary mid-run must preserve the initial plan but no verdict.
    state.update(replace=True, uuid_cand="GPU-A")
    calls.clear()
    args.output = tmp_path / "out-replaced"
    with pytest.raises(ValueError, match="binary changed"):
        paired.run(args)
    plan = json.loads((args.output / "manifest.json").read_text())
    assert [p for order in plan["schedule"] for p in order] == expected_phases
    assert len(calls) == 1 and not (args.output / "report.json").exists()


@pytest.mark.parametrize(
    "uuid, clock", [("", 1200), ("N/A", 1200), ("GPU-A", 0), ("GPU-A", "[N/A]")]
)
def test_bad_required_sample_is_not_dropped(uuid, clock):
    valid = _gpu_csv("GPU-A", 1200)
    bad = _gpu_csv(uuid, clock).splitlines()[1]
    with pytest.raises(ValueError):
        paired.parse_gpu_telemetry(valid + bad + "\n")


def test_opposing_clock_shifts_cannot_cancel(tmp_path, monkeypatch):
    # Both pooled medians are 1050. Each individual pair differs by 25%.
    args = SimpleNamespace(
        baseline=tmp_path / "base",
        candidate=tmp_path / "cand",
        baseline_label="base",
        candidate_label="cand",
        pairs=4,
        output=tmp_path / "out",
    )
    args.baseline.write_bytes(b"a")
    args.candidate.write_bytes(b"b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    samples = iter([1200, 900] * 4)

    class Monitor:
        def __init__(self, cmd, stdout, **kwargs):
            rows = _gpu_csv("GPU-A", next(samples)).splitlines()
            if any("noheader" in str(x) for x in cmd):
                rows = rows[1:]
            stdout.write("\n".join(rows) + "\n")

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self):
            return 0

    def fake_run(cmd, stdout, **kwargs):
        stdout.write(_sample_log())

    monkeypatch.setattr(paired.subprocess, "Popen", Monitor)
    monkeypatch.setattr(paired.subprocess, "run", fake_run)
    assert paired.run(args) == 2
    report = json.loads((args.output / "report.json").read_text())
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["telemetry"]["clock_drift_ratio"] == 0
    assert report["telemetry"]["worst_clock_drift_ratio"] == 0.25
    assert [p["pair"] for p in report["telemetry"]["pairs"]] == [1, 2, 3, 4]
