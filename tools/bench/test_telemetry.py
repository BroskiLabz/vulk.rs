from types import SimpleNamespace

import pytest
from telemetry import check_traces, monitor


class FakeNv:
    class NVMLError_NotSupported(Exception):
        pass

    NVML_CLOCK_SM = 0
    NVML_CLOCK_MEM = 1
    NVML_TEMPERATURE_GPU = 0

    def nvmlDeviceGetPowerUsage(self, d):
        return 65432

    def nvmlDeviceGetMemoryInfo(self, d):
        return SimpleNamespace(used=9876)

    def nvmlDeviceGetClockInfo(self, d, kind):
        return [960, 5001][kind]

    def nvmlDeviceGetTemperature(self, d, kind):
        return 76

    def nvmlDeviceGetUtilizationRates(self, d):
        return SimpleNamespace(gpu=98)

    def nvmlDeviceGetCurrentClocksEventReasons(self, d):
        return 4


def test_sample_columns_and_limits():
    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=456))
    with monitor(FakeNv(), 0, proc) as trace:
        pass
    assert trace["started_ns"] < trace["finished_ns"]
    assert trace["samples"][0][1:] == [9876, 456, 960, 76, 98]
    assert len(trace["samples"]) >= 2
    for key, value in [("power_w", 65.432), ("memory_mhz", 5001), ("clock_reasons", 4)]:
        assert trace[key] == [value] * len(trace["samples"])


def test_unsupported_counters_and_failed_measurement():
    class Unsupported(FakeNv):
        def nvmlDeviceGetCurrentClocksEventReasons(self, d):
            raise self.NVMLError_NotSupported

    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=456))
    with monitor(Unsupported(), 0, proc) as trace:
        pass
    assert all(value is None for value in trace["clock_reasons"])
    with pytest.raises(RuntimeError, match="bad prompt"), monitor(FakeNv(), 0, proc):
        raise RuntimeError("bad prompt")


def test_request_traces_stay_within_their_invocation():
    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=456))
    with monitor(FakeNv(), 0, proc) as burst:
        pass
    with monitor(FakeNv(), 0, proc) as request:
        pass
    run = {
        "group": "single",
        "single": [burst],
        "context": [{"telemetry": request}],
        "started_ns": burst["started_ns"],
        "finished_ns": request["finished_ns"],
    }
    check_traces(run)
    run["started_ns"] += 1
    with pytest.raises(ValueError, match="misordered"):
        check_traces(run)
    run["started_ns"] -= 1
    initial = request["samples"][0][0]
    last = request["samples"][-1][0]
    for offset in (-100, float("nan"), float("inf")):
        request["samples"][0][0] = offset
        with pytest.raises(ValueError, match="malformed"):
            check_traces(run)
    request["samples"][0][0] = initial
    request["samples"][-1][0] = 100.0
    with pytest.raises(ValueError, match="malformed"):
        check_traces(run)
    request["samples"][-1][0] = last
    request["power_w"].pop()
    with pytest.raises(ValueError, match="malformed"):
        check_traces(run)


@pytest.mark.parametrize("cut", ["start", "end", "middle"])
def test_resealed_incomplete_trace_rejected(tmp_path, cut):
    import json

    from recovery import checksum, read_record

    # 117 aligned observations, 13.49 s burst. Keep the first two at 0 and 0.1295 s.
    offsets = [0.0] + [
        round(0.1295 + i * (13.49 - 0.1295) / 115, 4) for i in range(116)
    ]
    trace = {
        "started_ns": 0,
        "finished_ns": 13_490_000_000,
        "samples": [[t, 1, 2, 1000, 60, 99] for t in offsets],
        "memory_mhz": [5000] * 117,
        "clock_reasons": [0] * 117,
        "power_w": [64.0] * 117,
    }
    record = {
        "group": "single",
        "started_ns": 0,
        "finished_ns": trace["finished_ns"],
        "single": [trace],
    }
    path = tmp_path / "3B-single-0-run.json"

    def seal():
        path.write_text(json.dumps(dict(record, checksum=checksum(record))))
        return read_record(path)

    assert seal() == record
    span = {"start": slice(0, 5), "end": slice(2, None), "middle": slice(28, 33)}[cut]
    for key in ("samples", "memory_mhz", "clock_reasons", "power_w"):
        del trace[key][span]
    with pytest.raises(ValueError, match="coverage"):
        seal()


def test_gpu_uuid_and_process_identity(monkeypatch):
    import telemetry

    monkeypatch.setattr(telemetry, "cuda_uuid", lambda: "GPU-B")
    nv = SimpleNamespace(
        nvmlDeviceGetHandleByUUID=lambda u: {"GPU-A": 0, "GPU-B": 1}[u],
        nvmlDeviceGetUUID=lambda i: ["GPU-A", "GPU-B"][i],
        nvmlDeviceGetComputeRunningProcesses=lambda i: [SimpleNamespace(pid=900 + i)],
    )
    assert telemetry.gpu_handle(nv) == 1
    telemetry.check_residency(nv, 1, SimpleNamespace(pid=901))
    with pytest.raises(RuntimeError, match="server"):
        telemetry.check_residency(nv, 1, SimpleNamespace(pid=900))
    nv.nvmlDeviceGetHandleByUUID = lambda u: 0
    with pytest.raises(RuntimeError, match="differ"):
        telemetry.gpu_handle(nv)


@pytest.mark.parametrize("profile", ["context", "mixed"])
def test_brief_trace_cannot_cover_long_request(profile):
    trace = {
        "started_ns": 0,
        "finished_ns": 129_500_000,
        "samples": [[t, 1, 2, 1000, 60, 99] for t in (0, 0.1295)],
        "memory_mhz": [5000] * 2,
        "clock_reasons": [0] * 2,
        "power_w": [64.0] * 2,
    }
    record = {
        "group": "single",
        "started_ns": 0,
        "finished_ns": 13_490_000_000,
        "single": [],
        profile: [{"seconds": 13.49, "telemetry": trace}],
    }
    with pytest.raises(ValueError, match="shorter than request"):
        check_traces(record)
    record[profile][0]["seconds"] = 0.12
    check_traces(record)
