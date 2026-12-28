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
