"""Record a consistent, time-aligned trace for bursts and context trials."""

import itertools
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

GREEDY_SAMPLER = {
    "temperature": 0,
    "top_p": 1,
    "min_p": 0,
    "repeat_last_n": 0,
    "repeat_penalty": 1,
    "samplers": ["temperature"],
    "backend_sampling": True,
}


def check_traces(run):
    traces = run[run["group"]] + run.get("prose", []) + run.get("warmups", [])
    traces.extend(row["telemetry"] for row in run.get("context", []))
    end = run["started_ns"]
    for trace in traces:
        samples = trace["samples"]
        if not end <= trace["started_ns"] < trace["finished_ns"] <= run["finished_ns"]:
            raise ValueError("misordered telemetry")
        end = trace["finished_ns"]
        # Samples use perf_counter offsets rounded to four decimal places.
        duration = (end - trace["started_ns"]) / 1e9
        if (
            len(samples) < 2
            or any(
                len(trace[k]) != len(samples)
                for k in ("memory_mhz", "clock_reasons", "power_w")
            )
            or any(len(s) != 6 for s in samples)
            or any(not 0 <= s[0] <= duration + 0.0001 for s in samples)
            or any(not math.isfinite(w) or w < 0 for w in trace["power_w"])
            or any(a[0] > b[0] for a, b in itertools.pairwise(samples))
        ):
            raise ValueError("malformed telemetry")


@contextmanager
def monitor(nv, device, process):
    # Retain the six original sample columns for historical comparisons.
    trace = {"samples": [], "power_w": [], "memory_mhz": [], "clock_reasons": []}
    reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
    if reasons is None:
        reasons = getattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None)

    def observe():
        nonlocal reasons
        try:
            flags = reasons(device) if reasons else None
        except nv.NVMLError_NotSupported:
            reasons = flags = None
        trace["clock_reasons"].append(flags)
        trace["memory_mhz"].append(nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM))
        trace["power_w"].append(nv.nvmlDeviceGetPowerUsage(device) / 1000)
        trace["samples"].append(
            [
                round(time.perf_counter() - start, 4),
                nv.nvmlDeviceGetMemoryInfo(device).used,
                process.memory_info().rss,
                nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                nv.nvmlDeviceGetUtilizationRates(device).gpu,
            ]
        )

    stop = threading.Event()

    def watch():
        while not stop.wait(0.1):
            observe()

    with ThreadPoolExecutor(1) as worker:
        start = time.perf_counter()
        trace["started_ns"] = time.time_ns()
        observe()
        task = worker.submit(watch)
        try:
            yield trace
        finally:
            stop.set()
        task.result()
        observe()
        trace["finished_ns"] = time.time_ns()
