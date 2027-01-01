"""Record a consistent, time-aligned trace for bursts and context trials."""

import ctypes
import itertools
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from uuid import UUID

SAMPLE_PERIOD = 0.1
# Allow two extra periods for scheduler/NVML jitter, plus timestamp rounding.
MAX_GAP = 3 * SAMPLE_PERIOD + 0.0001

GREEDY_SAMPLER = {
    "temperature": 0,
    "top_p": 1,
    "min_p": 0,
    "repeat_last_n": 0,
    "repeat_penalty": 1,
    "samplers": ["temperature"],
    "backend_sampling": True,
}


def cuda_uuid():
    # Query the driver without creating a CUDA context on the timing client.
    driver = ctypes.CDLL("libcuda.so.1")
    count, device = ctypes.c_int(), ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    if (
        driver.cuInit(0)
        or driver.cuDeviceGetCount(ctypes.byref(count))
        or count.value != 1
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetUuid(ctypes.byref(raw), device)
    ):
        raise RuntimeError("expose exactly one CUDA GPU")
    return "GPU-" + str(UUID(bytes=bytes(raw)))


def cuda_version():
    value = ctypes.c_int()
    if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(value)):
        raise RuntimeError("cannot query CUDA driver")
    return value.value


def gpu_handle(nv):
    uuid = cuda_uuid()
    device = nv.nvmlDeviceGetHandleByUUID(uuid)
    if nv.nvmlDeviceGetUUID(device) != uuid:
        raise RuntimeError("CUDA and NVML devices differ")
    return device


def check_residency(nv, device, process):
    pids = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(device)}
    if pids == {process.pid}:
        return
    # NVML can expose a host PID when the client sees a container PID.
    if len(pids) == 1 and hasattr(process, "is_running") and process.is_running():
        from pathlib import Path

        status = Path(f"/proc/{process.pid}/status").read_text().splitlines()
        for field in status:
            if field.startswith("NSpid:"):
                chain = [int(x) for x in field.split()[1:]]
                if chain and chain[-1] == process.pid and pids == {chain[0]}:
                    return
    raise RuntimeError("expected the server to be the only process on this GPU")


def check_coverage(trace):
    duration = (trace["finished_ns"] - trace["started_ns"]) / 1e9
    times = [0.0, *(s[0] for s in trace["samples"]), duration]
    if (
        len(times) < 4
        or not math.isfinite(duration)
        or duration <= 0
        or any(not 0 <= t <= duration + 0.0001 for t in times)
        or any(b - a > MAX_GAP for a, b in itertools.pairwise(times))
        or any(b < a for a, b in itertools.pairwise(times[1:-1]))
    ):
        raise ValueError("incomplete telemetry coverage")


def check_traces(run, *, historical=False):
    traces = run[run["group"]] + run.get("prose", []) + run.get("warmups", [])
    traces.extend(row["telemetry"] for row in run.get("context", []))
    if not historical:
        traces.extend(row["telemetry"] for row in run.get("mixed", []))
        for row in itertools.chain(run.get("context", []), run.get("mixed", [])):
            if "seconds" in row:
                trace = row["telemetry"]
                duration = (trace["finished_ns"] - trace["started_ns"]) / 1e9
                if not 0 < row["seconds"] <= duration + 0.0001:
                    raise ValueError("telemetry shorter than request")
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
        if not historical:
            check_coverage(trace)
            if (
                "runs" in trace
                and not 0 < sum(dt for dt, _ in trace["runs"]) <= duration + 0.0001
            ):
                raise ValueError("telemetry shorter than burst")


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
        while not stop.wait(SAMPLE_PERIOD):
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
        check_coverage(trace)
