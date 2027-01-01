"""Alternate two prebuilt execution test binaries on one idle GPU. Save each trial."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path
from statistics import median

from compare_results import METRICS, MODELS, paired

TELEMETRY_QUERY = (
    "timestamp,uuid,name,driver_version,clocks.sm,clocks.mem,"
    "temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used"
)


def milliseconds(value):
    for unit, factor in (("ms", 1), ("µs", 1e-3), ("ns", 1e-6), ("s", 1e3)):
        if value.endswith(unit):
            return float(value.removesuffix(unit)) * factor
    raise ValueError(f"invalid duration {value}")


def measurements(lines):
    result = {model: {} for model in MODELS}

    def add(model, key, value):
        if key in result[model] or key not in METRICS:
            raise ValueError(f"unexpected result {model} {key}")
        result[model][key] = value

    for line in lines:
        if match := re.search(
            r"precision (\S+) fp16 batch=(\d+) median=(\S+) IDs/s", line
        ):
            model, batch, rate = match.groups()
            add(model, "ids_s_b" + batch, float(rate))
        if match := re.search(
            r"summary (\S+) fp16 .*first=Some\(([^)]+)\) ITL=Some\(([^)]+)\)", line
        ):
            model, first, itl = match.groups()
            add(model, "p95_first_ms", milliseconds(first))
            add(model, "p95_itl_ms", milliseconds(itl))
    if any(row.keys() != set(METRICS) for row in result.values()):
        raise ValueError("incomplete benchmark log")
    return result


def build_schedule(baseline_label, candidate_label, pairs, *, seed=None):
    """Build an ordered list of (first, second) label pairs."""
    if not baseline_label or not candidate_label or baseline_label == candidate_label:
        raise ValueError("need distinct non-empty baseline and candidate labels")
    if pairs < 3:
        raise ValueError("need at least three paired trials")
    if seed is not None:
        if pairs % 2 != 0:
            raise ValueError("seeded counterbalanced schedule requires even --pairs")
        half = pairs // 2
        schedule = [(baseline_label, candidate_label)] * half + [
            (candidate_label, baseline_label)
        ] * half
        random.Random(seed).shuffle(schedule)
        return schedule
    return [
        (baseline_label, candidate_label)
        if i % 2 == 0
        else (candidate_label, baseline_label)
        for i in range(pairs)
    ]


def _parse_float(value):
    text = value.strip()
    if not text or text.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
        return None
    parsed = float(text)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"invalid telemetry value {value!r}")
    return parsed


def parse_gpu_telemetry(text):
    """Parse nvidia-smi CSV telemetry output into normalized sample dicts."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("no telemetry header found")
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError("no telemetry header found")
    field_map = {name.strip(): name for name in reader.fieldnames}
    required = ("uuid", "clocks.sm", "memory.used")
    if any(col not in field_map for col in required):
        raise ValueError(f"missing telemetry columns: {required}")
    samples = []
    for row in reader:
        sm_mhz = _parse_float(row[field_map["clocks.sm"]])
        memory_mib = _parse_float(row[field_map["memory.used"]])
        if sm_mhz is None or memory_mib is None:
            continue
        samples.append(
            {
                "timestamp": row.get(field_map.get("timestamp", ""), "").strip(),
                "uuid": row[field_map["uuid"]].strip(),
                "name": row.get(field_map.get("name", ""), "").strip(),
                "driver_version": row.get(
                    field_map.get("driver_version", ""), ""
                ).strip(),
                "sm_mhz": sm_mhz,
                "mem_mhz": _parse_float(row[field_map["clocks.mem"]])
                if "clocks.mem" in field_map
                else None,
                "temp_c": _parse_float(row[field_map["temperature.gpu"]])
                if "temperature.gpu" in field_map
                else None,
                "power_w": _parse_float(row[field_map["power.draw"]])
                if "power.draw" in field_map
                else None,
                "power_limit_w": _parse_float(row[field_map["power.limit"]])
                if "power.limit" in field_map
                else None,
                "util_pct": _parse_float(row[field_map["utilization.gpu"]])
                if "utilization.gpu" in field_map
                else None,
                "memory_mib": memory_mib,
            }
        )
    if not samples:
        raise ValueError("no telemetry samples recorded")
    return samples


def evaluate_telemetry(
    samples_by_phase,
    baseline_label,
    candidate_label,
    *,
    max_clock_drift=0.10,
    max_vram_delta_mib=64.0,
):
    """Validate hardware consistency and detect clock/VRAM confounds."""
    base = samples_by_phase.get(baseline_label, [])
    cand = samples_by_phase.get(candidate_label, [])
    if not base or not cand:
        return {
            "status": "INVALID",
            "reason": "missing telemetry samples for one or both phases",
            "uuids": [],
        }
    uuids = sorted({s["uuid"] for s in base + cand if s["uuid"]})
    if len(uuids) != 1:
        return {
            "status": "INVALID",
            "reason": f"expected exactly one GPU UUID, observed {uuids}",
            "uuids": uuids,
        }
    base_sm = median(s["sm_mhz"] for s in base)
    cand_sm = median(s["sm_mhz"] for s in cand)
    denom = max(base_sm, cand_sm)
    clock_drift_ratio = abs(cand_sm - base_sm) / denom if denom > 0 else 0.0
    base_vram = max(s["memory_mib"] for s in base)
    cand_vram = max(s["memory_mib"] for s in cand)
    vram_delta_mib = cand_vram - base_vram
    vram_warning = vram_delta_mib > max_vram_delta_mib
    status = "INCONCLUSIVE" if clock_drift_ratio > max_clock_drift else "VALID"
    return {
        "status": status,
        "uuids": uuids,
        "baseline_median_sm_mhz": base_sm,
        "candidate_median_sm_mhz": cand_sm,
        "clock_drift_ratio": clock_drift_ratio,
        "max_clock_drift": max_clock_drift,
        "baseline_peak_vram_mib": base_vram,
        "candidate_peak_vram_mib": cand_vram,
        "vram_delta_mib": vram_delta_mib,
        "vram_warning": vram_warning,
        "baseline_samples": len(base),
        "candidate_samples": len(cand),
    }


def run(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    baseline_label = getattr(args, "baseline_label", "9")
    candidate_label = getattr(args, "candidate_label", "9.1")
    seed = getattr(args, "seed", None)
    cooldown_seconds = getattr(args, "cooldown_seconds", 0.0)
    max_clock_drift = getattr(args, "max_clock_drift", 0.10)
    allow_identical = getattr(args, "allow_identical", False)

    if not gpu.isdecimal():
        raise ValueError("select one physical GPU via CUDA_VISIBLE_DEVICES")
    if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
        raise ValueError("cooldown must be finite and non-negative")
    if not math.isfinite(max_clock_drift) or not 0 < max_clock_drift <= 1:
        raise ValueError("max_clock_drift must be in (0, 1]")

    schedule = build_schedule(baseline_label, candidate_label, args.pairs, seed=seed)
    binaries = {
        baseline_label: args.baseline,
        candidate_label: args.candidate,
    }
    fingerprints = {
        label: hashlib.sha256(path.read_bytes()).hexdigest()
        for label, path in binaries.items()
    }
    if not allow_identical and len(set(fingerprints.values())) != 2:
        raise ValueError("identical binaries")

    args.output.mkdir(parents=True)
    (args.output / "binaries.json").write_text(
        json.dumps(fingerprints, allow_nan=False, indent=2) + "\n"
    )
    rows = []
    invocations = []
    samples_by_phase = {baseline_label: [], candidate_label: []}
    with (args.output / "default.csv").open("x", newline="") as table:
        writer = csv.DictWriter(
            table, ["pair", "phase", "model", *METRICS], lineterminator="\n"
        )
        writer.writeheader()
        for i, order in enumerate(schedule, start=1):
            for position, phase in enumerate(order):
                if (i > 1 or position > 0) and cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
                binary = binaries[phase]
                name = args.output / f"{i}-{phase}"
                started_ns = time.time_ns()
                print(time.time(), name, flush=True)
                with open(f"{name}.gpu.csv", "x") as clocks:
                    monitor = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "-i",
                            gpu,
                            f"--query-gpu={TELEMETRY_QUERY}",
                            "--format=csv,nounits",
                            "-l",
                            "1",
                        ],
                        stdout=clocks,
                    )
                    try:
                        with open(f"{name}.log", "x") as log:
                            subprocess.run(
                                [
                                    binary.resolve(),
                                    "phase9_default_latency",
                                    "--exact",
                                    "--ignored",
                                    "--nocapture",
                                    "--test-threads=1",
                                ],
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=True,
                            )
                        if monitor.poll() is not None:
                            raise RuntimeError("GPU monitor failed")
                    finally:
                        monitor.terminate()
                        monitor.wait()
                finished_ns = time.time_ns()
                samples = parse_gpu_telemetry(Path(f"{name}.gpu.csv").read_text())
                samples_by_phase[phase].extend(samples)
                invocations.append(
                    {
                        "pair": i,
                        "order_index": position,
                        "phase": phase,
                        "binary_sha256": fingerprints[phase],
                        "started_ns": started_ns,
                        "finished_ns": finished_ns,
                        "samples": len(samples),
                    }
                )
                with open(f"{name}.log") as f:
                    for model, values in measurements(f).items():
                        row = dict(pair=str(i), phase=phase, model=model, **values)
                        rows.append(row)
                        writer.writerow(row)
                table.flush()

    telemetry = evaluate_telemetry(
        samples_by_phase,
        baseline_label,
        candidate_label,
        max_clock_drift=max_clock_drift,
    )
    comparison = paired(rows, baseline_label, candidate_label, args.pairs)
    if telemetry["status"] == "INVALID":
        verdict = "INVALID"
        exit_code = 1
    elif telemetry["status"] == "INCONCLUSIVE":
        verdict = "INCONCLUSIVE"
        exit_code = 2
    elif comparison["regressions"]:
        verdict = "FAIL"
        exit_code = 1
    else:
        verdict = "PASS"
        exit_code = 0

    report = {
        "verdict": verdict,
        "telemetry": telemetry,
        "comparison": comparison,
        "regressions": comparison["regressions"],
        "measurements": comparison["measurements"],
    }
    manifest = {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "pairs": args.pairs,
        "seed": seed,
        "cooldown_seconds": cooldown_seconds,
        "allow_identical": allow_identical,
        "schedule": [list(order) for order in schedule],
        "binaries": fingerprints,
        "invocations": invocations,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, allow_nan=False, indent=2) + "\n"
    )
    (args.output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(report, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--baseline-label", default="9")
    p.add_argument("--candidate-label", default="9.1")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cooldown-seconds", type=float, default=0.0)
    p.add_argument("--max-clock-drift", type=float, default=0.10)
    p.add_argument("--allow-identical", action="store_true")
    raise SystemExit(run(p.parse_args()))
