"""Alternate two prebuilt execution test binaries on one idle GPU. Save each trial."""

import argparse
import csv
import hashlib
import io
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
from paired_windows import BATCHES, SAMPLE_MS, TRIALS, batch_latency, timed_trials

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
    if any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", label)
        for label in (baseline_label, candidate_label)
    ):
        raise ValueError("invalid trial label")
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
    field_map = {
        name.split("[", 1)[0].strip().replace("clocks.current.", "clocks."): name
        for name in reader.fieldnames
    }
    if len(field_map) != len(reader.fieldnames):
        raise ValueError("duplicate telemetry columns")
    required = ("uuid", "clocks.sm", "memory.used")
    if any(col not in field_map for col in required):
        raise ValueError(f"missing telemetry columns: {required}")
    samples = []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("malformed GPU sample")
        uuid = row[field_map["uuid"]].strip()
        sm_mhz = _parse_float(row[field_map["clocks.sm"]])
        memory_mib = _parse_float(row[field_map["memory.used"]])
        if (
            not uuid.startswith("GPU-")
            or not uuid[4:]
            or not sm_mhz
            or memory_mib is None
        ):
            raise ValueError("missing GPU UUID, SM clock or memory usage")
        samples.append(
            {
                "timestamp": row.get(field_map.get("timestamp", ""), "").strip(),
                "uuid": uuid,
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
    uuids = sorted({s["uuid"] for s in base + cand})
    if len(uuids) != 1 or not uuids[0]:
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


def _assess_pair(number, phases, labels, max_drift):
    base, cand = labels
    pair = evaluate_telemetry(
        {phase: phases[phase][0] for phase in labels},
        base,
        cand,
        max_clock_drift=max_drift,
    )
    pair["pair"] = number
    if pair["status"] == "INVALID" or phases[base][1] is None:
        return pair
    left, right = phases[base][1], phases[cand][1]
    pair["batch_latency"] = {base: batch_latency(left), cand: batch_latency(right)}
    pair["trials"] = []
    for key, (before, baseline) in left.items():
        after, candidate = right[key]
        if before["ids"] != after["ids"]:
            raise ValueError(f"output ID mismatch in pair {number} {key}")
        timing = evaluate_telemetry(
            {base: baseline, cand: candidate}, base, cand, max_clock_drift=max_drift
        )
        model, batch, trial = key
        pair["trials"].append(dict(model=model, batch=batch, trial=trial, **timing))
        if timing["status"] != "VALID":
            pair["status"] = timing["status"]
    return pair


def _compare_batch_latency(comparison, pairs, labels):
    """Apply the same 5% gate to each warmup-free p95 as to the legacy p95."""
    base, cand = labels
    for model in MODELS:
        for batch in BATCHES:
            for key in ("p95_first_ms", "p95_itl_ms"):
                ratios = []
                for pair in pairs:
                    stats = pair["batch_latency"]
                    a = stats[base][model][str(batch)][key]
                    b = stats[cand][model][str(batch)][key]
                    ratios.append(b / a)
                metric = f"{key}_b{batch}"
                ratio = median(ratios)
                comparison["measurements"][model][metric] = {
                    "median_ratio": ratio,
                    "ratios": ratios,
                }
                if ratio > 1.05:
                    comparison["regressions"].append((model, metric))


def replay(output, manifest):
    """Read raw trial files without modifying them. Used by both the runner and CI."""
    base, cand = labels = manifest["baseline_label"], manifest["candidate_label"]
    n = manifest["pairs"]
    limit = manifest["max_clock_drift"]
    order = build_schedule(base, cand, n, seed=manifest["seed"])
    if [list(pair) for pair in order] != manifest["schedule"]:
        raise ValueError("incorrect schedule")
    invocations = manifest["invocations"]
    if len(invocations) != n * 2:
        raise ValueError("incorrect number of invocations")
    rows, pairs = [], []
    pooled = {base: [], cand: []}
    gpu_ids = set()
    previous_end = None
    cooldown = manifest["cooldown_seconds"]
    if (
        type(cooldown) not in (float, int)
        or not math.isfinite(cooldown)
        or cooldown < 0
    ):
        raise ValueError("invalid cooldown")
    cooldown_ns = round(cooldown * 1_000_000_000)
    for i, phases in enumerate(order, start=1):
        traces = {}
        for j, phase in enumerate(phases):
            inv = invocations[2 * (i - 1) + j]
            if (
                inv["pair"],
                inv["order_index"],
                inv["phase"],
                inv["binary_sha256"],
            ) != (
                i,
                j,
                phase,
                manifest["binaries"][phase],
            ):
                raise ValueError("invocation identity mismatch")
            log = (output / f"{i}-{phase}.log").read_text().splitlines()
            rates = measurements(log)
            for model, values in rates.items():
                rows.append(dict(pair=str(i), phase=phase, model=model, **values))
            samples = parse_gpu_telemetry((output / f"{i}-{phase}.gpu.csv").read_text())
            gpu_ids.update(s["uuid"] for s in samples)
            if manifest.get("gpu_uuid") and gpu_ids != {manifest["gpu_uuid"]}:
                raise ValueError("GPU UUID differs from the selected device")
            windows = None
            start, end = inv["started_ns"], inv["finished_ns"]
            if type(start) is not int or type(end) is not int or not 0 < start < end:
                raise ValueError("invalid invocation timestamps")
            if previous_end is not None and start - previous_end < cooldown_ns:
                raise ValueError("overlapping invocations or shortened cooldown")
            previous_end = end
            if manifest["timed_trials"]:
                windows = timed_trials(log, samples, inv)
                samples = [s for _, timed in windows.values() for s in timed]
                # Check the rate as well as the number and identity of timed trials.
                for model in MODELS:
                    for batch in BATCHES:
                        elapsed = median(
                            windows[model, batch, t][0]["elapsed_ns"] for t in TRIALS
                        )
                        rate = rates[model][f"ids_s_b{batch}"]
                        if abs(rate - batch * 12e9 / elapsed) > 0.005001:
                            raise ValueError("trial times disagree with throughput")
            traces[phase] = samples, windows
            pooled[phase].extend(samples)
        pairs.append(_assess_pair(i, traces, labels, limit))
    telemetry = evaluate_telemetry(pooled, base, cand, max_clock_drift=limit)
    telemetry["pairs"] = pairs
    telemetry["worst_clock_drift_ratio"] = max(
        (
            entry.get("clock_drift_ratio", 0)
            for pair in pairs
            for entry in (pair, *pair.get("trials", []))
        ),
        default=0,
    )
    if len(gpu_ids) != 1 or any(p["status"] == "INVALID" for p in pairs):
        telemetry.update(
            status="INVALID", reason="inconsistent GPU UUID", uuids=sorted(gpu_ids)
        )
    elif any(p["status"] == "INCONCLUSIVE" for p in pairs):
        telemetry["status"] = "INCONCLUSIVE"
    comparison = paired(rows, base, cand, n)
    if manifest["timed_trials"] and telemetry["status"] != "INVALID":
        _compare_batch_latency(comparison, pairs, labels)
    verdict = telemetry["status"]
    if verdict == "VALID":
        verdict = "FAIL" if comparison["regressions"] else "PASS"
    report = {
        "verdict": verdict,
        "telemetry": telemetry,
        "comparison": comparison,
        **comparison,
    }
    table = io.StringIO()
    writer = csv.DictWriter(
        table, ["pair", "phase", "model", *METRICS], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return report, table.getvalue()


def run(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    baseline_label = getattr(args, "baseline_label", "9")
    candidate_label = getattr(args, "candidate_label", "9.1")
    seed = getattr(args, "seed", None)
    cooldown_seconds = getattr(args, "cooldown_seconds", 0.0)
    max_clock_drift = getattr(args, "max_clock_drift", 0.10)
    allow_identical = getattr(args, "allow_identical", False)

    if not (gpu.isdecimal() or re.fullmatch(r"GPU-[0-9a-fA-F-]+", gpu)):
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

    def fingerprint(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    fingerprints = {key: fingerprint(path) for key, path in binaries.items()}
    if not allow_identical and len(set(fingerprints.values())) != 2:
        raise ValueError("identical binaries")

    args.output.mkdir(parents=True)
    (args.output / "binaries.json").write_text(
        json.dumps(fingerprints, allow_nan=False, indent=2) + "\n"
    )
    timed = getattr(args, "timed_trials", False)
    invocations = []
    manifest = {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "pairs": args.pairs,
        "seed": seed,
        "cooldown_seconds": cooldown_seconds,
        "allow_identical": allow_identical,
        "schedule": [list(order) for order in schedule],
        "timed_trials": timed,
        "gpu_uuid": gpu if gpu.startswith("GPU-") else None,
        "max_clock_drift": max_clock_drift,
        "binaries": fingerprints,
        "invocations": invocations,
    }

    def save_manifest():
        draft = args.output / "manifest.tmp"
        draft.write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n")
        draft.replace(args.output / "manifest.json")

    def check_binary(label):
        if fingerprint(binaries[label]) != fingerprints[label]:
            raise ValueError(f"{label} binary changed during paired run")

    save_manifest()
    for i, order in enumerate(schedule, start=1):
        for position, phase in enumerate(order):
            if (i > 1 or position > 0) and cooldown_seconds > 0:
                time.sleep(cooldown_seconds)
            binary = binaries[phase]
            name = args.output / f"{i}-{phase}"
            check_binary(phase)
            started_ns = time.time_ns()
            print(time.time(), name, flush=True)
            with open(f"{name}.gpu.csv", "x") as clocks:
                clocks.write(TELEMETRY_QUERY + "\n")
                clocks.flush()
                monitor = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "-i",
                        gpu,
                        f"--query-gpu={TELEMETRY_QUERY}",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        str(SAMPLE_MS if timed else 1000),
                    ],
                    stdout=clocks,
                    env={**os.environ, "TZ": "UTC"},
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
            check_binary(phase)
            invocations.append(
                {
                    "pair": i,
                    "order_index": position,
                    "phase": phase,
                    "binary_sha256": fingerprints[phase],
                    "started_ns": started_ns,
                    "finished_ns": finished_ns,
                }
            )
            save_manifest()
    try:
        report, table = replay(args.output, manifest)
        (args.output / "default.csv").write_text(table)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report = {
            "verdict": "INVALID",
            "telemetry": {"status": "INVALID", "reason": str(exc)},
        }
    (args.output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(report, allow_nan=False))
    return {"PASS": 0, "INCONCLUSIVE": 2}.get(report["verdict"], 1)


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
    p.add_argument(
        "--timed-trials",
        action="store_true",
        help="require the shared CI trial log format",
    )
    raise SystemExit(run(p.parse_args()))
