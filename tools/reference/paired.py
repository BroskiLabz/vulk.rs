"""Alternate two prebuilt execution test binaries on one idle GPU. Save each trial."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from time import time

from compare_results import METRICS, MODELS, paired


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


def run(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or args.pairs < 3:
        raise ValueError("select one physical GPU and at least three pairs")
    builds = [("9", args.baseline), ("9.1", args.candidate)]
    fingerprints = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in builds}
    if len(set(fingerprints.values())) != 2:
        raise ValueError("identical binaries")
    args.output.mkdir(parents=True)
    (args.output / "binaries.json").write_text(json.dumps(fingerprints))
    rows = []
    with (args.output / "default.csv").open("x") as table:
        writer = csv.DictWriter(table, ["pair", "phase", "model", *METRICS])
        writer.writeheader()
        for i in range(1, args.pairs + 1):
            for phase, binary in builds:
                name = args.output / f"{i}-{phase}"
                print(time(), name, flush=True)
                with open(f"{name}.gpu.csv", "x") as clocks:
                    monitor = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "-i",
                            gpu,
                            "--query-gpu=timestamp,uuid,name,driver_version,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used",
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
                with open(f"{name}.log") as f:
                    for model, values in measurements(f).items():
                        row = dict(pair=str(i), phase=phase, model=model, **values)
                        rows.append(row)
                        writer.writerow(row)
                table.flush()
            builds.reverse()
    report = paired(rows, "9", "9.1", args.pairs)
    print(json.dumps(report, allow_nan=False))
    if report["regressions"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=5)
    run(p.parse_args())
