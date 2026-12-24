"""Check complete, paired phase results. A promotion check rejects known misses too."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

MODELS = {"0.5B": 32768, "3B": 32768, "SmolLM2": 8192}
METRICS = ("ids_s_b1", "ids_s_b8", "ids_s_b32", "p95_first_ms", "p95_itl_ms")
BASE = Path(__file__).resolve().parents[2] / "docs/phase-9"


def unique(rows, fields, expected):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result or key not in expected:
            raise ValueError(f"duplicate or unexpected measurement {key}")
        result[key] = row
    if missing := expected - result.keys():
        raise ValueError(f"missing measurements {sorted(missing)}")
    return result


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"invalid measurement {value}")
    return x


def boundary_misses(rows, *, models=MODELS, modes=("fp16", "int8")):
    expected = {
        (model, kv, str(n + delta))
        for model in models
        for kv in modes
        for n in (16, 128, 256, 4096, 8192, 16384, 32768)
        for delta in (-1, 0, 1)
        if n + delta <= MODELS[model]
    }
    misses = set()
    for key, row in unique(rows, ["model", "kv", "positions"], expected).items():
        peak, rel = number(row["max_abs"]), number(row["relative_l2"])
        if peak > 0.55 or rel > 0.025:
            misses.add(key)
    return misses


def balanced(rows):
    misses = boundary_misses(rows, models=("0.5B",), modes=("int8-balanced",))
    return {"misses": sorted(misses), "regressions": []}


def balanced_reference(report):
    from kv_quality import REVISIONS, corpus_passes

    identity = report["model"], report["revision"], report["kv"]
    if identity != ("0.5B", REVISIONS["0.5B"], "int8-balanced"):
        raise ValueError("wrong balanced KV reference")
    misses = []
    for split, n in (("heldout", 51150), ("long", 16380)):
        if report[split]["tokens"] != n:
            raise ValueError(f"incomplete {split} split")
        if not corpus_passes(report[split]):
            misses.append(split)
    contexts = {(n,) for n in (4096, 8192, 16384, 32768)}
    for (length,), row in unique(report["retrieval"], ["context"], contexts).items():
        correct = []
        for mode in ("fp16", "int8"):
            counts = [row[mode][part] for part in ("beginning", "middle", "end")]
            if row["questions"] != 60 or not all(
                type(x) is int and 0 <= x <= 20 for x in counts
            ):
                raise ValueError(f"invalid retrieval counts at {length}")
            correct.append(sum(counts))
        if 100 * (correct[0] - correct[1]) / row["questions"] > 2:
            misses.append(length)
    return {"misses": misses, "regressions": []}


def boundaries(rows):
    with (BASE / "boundaries.csv").open() as f:
        known = boundary_misses(csv.DictReader(f))
    misses = boundary_misses(rows)
    return {
        "regressions": sorted(misses - known),
        "misses": sorted(misses),
        "recovered": sorted(known - misses),
    }


def paired(rows, baseline="8.1", candidate="9", pairs=5):
    if baseline == candidate or pairs < 3:
        raise ValueError("need distinct builds and at least three paired trials")
    trials = range(1, pairs + 1)
    expected = {
        (str(i), phase, model)
        for i in trials
        for phase in (baseline, candidate)
        for model in MODELS
    }
    data = unique(rows, ["pair", "phase", "model"], expected)
    changes, failed = {}, []
    for model in MODELS:
        changes[model] = {}
        for metric in METRICS:
            ratios = []
            for i in trials:
                a, b = (
                    number(data[str(i), phase, model][metric])
                    for phase in (baseline, candidate)
                )
                if min(a, b) <= 0 or not math.isfinite(b / a):
                    raise ValueError(f"invalid trial {model} {metric} {i}")
                ratios.append(b / a)
            ratio = median(ratios)
            changes[model][metric] = {"median_ratio": ratio, "ratios": ratios}
            if ratio < 0.97 if metric.startswith("ids_s") else ratio > 1.05:
                failed.append((model, metric))
    return {"measurements": changes, "regressions": failed}


def runtime(rows, *, full=False):
    from evaluation import gate

    groups = {}
    for row in rows:
        key = row["model"], row["weights"], row["kv"]
        groups.setdefault(key, []).append(row)
    valid = {
        (model, weight, kv)
        for model in MODELS
        for weight in ("fp16", "packed-int8-g32", "packed-int4-g32", "mixed-int4-int8")
        for kv in ("fp16", "int8")
        if weight != "mixed-int4-int8" or model == "3B"
    }
    valid.add(("0.5B", "fp16", "int8-balanced"))
    if not groups or not groups.keys() <= valid or (full and groups.keys() != valid):
        raise ValueError(
            f"unexpected or missing configurations: {groups.keys() ^ valid}"
        )

    misses = []
    references = {}
    for (model, weight, kv), records in groups.items():
        counts = {
            "dev": 10220,
            "heldout": 51150,
            "long": 16380,
            "original": 874 if model == "SmolLM2" else 680,
        }
        complete = unique(records, ["split"], {(key,) for key in counts})
        for split, n in counts.items():
            stats = complete[split,]["metrics"]
            if (
                stats["tokens"] != n
                or not all(
                    math.isfinite(stats[k])
                    for k in (
                        "perplexity",
                        "fp16_perplexity",
                        "relative_increase",
                        "top1",
                        "kl",
                        "cosine",
                    )
                )
                or not 0 <= stats["top1"] <= 1
                or not -1.000001 <= stats["cosine"] <= 1.000001
                or min(stats["fp16_perplexity"], stats["perplexity"]) < 1
                or stats["kl"] < -1e-8
                or not math.isclose(
                    stats["perplexity"] / stats["fp16_perplexity"] - 1,
                    stats["relative_increase"],
                    abs_tol=1e-10,
                )
            ):
                raise ValueError(
                    f"invalid runtime measurements {model} {weight} {kv} {split}"
                )
            reference = stats["fp16_perplexity"]
            if references.setdefault((model, split), reference) != reference:
                raise ValueError(f"inconsistent FP16 baseline for {model} {split}")
            if weight == kv == "fp16":
                ok = (
                    stats["top1"] == 1
                    and stats["relative_increase"] == 0
                    and abs(stats["kl"]) < 1e-10
                    and math.isclose(stats["cosine"], 1)
                )
            elif split == "dev" or (
                weight == "fp16" and kv != "fp16" and split == "original"
            ):
                continue
            else:
                ok = gate(stats, 4 if "int4" in weight else 8) == "pass"
                if weight == "fp16":
                    ok &= stats["cosine"] >= 0.999
            if not ok:
                misses.append((model, weight, kv, split))
    return {"configurations": len(groups), "misses": misses, "regressions": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind",
        choices=("boundaries", "balanced", "balanced-reference", "default", "runtime"),
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--baseline", default="9")
    parser.add_argument("--candidate", default="9.1")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--promotion", action="store_true")
    args = parser.parse_args()
    with args.input.open() as f:
        if args.kind == "runtime":
            report = runtime((json.loads(line) for line in f), full=True)
        elif args.kind == "balanced-reference":
            report = balanced_reference(json.load(f))
        elif args.kind == "boundaries":
            report = boundaries(csv.DictReader(f))
        elif args.kind == "balanced":
            report = balanced(csv.DictReader(f))
        else:
            report = paired(
                csv.DictReader(f), args.baseline, args.candidate, args.pairs
            )
    print(json.dumps(report, allow_nan=False, indent=2))
    if report["regressions"] or (
        (args.promotion or args.kind in ("runtime", "balanced", "balanced-reference"))
        and report.get("misses")
    ):
        raise SystemExit(1)
