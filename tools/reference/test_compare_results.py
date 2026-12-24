import csv
import json
from pathlib import Path

import pytest
from compare_results import boundaries, paired

BASE = Path(__file__).resolve().parents[2] / "docs/phase-9"


def read(name):
    with (BASE / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_existing_failures_and_new_regression():
    rows = read("boundaries")
    result = boundaries(rows)
    assert result["regressions"] == []
    assert len(result["misses"]) == 7
    rows[0]["relative_l2"] = "0.026"
    assert len(boundaries(rows)["regressions"]) == 1
    rows[0]["max_abs"] = "nan"
    with pytest.raises(ValueError):
        boundaries(rows)


def test_balanced_has_its_own_boundaries_without_grandfathered_misses():
    from compare_results import balanced

    rows = [
        dict(r, kv="int8-balanced")
        for r in read("boundaries")
        if r["model"] == "0.5B" and r["kv"] == "fp16"
    ]
    assert balanced(rows)["misses"] == []
    rows[0]["relative_l2"] = "0.026"
    assert len(balanced(rows)["misses"]) == 1
    for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], model="3B"), *rows[1:]]):
        with pytest.raises(ValueError):
            balanced(bad)


def test_balanced_reference_checks_each_context_and_recomputes_loss():
    from compare_results import balanced_reference

    path = BASE.parent / "phase-9.1/kv-quality-balanced-0.5B.json"
    report = json.loads(path.read_text())
    report["gate"] = "pass"
    lookup = report["retrieval"][1]
    lookup["degradation_pp"] = 0
    assert balanced_reference(report)["misses"] == [8192]
    lookup["int8"] = lookup["fp16"]
    assert balanced_reference(report)["misses"] == []
    report["heldout"]["top1"] = 0.97
    assert balanced_reference(report)["misses"] == ["heldout"]
    report["retrieval"].pop()
    with pytest.raises(ValueError):
        balanced_reference(report)
    report["kv"] = "int8"
    with pytest.raises(ValueError, match="wrong balanced"):
        balanced_reference(report)


@pytest.mark.parametrize("name", ["default", "boundaries"])
def test_incomplete_or_duplicate_input(name):
    rows = read(name)
    check = paired if name == "default" else boundaries
    for bad in ([], rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError):
            check(bad)


def test_paired_per_model_per_metric():
    rows = read("default")
    assert paired(rows)["regressions"] == []
    for row in rows:
        if row["model"] == "3B" and row["phase"] == "9":
            row["ids_s_b1"] = "1"
            row["p95_first_ms"] = "999"
    assert len(paired(rows)["regressions"]) == 2
    rows[0]["ids_s_b1"] = "0"
    with pytest.raises(ValueError):
        paired(rows)


def test_runtime_checks_complete_splits_and_independent_gates():
    from compare_results import runtime

    splits = {"dev": 10220, "heldout": 51150, "long": 16380, "original": 680}
    rows = [
        {
            "model": "0.5B",
            "weights": "fp16",
            "kv": "int8-balanced",
            "split": split,
            "metrics": {
                "tokens": n,
                "cosine": 0.999,
                "top1": 0.98,
                "relative_increase": 0.0,
                "perplexity": 5,
                "fp16_perplexity": 5,
                "kl": 0.001,
            },
        }
        for split, n in splits.items()
    ]
    assert runtime(rows)["misses"] == []
    for incomplete in (rows[1:], [*rows, rows[0]], []):
        with pytest.raises(ValueError):
            runtime(incomplete)
    rows[1]["metrics"]["top1"] = 0.94
    assert len(runtime(rows)["misses"]) == 1
    for row in rows:
        row.update(weights="packed-int4-g32", kv="int8")
    assert runtime(rows)["misses"] == []
    rows[0]["metrics"]["tokens"] = 1
    with pytest.raises(ValueError):
        runtime(rows)
    rows[0]["metrics"].update(tokens=10220, cosine=float("nan"))
    with pytest.raises(ValueError):
        runtime(rows)


def test_runtime_requires_one_consistent_fp16_reference_per_model_and_split():
    from compare_results import runtime

    with (BASE.parent / "phase-9.1/runtime.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    report = runtime(rows, full=True)
    assert report["configurations"] == 21
    assert not any(weight == kv == "fp16" for _, weight, kv, _ in report["misses"])
    with pytest.raises(ValueError):
        runtime(rows[:-4], full=True)
    # Both values still produce a valid relative change, but for a different baseline.
    for name in ("perplexity", "fp16_perplexity"):
        rows[-1]["metrics"][name] *= 2
    with pytest.raises(ValueError, match="inconsistent FP16"):
        runtime(reversed(rows), full=True)


def test_benchmark_log_requires_each_metric_once():
    from paired import measurements

    sample = [
        f"precision {model} fp16 batch={b} median=24.37 IDs/s range=23..27"
        for model in ("0.5B", "3B", "SmolLM2")
        for b in (1, 8, 32)
    ] + [
        f"summary {model} fp16 load=1.1s rolling p95 first=Some(1.2s) ITL=Some(970µs)"
        for model in ("0.5B", "3B", "SmolLM2")
    ]
    got = measurements(sample)
    assert got["0.5B"]["p95_first_ms"] == 1200
    assert got["3B"]["p95_itl_ms"] == pytest.approx(0.97)
    for invalid in (sample[1:], sample + sample[-1:], sample[:-1]):
        with pytest.raises(ValueError):
            measurements(invalid)
