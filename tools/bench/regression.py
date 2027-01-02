"""Reduce matched Phase 9.1 and 9.2 runs. Uses only the standard library."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import context_summary
import summarize


def p95(values):
    ordered = sorted(values)
    assert ordered and all(math.isfinite(x) and x >= 0 for x in ordered)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


def cohorts(root):
    baseline = summarize.collect(root, ["before"])
    runs = summarize.collect(root, ["speed", "prose"])
    assert len(baseline) == 6 and len(runs) == 48
    for (size, engine, group, pair), ref in sorted(baseline.items()):
        assert engine == "vulk" and pair == 0
        for i, (length, tokens, clients) in enumerate(summarize.CASES[group]):
            for build, selected in [
                ("9.1", [ref]),
                ("9.2", [runs[size, engine, group, p] for p in range(4)]),
            ]:
                assert all(r["command"] == ref["command"] for r in selected)
                metrics, rows = zip(*(summarize.measurements(r, i) for r in selected))
                events = [e for batch in rows for e in batch]
                gaps = [g for e in events for g in e.get("gaps_ms", [])]
                if gaps:
                    assert all(len(e["gaps_ms"]) == e["events"] - 1 for e in events)
                yield dict(
                    model=size,
                    group=group,
                    clients=clients,
                    input=length,
                    output=tokens,
                    phase=build,
                    trials=len(selected),
                    p95_first_ms=p95(1000 * e["first"] for e in events),
                    p95_gap_ms=p95(gaps) if gaps else None,
                    **{
                        k: median(m[k] for m in metrics)
                        for k in (
                            "output_tps",
                            "joules_per_output",
                            "vram_mib",
                            "clock_mhz",
                        )
                    },
                )


def answers(root):
    baseline = summarize.collect(root, ["previousanswers"])
    runs = summarize.collect(root, ["quality"])
    assert len(baseline) == 2 and len(runs) == 4
    for size in summarize.SIZES:
        key = size, "vulk", "multi", 0
        for subset in ("Easy", "Challenge", "prose"):
            a, b = (
                [row for row in source[key]["quality"] if row["subset"] == subset]
                for source in (baseline, runs)
            )
            assert [(x["id"], x["expected"]) for x in a] == [
                (x["id"], x["expected"]) for x in b
            ]
            assert all(
                x["reason"] == "length"
                and x["output"] == (64 if subset == "prose" else 1)
                for x in a + b
            )
            yield {
                "model": size,
                "subset": subset,
                "count": len(a),
                "unchanged": sum(
                    x["answer"] == y["answer"] for x, y in zip(a, b, strict=True)
                ),
                "previous_correct": sum(x["answer"] == x["expected"] for x in a)
                if subset != "prose"
                else None,
                "current_correct": sum(x["answer"] == x["expected"] for x in b)
                if subset != "prose"
                else None,
            }


def short(root):
    """Compare old and new servers on identical bursts in alternating order."""
    runs = summarize.collect(root, ["short"])
    pairs = 4
    assert len(runs) == 2 * len(summarize.SIZES) * pairs
    for size in summarize.SIZES:
        for idx, (_, _, clients) in enumerate(summarize.CASES["multi"][:2]):
            responses = {}
            for build in ("9.1", "9.2"):
                selected = [runs[size, build, "multi", p] for p in range(pairs)]
                for p, run in enumerate(selected):
                    assert (
                        run["command"][1:]
                        == runs[size, "9.1", "multi", p]["command"][1:]
                    )
                    assert run["command"][0].startswith(
                        "base/" if build == "9.1" else "final/run/"
                    )
                metrics, rows = zip(*(summarize.measurements(r, idx) for r in selected))
                for p, batch in enumerate(rows):
                    assert all(len(r["gaps_ms"]) == r["events"] - 1 for r in batch)
                    hashes = [r["sha256"] for r in batch]
                    assert responses.setdefault(p, hashes) == hashes
                yield {
                    "model": size,
                    "clients": clients,
                    "phase": build,
                    "pairs": pairs,
                    "output_tps": median(m["output_tps"] for m in metrics),
                    "p95_first_ms": p95(
                        1000 * r["first"] for batch in rows for r in batch
                    ),
                    "p95_gap_ms": p95(
                        g for batch in rows for r in batch for g in r["gaps_ms"]
                    ),
                }


def tails(root):
    runs = defaultdict(list)
    prompts = {}
    for line in (root / "tails.jsonl").read_text().splitlines():
        r = json.loads(line)
        profile = r["profile"]
        key = profile, r["pair"], r["trial"]
        assert prompts.setdefault(key, r["prompt_hash"]) == r["prompt_hash"]
        assert r["model"] == ("0.5B" if profile == "single" else "3B")
        runs[profile, r["phase"]].append(r)
    assert len(runs) == 6
    for profile, lengths, n in (
        ("single", [128], 128),
        ("prose", [128] * 8, 64),
        ("mixed", [128] * 7 + [768], 32),
    ):
        hashes = []
        for phase in ("9.1", "9.2"):
            batches = runs[profile, phase]
            assert [(r["pair"], r["trial"]) for r in batches] == [
                (p, i) for p in range(2) for i in range(3)
            ]
            assert all([e["prompt"] for e in r["rows"]] == lengths for r in batches)
            rows = [e for r in batches for e in r["rows"]]
            assert all(
                e["output"] == e["events"] == n
                and e["reason"] == "length"
                and len(e["gaps_ms"]) == n - 1
                for e in rows
            )
            hashes.append([e["sha256"] for e in rows])
            first = [1000 * e["first"] for e in rows]
            yield {
                "model": batches[0]["model"],
                "profile": profile,
                "phase": phase,
                "requests": len(rows),
                "output_tps": len(rows) * n / sum(r["seconds"] for r in batches),
                "first_ms": median(first),
                "p95_first_ms": p95(first),
                "p95_gap_ms": p95(g for e in rows for g in e["gaps_ms"]),
            }
        if profile != "prose":
            assert hashes[0] == hashes[1]


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_context(run, build, legacy):
    label = f"{build} {run['model']} {run['mode']} trial {run['trial']}"
    rows, seconds = run["rows"], run["seconds"]
    if len(rows) != run["clients"] or not _finite(seconds) or seconds <= 0:
        raise ValueError(f"{label}: invalid request count or duration")
    for i, row in enumerate(rows):
        request = f"{label} request {i}"
        first, last, total = (row.get(k) for k in ("first", "last", "total"))
        if not (
            all(map(_finite, (first, last, total)))
            and 0 < first < last <= total <= seconds
        ):
            raise ValueError(f"{request}: invalid stream times")
        if legacy:
            if "gaps_ms" in row:
                raise ValueError(f"{request}: unexpected gaps in the 9.1 control")
            continue
        gaps = row.get("gaps_ms")
        # Each gap was rounded independently to 0.001 ms.
        if (
            not isinstance(gaps, list)
            or type(row.get("events")) is not int
            or len(gaps) != row["events"] - 1
            or any(not _finite(g) or g < 0 for g in gaps)
            or abs(math.fsum(gaps) - 1000 * (last - first)) > 0.0005 * len(gaps) + 1e-8
        ):
            raise ValueError(f"{request}: missing or inconsistent gaps_ms")
    if run["mode"] == "mixed":
        metrics = run["metrics"]
        if (
            metrics.get("completed") != len(rows)
            or metrics.get("output_tokens") != run["output"] * len(rows)
            or metrics.get("prompt_tokens") != sum(run["input"])
            or any(
                metrics.get(k)
                for k in ("reused_tokens", "preemptions", "failed", "replayed_tokens")
            )
        ):
            raise ValueError(f"{label}: inconsistent mixed counters")


def context(root):
    groups = defaultdict(list)
    prompts = {}
    responses = {}
    for build, name in [("9.1", "before-ctx"), ("9.2", "after-ctx")]:
        for line in (root / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(line)
            size, mode, clients = r["model"], r["mode"], r["clients"]
            length = r["input"]
            assert r["output"] == 32
            if mode == "mixed":
                assert length == [128] * 7 + [768] and clients == 8
                assert [e["prompt"] for e in r["rows"]] == length
                assert all(
                    e["events"] == e["output"] == 32 and e["reason"] == "length"
                    for e in r["rows"]
                )
                length = "7x128+768"
            key = size, clients, length, r["trial"]
            assert prompts.setdefault(key, r["prompt_hash"]) == r["prompt_hash"]
            hashes = [e["sha256"] for e in r["rows"]]
            assert responses.setdefault(key, hashes) == hashes
            groups[size, clients, length, build, mode].append(r)
    expected = set()
    for model in summarize.SIZES:
        for clients, length in [(1, n) for n in (128, 512, 1024, 2048, 3968)] + [
            (8, 128),
            (8, 768),
            (32, 128),
            (8, "7x128+768"),
        ]:
            for build in ["9.1", "9.2"]:
                mode = "mixed" if isinstance(length, str) else "normal"
                expected.add((model, clients, length, build, mode))
                if clients == 1 and build == "9.2":
                    expected.add((model, clients, length, build, "events"))
    assert set(groups) == expected
    for key, trials in groups.items():
        size, clients, length, build, mode = key
        assert sorted(r["trial"] for r in trials) == [0, 1, 2]
        # The ordinary 9.1 control predates gap logging. Its mixed run has gaps.
        legacy = build == "9.1" and mode == "normal"
        for run in trials:
            _check_context(run, build, legacy)
        if mode == "mixed":
            data = {
                "first_ms": 1000
                * median(median(e["first"] for e in r["rows"]) for r in trials),
                "output_tps": clients * 32 / median(r["seconds"] for r in trials),
            }
        else:
            data = context_summary.summarize(trials)
        gaps = (
            []
            if legacy
            else [g for r in trials for e in r["rows"] for g in e["gaps_ms"]]
        )
        yield dict(
            model=size,
            clients=clients,
            input=length,
            phase=build,
            mode=mode,
            p95_first_ms=p95(1000 * e["first"] for r in trials for e in r["rows"]),
            p95_gap_ms=p95(gaps) if gaps else None,
            **{
                k: data.get(k)
                for k in (
                    "first_ms",
                    "output_tps",
                    "stream_tps",
                    "attention_ms",
                    "projection_groups_ms",
                )
            },
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with validation enabled")
    root = Path(sys.argv[1])
    summarize.write(root / "answers.csv", list(answers(root)))
    summarize.write(root / "tails.csv", list(tails(root)))
    summarize.write(root / "short.csv", list(short(root)))
    summarize.write(root / "regression.csv", list(cohorts(root)))
    summarize.write(root / "context.csv", list(context(root)))
