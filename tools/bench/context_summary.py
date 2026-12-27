"""Reduce the fixed-output context sweep. No GPU or third-party packages required."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(runs):
    assert sorted(r["trial"] for r in runs) == [0, 1, 2]
    first = runs[0]
    mode = first["mode"]
    n, t, c = first["input"], first["output"], first["clients"]
    assert all(r["command"] == first["command"] for r in runs)
    for r in runs:
        assert r["group"] == ("single" if c == 1 else "multi")
        assert len(bytes.fromhex(r["prompt_hash"])) == 32
        assert len(r["rows"]) == c and r["seconds"] >= max(
            x["total"] for x in r["rows"]
        )
        for x in r["rows"]:
            assert len(bytes.fromhex(x["sha256"])) == 32
            assert (x["prompt"], x["output"], x["events"], x["reason"]) == (
                n,
                t,
                t,
                "length",
            )
            assert 0 < x["first"] <= x["last"] <= x["total"]
        if mode not in ("flash", "no_flash"):
            m = r["metrics"]
            assert (
                m["completed"] == c
                and m["output_tokens"] == c * t
                and m["prompt_tokens"] == c * n
            )
            assert not any(
                m.get(k)
                for k in ("reused_tokens", "preemptions", "failed", "replayed_tokens")
            )
            if c == 1:
                decode = 0 if mode == "direct" else t - 1
                assert m.get("graph_replays", 0) == decode
                assert (
                    m["direct_steps"]
                    == math.ceil(n / (256 if mode == "larger" else 128))
                    + t
                    - 1
                    - decode
                )
    result = {k: first[k] for k in ("model", "clients", "input", "output", "mode")}
    result["first_ms"] = (
        median(median(x["first"] for x in r["rows"]) for r in runs) * 1000
    )
    result["wall_ms"] = median(r["seconds"] for r in runs) * 1000
    result["output_tps"] = 1000 * c * t / result["wall_ms"]
    if t > 1:
        result["stream_tps"] = median(
            median((t - 1) / (x["last"] - x["first"]) for x in r["rows"]) for r in runs
        )
    if first["metrics"]:
        for key in [
            "direct_steps",
            "graph_replays",
            "tokenization_seconds",
            "planning_seconds",
            "commit_seconds",
        ]:
            result[key.replace("_seconds", "_ms")] = median(
                r["metrics"].get(key, 0) for r in runs
            ) * (1000 if key.endswith("_seconds") else 1)
    if mode in ("events", "direct"):
        for name, stages in (
            # New detailed profiles separate the ordered KV scan from its merge.
            ("attention", ["attention", "kv_scan"]),
            ("projection_groups", ["qkv", "output", "gate_up", "down"]),
            ("graph", ["graph"]),
        ):
            result[name + "_ms"] = 1000 * median(
                sum(
                    r["metrics"].get("device_" + stage + "_seconds", 0)
                    for stage in stages
                )
                for r in runs
            )
        assert result["attention_ms"] > 0
    return result


def main(root):
    if not __debug__:
        raise RuntimeError("run without -O")
    groups = defaultdict(list)
    hashes = {}
    responses = {}
    for line in (root / "context.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["model"], r["clients"], r["input"]
        prompt = key + (r["trial"],)
        assert hashes.setdefault(prompt, r["prompt_hash"]) == r["prompt_hash"]
        response = prompt + (r["output"],)
        values = [x["sha256"] for x in r["rows"]]
        assert responses.setdefault(response, values) == values
        groups[key + (r["output"], r["mode"])].append(r)
    expected = set()
    for model in ("0.5B", "3B"):
        for c, n in [
            (1, 128),
            (1, 512),
            (1, 1024),
            (1, 2048),
            (1, 3968),
            (8, 128),
            (8, 768),
            (32, 128),
        ]:
            for mode in ("events", "normal", "flash", "split"):
                expected.add((model, c, n, 32, mode))
            if c == 1 and n in (128, 2048):
                for mode in ("larger", "no_flash", "direct"):
                    expected.add((model, c, n, 32, mode))
                expected.add((model, c, n, 1, "direct"))
    assert expected == set(groups)
    table = [summarize(groups[k]) for k in sorted(groups)]
    fields = list(dict.fromkeys(k for row in table for k in row))
    with (root / "context.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
