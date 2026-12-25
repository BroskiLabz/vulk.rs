"""Validate paired T4 measurements and produce CSV tables. Python standard library only."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

ENGINES = ("vulk", "llama")
SIZES = ("0.5B", "3B")
CASES = {
    "single": [(128, 128, 1), (2048, 64, 1)],
    "multi": [(128, 64, 8), (128, 64, 32), (768, 32, 8)],
    "prose": [(128, 64, 8)],
}


def write(path, rows):
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        for row in rows:
            table.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def measurements(run, idx):
    x = run["cases"][idx]
    shape = CASES[run["group"]][idx]
    assert (x["input"], x["output"], x["clients"]) == shape
    length, n, clients = shape
    assert x["case"] == idx and len(x["runs"]) == 3
    assert all(
        len(rows) == clients and dt >= max(r["total"] for r in rows)
        for dt, rows in x["runs"]
    )
    rows = [r for _, batch in x["runs"] for r in batch]
    assert all(
        (r["prompt"], r["output"], r["reason"]) == (length, n, "length") for r in rows
    )
    assert all(0 < r["first"] < r["last"] <= r["total"] for r in rows)
    count = n * len(rows)
    gpu, rss, clocks, temp, util = zip(*(sample[1:] for sample in x["samples"]))
    assert x["energy_j"] > 0 and x["seconds"] >= sum(dt for dt, _ in x["runs"]) > 0
    return {
        "output_tps": count / x["seconds"],
        "joules_per_output": x["energy_j"] / count,
        "vram_mib": (max(gpu) - run["baseline"]) / 2**20,
        "rss_mib": max(rss) / 2**20,
        "cpu_cores": x["cpu_s"] / x["seconds"],
        "clock_mhz": median(clocks),
        "peak_c": max(temp),
        "util_pct": median(util),
        "ready_s": run["ready"],
    }, rows


def stable_prose(rows):
    # In compare.py each pair rotates which eight prompts go to warm-up.
    hashes = [[] for _ in range(32)]
    assert len(rows) == 4 * 3 * 8
    for i, row in enumerate(rows):
        pair, offset = divmod(i, 24)
        hashes[(8 * (pair + 1) + offset) % 32].append(row["sha256"])
    assert all(len(sample) == 3 for sample in hashes)
    return sum(len(set(sample)) == 1 for sample in hashes)


def speed(runs, *, bounded=False):
    pairs = []
    summary = []
    for size in SIZES:
        for group, cases in CASES.items():
            if bounded and group == "prose":
                continue
            for idx, (length, n, clients) in enumerate(cases):
                key = {
                    "model": size,
                    "profile": group,
                    "input": length,
                    "output": n,
                    "clients": clients,
                }
                metrics = {e: [] for e in ENGINES}
                responses = {e: [] for e in ENGINES}
                for p in range(1 if bounded else 4):
                    for e in ENGINES:
                        run = runs[size, e, group, p]
                        assert run["command"] == runs[size, e, group, 0]["command"]
                        assert len(run["cases"]) == len(cases)
                        if e == "llama":
                            assert run["verified_prompts"] == 4 * sum(
                                c for _, _, c in cases
                            )
                        m, rows = measurements(run, idx)
                        metrics[e].append(m)
                        responses[e].extend(rows)
                        pairs.append({**key, "pair": p, "engine": e, **m})
                a, b = (metrics[e] for e in ENGINES)
                ratios = [
                    u["output_tps"] / v["output_tps"] for u, v in zip(a, b, strict=True)
                ]
                same = sum(
                    u["sha256"] == v["sha256"]
                    for u, v in zip(*responses.values(), strict=True)
                )
                for e in ENGINES:
                    rows = responses[e]
                    first = sorted(1000 * r["first"] for r in rows)
                    summary.append(
                        {
                            **key,
                            "engine": e,
                            "requests": len(rows),
                            "same_text": same,
                            "stable_prose_of_32": stable_prose(rows)
                            if group == "prose"
                            else None,
                            **{k: median(m[k] for m in metrics[e]) for k in a[0]},
                            "first_ms": median(first),
                            "p95_first_ms": first[math.ceil(0.95 * len(first)) - 1],
                            "end_ms": median(1000 * r["total"] for r in rows),
                            "stream_tps": median(
                                (n - 1) / (r["last"] - r["first"]) for r in rows
                            ),
                            "paired_vulk_over_llama": median(ratios),
                            "ratio_min": min(ratios),
                            "ratio_max": max(ratios),
                        }
                    )
    return pairs, summary


def quality(runs):
    table = []
    for size in SIZES:
        a, b = (runs[size, e, "multi", 0]["quality"] for e in ENGINES)
        assert (
            len(a)
            == len(b)
            == runs[size, "llama", "multi", 0]["verified_prompts"]
            == 288
        )
        assert [(r["id"], r["expected"], r["subset"]) for r in a] == [
            (r["id"], r["expected"], r["subset"]) for r in b
        ]
        for subset in ("Easy", "Challenge", "prose"):
            x, y = ([r for r in rows if r["subset"] == subset] for rows in (a, b))
            assert (
                len({r["id"] for r in x})
                == len(x)
                == (32 if subset == "prose" else 128)
            )
            row = {
                "model": size,
                "subset": subset,
                "n": len(x),
                "same": sum(
                    r["answer"] == s["answer"] for r, s in zip(x, y, strict=True)
                ),
            }
            for e, answers in zip(ENGINES, (x, y), strict=True):
                assert all(r["reason"] == "length" for r in answers)
                if subset != "prose":
                    assert all(r["output"] == 1 for r in answers)
                    row[e + "_correct"] = sum(
                        r["expected"] == r["answer"] for r in answers
                    )
                else:
                    assert all(r["output"] == 64 for r in answers)
            table.append(row)
    return table


def perplexity(root):
    lines = (root / "rustscore.log").read_text().splitlines()
    rust = [json.loads(l.split("runtime ", 1)[1]) for l in lines if "runtime {" in l]
    assert len(rust) == 8
    rows = []
    for size in SIZES:
        docs = [
            line.split()
            for line in (root / f"llama-{size}.nll").read_text().splitlines()
        ]
        for split, num, tokens in (
            ("dev", 20, 10220),
            ("heldout", 50, 51150),
            ("long", 4, 16380),
            ("original", 16, 680),
        ):
            (ref,) = [r for r in rust if r["model"] == size and r["split"] == split]
            assert ref["kv"] == ref["weights"] == "fp16"
            assert (
                ref["metrics"]["tokens"] == tokens == sum(int(n) for n, _ in docs[:num])
            )
            a = ref["metrics"]["perplexity"]
            b = math.exp(sum(float(loss) for _, loss in docs[:num]) / tokens)
            assert a >= 1 and b >= 1 and math.isfinite(a + b)
            rows.append(
                {
                    "model": size,
                    "split": split,
                    "labels": tokens,
                    "vulk": a,
                    "llama": b,
                    "delta_pct": 100 * (a / b - 1),
                }
            )
            docs = docs[num:]
        assert not docs
    return rows


def collect(root, modes):
    runs = {}
    for mode in modes:
        for line in (root / f"{mode}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["engine"] == "llama":
                s = r["sampler"]
                assert (
                    s["repeat_penalty"] == 1
                    and s["repeat_last_n"] == 0
                    and s["top_p"] == 1
                    and s["min_p"] == 0
                    and s["temperature"] == 0
                    and s["samplers"] == ["temperature"]
                    and s["backend_sampling"]
                )
            key = r["model"], r["engine"], r["group"], r["pair"]
            assert key not in runs
            runs[key] = r
    return runs


def main(root):
    if not __debug__:
        raise RuntimeError("run without -O to validate the measurements")
    runs = collect(root, ["speed", "prose"])
    scores = collect(root, ["quality"])
    assert len(runs) == 48 and len(scores) == 4
    pairs, summary = speed(runs)
    answers = quality(scores)
    losses = perplexity(root)
    if (root / "budget.jsonl").exists():
        control = collect(root, ["budget"])
        assert len(control) == 8
        for key, run in control.items():
            limits = (
                ["--prefill-chunk", "256", "--max-batch-tokens", "256"]
                if run["engine"] == "vulk"
                else ["-b", "256", "-ub", "256"]
            )
            assert run["command"] == runs[key]["command"] + limits
        _, bounded = speed(control, bounded=True)
        write(root / "budget.csv", bounded)
    write(root / "pairs.csv", pairs)
    write(root / "summary.csv", summary)
    write(root / "quality.csv", answers)
    write(root / "perplexity.csv", losses)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
