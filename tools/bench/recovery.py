"""Paired 9.2, candidate and llama.cpp release checks. See README.md."""

import argparse
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import context_summary
import receipts
import summarize
from regression import p95
from telemetry import GREEDY_SAMPLER, check_traces


@cache
def archived_digests():
    # Only the committed historical records predate per-invocation checksums.
    docs = Path(__file__).resolve().parents[2] / "docs"
    digests = set()
    for phase in ("9.2.1", "9.2.2"):
        with ZipFile(docs / f"phase-{phase}/runs.zip") as archive:
            for name in archive.namelist():
                digests.add(hashlib.sha256(archive.read(name)).hexdigest())
    return digests


def checksum(record):
    return hashlib.sha256(
        json.dumps(
            record, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def read_record(path):
    raw = path.read_bytes()
    record = json.loads(raw)
    if "checksum" in record:
        receipt = record.pop("checksum")
        if receipt != checksum(record):
            raise ValueError(f"changed invocation {path.name}")
        if "group" in record:
            check_traces(record)
    elif hashlib.sha256(raw).hexdigest() not in archived_digests():
        raise ValueError(f"unverified invocation {path.name}")
    return record


def check_stream(row):
    gaps = row["gaps_ms"]
    if (
        len(gaps) != row["events"] - 1
        or not 0 < row["first"] <= row["last"] <= row["total"] < math.inf
        or any(not 0 <= gap < math.inf for gap in gaps)
        or abs(sum(gaps) - 1000 * (row["last"] - row["first"])) > 0.000501 * len(gaps)
    ):
        raise ValueError("inconsistent stream timing")


def check_context(case):
    rows, metrics = case["rows"], case["metrics"]
    if (
        metrics.get("completed") != len(rows)
        or metrics.get("prompt_tokens") != sum(r["prompt"] for r in rows)
        or metrics.get("output_tokens") != sum(r["output"] for r in rows)
        or any(metrics.get(k) for k in ("preemptions", "replayed_tokens", "failed"))
    ):
        raise ValueError("inconsistent request counters")
    for row in rows:
        check_stream(row)


def check_sampler(record):
    if record.get("sampler") != GREEDY_SAMPLER:
        raise ValueError("unexpected archived sampler")


def orders(seed, confirm=False, same_head=False):
    # Each model and prompt cohort runs once in each direction. Rotate the
    # middle build so the candidate isn't always the second server.
    rng = random.Random(seed)
    forward = [("base", "run", "llama"), ("run", "llama", "base")]
    block = forward + [x[::-1] for x in forward]
    rng.shuffle(block)
    if same_head:
        block = [tuple(b for b in row if b != "llama") for row in block]
    return block if confirm else block + [x[::-1] for x in block]


def validate(records, seed, confirm=False, same_head=False):
    expected = [
        (p, b)
        for p, order in enumerate(orders(seed, confirm, same_head))
        for b in order
    ]
    if [(r["pair"], r["build"]) for r in records] != expected:
        raise ValueError("missing, duplicated or out-of-order invocation")
    if len({r["device"] for r in records}) != 1:
        raise ValueError("device changed")
    binaries, prompts = {}, {}
    last = 0
    for r in records:
        if not last <= r["started_ns"] < r["finished_ns"]:
            raise ValueError("overlapping or reordered invocations")
        last = r["finished_ns"]
        signature = r["binary"], r["command"]
        if binaries.setdefault(r["build"], signature) != signature:
            raise ValueError("binary or command changed")
        if prompts.setdefault(r["pair"] % 4, r["prompts"]) != r["prompts"]:
            raise ValueError("mismatched prompts")

    if len({digest for digest, _ in binaries.values()}) != len(binaries):
        raise ValueError("identical binaries")
    if binaries["base"][1][1:] != binaries["run"][1][1:]:
        raise ValueError("server configurations differ")


def interval(values, first):
    # Resample complete comparisons within each order, never individual tokens.
    rng = random.Random(921)
    bins = [
        [v for v, f in zip(values, first, strict=True) if f == key]
        for key in (True, False)
    ]
    estimates = sorted(
        median([x for group in bins for x in rng.choices(group, k=len(group))])
        for _ in range(2000)
    )
    return estimates[49], estimates[1949]


def contexts(pool, model, inputs, command, device, process, warmups):
    import context

    for i in (3, 4):
        n, _, _ = context.CASES["single"][i]
        with context.bench.monitor(context.bench.nv, device, process) as trace:
            context.measure(pool, "vulk", inputs[f"single-{i}-0--1"], n, 1)
        warmups.append({"input": n, **trace})
    for trial in range(3):
        for i in (4, 3) if trial == 1 else (3, 4):
            n, t, c = context.CASES["single"][i]
            prompts = inputs[f"single-{i}-0-{trial}"]
            with context.bench.monitor(context.bench.nv, device, process) as trace:
                result = context.measure(pool, "vulk", prompts, n, t)
            yield dict(
                model=model,
                mode="normal",
                group="single",
                clients=c,
                input=n,
                output=t,
                trial=trial,
                command=command,
                prompt_hash=context.bench.digest(json.dumps(prompts)),
                telemetry=trace,
                **result,
            )


def mixed(pool, inputs, cohort, device, process):
    import context

    for trial in range(-1, 3):
        prompts = (
            inputs[f"multi-1-{cohort}-{trial}"][:1]
            + inputs[f"multi-0-{cohort}-{trial}"][:7]
        )
        with context.bench.monitor(context.bench.nv, device, process) as trace:
            data = context.measure(
                pool,
                "vulk",
                prompts,
                [768] + [128] * 7,
                32,
                offsets_ms=range(0, 80, 10),
            )
            data["telemetry"] = trace
        if trial >= 0:
            yield dict(
                trial=trial,
                prompt_hash=context.bench.digest(json.dumps(prompts)),
                **data,
            )


def run(root, seed, models, confirm=None, same_head=False):
    import os

    import compare as bench
    import context

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    bench.nv.nvmlInit()
    nv = bench.nv
    device = bench.gpu_handle(nv)
    inputs, tests = bench.prepare(prose_only=same_head)
    prompts = [row[2] for row in tests if row[0] == "prose"]
    assert len(prompts) == 32
    for cohort in range(4):
        for trial in range(-1, 3):
            start = (trial + cohort + 1) % 4 * 8
            inputs[f"prose-0-{cohort}-{trial}"] = prompts[start : start + 8]
    long_inputs, _ = bench.prepare(context.CASES, prompts_only=True)
    root.mkdir(exist_ok=True, parents=True)
    experiment = receipts.manifest(
        root,
        confirm,
        receipts.snapshot(bench, models, inputs, long_inputs, seed, same_head),
    )
    with ThreadPoolExecutor(32) as pool:
        for model in models:
            for group in [confirm] if confirm else ("single", "multi"):
                profiles = [group] if group == "single" else ["multi", "prose"]
                for pair, order in enumerate(orders(seed, bool(confirm), same_head)):
                    cohort = pair % 4
                    group_inputs = [
                        prompt
                        for key, batch in inputs.items()
                        if key.split("-")[0] in profiles
                        and int(key.split("-")[2]) == cohort
                        for prompt in batch
                    ]
                    for build in order:
                        name = f"{model}-{group}-{pair}-{build}"
                        path = root / (name + ".json")
                        engine = "llama" if build == "llama" else "vulk"
                        cmd = bench.command(engine, model, group)
                        if engine == "vulk":
                            cmd[0] = f"{build}/target/release/vulk-server"
                        with Path(cmd[0]).open("rb") as f:
                            binary = hashlib.file_digest(f, "sha256").hexdigest()
                        info = {
                            "manifest": receipts.digest(experiment),
                            "model": model,
                            "group": group,
                            "build": build,
                            "pair": pair,
                            "seed": seed,
                            "command": cmd,
                            "binary": binary,
                            "prompts": [bench.digest(json.dumps(group_inputs))],
                            "device": nv.nvmlDeviceGetUUID(device),
                        }
                        receipts.match_receipt(info, experiment)
                        if path.exists():
                            saved = read_record(path)
                            if not all(saved[k] == v for k, v in info.items()):
                                raise ValueError(f"stale run {name}")
                            continue
                        info["started_ns"] = time.time_ns()
                        print("start", name, time.strftime("%T"), flush=True)
                        if nv.nvmlDeviceGetComputeRunningProcesses(device):
                            raise RuntimeError("GPU busy")
                        info["baseline"] = nv.nvmlDeviceGetMemoryInfo(device).used
                        with bench.server(
                            engine, model, group, root / (name + ".log"), args=cmd
                        ) as (proc, ready):
                            bench.check_residency(nv, device, proc)
                            info["ready"] = ready
                            if engine == "llama":
                                bench.check_llama(model, group_inputs, info)
                            time.sleep(3)
                            for profile in profiles:
                                info[profile] = [
                                    bench.measure(
                                        pool,
                                        device,
                                        proc,
                                        engine,
                                        inputs,
                                        profile,
                                        i,
                                        cohort,
                                        3,
                                        shape=shape,
                                    )
                                    for i, shape in enumerate(summarize.CASES[profile])
                                ]
                            if group == "single" and engine == "vulk":
                                info["warmups"] = []
                                info["context"] = list(
                                    contexts(
                                        pool,
                                        model,
                                        long_inputs,
                                        cmd,
                                        device,
                                        proc,
                                        info["warmups"],
                                    )
                                )
                            elif engine == "vulk":
                                info["mixed"] = list(
                                    mixed(pool, long_inputs, cohort, device, proc)
                                )
                            bench.check_residency(nv, device, proc)
                        info["finished_ns"] = time.time_ns()
                        check_traces(info)
                        if receipts.file_hash(cmd[0]) != binary:
                            raise ValueError("server changed during measurement")
                        info["checksum"] = checksum(info)
                        temp = path.with_suffix(".tmp")
                        temp.write_text(
                            json.dumps(info, allow_nan=False, separators=(",", ":"))
                        )
                        temp.replace(path)
                        print("done", name, time.strftime("%T"), flush=True)
                    matched = [
                        read_record(root / f"{model}-{group}-{pair}-{b}.json")
                        for b in ("base", "run")
                    ]
                    list(receipts.compare_outputs(*matched))
                    if group == "single":
                        list(target_rows(matched, model))
                    else:
                        list(arrival_rows(matched, model))
    receipts.manifest(
        root,
        confirm,
        receipts.snapshot(bench, models, inputs, long_inputs, seed, same_head),
    )


def compare_pairs(records, profile, index, reference):
    def metrics(r):
        values, rows = summarize.measurements(
            {**r, "group": profile, "cases": r[profile]}, index
        )
        case = r[profile][index]
        values["aggregate_tps"] = values["output_tps"]
        values["output_tps"] = median(
            case["output"] * len(batch) / dt for dt, batch in case["runs"]
        )
        values["p95_first_ms"] = p95(1000 * e["first"] for e in rows)
        for row in rows:
            check_stream(row)
        gaps = [gap for e in rows for gap in e["gaps_ms"]]
        values["p95_gap_ms"] = p95(gaps)
        values["max_gap_ms"] = max(gaps)
        return values

    a, b = (
        [metrics(r) for r in records if r["build"] == name]
        for name in (reference, "run")
    )
    first = [r["build"] == "run" for r in records if r["build"] in (reference, "run")][
        ::2
    ]
    ratios = [y["output_tps"] / x["output_tps"] for x, y in zip(a, b, strict=True)]
    lo, hi = interval(ratios, first)
    length, output, clients = summarize.CASES[profile][index]
    row = {
        "model": records[0]["model"],
        "profile": profile,
        "clients": clients,
        "input": length,
        "output": output,
        "reference": reference,
        "ratio": median(ratios),
        "aggregate_ratio": median(
            y["aggregate_tps"] / x["aggregate_tps"] for x, y in zip(a, b, strict=True)
        ),
        "block_1": median(ratios[:4]),
        "block_2": median(ratios[4:]) if len(ratios) > 4 else None,
        **{f"pair_{i}": v for i, v in enumerate(ratios)},
        "lower": lo,
        "upper": hi,
        "candidate_first": median(v for v, f in zip(ratios, first) if f),
        "reference_first": median(v for v, f in zip(ratios, first) if not f),
    }
    for key in a[0]:
        row[key] = median(m[key] for m in b)
        row["ref_" + key] = median(m[key] for m in a)
    return row


def arrival_rows(runs, model):
    expected = {}
    for r in runs:
        if r["build"] == "llama":
            continue
        assert [t["trial"] for t in r["mixed"]] == [0, 1, 2]
        for t in r["mixed"]:
            key = r["pair"] % 4, t["trial"]
            if expected.setdefault(key, t["prompt_hash"]) != t["prompt_hash"]:
                raise ValueError("mixed prompts changed")
            check_context(t)
            assert [e["prompt"] for e in t["rows"]] == [768] + [128] * 7
            for i, e in enumerate(t["rows"]):
                assert e["events"] == e["output"] == 32 and e["reason"] == "length"
                yield (
                    {
                        "model": model,
                        "build": r["build"],
                        "pair": r["pair"],
                        "trial": t["trial"],
                        "input": e["prompt"],
                        "offset_ms": 10 * i,
                        "arrival_ms": e["arrival_ms"],
                        "first_ms": e["first"] * 1000,
                        "p95_gap_ms": p95(e["gaps_ms"]),
                        "max_gap_ms": max(e["gaps_ms"]),
                    }
                )


def target_rows(runs, model):
    for i, n in enumerate((2048, 3968)):
        expected = {}
        cases = {"run": [], "base": []}
        for r in runs:
            if r["build"] == "llama":
                continue
            batch = [x for x in r["context"] if x["input"] == n]
            for x in batch:
                key = x["trial"]
                value = x["prompt_hash"], x["rows"][0]["sha256"]
                if expected.setdefault(key, value) != value:
                    raise ValueError("changed fixed context prompt or response")
            stats = context_summary.summarize(batch)
            cases[r["build"]].append(stats)
        first = median(r["first_ms"] for r in cases["run"])
        stream = median(r["stream_tps"] for r in cases["run"])
        limit = (
            (804.375045, 2778.428922) if model == "0.5B" else (2689.774003, 8748.760804)
        )[i] * (0.5 if i == 0 else 0.4)
        floor = ((140, 125) if model == "0.5B" else (34, 32))[i]
        yield (
            {
                "model": model,
                "input": n,
                "base_first_ms": median(r["first_ms"] for r in cases["base"]),
                "base_stream_tps": median(r["stream_tps"] for r in cases["base"]),
                "first_ms": first,
                "limit_ms": limit,
                "stream_tps": stream,
                "floor_tps": floor,
                "first_pass": first <= limit,
                "stream_pass": stream >= floor,
            }
        )


def reduce(root, seed, models, confirm=None, same_head=False):
    experiment = receipts.manifest(root, confirm)
    if (experiment is None and same_head) or (
        experiment is not None and experiment["same_head"] != same_head
    ):
        raise ValueError("wrong experiment type")
    parity_rows = []
    comparisons = []
    targets = []
    arrivals = []
    binaries = {}
    devices = set()
    traced = set()
    for model in models:
        for group in [confirm] if confirm else ("single", "multi"):
            runs = []
            for pair, order in enumerate(orders(seed, bool(confirm), same_head)):
                for build in order:
                    path = root / f"{model}-{group}-{pair}-{build}.json"
                    r = read_record(path)
                    if experiment is not None or "manifest" in r:
                        receipts.match_receipt(r, experiment)
                    elif (
                        hashlib.sha256(path.read_bytes()).hexdigest()
                        not in archived_digests()
                    ):
                        raise ValueError("current records require a manifest")
                    if (r["model"], r["group"], r["seed"]) != (model, group, seed):
                        raise ValueError("unexpected run")
                    devices.add(r["device"])
                    if (
                        len(devices) != 1
                        or binaries.setdefault(build, r["binary"]) != r["binary"]
                    ):
                        raise ValueError("device or binary changed across workloads")
                    runs.append(r)
            validate(runs, seed, bool(confirm), same_head)
            if experiment is not None:
                left, right = (
                    [r for r in runs if r["build"] == build]
                    for build in ("base", "run")
                )
                for a, b in zip(left, right, strict=True):
                    parity_rows.extend(receipts.compare_outputs(a, b))
            for r in runs:
                # Archived 9.2.1 runs lack timestamps. A new comparison must
                # sample every server, including both sides of each pair.
                traced.add("started_ns" in r[group][0])
                if len(traced) != 1:
                    raise ValueError("inconsistent telemetry across servers")
                if True in traced:
                    if group == "single" and r["build"] != "llama":
                        assert [w["input"] for w in r["warmups"]] == [2048, 3968]
                    check_traces(r, historical=experiment is None)
                if r["build"] == "llama":
                    check_sampler(r)
                    profiles = ["single"] if group == "single" else ["multi", "prose"]
                    assert r["verified_prompts"] == 4 * sum(
                        c for p in profiles for _, _, c in summarize.CASES[p]
                    )
                elif group == "single":
                    assert len(r["context"]) == 6
                    for x in r["context"]:
                        check_context(x)
                        assert x["mode"] == "normal" and x["clients"] == 1
                        assert x["model"] == model and x["command"] == r["command"]
                        assert x["output"] == 32
            for profile in [group] + (["prose"] if group == "multi" else []):
                for index in range(len(summarize.CASES[profile])):
                    for reference in ["base"] if same_head else ["base", "llama"]:
                        comparisons.append(
                            compare_pairs(runs, profile, index, reference)
                        )
            if group == "multi":
                arrivals.extend(arrival_rows(runs, model))
            else:
                targets.extend(target_rows(runs, model))
    summarize.write(root / "comparisons.csv", comparisons)
    if arrivals:
        summarize.write(root / "arrivals.csv", arrivals)
    if targets:
        summarize.write(root / "targets.csv", targets)
    if parity_rows:
        summarize.write(root / "parity.csv", parity_rows)
    if same_head:
        # Relative experiment only. Frozen release gates belong to the three-server run.
        return
    gates = []

    def gate(row, name, value, limit, passed):
        gates.append(
            {
                "model": row["model"],
                "profile": row.get("profile", "context"),
                "input": row["input"],
                "output": row.get("output", 32),
                "clients": row.get("clients", 1),
                "reference": row.get("reference", "absolute"),
                "metric": name,
                "value": value,
                "limit": limit,
                "passed": passed,
            }
        )

    for row in targets:
        gate(row, "first_ms", row["first_ms"], row["limit_ms"], row["first_pass"])
        gate(row, "stream_tps", row["stream_tps"], row["floor_tps"], row["stream_pass"])
    failures = [r for r in targets if not (r["first_pass"] and r["stream_pass"])]
    for r in comparisons:
        if r["reference"] == "base":
            gate(r, "throughput_ratio", r["ratio"], 0.98, r["ratio"] >= 0.98)
            for key in ("p95_first_ms", "p95_gap_ms"):
                limit = r["ref_" + key] * 1.05
                gate(r, key, r[key], limit, r[key] <= limit)
            if r["input"] == 2048:
                limit = 0.75 * (1.47175 if r["model"] == "0.5B" else 5.328292)
                gate(
                    r,
                    "joules_per_output",
                    r["joules_per_output"],
                    limit,
                    r["joules_per_output"] <= limit,
                )
            if r["ratio"] < 0.98 or any(
                r[k] > r["ref_" + k] * 1.05 for k in ("p95_first_ms", "p95_gap_ms")
            ):
                failures.append(r)
            if r["input"] == 2048 and r["joules_per_output"] > 0.75 * (
                1.47175 if r["model"] == "0.5B" else 5.328292
            ):
                failures.append(r)
        elif r["input"] == 128 and (r["model"] == "0.5B" or r["clients"] > 1):
            for key in ("ratio", "candidate_first", "reference_first"):
                gate(r, key, r[key], 1.0, r[key] > 1)
            if min(r["ratio"], r["candidate_first"], r["reference_first"]) <= 1:
                failures.append(r)
    summarize.write(root / "gates.csv", gates)
    if failures:
        raise SystemExit(f"{len(failures)} profiles need review, see {root}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "reduce"])
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=summarize.SIZES, default=summarize.SIZES
    )
    parser.add_argument("--seed", type=int, default=921)
    parser.add_argument(
        "--confirm",
        choices=("single", "multi"),
        help="repeat one balanced block separately from the full release run",
    )
    parser.add_argument(
        "--same-head",
        action="store_true",
        help="pair baseline with unset, independently of the release run",
    )
    args = parser.parse_args()
    root = args.root / f"confirm-{args.confirm}" if args.confirm else args.root
    action = run if args.action == "run" else reduce
    action(root, args.seed, args.models, args.confirm, args.same_head)
