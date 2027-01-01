"""Isolate prompt length under constant generation length using the paired HTTP harness."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import compare as bench

CASES = {
    "single": [(n, 32, 1) for n in (128, 512, 1024, 2048, 3968)],
    "multi": [(128, 32, 8), (768, 32, 8), (128, 32, 32)],
}
FLAGS = {
    "events": ["--profile", "detailed"],
    "direct": ["--profile", "detailed", "--cuda-graphs", "off"],
    "normal": [],
    "mixed": [],
    "larger": ["--prefill-chunk", "256"],
    "flash": [],
    "no_flash": [],
}


def metrics():
    result = {}
    for line in bench.call("/metrics").decode().splitlines():
        if line.startswith("vulk_") and "_total " in line:
            key, value = line.split()
            result[key[5:-6]] = float(value)
    return result


def measure(pool, engine, prompts, length, outputs, *, offsets_ms=None):
    clients = len(prompts)
    vulk = engine == "vulk"
    cache = (
        "vulk_reused_tokens_total" if vulk else "llamacpp:prompt_tokens_cached_total"
    )
    cached = bench.metric(cache)
    before = metrics() if vulk else {}
    seconds, rows = bench.burst(pool, prompts, outputs, offsets_ms=offsets_ms)
    assert cached == bench.metric(cache)
    lengths = [length] * clients if isinstance(length, int) else length
    for r, expected in zip(rows, lengths, strict=True):
        assert (r["prompt"], r["output"], r["reason"], r["events"]) == (
            expected,
            outputs,
            "length",
            outputs,
        )
        r["sha256"] = bench.digest(r.pop("text"))
    delta = {}
    if vulk:
        for _ in range(100):
            after = metrics()
            delta = {
                k: v - before.get(k, 0)
                for k, v in after.items()
                if v != before.get(k, 0)
            }
            if delta.get("completed") == clients:
                break
            time.sleep(0.01)
        assert delta.get("completed") == clients
        assert delta["prompt_tokens"] == sum(lengths)
        assert delta["output_tokens"] == outputs * clients
        assert not any(
            delta.get(k) for k in ("preemptions", "replayed_tokens", "failed")
        )
    return {"seconds": seconds, "rows": rows, "metrics": delta}


def main(args):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    bench.nv.nvmlInit()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device = bench.gpu_handle(bench.nv)
    bench.CASES = CASES
    examples, _ = bench.prepare()
    if args.mode == "mixed":
        # Pair the first short cohort with a fresh long request, including warm-up.
        args.groups = ["multi"]
        for trial in range(-1, 3):
            examples[f"multi-0-0-{trial}"][-1] = examples[f"multi-1-0-{trial}"][-1]
        CASES["multi"] = [([128] * 7 + [768], 32, 8)]
    engine = "llama" if args.mode in ("flash", "no_flash") else "vulk"
    default = bench.command

    def command(*params):
        cmd = default(*params) + FLAGS[args.mode]
        if args.mode == "no_flash":
            cmd[cmd.index("-fa") + 1] = "off"
        return cmd

    bench.command = command
    with ThreadPoolExecutor(32) as pool:
        for size in args.models:
            for group in args.groups:
                label = f"{args.mode}-{size}-{group}"
                assert not bench.nv.nvmlDeviceGetComputeRunningProcesses(device)
                print("starting", label, flush=True)
                with (
                    bench.server(engine, size, group, Path(label + ".log")) as (
                        proc,
                        _,
                    ),
                    Path(label + ".jsonl").open("x") as out,
                ):
                    bench.check_residency(bench.nv, device, proc)
                    cmd = command(engine, size, group)
                    cases = CASES[group]
                    indices = list(range(len(cases)))
                    if args.mode in ("direct", "no_flash", "larger"):
                        indices = [0, 3] if group == "single" else [1]
                    for i in indices:
                        n, _, _ = cases[i]
                        measure(pool, engine, examples[f"{group}-{i}-0--1"], n, 1)
                    for trial in range(3):
                        for i in indices if trial != 1 else indices[::-1]:
                            n, _, clients = cases[i]
                            prompts = examples[f"{group}-{i}-0-{trial}"]
                            if engine == "llama":
                                for prompt in prompts:
                                    ids = json.loads(
                                        bench.call(
                                            "/tokenize",
                                            {
                                                "content": prompt,
                                                "add_special": False,
                                                "parse_special": True,
                                            },
                                        )
                                    )["tokens"]
                                    assert (
                                        ids
                                        == tokenizer.encode(
                                            prompt, add_special_tokens=False
                                        ).ids
                                    )
                            for count in (1, 32) if args.mode == "direct" else (32,):
                                energy = bench.nv.nvmlDeviceGetTotalEnergyConsumption
                                start = energy(device)
                                row = measure(pool, engine, prompts, n, count)
                                row["energy_j"] = (energy(device) - start) / 1000
                                row.update(
                                    mode=args.mode,
                                    model=size,
                                    group=group,
                                    trial=trial,
                                    command=cmd,
                                    input=n,
                                    output=count,
                                    clients=clients,
                                    prompt_hash=bench.digest(json.dumps(prompts)),
                                )
                                print(
                                    json.dumps(row, allow_nan=False),
                                    file=out,
                                    flush=True,
                                )
                                print(
                                    label,
                                    trial,
                                    n,
                                    clients,
                                    count,
                                    round(
                                        median(r["first"] for r in row["rows"]) * 1000,
                                        1,
                                    ),
                                    round(
                                        sum(
                                            row["metrics"].get(
                                                f"device_{stage}_seconds", 0
                                            )
                                            for stage in ("attention", "kv_scan")
                                        )
                                        * 1000,
                                        1,
                                    ),
                                    flush=True,
                                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=FLAGS)
    p.add_argument("--models", nargs="+", choices=bench.SIZES, default=bench.SIZES)
    p.add_argument("--groups", nargs="+", choices=CASES, default=list(CASES))
    tokenizer = bench.Tokenizer.from_file("models/0.5B/tokenizer.json")
    main(p.parse_args())
