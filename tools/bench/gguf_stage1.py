"""Private, offline GGUF comparison. Run from the checkout after the correctness gates."""

import argparse
import concurrent.futures
import csv
import hashlib
import http.client
import itertools
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SIZES = ("0.5B", "3B")
FORMATS = ("dir", "gguf", "llama")
EXPECTED = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220]
EXPECTED_HASH = hashlib.sha256(b"1, 2, 3, 4, ").hexdigest()
SAMPLE_MS = 500
MAX_GAP_NS = 3 * SAMPLE_MS * 1_000_000
TRIALS = {
    "batch-1": (1, 5),
    "batch-8": (8, 5),
    "batch-32": (32, 5),
    **{f"context-{n}": (1, 2) for n in (128, 512, 2048, 3968, 8192, 16384)},
    "pressure-68-false": (2, 4),
    "pressure-64-false": (2, 4),
    "pressure-64-true": (2, 4),
}
TEST = "model::gguf::parity::workload::gguf_measure"
PORT = 18942
median = statistics.median


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule(seed):
    # Balance all six permutations, including the position of the reference.
    rng = random.Random(seed)
    plan = []
    for size in SIZES:
        orders = list(itertools.permutations(FORMATS)) * 2
        rng.shuffle(orders)
        for pair, order in enumerate(orders):
            plan.append({"size": size, "pair": pair, "order": list(order)})
    return plan


def quantile(values, p):
    if not values or not 0 < p <= 100:
        raise ValueError("missing timing samples")
    return sorted(values)[math.ceil(p * len(values) / 100) - 1]


def paired(rows, rate=True):
    if len(rows) != 12 or {p for p, _, _ in rows} != set(range(12)):
        raise ValueError("duplicate or missing pair")
    if any(sum(o == order for _, o, _ in rows) != 6 for order in ("AB", "BA")):
        raise ValueError("unbalanced order")
    if any(not math.isfinite(v) for _, _, v in rows):
        raise ValueError("invalid paired measurement")
    split = {
        order: median(v for _, o, v in rows if o == order) for order in ("AB", "BA")
    }
    values = [v for _, _, v in rows]
    estimate = median(values)
    omitted = [median(values[:i] + values[i + 1 :]) for i in range(len(rows))]

    def regressed(pct):
        # Ratios exactly on the threshold can round a few ulps past it.
        return pct < -3 - 1e-10 if rate else pct > 5 + 1e-10

    return {
        "median_pct": estimate,
        "regressed": regressed(estimate),
        "gate_unstable": any(regressed(v) != regressed(estimate) for v in omitted),
        "by_order": split,
        "opposite_sign": split["AB"] * split["BA"] < 0,
        "omit_one_range": [min(omitted), max(omitted)],
        "sign_unstable": any((v > 0) != (estimate > 0) for v in omitted),
    }


def checked(group, rows):
    batch, count = TRIALS[group]
    if len(rows) != count + 1:
        raise ValueError("missing trials")
    for i, row in enumerate(rows):
        if row["trial"] != i or row["warmup"] is not (i == 0) or row["batch"] != batch:
            raise ValueError("duplicate trial, wrong batch or warmup")
        if row["start_ns"] >= row["end_ns"] or row["length_stops"] != batch:
            raise ValueError("invalid timing window or finish")
        if i and row["start_ns"] < rows[i - 1]["end_ns"]:
            raise ValueError("overlapping trials")
        if any(
            row[k]
            for k in ("cancelled", "rejected", "failed", "capacity_stops", "skipped")
        ):
            raise ValueError("unexpected stop or cache hit")
        if row["completed"] != batch or len(row["ids"]) != batch:
            raise ValueError("incomplete generation")
        expected = 32 if group.startswith("context-") else 12
        if row["output"] != expected or any(len(ids) != expected for ids in row["ids"]):
            raise ValueError("invalid output length")
        if group.startswith("batch-") and any(ids != EXPECTED for ids in row["ids"]):
            raise ValueError("pinned greedy ID mismatch")
        if len(row["itl_ns"]) != batch * (row["output"] - 1) or row["elapsed_ns"] <= 0:
            raise ValueError("invalid latency samples")
        if len(row["first_token_ns"]) != batch or len(row["end_to_end_ns"]) != batch:
            raise ValueError("missing latency samples")
        for key in (
            "first_ns",
            "first_token_ns",
            "itl_ns",
            "visible_gap_ns",
            "end_to_end_ns",
        ):
            if any(type(ns) is not int or ns < 0 for ns in row[key]):
                raise ValueError(f"invalid {key} timing")
        if row["prefilled"] != row["input"] * batch:
            raise ValueError("wrong prefill count")
        if group.startswith("pressure-"):
            pressure = group.startswith("pressure-64-")
            pages = 64 if pressure else 68
            if row["input"] != 512 or row["pool_bytes"] != row["page_bytes"] * pages:
                raise ValueError("unexpected KV geometry")
            if row["restore_bytes"] != row["offload_bytes"]:
                raise ValueError("unbalanced KV transfer")
            if row["admission_probe_rejections"] != int(pressure and i == 0):
                raise ValueError("admission probe")
            if row["preemptions"] != int(pressure):
                raise ValueError("unexpected preemption count")
            if group.endswith("false") and row["replay"] != 512 * int(pressure):
                raise ValueError("unexpected replay")
            if group.endswith("false") and row["offload_bytes"]:
                raise ValueError("transfer with offload disabled")
            # Auto can spill a full prompt or fall back to replay.
            if group.endswith("true") and (row["offload_bytes"], row["replay"]) not in (
                (32 * row["page_bytes"], 0),
                (0, 512),
            ):
                raise ValueError("incomplete auto offload or replay")
        elif group.startswith("context-") and int(group.split("-")[1]) != row["input"]:
            raise ValueError("incorrect context")
    return rows[1:]


def stats(record):
    if set(record["groups"]) != set(TRIALS):
        raise ValueError("incomplete workload matrix")
    if record["capture_failures"] or not record["captures"]:
        raise ValueError("graph capture was unavailable")
    timing = {
        "load_ms": record["load_ns"] / 1e6,
        "tokenizer_ready_ms": record["tokenizer"]["tokenizer_ready_ns"] / 1e6,
        "encoding_us": median(record["tokenizer"]["encoding_ns"]) / 1e3,
        "host_peak_mib": record["peak_host_kib"] / 1024,
    }
    if len(record["prefix"]) != 2:
        raise ValueError("prefix scope cases")
    for n, group in zip((256, 257), record["prefix"], strict=True):
        expected = [0, (n - 1) // 16 * 16, 0, 0]
        actual = [(r["skipped"], r["prefilled"]) for r in group]
        if actual != [(k, n - k) for k in expected]:
            raise ValueError("prefix accounting mismatch")
    for name, all_rows in record["groups"].items():
        rows = checked(name, all_rows)
        timing[name + "/total_ids_s"] = median(
            r["batch"] * r["output"] * 1e9 / r["elapsed_ns"] for r in rows
        )
        for metric in (
            "first_ns",
            "first_token_ns",
            "itl_ns",
            "visible_gap_ns",
            "end_to_end_ns",
        ):
            samples = [t for r in rows for t in r[metric]]
            if metric in ("first_ns", "visible_gap_ns") and not samples:
                continue
            for p in (50, 95):
                timing[f"{name}/{metric[:-3]}_p{p}_ms"] = quantile(samples, p) / 1e6
        if name.startswith("context-"):
            if any(r["mixed_exec_ns"] or r["replay"] for r in rows):
                raise ValueError("nonisolated context workload")
            timing[name + "/prefill_exec_ids_s"] = median(
                r["input"] * 1e9 / r["prefill_exec_ns"] for r in rows
            )
            timing[name + "/decode_exec_ids_s"] = median(
                (r["output"] - 1) * 1e9 / r["decode_exec_ns"] for r in rows
            )
            # Single stream, no queueing. Includes submission and first sampling.
            timing[name + "/prefill_to_first_ids_s"] = median(
                r["input"] * 1e9 / r["first_token_ns"][0] for r in rows
            )
            timing[name + "/decode_ids_s"] = median(
                len(r["itl_ns"]) * 1e9 / sum(r["itl_ns"]) for r in rows
            )
    return timing


def compare_ids(left, right):
    if left["input_ids"] != right["input_ids"]:
        raise ValueError("input ID mismatch")
    for name in TRIALS:
        a, b = left["groups"][name], right["groups"][name]
        if [r["ids"] for r in a] != [r["ids"] for r in b]:
            raise ValueError("paired output ID mismatch: " + name)
    for a, b in zip(left["prefix"], right["prefix"], strict=True):
        if [r["ids"] for r in a] != [r["ids"] for r in b]:
            raise ValueError("prefix schedule mismatch")


@contextmanager
def samples(path):
    fields = (
        "timestamp,uuid,name,pstate,temperature.gpu,clocks.sm,clocks.mem,"
        "utilization.gpu,memory.used,power.draw"
    )
    cmd = [
        "stdbuf",
        "-oL",
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=" + fields,
        "--format=csv,noheader,nounits",
        "-lms",
        str(SAMPLE_MS),
    ]
    with path.open("x") as stream:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

        def consume():
            for line in proc.stdout:
                stream.write(str(time.time_ns()) + "," + line)
                stream.flush()

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        try:
            time.sleep(1)
            if proc.poll() is not None:
                raise RuntimeError("telemetry failed to start")
            yield
            if proc.poll() is not None:
                raise RuntimeError("telemetry stopped early")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            reader.join(timeout=5)
            proc.stdout.close()


def telemetry(path, uuid, start_ns, end_ns):
    if end_ns <= start_ns:
        raise ValueError("invalid GPU timing window")
    seconds = (end_ns - start_ns) / 1e9
    with path.open() as f:
        rows = [r for r in csv.reader(f, skipinitialspace=True) if r]
    if len(rows) < max(2, seconds * 1.4) or any(
        len(r) != 11 or r[2] != uuid for r in rows
    ):
        raise ValueError("incomplete or wrong GPU trace")
    stamps = [int(r[0]) for r in rows]
    if any(b <= a for a, b in itertools.pairwise(stamps)):
        raise ValueError("duplicate or reordered GPU samples")
    # Ignore samples collected while waiting for nvidia-smi to start.
    inside = [s for s in stamps if start_ns <= s <= end_ns]
    if not inside or any(
        b - a > MAX_GAP_NS for a, b in itertools.pairwise([start_ns, *inside, end_ns])
    ):
        raise ValueError("GPU trace has a coverage gap")
    return {
        "samples": len(rows),
        "median_sm_mhz": median(float(r[6]) for r in rows),
        "peak_mib": max(int(r[9]) for r in rows),
        "max_temp_c": max(int(r[5]) for r in rows),
    }


def call(path, obj=None, timeout=180):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        if obj is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST", path, json.dumps(obj), {"Content-Type": "application/json"}
            )
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"{path} HTTP {res.status}")
        data = res.read()
        return data if obj is None else json.loads(data)
    finally:
        conn.close()


def completion(body, barrier):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    pieces, stamps = [], []
    finish = usage = None
    try:
        barrier.wait(30)
        start_ns = time.time_ns()
        begin = time.perf_counter_ns()
        conn.request(
            "POST", "/v1/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"completion HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            packet = json.loads(line[5:])
            usage = packet.get("usage") or usage
            for choice in packet["choices"]:
                finish = choice.get("finish_reason") or finish
                if choice.get("text"):
                    stamps.append(time.perf_counter_ns() - begin)
                    pieces.append(choice["text"])
        else:
            raise RuntimeError("incomplete stream")
        elapsed = time.perf_counter_ns() - begin
        if not usage or not stamps or finish not in ("stop", "length"):
            raise RuntimeError("missing completion metadata")
        return {
            "start_ns": start_ns,
            "monotonic_ns": begin,
            "output": usage["completion_tokens"],
            "input": usage["prompt_tokens"],
            "finish": finish,
            "times_ns": stamps,
            "elapsed_ns": elapsed,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "text_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
        }
    finally:
        conn.close()


def command(kind, size, llama):
    directory = Path(os.environ["VULK_MODELS"]) / size
    gguf = Path(os.environ["VULK_GGUF"]) / size / (size + ".gguf")
    bind = ["--host", "127.0.0.1", "--port", str(PORT)]
    if kind != "llama":
        return [
            "target/release/vulk-server",
            "--model",
            str(directory if kind == "dir" else gguf),
            "--model-name",
            "qwen",
            "--context",
            "1024",
            "--max-active",
            "32",
            "--pages",
            "2048",
            "--weight-precision",
            "fp16",
            "--kv-precision",
            "fp16",
            "--speculation",
            "off",
            *bind,
        ]
    return [
        str(llama),
        "-m",
        str(gguf),
        "--alias",
        "qwen",
        "-ngl",
        "999",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-np",
        "32",
        "-c",
        "32768",
        "-t",
        "4",
        "--fit",
        "off",
        "--backend-sampling",
        "--temp",
        "0",
        "--repeat-penalty",
        "1",
        "--repeat-last-n",
        "0",
        "--top-p",
        "1",
        "--min-p",
        "0",
        "--samplers",
        "temperature",
        "--kv-unified",
        "--kv-unified-per-slot",
        "1024",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--metrics",
        "--no-context-shift",
        *bind,
    ]


def smi(fields):
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()


@contextmanager
def server(kind, size, llama, path):
    args = command(kind, size, llama)
    env = os.environ | {"RUST_LOG": "warn"}
    if kind == "llama":
        env["LD_LIBRARY_PATH"] = (
            str(llama.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
        )
    before = int(smi("memory.used"))
    start = time.perf_counter()
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )

    def consume():
        # Keep load placement and memory figures only. Never copy request bodies.
        with path.open("x", encoding="utf-8") as log:
            for b in proc.stdout:
                s = b.decode("utf-8", errors="replace")
                for value in re.findall(
                    r"offloaded \d+/\d+ layers to GPU|CUDA\d+ [a-zA-Z ]*buffer size\s*=\s*[\d.]+ MiB",
                    s,
                ):
                    print(value, file=log, flush=True)
            print("server stream closed", file=log)

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    try:
        while proc.poll() is None and time.perf_counter() - start < 240:
            try:
                call("/health" if kind == "llama" else "/ready", timeout=3)
                break
            except (OSError, RuntimeError, http.client.HTTPException):
                time.sleep(0.1)
        else:
            raise RuntimeError("server startup failed")
        ready = time.perf_counter() - start
        delta = int(smi("memory.used")) - before
        if delta < {"0.5B": 800, "3B": 5100}[size]:
            raise RuntimeError("insufficient GPU residency")
        yield {"startup_ms": ready * 1000, "resident_delta_mib": delta, "args": args}
        if proc.poll() is not None:
            raise RuntimeError("server exited during comparison")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        reader.join(timeout=5)
        proc.stdout.close()


def http_stats(trials, inputs, expected_hash):
    result = {}
    for batch in (1, 8, 32):
        name = f"http-{batch}"
        rows = [r for r in trials if r["batch"] == batch]
        if len(rows) != 6:
            raise ValueError("missing HTTP trials")
        for i, row in enumerate(rows):
            requests = row["requests"]
            if (
                row["trial"] != i
                or row["warmup"] is not (i == 0)
                or len(requests) != batch
                or row["elapsed_ns"] <= 0
            ):
                raise ValueError("invalid HTTP trial")
            for r in requests:
                stamps = r["times_ns"]
                if (
                    not stamps
                    or any(
                        type(t) is not int or not 0 < t <= r["elapsed_ns"]
                        for t in stamps
                    )
                    or any(b < a for a, b in itertools.pairwise(stamps))
                ):
                    raise ValueError("invalid HTTP event timestamps")
                if r["input"] != inputs or r["cached"] or r["output"] != len(EXPECTED):
                    raise ValueError("unexpected token count or cached prompt")
                if r["text_sha256"] != expected_hash or r["finish"] != "length":
                    raise ValueError("HTTP output mismatch")
        measured = rows[1:]
        requests = [r for row in measured for r in row["requests"]]
        result[name + "/total_ids_s"] = median(
            batch * len(EXPECTED) * 1e9 / r["elapsed_ns"] for r in measured
        )
        for field, values in {
            "visible_first": [r["times_ns"][0] for r in requests],
            "end_to_end": [r["elapsed_ns"] for r in requests],
            "event_gap": [
                b - a for r in requests for a, b in itertools.pairwise(r["times_ns"])
            ],
        }.items():
            if field == "event_gap" and not values:
                continue
            for p in (50, 95):
                result[f"{name}/{field}_p{p}_ms"] = quantile(values, p) / 1e6
    if len(trials) != 18:
        raise ValueError("unexpected HTTP batch")
    return result


def serving(kind, size, ids, llama, prefix):
    # Decode just the public fixture. Do not persist request or response text.
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        str(Path(os.environ["VULK_MODELS"]) / size / "tokenizer.json")
    )
    text = tok.decode(ids, skip_special_tokens=False)
    if tok.encode(text, add_special_tokens=False).ids != ids:
        raise ValueError("reference tokenizer round trip failed")
    expected_hash = hashlib.sha256(tok.decode(EXPECTED).encode()).hexdigest()
    if expected_hash != EXPECTED_HASH:
        raise ValueError("unexpected reference tokenizer output")
    body = json.dumps(
        {
            "model": "qwen",
            "prompt": text,
            "max_tokens": len(EXPECTED),
            "temperature": 0,
            "top_p": 1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    trials = []
    with server(kind, size, llama, prefix.with_suffix(".log")) as info:
        if kind == "llama":
            tokens = call(
                "/tokenize",
                {"content": text, "add_special": False, "parse_special": True},
            )
            if tokens["tokens"] != ids:
                raise ValueError("llama.cpp tokenizer mismatch")
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            for batch in (1, 8, 32):
                for trial in range(6):
                    barrier = threading.Barrier(batch)
                    futures = [
                        pool.submit(completion, body, barrier) for _ in range(batch)
                    ]
                    replies = [f.result() for f in futures]
                    begin = min(r["start_ns"] for r in replies)
                    first = min(r["monotonic_ns"] for r in replies)
                    last = max(r["monotonic_ns"] + r["elapsed_ns"] for r in replies)
                    elapsed = last - first
                    trials.append(
                        {
                            "batch": batch,
                            "trial": trial,
                            "warmup": trial == 0,
                            "start_ns": begin,
                            "end_ns": begin + elapsed,
                            "elapsed_ns": elapsed,
                            "requests": replies,
                        }
                    )
        if kind == "llama":
            # This native probe is separate from timed OpenAI SSE requests.
            reply = call(
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": len(EXPECTED),
                    "temperature": 0,
                    "return_tokens": True,
                    "cache_prompt": False,
                },
            )
            info["probe_ids"] = reply["tokens"]
            info["probe_evaluated"] = reply["tokens_evaluated"]
    save(prefix.with_suffix(".json"), dict(**info, trials=trials, input_ids=ids))
    if kind == "llama" and (
        info["probe_ids"] != EXPECTED or info["probe_evaluated"] != len(ids)
    ):
        raise ValueError("independent llama.cpp greedy probe failed")
    return {
        "startup_ms": info["startup_ms"],
        **http_stats(trials, len(ids), expected_hash),
    }


def engine(kind, size, binary, prefix):
    raw = prefix.with_suffix(".json")
    env = os.environ | {
        "VULK_GGUF_SIZE": size,
        "VULK_GGUF_FORMAT": kind,
        "VULK_GGUF_OUTPUT": str(raw),
    }
    proc = subprocess.run(
        [str(binary), TEST, "--ignored", "--exact", "--nocapture", "--test-threads=1"],
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=1200,
        text=True,
    )
    lines = [
        s[:500]
        for s in proc.stdout.splitlines()
        if re.match(
            r"^(running |test |thread |assertion |Error:|GGUF_TRIAL | +left:| +right:)",
            s,
        )
        and not re.search(r"(?i)prompt|tokenizer|content|secret|key|<\|", s)
    ]
    prefix.with_suffix(".log").write_text("\n".join(lines) + "\n")
    if proc.returncode or "test result: ok. 1 passed" not in proc.stdout:
        raise RuntimeError(f"in-engine comparison failed for {size} {kind}")
    record = json.loads(raw.read_text())
    if record["format"] != kind or record["size"] != size:
        raise ValueError("wrong model or format")
    return record


def pressure_totals(records):
    results = {}
    for group in TRIALS:
        if not group.startswith("pressure-"):
            continue
        rows = [r for rec in records for r in checked(group, rec["groups"][group])]
        totals = {
            k: sum(r[k] for r in rows)
            for k in (
                "completed",
                "length_stops",
                "capacity_stops",
                "rejected",
                "failed",
                "cancelled",
                "preemptions",
                "replay",
                "replay_exec_ns",
                "transfer_ns",
                "offload_bytes",
                "restore_bytes",
                "skipped",
                "mixed_exec_ns",
            )
        }
        totals["admission_probes_rejected"] = sum(
            r["admission_probe_rejections"]
            for rec in records
            for r in rec["groups"][group]
        )
        for key in ("host_capacity", "page_bytes", "pool_bytes", "pinned_bytes"):
            values = {r[key] for r in rows}
            if len(values) != 1:
                raise ValueError("different memory budgets")
            totals[key] = values.pop()
        results[group] = totals
    return results


def compare_pair(order, metrics, a, b):
    if set(order) != set(FORMATS) or len(order) != len(FORMATS):
        raise ValueError("incomplete order")
    x, y = metrics[a], metrics[b]
    if x.keys() != y.keys():
        raise ValueError("unmatched metrics")
    if any(v <= 0 or not math.isfinite(v) for v in (*x.values(), *y.values())):
        raise ValueError("invalid timing")
    return {
        "order": "AB"
        if order.index(a.split("-")[-1]) < order.index(b.split("-")[-1])
        else "BA",
        "pct": {k: 100 * (y[k] / v - 1) for k, v in x.items()},
    }


def run_pair(args, group, uuid):
    size, order = group["size"], group["order"]
    path = args.output / size / str(group["pair"])
    path.mkdir(parents=True)
    telemetry_rows = {}
    records, metrics = {}, {}
    # Keep the server-only comparison separate from the in-engine workload.
    for mode in ("engine", "http"):
        for kind in order:
            if mode == "engine" and kind == "llama":
                continue
            name = mode + "-" + kind
            prefix = path / name
            print(size, group["pair"], name, flush=True)
            trace = prefix.with_suffix(".csv")
            with samples(trace):
                start_ns = time.time_ns()
                if mode == "engine":
                    records[kind] = engine(kind, size, args.binary, prefix)
                    metrics[name] = stats(records[kind])
                else:
                    metrics[name] = serving(
                        kind, size, records["dir"]["input_ids"], args.llama, prefix
                    )
                end_ns = time.time_ns()
            telemetry_rows[name] = dict(
                start_ns=start_ns,
                end_ns=end_ns,
                **telemetry(trace, uuid, start_ns, end_ns),
            )
        if mode == "engine":
            compare_ids(records["dir"], records["gguf"])
            for key in ("weight_bytes", "workspace_bytes"):
                if records["dir"][key] != records["gguf"][key]:
                    raise ValueError("unequal FP16 memory budgets")
    changes = {}
    for a, b in COMPARISONS:
        changes[a] = compare_pair(order, metrics, a, b)
    result = dict(
        **group, metrics=metrics, telemetry=telemetry_rows, comparisons=changes
    )
    save(path / "pair.json", result)
    return result


COMPARISONS = [
    ("engine-dir", "engine-gguf"),
    ("http-dir", "http-gguf"),
    ("http-llama", "http-gguf"),
]


def verify_pair(root, pair, uuid, ids):
    names = ["engine-dir", "engine-gguf", "http-dir", "http-gguf", "http-llama"]
    if set(pair["telemetry"]) != set(names) or set(pair["metrics"]) != set(names):
        raise ValueError("incomplete paired evidence")
    for name in names:
        trace = pair["telemetry"][name]
        observed = telemetry(
            root / (name + ".csv"), uuid, trace["start_ns"], trace["end_ns"]
        )
        if any(trace[k] != v for k, v in observed.items()):
            raise ValueError("GPU trace does not reproduce")
        if name.startswith("http-"):
            raw = json.loads((root / (name + ".json")).read_text())
            if raw["input_ids"] != ids:
                raise ValueError("HTTP input ID mismatch")
            if name == "http-llama" and (
                raw["probe_ids"] != EXPECTED or raw["probe_evaluated"] != len(ids)
            ):
                raise ValueError("llama.cpp greedy probe mismatch")
            measured = http_stats(raw["trials"], len(ids), EXPECTED_HASH)
            if {"startup_ms": raw["startup_ms"], **measured} != pair["metrics"][name]:
                raise ValueError("HTTP metrics do not reproduce")


def aggregate(output, plan):
    manifest = json.loads((output / "schedule.json").read_text())
    if plan != manifest["plan"] or plan != schedule(manifest["seed"]):
        raise ValueError("unexpected schedule")
    summaries = {}
    for size in SIZES:
        data = []
        raw = {"dir": [], "gguf": []}
        for group in plan:
            if group["size"] != size:
                continue
            root = output / size / str(group["pair"])
            pair = json.loads((root / "pair.json").read_text())
            if any(pair[k] != group[k] for k in group):
                raise ValueError("wrong pair metadata")
            data.append(pair)
            for kind, rows in raw.items():
                record = json.loads((root / f"engine-{kind}.json").read_text())
                if record["size"] != size or record["format"] != kind:
                    raise ValueError("wrong engine record")
                if stats(record) != pair["metrics"]["engine-" + kind]:
                    raise ValueError("metrics do not reproduce")
                rows.append(record)
            left, right = raw["dir"][-1], raw["gguf"][-1]
            compare_ids(left, right)
            if any(
                left[key] != right[key] for key in ("weight_bytes", "workspace_bytes")
            ):
                raise ValueError("unequal FP16 memory budgets")
            verify_pair(root, pair, manifest["uuid"], left["input_ids"])
        pressure = {kind: pressure_totals(rows) for kind, rows in raw.items()}
        for k, row in pressure["dir"].items():
            for field in ("pool_bytes", "host_capacity", "page_bytes", "pinned_bytes"):
                if pressure["gguf"][k][field] != row[field]:
                    raise ValueError("different paired pressure budgets")
        prefix = {
            kind: [
                [sum(r["prefix"][i][j]["skipped"] for r in rows) for j in range(4)]
                for i in range(2)
            ]
            for kind, rows in raw.items()
        }
        summaries[size] = {
            "pressure": pressure,
            "prefix_skipped": prefix,
            "comparisons": {},
        }
        for a, b in COMPARISONS:
            metrics = {}
            for pair in data:
                if (
                    compare_pair(pair["order"], pair["metrics"], a, b)
                    != pair["comparisons"][a]
                ):
                    raise ValueError("inconsistent paired change")
            for name in data[0]["metrics"][a]:
                rows = [
                    (
                        p["pair"],
                        p["comparisons"][a]["order"],
                        p["comparisons"][a]["pct"][name],
                    )
                    for p in data
                ]
                metrics[name] = dict(
                    a=median(p["metrics"][a][name] for p in data),
                    b=median(p["metrics"][b][name] for p in data),
                    **paired(rows, name.endswith("_ids_s")),
                )
            summaries[size]["comparisons"][a] = metrics
    return summaries


def report(output, results):
    lines = [
        "# Stage 1 offline FP16 comparison",
        "",
        "Each size used 12 groups, two of each three-way ordering. A is the named reference.",
        "B is Vulk with GGUF. Higher IDs/s and lower latency are better. Percentages are B/A minus one.",
        "Order-sensitive rows and changes near a threshold need another independent run.",
        "The throughput and latency screens are -3% and +5%. They do not establish significance.",
        "Each new distribution excludes warmups. Raw files preserve the legacy rolling p95 separately.",
        "Startup uses a fresh process with a potentially warm OS cache. The trace records GPU clocks under automatic control.",
        "Engine execution times include synchronization. Mixed steps have their own counter.",
        "HTTP uses visible text events. Native llama.cpp output IDs come from a separate untimed probe.",
        "The synthetic count request covers one short output pattern.",
        "",
    ]
    for size, result in results.items():
        lines += [f"## {size}", ""]
        for key, metrics in result["comparisons"].items():
            lines += [
                f"### A = {key}",
                "",
                "| Metric | A | B | Paired % | AB % | BA % | Omit one % | Flags |",
                "|---|---:|---:|---:|---:|---:|---|---|",
            ]
            for metric, m in sorted(metrics.items()):
                marks = [
                    k
                    for k in (
                        "opposite_sign",
                        "sign_unstable",
                        "gate_unstable",
                        "regressed",
                    )
                    if m[k]
                    and not (
                        metric.endswith("_mib") and k in ("gate_unstable", "regressed")
                    )
                ]
                lo, hi = m["omit_one_range"]
                lines.append(
                    f"| {metric} | {m['a']:.3f} | {m['b']:.3f} | {m['median_pct']:+.2f} "
                    f"| {m['by_order']['AB']:+.2f} | {m['by_order']['BA']:+.2f} "
                    f"| {lo:+.2f} to {hi:+.2f} | {', '.join(marks)} |"
                )
            lines.append("")
        lines += [
            "### KV pressure and prefix reuse",
            "",
            (
                "| Format | Pages and auto | Completed | Capacity stops | Preemptions | Replayed IDs | "
                "Replay ms | Transfer ms | Moved MiB |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for kind, workloads in result["pressure"].items():
            for name, m in workloads.items():
                moved = (m["offload_bytes"] + m["restore_bytes"]) / 2**20
                lines.append(
                    f"| {kind} | {name} | {m['completed']} | {m['capacity_stops']} | "
                    f"{m['preemptions']} | {m['replay']} | {m['replay_exec_ns'] / 1e6:.2f} | "
                    f"{m['transfer_ns'] / 1e6:.2f} | {moved:.2f} |"
                )
        lines += [
            "",
            (
                "Admission probes are separate from measured completions. Transfer time covers host "
                "submission and fencing. Auto has an extra host budget, reported in summary.json."
            ),
            "Skipped positions totalled across 12 groups in cold, repeat, other-scope and unscoped order.",
            "",
        ]
        for kind, (a, b) in result["prefix_skipped"].items():
            lines.append(f"* {kind} had {a} for 256 input IDs and {b} for 257.")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--llama", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=156730)
    args = parser.parse_args()
    args.output = args.output.absolute()
    args.llama = args.llama.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("require exactly device zero")
    uuid = smi("uuid")
    if "T4" not in smi("name") or int(smi("memory.free")) < 13500:
        raise RuntimeError("require an idle T4")
    if TEST + ": test" not in subprocess.check_output(
        [str(args.binary), "--list"], text=True
    ):
        raise RuntimeError("wrong Rust test executable")
    args.output.mkdir(parents=True)
    plan = schedule(args.seed)
    hashes = {
        p.name: digest(p)
        for p in [
            args.binary,
            args.llama,
            args.llama.parent / "libllama.so",
            Path("target/release/vulk-server"),
            Path(__file__),
        ]
    }
    save(
        args.output / "schedule.json",
        {"seed": args.seed, "plan": plan, "binaries": hashes, "uuid": uuid},
    )
    for group in plan:
        run_pair(args, group, uuid)
    summary = aggregate(args.output, plan)
    save(args.output / "summary.json", summary)
    report(args.output, summary)
    print("GGUF_PAIRS_OK", len(plan), flush=True)


if __name__ == "__main__":
    main()
