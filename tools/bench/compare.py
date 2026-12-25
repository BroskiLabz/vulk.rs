"""Paired loopback comparison. Run from a private work directory, see the report."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import psutil
import pynvml as nv
from tokenizers import Tokenizer

PORT = 18942
CLOCK = time.perf_counter
SIZES = ("0.5B", "3B")
ENGINES = ("vulk", "llama")
# prompt tokens, output tokens, simultaneous clients
CASES = {
    "single": [(128, 128, 1), (2048, 64, 1)],
    "multi": [(128, 64, 8), (128, 64, 32), (768, 32, 8)],
}
ROUNDS = 3
PAIRS = 4
ARC = {
    "Easy": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "Challenge": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare():
    import pyarrow.parquet as pq

    tok = Tokenizer.from_file("models/0.5B/tokenizer.json")
    assert (
        Path("models/0.5B/tokenizer.json").read_bytes()
        == Path("models/3B/tokenizer.json").read_bytes()
    )
    raw = Path("ref/score-0.5B.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "8e45185a172d16682de7ee4079468d820f58817e15ea6772077b96cafcc3a295"
    )
    docs = json.loads(raw)
    ids = [t for doc in docs["dev"] for t in doc]

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    examples = {}
    prefixes = set()
    # Fresh text before token 16 defeats whole-page reuse. The trailing list
    # keeps greedy generation running without changing either sampler.
    tail = encode("\n\n1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,")
    for group, cases in CASES.items():
        for case, (length, _, clients) in enumerate(cases):
            for pair in range(PAIRS):
                for trial in range(-1, ROUNDS):
                    key = f"{group}-{case}-{pair}-{trial}"
                    examples[key] = []
                    for i in range(clients):
                        tag = digest(f"{key}-{i}")
                        head = encode(f"Record {tag[:10]}:\n")
                        n = length - len(head) - len(tail)
                        start = int(tag, 16) % (len(ids) - n)
                        for j in range(500):
                            k = (start + j) % (len(ids) - n)
                            tokens = head + ids[k : k + n] + tail
                            prompt = tok.decode(tokens, skip_special_tokens=False)
                            if encode(prompt) == tokens and "\ufffd" not in prompt:
                                break
                        else:
                            raise ValueError("no lossless prompt")
                        assert (
                            len(tokens) == length and tuple(tokens[:16]) not in prefixes
                        )
                        prefixes.add(tuple(tokens[:16]))
                        examples[key].append(prompt)
    tests = []
    for subset, sha in ARC.items():
        path = Path(subset + ".parquet")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        records = pq.read_table(path).to_pylist()
        eligible = [
            r
            for r in records
            if r["choices"]["label"] == list("ABCD") and r["answerKey"] in "ABCD"
        ]
        sample = sorted(eligible, key=lambda r: digest(r["id"]))[:128]
        assert len(sample) == 128
        for r in sample:
            options = "\n".join(
                f"{letter}. {s}"
                for letter, s in zip("ABCD", r["choices"]["text"], strict=True)
            )
            prompt = (
                "<|im_start|>system\nAnswer with only the letter of the correct option.<|im_end|>\n"
                "<|im_start|>user\n"
                + r["question"]
                + "\n"
                + options
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            tokens = encode(prompt)
            assert len(tokens) < 1024
            tests.append([subset, r["id"], prompt, r["answerKey"], len(tokens)])
    # Open continuations start at document-specific offsets away from article titles.
    for index, row in enumerate(docs["heldout"][:32]):
        for start in range(40, 100):
            tokens = row[start : start + 128]
            prompt = tok.decode(tokens, skip_special_tokens=False)
            if encode(prompt) == tokens and "\ufffd" not in prompt:
                break
        else:
            raise ValueError("invalid document slice")
        tests.append(["prose", str(index), prompt, None, len(tokens)])
    return examples, tests


def command(engine, size, group):
    active, ctx = (1, 4096) if group == "single" else (32, 1024)
    endpoint = ["--host", "127.0.0.1", "--port", str(PORT)]
    if engine == "vulk":
        return [
            "run/target/release/vulk-server",
            "--model",
            "models/" + size,
            "--model-name",
            "qwen",
            "--context",
            str(ctx),
            "--max-active",
            str(active),
            "--pages",
            str(active * ctx // 16),
            "--weight-precision",
            "fp16",
            "--kv-precision",
            "fp16",
            "--speculation",
            "off",
            *endpoint,
        ]
    return [
        "bin/llama-server",
        "-m",
        size + ".gguf",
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
        str(active),
        "-c",
        str(ctx * active),
        "-t",
        "4",
        "--fit",
        "off",
        "--backend-sampling",
        # GGUF can carry a non-neutral repetition penalty even at temperature zero.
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
        str(ctx),
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--metrics",
        "--no-context-shift",
        *endpoint,
    ]


def call(path, body=None):
    h = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    try:
        h.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        r = h.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError((path, r.status, data[:180]))
        return data
    finally:
        h.close()


@contextmanager
def server(engine, size, group, log, *, args=None):
    if args is None:
        args = command(engine, size, group)
    with log.open("wb") as f:
        start = CLOCK()
        proc = subprocess.Popen(
            args, stdout=f, stderr=f, env=os.environ | {"RUST_LOG": "warn"}
        )
        try:
            while proc.poll() is None and CLOCK() - start < 180:
                try:
                    call("/ready" if engine == "vulk" else "/health")
                    break
                except (OSError, RuntimeError):
                    time.sleep(0.1)
            else:
                raise RuntimeError(f"startup failed, inspect {log}")
            yield psutil.Process(proc.pid), CLOCK() - start
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise


def request(prompt, n, barrier=None):
    raw = json.dumps(
        {
            "model": "qwen",
            "prompt": prompt,
            "max_tokens": n,
            "temperature": 0,
            "top_p": 1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    h = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    pieces, times = [], []
    usage = finish = None
    done = False
    try:
        if barrier:
            barrier.wait(timeout=20)
        start = CLOCK()
        h.request("POST", "/v1/completions", raw, {"Content-Type": "application/json"})
        resp = h.getresponse()
        if resp.status != 200:
            raise RuntimeError((resp.status, resp.read(240)))
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            packet = json.loads(line[5:])
            if "error" in packet:
                raise RuntimeError(packet["error"])
            if packet.get("usage"):
                usage = packet["usage"]
            for choice in packet["choices"]:
                finish = choice.get("finish_reason") or finish
                if choice.get("text"):
                    pieces.append(choice["text"])
                    times.append(CLOCK() - start)
        elapsed = CLOCK() - start
        if not (done and usage and finish in ("length", "stop")):
            raise RuntimeError((done, usage, finish))
        return {
            "text": "".join(pieces),
            "prompt": usage["prompt_tokens"],
            "output": usage["completion_tokens"],
            "reason": finish,
            "first": times[0] if times else None,
            "last": times[-1] if times else None,
            "total": elapsed,
            "events": len(times),
            "gaps_ms": [round((b - a) * 1000, 3) for a, b in pairwise(times)],
        }
    finally:
        h.close()


def metric(name):
    line = next(
        s for s in call("/metrics").decode().splitlines() if s.startswith(name + " ")
    )
    return int(float(line.split()[1]))


def burst(pool, prompts, n):
    tick = []
    barrier = threading.Barrier(len(prompts), action=lambda: tick.append(CLOCK()))
    tasks = [pool.submit(request, p, n, barrier) for p in prompts]
    results = [x.result() for x in tasks]
    return CLOCK() - tick[0], results


def measure(pool, device, process, engine, examples, group, case, pair, rounds):
    length, n, clients = CASES[group][case]
    key = f"{group}-{case}-{pair}"
    burst(pool, examples[key + "--1"], n)
    samples = []

    def observe():
        samples.append(
            [
                round(CLOCK() - start, 4),
                nv.nvmlDeviceGetMemoryInfo(device).used,
                process.memory_info().rss,
                nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                nv.nvmlDeviceGetUtilizationRates(device).gpu,
            ]
        )

    def monitor():
        while not stop.wait(0.1):
            observe()

    cache_metric = (
        "vulk_reused_tokens_total"
        if engine == "vulk"
        else "llamacpp:prompt_tokens_cached_total"
    )
    before = metric(cache_metric)
    stop = threading.Event()
    start = CLOCK()
    observe()
    watcher = threading.Thread(target=monitor)
    watcher.start()
    try:
        joules = nv.nvmlDeviceGetTotalEnergyConsumption(device)
        cpu = process.cpu_times()
        runs = [burst(pool, examples[f"{key}-{trial}"], n) for trial in range(rounds)]
        after = process.cpu_times()
        energy = (nv.nvmlDeviceGetTotalEnergyConsumption(device) - joules) / 1000
        seconds = CLOCK() - start
        observe()
    finally:
        stop.set()
        watcher.join()
    if metric(cache_metric) != before:
        raise RuntimeError("unexpected cached prompt tokens")
    assert energy > 0 and len(samples) > 2
    if group == "prose":
        tok = Tokenizer.from_file("models/0.5B/tokenizer.json")
    for _, responses in runs:
        for r in responses:
            if (r["prompt"], r["output"], r["reason"]) != (
                length,
                n,
                "length",
            ) or not r["first"]:
                raise ValueError((length, n, r))
            text = r.pop("text")
            if group == "prose":
                ids = tok.encode(text, add_special_tokens=False).ids
                r["prefix"] = [digest(str(ids[:k])) for k in (1, 8, 32)]
            r["sha256"] = digest(text)
    return {
        "case": case,
        "input": length,
        "output": n,
        "clients": clients,
        "energy_j": energy,
        "cpu_s": after.user + after.system - cpu.user - cpu.system,
        "seconds": seconds,
        "samples": samples,
        "runs": runs,
    }


def quality(pool, tests):
    def query(row):
        subset, qid, prompt, target, length = row
        result = request(prompt, 64 if subset == "prose" else 1)
        if result["prompt"] != length:
            raise ValueError((qid, length, result["prompt"]))
        text = result["text"]
        return {
            "subset": subset,
            "id": qid,
            "expected": target,
            "answer": text.strip() if target else digest(text),
            "output": result["output"],
            "reason": result["reason"],
        }

    return list(pool.map(query, tests))


def run(args):
    nv.nvmlInit()
    index = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    device = nv.nvmlDeviceGetHandleByIndex(index)
    examples, tests = prepare()
    groups = list(CASES)
    if args.mode == "prose":
        # Rotate the warmup cohort. Each of the 32 prompts is timed three times.
        prompts = [row[2] for row in tests if row[0] == "prose"]
        assert len(prompts) == 32
        groups = ["prose"]
        CASES["prose"] = [(128, 64, 8)]
        for pair in range(PAIRS):
            for trial in range(-1, ROUNDS):
                start = (trial + pair + 1) % 4 * 8
                examples[f"prose-0-{pair}-{trial}"] = prompts[start : start + 8]
    args.output.mkdir(exist_ok=True)
    if not __debug__:
        raise RuntimeError("benchmark checks require Python assertions")
    check = args.mode == "quality"
    pilot = args.mode == "pilot"
    with concurrent.futures.ThreadPoolExecutor(8 if check else 32) as pool:
        for size in args.models:
            for group in ["multi"] if check else groups:
                for pair in range(1 if check or pilot else PAIRS):
                    for engine in ENGINES if pair % 2 == 0 else ENGINES[::-1]:
                        label = args.output / f"{size}-{group}-{pair}-{engine}"
                        path = Path(f"{label}.json")
                        if path.exists():
                            continue
                        if nv.nvmlDeviceGetComputeRunningProcesses(device):
                            raise RuntimeError(f"GPU {index} is busy")
                        baseline = nv.nvmlDeviceGetMemoryInfo(device).used
                        print("start", label, time.strftime("%T"), flush=True)
                        with server(engine, size, group, Path(f"{label}.log")) as (
                            proc,
                            ready,
                        ):
                            out = {
                                "model": size,
                                "engine": engine,
                                "group": group,
                                "pair": pair,
                                "ready": ready,
                                "command": command(engine, size, group),
                                "baseline": baseline,
                            }
                            if engine == "llama":
                                params = json.loads(call("/props"))[
                                    "default_generation_settings"
                                ]["params"]
                                expected = {
                                    "temperature": 0,
                                    "top_p": 1,
                                    "min_p": 0,
                                    "repeat_last_n": 0,
                                    "repeat_penalty": 1,
                                    "samplers": ["temperature"],
                                    "backend_sampling": True,
                                }
                                out["sampler"] = {k: params[k] for k in expected}
                                if out["sampler"] != expected:
                                    raise RuntimeError(
                                        f"unexpected sampler {out['sampler']}"
                                    )
                                tok = Tokenizer.from_file(
                                    f"models/{size}/tokenizer.json"
                                )
                                inputs = (
                                    [t[2] for t in tests]
                                    if check
                                    else [
                                        s
                                        for k, prompts in examples.items()
                                        if k.startswith(group + "-")
                                        and int(k.split("-")[2]) == pair
                                        for s in prompts
                                    ]
                                )
                                for s in inputs:
                                    ids = json.loads(
                                        call(
                                            "/tokenize",
                                            {
                                                "content": s,
                                                "add_special": False,
                                                "parse_special": True,
                                            },
                                        )
                                    )["tokens"]
                                    if (
                                        ids
                                        != tok.encode(s, add_special_tokens=False).ids
                                    ):
                                        raise ValueError(
                                            f"tokenizer mismatch for {digest(s)}"
                                        )
                                out["verified_prompts"] = len(inputs)
                                del tok
                            if check:
                                out["quality"] = quality(pool, tests)
                            else:
                                out["cases"] = []
                                for case in range(len(CASES[group])):
                                    bench = measure(
                                        pool,
                                        device,
                                        proc,
                                        engine,
                                        examples,
                                        group,
                                        case,
                                        pair,
                                        1 if pilot else ROUNDS,
                                    )
                                    count = sum(
                                        len(rows) * bench["output"]
                                        for _, rows in bench["runs"]
                                    )
                                    print(
                                        "case",
                                        case,
                                        round(count / bench["seconds"], 2),
                                        round(bench["energy_j"], 2),
                                        flush=True,
                                    )
                                    out["cases"].append(bench)
                        with path.open("x") as f:
                            json.dump(out, f, allow_nan=False)
                        print("done", label, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "speed", "quality", "prose"))
    p.add_argument("output", type=Path)
    p.add_argument("--models", nargs="+", choices=SIZES, default=SIZES)
    run(p.parse_args())
