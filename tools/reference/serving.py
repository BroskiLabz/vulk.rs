"""Exercise the real server over loopback. Only the standard library is needed."""

import concurrent.futures
import http.client
import itertools
import json
import math
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

CHAT = "/v1/chat/completions"
RAW = "/v1/completions"
PROMPT = "Count from 1 to 10, separated by commas."
TEXT = "1, 2, 3, 4, "
KEY = secrets.token_hex(32)


def percentile(values):
    return round(1000 * sorted(values)[math.ceil(len(values) * 0.95) - 1], 2)


class Server:
    def __init__(self, model):
        self.model = model
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 12,
        }

    def request(self, path, data=None, expected=200, key=KEY, disconnect=False):
        start = time.monotonic()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        try:
            if data is None:
                c.request("GET", path, headers=headers)
            else:
                body = data if isinstance(data, bytes) else json.dumps(data)
                c.request("POST", path, body, headers)
            with c.getresponse() as response:
                assert response.status == expected, (
                    path,
                    response.status,
                    expected,
                    response.read(256),
                )
                if disconnect:
                    assert response.readline().startswith(b"data:")
                    return
                if response.headers.get_content_type() == "text/event-stream":
                    return self.parse_stream(response, start, path)
                raw = response.read().decode()
                if path.startswith("/v1/") or expected != 200:
                    return json.loads(raw)
                return raw
        finally:
            c.close()

    @staticmethod
    def parse_stream(response, start, path):
        parts, times, finish = [], [], []
        usage, ident, done, scores = None, None, False, None
        for line in response:
            if not line.startswith(b"data:"):
                continue
            assert not done
            if line.strip() == b"data: [DONE]":
                done = True
                continue
            obj = json.loads(line[5:])
            assert "error" not in obj, obj
            ident = ident or obj["id"]
            assert ident == obj["id"]
            if not obj["choices"]:
                usage = obj["usage"]
                continue
            choice = obj["choices"][0]
            if choice["finish_reason"]:
                finish.append(choice["finish_reason"])
                scores = choice["logprobs"]
            text = choice["delta"].get("content") if path == CHAT else choice["text"]
            if text:
                times.append(time.monotonic() - start)
                parts.append(text)
        assert done and len(finish) == 1
        return "".join(parts), finish[0], usage, times, scores

    def metrics(self):
        return {
            k: float(v)
            for k, v in (line.split() for line in self.request("/metrics").splitlines())
        }

    def check(self):
        self.request("/health")
        self.request("/ready", expected=401, key="wrong")
        assert self.request("/v1/models")["data"][0]["id"] == self.model
        for data, status in [
            (b"{", 400),
            (self.base | {"scope": 42}, 400),
            (self.base | {"max_tokens": 4096}, 400),
            (self.base | {"model": "other"}, 404),
            (self.base | {"messages": []}, 400),
            (self.base | {"temperature": -1}, 400),
            (self.base | {"stop": ""}, 400),
            (self.base | {"banned_tokens": [151935]}, 400),
            (self.base | {"prompt": "x" * (1 << 20)}, 413),
        ]:
            assert "error" in self.request(CHAT, data, status)
        self.compare(CHAT, self.base, TEXT)
        self.compare(CHAT, self.base | {"stop": ", 2", "logprobs": True}, "1")
        self.compare(CHAT, self.base | {"stop": ["1, ", "other"]}, "")
        self.compare(CHAT, self.base | {"banned_tokens": [16]}, forbidden="1")
        sample = {
            "seed": 42,
            "temperature": 0.85,
            "top_k": 40,
            "top_p": 0.9,
            "frequency_penalty": 0.3,
            "repetition_penalty": 1.1,
            "presence_penalty": 0.2,
        }
        self.compare(CHAT, self.base | sample | {"logprobs": True, "top_logprobs": 3})
        self.compare(
            CHAT,
            self.base | {"messages": [{"role": "user", "content": "नमस्ते 世界 🌍"}]},
        )
        self.compare(
            RAW,
            {"model": self.model, "prompt": "Hello", "max_tokens": 5, "logprobs": 3},
        )
        for _ in range(3):
            for mode in ("json", "sse"):
                self.burst(mode)
        before = self.metrics()["vulk_cancelled_total"]
        self.request(
            CHAT, self.base | {"max_tokens": 256, "stream": True}, disconnect=True
        )
        for _ in range(100):
            time.sleep(0.05)
            m = self.metrics()
            if m["vulk_cancelled_total"] > before and not m["vulk_pages_live"]:
                break
        else:
            raise AssertionError(m)
        assert not m["vulk_pages_reserved"] and not m["vulk_failed_total"]
        self.compare(CHAT, self.base, TEXT)
        print(
            self.model,
            "HTTP and SSE checks passed, cancellation reclaimed pages",
            flush=True,
        )

    def compare(self, path, data, expected=None, forbidden=None):
        plain = self.request(path, data)
        c = plain["choices"][0]
        text = c["message"]["content"] if path == CHAT else c["text"]
        if expected is not None:
            assert expected == text, (expected, text)
        if forbidden is not None:
            assert not text.startswith(forbidden)
        stream = data | {"stream": True, "stream_options": {"include_usage": True}}
        s, reason, usage, _, scores = self.request(path, stream)
        assert (s, reason, usage, scores) == (
            text,
            c["finish_reason"],
            plain["usage"],
            c["logprobs"],
        )
        if data.get("logprobs"):
            assert scores
            if path == CHAT:
                raw = bytes(b for t in scores["content"] for b in t["bytes"])
                assert raw.decode(errors="replace") == text
                assert all(t["logprob"] <= 0 for t in scores["content"])

    def burst(self, mode):
        start = None

        def start_clock():
            nonlocal start
            start = time.monotonic()

        # Set the timestamp before the barrier releases any producer.
        barrier = threading.Barrier(32, action=start_clock, timeout=30)

        def one(i):
            n = [1, 4, 8, 12][i % 4]
            body = self.base | {"max_tokens": n, "stream": mode == "sse"}
            barrier.wait()
            data = self.request(CHAT, body)
            if mode == "sse":
                assert data[0] == TEXT[:n]
                return data[3]
            assert data["choices"][0]["message"]["content"] == TEXT[:n]
            return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            tasks = [pool.submit(one, i) for i in range(32)]
            batches = [t.result() for t in tasks]
            duration = time.monotonic() - start
        timing = ""
        if mode == "sse":
            gaps = [b - a for times in batches for a, b in itertools.pairwise(times)]
            timing = f"client first p95 {percentile([v[0] for v in batches])}ms gap p95 {percentile(gaps)}ms"
        print(self.model, mode, f"{200 / duration:.1f} IDs/s", timing, flush=True)

    def run(self):
        args = [
            "target/release/vulk-server",
            "--model",
            str(Path(os.environ["VULK_MODELS"]) / self.model),
            "--port",
            str(self.port),
            "--max-active",
            "8",
            "--device",
            "0",
        ]
        with subprocess.Popen(args, env=os.environ | {"VULK_API_KEY": KEY}) as p:
            try:
                for _ in range(900):
                    assert p.poll() is None, "worker exited during startup"
                    try:
                        self.request("/ready")
                        break
                    except ConnectionRefusedError:
                        time.sleep(0.1)
                else:
                    raise TimeoutError("server startup")
                self.check()
            finally:
                p.terminate()
                try:
                    assert p.wait(timeout=40) == 0
                except subprocess.TimeoutExpired:
                    p.kill()
                    raise


if __name__ == "__main__":
    for size in ("0.5B", "3B"):
        Server(size).run()
