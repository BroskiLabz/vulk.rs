"""Match the timed Phase 9 trials in one invocation to nvidia-smi samples."""

import json
from datetime import datetime, timezone
from itertools import pairwise, product
from math import ceil
from statistics import median

from compare_results import MODELS

SAMPLE_MS = 10
MAX_GAP_NS = 3 * SAMPLE_MS * 1_000_000
BATCHES = (1, 8, 32)
TRIALS = range(1, 6)


def timestamp_ns(text):
    # The monitor runs with TZ=UTC. nvidia-smi emits millisecond timestamps.
    value = datetime.strptime(text, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return int(value.timestamp()) * 1_000_000_000 + value.microsecond * 1000


def _positive(x):
    return type(x) is int and x > 0


def timed_trials(lines, samples, invocation):
    """Require all five trials per shape, with clocks covering both edges and the interior."""
    stamps = [timestamp_ns(s["timestamp"]) for s in samples]
    if any(a >= b for a, b in pairwise(stamps)):
        raise ValueError("GPU sample timestamps must increase")
    expected = list(product(MODELS, BATCHES, TRIALS))
    rows = [
        json.loads(line.removeprefix("vulk_trial "))
        for line in lines
        if line.startswith("vulk_trial ")
    ]
    if len(rows) != len(expected):
        raise ValueError("missing or extra timed trials")
    previous = invocation["started_ns"]
    result = {}
    index = 0
    for key, row in zip(expected, rows, strict=True):
        model, batch, trial = key
        if (
            (row["model"], row["batch"], row["trial"]) != key
            or not _positive(row["batch"])
            or not _positive(row["trial"])
        ):
            raise ValueError("unexpected trial order or identity")
        start, elapsed = row["start_ns"], row["elapsed_ns"]
        if not (
            _positive(start)
            and _positive(elapsed)
            and previous <= start
            and start + elapsed <= invocation["finished_ns"]
        ):
            raise ValueError(f"bad timing interval for {key}")
        end = previous = start + elapsed
        for measure, count in (("first_ns", batch), ("itl_ns", 11 * batch)):
            values = row[measure]
            if len(values) != count or not all(
                _positive(v) and v <= elapsed for v in values
            ):
                raise ValueError(f"invalid {measure} in {key}")
        if len(row["ids"]) != batch or any(
            len(ids) != 12 or any(type(x) is not int or not 0 <= x < 2**32 for x in ids)
            for ids in row["ids"]
        ):
            raise ValueError(f"invalid output IDs in {key}")
        while index < len(stamps) and stamps[index] < start:
            index += 1
        first = index
        while index < len(stamps) and stamps[index] < end:
            index += 1
        boundaries = [start, *stamps[first:index], end]
        if index - first < 2 or any(
            t - s > MAX_GAP_NS for s, t in pairwise(boundaries)
        ):
            raise ValueError(f"insufficient GPU coverage for {key}")
        result[model, batch, trial] = row, samples[first:index]
    return result


def batch_latency(trials):
    """Nearest-rank p95, using every observation from timed trials of one batch size."""

    def p95(name, rows):
        ns = sorted(t for row in rows for t in row[name])
        return ns[ceil(0.95 * len(ns)) - 1] / 1e6

    result = {}
    for model in MODELS:
        result[model] = {}
        for batch in BATCHES:
            rows = [trials[model, batch, i][0] for i in TRIALS]
            result[model][str(batch)] = {
                "p95_first_ms": p95("first_ns", rows),
                "p95_itl_ms": p95("itl_ns", rows),
                "median_batch_ms": median(r["elapsed_ns"] for r in rows) / 1e6,
            }
    return result
