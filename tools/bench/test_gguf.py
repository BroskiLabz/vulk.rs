"""Offline checks for the paired reducer. No models or GPU required."""

import collections
import copy
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gguf_stage1 as bench


def group(name):
    batch, count = bench.TRIALS[name]
    context = name.startswith("context-")
    pressure = name.startswith("pressure-64-")
    n = (
        int(name.split("-")[1])
        if context
        else 512
        if name.startswith("pressure-")
        else 42
    )
    ids = [5] * 32 if context else bench.EXPECTED.copy()
    return [
        {
            "trial": i,
            "batch": batch,
            "warmup": i == 0,
            "elapsed_ns": 1 if not i else 1_000_000,
            "input": n,
            "output": len(ids),
            "completed": batch,
            "length_stops": batch,
            "capacity_stops": 0,
            "start_ns": 1 + i * 1000000,
            "end_ns": 1000001 + i * 1000000,
            "rejected": 0,
            "failed": 0,
            "cancelled": 0,
            "skipped": 0,
            "pool_bytes": 64 if pressure else 68,
            "page_bytes": 1,
            "host_capacity": 0,
            "pinned_bytes": 0,
            "offload_bytes": 0,
            "restore_bytes": 0,
            "transfer_ns": 0,
            "replay_exec_ns": 0,
            "ids": [ids[:] for _ in range(batch)],
            "itl_ns": [1] * (batch * (len(ids) - 1)),
            "first_ns": [1 if not i else 1000 * batch] * batch,
            "first_token_ns": [1] * batch,
            "end_to_end_ns": [3] * batch,
            "visible_gap_ns": [2],
            "prefilled": batch * n,
            "prefill_exec_ns": 3,
            "decode_exec_ns": 2,
            "mixed_exec_ns": 0,
            "preemptions": int(pressure),
            "replay": 512 * int(pressure),
            "admission_probe_rejections": int(pressure and i == 0),
        }
        for i in range(count + 1)
    ]


def record():
    return {
        "groups": {k: group(k) for k in bench.TRIALS},
        "input_ids": [42],
        "load_ns": 123,
        "weight_bytes": 1234,
        "workspace_bytes": 100,
        "captures": 1,
        "capture_failures": 0,
        "peak_host_kib": 512,
        "tokenizer": {"tokenizer_ready_ns": 100, "encoding_ns": [1, 2]},
        "prefix": [
            [{"skipped": s, "prefilled": n - s, "ids": [[4]]} for s in [0, k, 0, 0]]
            for n, k in [(256, 240), (257, 256)]
        ],
    }


def pairs(ab, ba):
    return [
        (i, "AB" if i % 2 == 0 else "BA", ab if i % 2 == 0 else ba) for i in range(12)
    ]


def trace(path, times):
    path.write_text(
        "".join(
            f"{t * 1_000_000},t,uuid,T4,P0,50,1000,5000,100,7890,65.4\n" for t in times
        )
    )


def http_trials():
    return [
        {
            "batch": n,
            "warmup": i == 0,
            "trial": i,
            "elapsed_ns": 5000,
            "requests": [
                {
                    "input": 1,
                    "cached": 0,
                    "output": 12,
                    "text_sha256": bench.EXPECTED_HASH,
                    "finish": "length",
                    "times_ns": [1000, 4000],
                    "elapsed_ns": 5000,
                }
                for _ in range(n)
            ],
        }
        for n in (1, 8, 32)
        for i in range(6)
    ]


class Reducer(unittest.TestCase):
    def test_seeded_balanced_schedule(self):
        plan = bench.schedule(42)
        self.assertEqual(plan, bench.schedule(42))
        self.assertNotEqual(plan, bench.schedule(43))
        for size in bench.SIZES:
            orders = [p["order"] for p in plan if p["size"] == size]
            self.assertEqual(
                collections.Counter(map(tuple, orders)),
                {order: 2 for order in itertools.permutations(bench.FORMATS)},
            )
            for a, b in bench.COMPARISONS:
                rows = []
                for i, order in enumerate(orders):
                    metrics = {a: {"rate": 100}, b: {"rate": 110}}
                    delta = bench.compare_pair(order, metrics, a, b)
                    rows.append((i, delta["order"], delta["pct"]["rate"]))
                self.assertAlmostEqual(bench.paired(rows)["median_pct"], 10)

    def test_second_position_advantage_and_gate(self):
        result = bench.paired(pairs(10, -9))
        self.assertTrue(result["opposite_sign"])
        self.assertTrue(result["sign_unstable"])
        self.assertTrue(result["gate_unstable"])
        self.assertFalse(bench.paired(pairs(5, 7))["opposite_sign"])
        self.assertTrue(bench.paired(pairs(-5, -5))["regressed"])
        self.assertTrue(bench.paired(pairs(6, 7), rate=False)["regressed"])
        self.assertFalse(bench.paired(pairs(-3, -3))["regressed"])

    def test_duplicate_missing_nonfinite_pairs(self):
        rows = pairs(1, 2)
        for bad in (
            rows[:-1],
            rows[1:] + rows[1:2],
            pairs(1, float("nan")),
            [(i, "AB", value) for i, _, value in rows],
        ):
            with self.assertRaises(ValueError):
                bench.paired(bad)

    def test_aggregate_replays_schedule_and_finds_swapped_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = bench.schedule(79)
            bench.save(
                root / "schedule.json", {"plan": plan, "seed": 79, "uuid": "uuid"}
            )
            trials = http_trials()
            http = {
                "startup_ms": 15,
                **bench.http_stats(trials, 1, bench.EXPECTED_HASH),
            }
            for entry in plan:
                path = root / entry["size"] / str(entry["pair"])
                path.mkdir(parents=True)
                metrics = {}
                for kind in ("dir", "gguf"):
                    rec = dict(record(), format=kind, size=entry["size"])
                    metrics["engine-" + kind] = bench.stats(rec)
                    bench.save(path / f"engine-{kind}.json", rec)
                for kind in bench.FORMATS:
                    metrics["http-" + kind] = http
                    bench.save(
                        path / f"http-{kind}.json",
                        {
                            "startup_ms": 15,
                            "trials": trials,
                            "input_ids": [42],
                            "probe_ids": bench.EXPECTED,
                            "probe_evaluated": 1,
                        },
                    )
                telemetry = {}
                for name in metrics:
                    trace(path / (name + ".csv"), [500, 1000, 1500, 2000])
                    telemetry[name] = {
                        "start_ns": 1,
                        "end_ns": 2_000_000_001,
                        "samples": 4,
                        "median_sm_mhz": 1000,
                        "peak_mib": 7890,
                        "max_temp_c": 50,
                    }
                comparisons = {
                    a: bench.compare_pair(entry["order"], metrics, a, b)
                    for a, b in bench.COMPARISONS
                }
                bench.save(
                    path / "pair.json",
                    dict(
                        **entry,
                        metrics=metrics,
                        comparisons=comparisons,
                        telemetry=telemetry,
                    ),
                )
            result = bench.aggregate(root, plan)
            bench.report(root, result)
            self.assertEqual(result["3B"]["prefix_skipped"]["gguf"][0], [0, 2880, 0, 0])
            self.assertEqual(
                result["0.5B"]["pressure"]["dir"]["pressure-64-false"]["completed"], 96
            )
            raw = root / "0.5B" / "0" / "http-gguf.json"
            original = raw.read_bytes()
            raw.write_bytes(
                original.replace(bench.EXPECTED_HASH.encode(), b"0" * 64, 1)
            )
            with self.assertRaisesRegex(ValueError, "HTTP output"):
                bench.aggregate(root, plan)
            raw.write_bytes(original)
            trace(raw.with_suffix(".csv"), [5, 10, 15, 20])
            with self.assertRaisesRegex(ValueError, "coverage gap"):
                bench.aggregate(root, plan)
            trace(raw.with_suffix(".csv"), [500, 1000, 1500, 2000])
            plan[0]["order"].reverse()
            with self.assertRaises(ValueError):
                bench.aggregate(root, plan)

    def test_exclude_warmups_and_isolate_batches(self):
        result = bench.stats(record())
        for n in (1, 8, 32):
            self.assertEqual(result[f"batch-{n}/total_ids_s"], 12000 * n)
            self.assertEqual(result[f"batch-{n}/first_p50_ms"], n / 1000)
        self.assertEqual(result["context-2048/decode_exec_ids_s"], 31 * 1e9 / 2)

    def test_substituted_id_fails_including_warmup(self):
        for index in (0, 2):
            rows = group("batch-8")
            rows[index]["ids"][2][4] += 1
            with self.assertRaises(ValueError):
                bench.checked("batch-8", rows)
        a = record()
        b = copy.deepcopy(a)
        b["groups"]["context-3968"][2]["ids"][0][-1] += 1
        with self.assertRaises(ValueError):
            bench.compare_ids(a, b)

    def test_reject_malformed_trial_and_bad_latency(self):
        for key, value in (
            ("trial", 0),
            ("warmup", True),
            ("batch", 8),
            ("first_token_ns", []),
            ("capacity_stops", 1),
            ("completed", 0),
            ("itl_ns", []),
        ):
            rows = group("batch-1")
            rows[1][key] = value
            with self.assertRaises(ValueError):
                bench.checked("batch-1", rows)
        with self.assertRaises(ValueError):
            bench.checked("batch-1", group("batch-1")[1:])

    def test_scope_isolation_and_pressure(self):
        rec = record()
        rec["prefix"][1][2]["skipped"] = 256
        with self.assertRaises(ValueError):
            bench.stats(rec)
        rows = group("pressure-64-false")
        rows[1]["admission_probe_rejections"] = 1
        with self.assertRaises(ValueError):
            bench.checked("pressure-64-false", rows)
        rows[1]["admission_probe_rejections"] = 0
        rows[1]["replay"] = 0
        with self.assertRaises(ValueError):
            bench.checked("pressure-64-false", rows)

    def test_http_counts_and_event_gaps(self):
        snapshot = {
            "input": 42,
            "cached": 0,
            "output": 12,
            "text_sha256": "abc",
            "finish": "length",
            "times_ns": [1000, 4000],
            "elapsed_ns": 5000,
        }
        trials = [
            {
                "batch": n,
                "warmup": i == 0,
                "trial": i,
                "elapsed_ns": 1 if not i else 5000,
                "requests": [snapshot.copy() for _ in range(n)],
            }
            for n in (1, 8, 32)
            for i in range(6)
        ]
        summary = bench.http_stats(trials, 42, "abc")
        self.assertEqual(summary["http-8/event_gap_p95_ms"], 0.003)
        self.assertEqual(summary["http-1/total_ids_s"], 2_400_000)
        trials[1]["requests"][0]["cached"] = 42
        with self.assertRaises(ValueError):
            bench.http_stats(trials, 42, "abc")

    def test_impossible_stream_events(self):
        for stamps in ([], [0], [5001], [4000, 1000], [float("nan")]):
            trials = http_trials()
            trials[1]["requests"][0]["times_ns"] = stamps
            with self.assertRaisesRegex(ValueError, "event timestamps"):
                bench.http_stats(trials, 1, bench.EXPECTED_HASH)

    def test_pressure_requires_offload_or_replay(self):
        rows = group("pressure-64-true")
        rows[2]["replay"] = 0
        with self.assertRaisesRegex(ValueError, "auto offload"):
            bench.checked("pressure-64-true", rows)
        rows[2].update(offload_bytes=32, restore_bytes=32)
        bench.checked("pressure-64-true", rows)
        rows[2]["replay"] = 512
        with self.assertRaisesRegex(ValueError, "auto offload"):
            bench.checked("pressure-64-true", rows)

    def test_plain_text_ready(self):
        with patch("http.client.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b"ready\n"
            self.assertEqual(bench.call("/ready"), b"ready\n")

    def test_telemetry_identity_and_coverage(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "gpu.csv"
            trace(path, [500, 1000, 1500, 2000])
            self.assertEqual(
                bench.telemetry(path, "uuid", 1, 2_000_000_001)["peak_mib"], 7890
            )
            with self.assertRaises(ValueError):
                bench.telemetry(path, "wrong", 1, 2_000_000_001)
            with self.assertRaises(ValueError):
                bench.telemetry(path, "uuid", 1, 10_000_000_001)
            with self.assertRaises(ValueError):
                bench.telemetry(path, "uuid", 1, 1)

    def test_dense_but_incomplete_traces(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "gpu.csv"
            for times in (
                [1, 2, 3, 4, 5, 6],
                [2000, 2400, 2800, 3200, 3600, 4000],
                [100, 200, 300, 3000, 3500, 3900],
                [100, 500, 500, 2000, 3000, 3900],
                [100, 900, 800, 2000, 3000, 3900],
            ):
                trace(path, times)
                with self.assertRaises(ValueError):
                    bench.telemetry(path, "uuid", 1, 4_000_000_001)
            trace(path, [0, 500, 1000, 2500, 3000, 3500, 4000])
            bench.telemetry(path, "uuid", 1, 4_000_000_001)


if __name__ == "__main__":
    unittest.main()
