import pytest
from recovery import interval, orders, validate


def records():
    for pair, order in enumerate(orders(921)):
        for i, build in enumerate(order):
            yield {
                "device": "T4",
                "started_ns": 3 * pair + i,
                "finished_ns": 3 * pair + i + 1,
                "pair": pair,
                "build": build,
                "binary": build,
                "prompts": [str(pair % 4)],
                "command": [build],
            }


def test_orders_balance_per_block_and_prompt():
    runs = list(records())
    validate(runs, 921)
    assert orders(921) == orders(921)
    for a, b in zip(orders(921)[:4], orders(921)[4:], strict=True):
        assert a == b[::-1]
    assert interval([1.1] * 8, [True, False] * 4) == (1.1, 1.1)


def test_confirmation_block_cannot_replace_full_release():
    runs = list(records())
    validate(runs[:12], 921, confirm=True)
    with pytest.raises(ValueError):
        validate(runs[:12], 921)
    with pytest.raises(ValueError):
        validate(runs, 921, confirm=True)


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "duplicate",
        "reversed",
        "prompts",
        "binary",
        "command",
        "device",
        "time",
        "overlap",
        "flags",
        "same",
    ],
)
def test_reject_unpaired_or_changed_invocations(bad):
    runs = list(records())
    if bad == "missing":
        runs.pop()
    elif bad == "duplicate":
        runs.append(runs[0])
    elif bad == "reversed":
        runs[:3] = runs[:3][::-1]
    elif bad == "time":
        runs[-1]["started_ns"] = 0
    elif bad == "overlap":
        runs[0]["finished_ns"] += 1
    elif bad == "flags":
        for r in runs:
            if r["build"] == "run":
                r["command"].append("--profile")
    elif bad == "same":
        for r in runs:
            r["binary"] = "base"
    else:
        runs[-1][bad] = "different"
    with pytest.raises(ValueError):
        validate(runs, 921)


def test_archived_context_targets_and_response_drift():
    import json
    from pathlib import Path

    from recovery import target_rows

    archive = Path(__file__).resolve().parents[2] / "docs/phase-9.2/after-ctx.jsonl"
    by_model = {}
    for line in archive.read_text().splitlines():
        r = json.loads(line)
        if r["mode"] == "normal" and r["clients"] == 1 and r["input"] in (2048, 3968):
            by_model.setdefault(r["model"], []).append(r)
    assert set(by_model) == {"0.5B", "3B"}
    for model, data in by_model.items():
        runs = [{"build": b, "context": data} for b in ("base", "run")]
        rows = list(target_rows(runs, model))
        assert [r["first_pass"] for r in rows] == [model == "0.5B", False]
        assert [r["stream_pass"] for r in rows] == [model == "0.5B"] * 2
        runs[1]["context"] = json.loads(json.dumps(data))
        runs[1]["context"][0]["rows"][0]["sha256"] = "ff" * 32
        with pytest.raises(ValueError, match="response"):
            list(target_rows(runs, model))


def test_attention_total_across_profile_versions():
    import json
    from pathlib import Path

    from context_summary import summarize

    archive = Path(__file__).resolve().parents[2] / "docs/phase-9.2/after-ctx.jsonl"
    rows = [json.loads(line) for line in archive.read_text().splitlines()]
    samples = [
        r
        for r in rows
        if r["mode"] == "events"
        and r["model"] == "3B"
        and r["clients"] == 1
        and r["input"] == 2048
    ]
    before = summarize(samples)
    for r in samples:
        r["metrics"]["device_attention_seconds"] -= 0.01
        r["metrics"]["device_kv_scan_seconds"] = 0.01
    assert summarize(samples)["attention_ms"] == pytest.approx(before["attention_ms"])


@pytest.mark.parametrize(
    ("phase", "checks"),
    [
        ("9.2.1", [(None, "", 2), ("single", "confirm-", 2)]),
        (
            "9.2.2",
            [
                (None, "", 4),
                ("single", "confirm-single-", 4),
                ("multi", "confirm-multi-", 0),
            ],
        ),
    ],
)
def test_release_and_confirmation_reproduce_archived_tables(tmp_path, phase, checks):
    from contextlib import nullcontext
    from pathlib import Path
    from zipfile import ZipFile

    from recovery import reduce

    archive = Path(__file__).resolve().parents[2] / "docs" / f"phase-{phase}"
    expected = 96 + 12 * (len(checks) - 1)
    with ZipFile(archive / "runs.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist())) == expected
        z.extractall(tmp_path)
    # A failed performance gate must still emit the complete comparison.
    for confirm, prefix, misses in checks:
        root = tmp_path / f"confirm-{confirm}" if confirm else tmp_path
        models = ["3B"] if confirm else ["0.5B", "3B"]
        outcome = (
            pytest.raises(SystemExit, match=f"^{misses} profiles need review")
            if misses
            else nullcontext()
        )
        with outcome:
            reduce(root, 921, models, confirm)
        tables = ["comparisons.csv"]
        if confirm != "multi":
            tables.append("targets.csv")
        if confirm != "single":
            tables.append("arrivals.csv")
        for name in tables:
            assert (root / name).read_text() == (archive / (prefix + name)).read_text()


def test_mixed_timing_tracks_each_request_and_its_worst_gap():
    from recovery import arrival_rows

    rows = [
        {
            "prompt": length,
            "first": 0.1,
            "arrival_ms": 10 * i,
            "reason": "length",
            "output": 32,
            "events": 32,
            "gaps_ms": [1] * 30 + [i + 2],
        }
        for i, length in enumerate([768] + [128] * 7)
    ]
    for row in rows:
        row["last"] = row["first"] + sum(row["gaps_ms"]) / 1000
        row["total"] = row["last"] + 0.01
    metrics = {"completed": 8, "prompt_tokens": 1664, "output_tokens": 256}
    samples = [
        {"rows": rows, "metrics": metrics, "trial": i, "prompt_hash": str(i)}
        for i in range(3)
    ]
    run = {"build": "run", "pair": 0, "mixed": samples}
    result = list(arrival_rows([run], "3B"))
    assert len(result) == 24
    assert result[-1]["max_gap_ms"] == 9 and result[-1]["p95_gap_ms"] == 1
    assert result[-1]["offset_ms"] == 70
    metrics["completed"] = 0
    with pytest.raises(ValueError, match="counters"):
        list(arrival_rows([run], "3B"))
    metrics["completed"] = 8
    rows[0]["gaps_ms"].pop()
    with pytest.raises(ValueError, match="timing"):
        list(arrival_rows([run], "3B"))
    rows[0]["gaps_ms"].append(2)
    samples.pop()
    with pytest.raises(AssertionError):
        list(arrival_rows([run], "3B"))


def test_paired_ratios_use_median_burst_and_both_orders():
    from recovery import compare_pairs

    runs = []
    for run in records():
        if run["build"] == "llama":
            continue
        run.update(ready=1, baseline=0, model="3B")
        row = {
            "prompt": 128,
            "output": 128,
            "reason": "length",
            "total": 0.4,
            "first": 0.1,
            "last": 0.3,
            "events": 128,
            "gaps_ms": [round(200 / 127, 3)] * 127,
        }
        # A slow first burst should hurt aggregate throughput only.
        spans = [100, 1, 1] if run["build"] == "run" else [2, 2, 2]
        run["single"] = [
            {
                "input": 128,
                "output": 128,
                "clients": 1,
                "case": 0,
                "cpu_s": 1,
                "seconds": sum(spans),
                "energy_j": 10,
                "samples": [[0, 1, 1, 1000, 60, 80]],
                "runs": [[dt, [row]] for dt in spans],
            }
        ]
        runs.append(run)
    out = compare_pairs(runs, "single", 0, "base")
    assert out["ratio"] == out["reference_first"] == out["candidate_first"] == 2
    assert out["aggregate_ratio"] < 1
    confirmation = compare_pairs(runs[:8], "single", 0, "base")
    assert confirmation["block_1"] == 2
    assert confirmation["block_2"] is None


def test_timed_digest_change_and_missing_receipt(tmp_path):
    import json

    from recovery import checksum, read_record

    path = tmp_path / "run.json"
    row = {"sha256": "01" * 32}
    record = {"multi": [{"runs": [[1, [row]]]}]}
    sealed = dict(record, checksum=checksum(record))
    path.write_text(json.dumps(sealed))
    assert read_record(path) == record
    row["sha256"] = "00" * 32
    path.write_text(json.dumps(sealed))
    with pytest.raises(ValueError, match="changed invocation"):
        read_record(path)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="unverified invocation"):
        read_record(path)


def test_sampler_replay_matches_greedy_collection():
    from recovery import check_sampler
    from telemetry import GREEDY_SAMPLER

    check_sampler({"sampler": GREEDY_SAMPLER})
    with pytest.raises(ValueError, match="sampler"):
        check_sampler({"sampler": dict(GREEDY_SAMPLER, temperature=1.0)})


@pytest.mark.parametrize("gap", [-1, 0, 1000, float("nan"), float("inf")])
def test_stream_checks_event_interval(gap):
    from recovery import check_stream

    row = {"first": 0.001, "last": 0.003, "total": 0.004, "events": 2, "gaps_ms": [2]}
    check_stream(row)
    with pytest.raises(ValueError, match="timing"):
        check_stream(dict(row, gaps_ms=[gap]))


def test_paired_default_is_balanced_and_excludes_llama():
    pairs = orders(921, same_head=True)
    assert pairs.count(("base", "run")) == pairs.count(("run", "base")) == 4
    for a, b in zip(pairs[:4], pairs[4:], strict=True):
        assert a == b[::-1]
    validate([r for r in records() if r["build"] != "llama"], 921, same_head=True)


def test_manifest_confirms_subset_and_rejects_stale_build(tmp_path):
    from receipts import manifest

    root = tmp_path / "confirm-single"
    root.mkdir()
    main = {
        "models": {"3B": "one", "0.5B": "two"},
        "builds": {"run": "a"},
        "workloads": "fixed",
    }
    manifest(tmp_path, None, main)
    subset = dict(main, models={"3B": "one"})
    assert manifest(root, "single", subset) == subset
    for changed in (
        dict(subset, builds={"run": "b"}),
        dict(subset, models={"3B": "changed"}),
        dict(subset, workloads="mixed"),
    ):
        with pytest.raises(ValueError, match="confirmation"):
            manifest(root, "single", changed)
    with pytest.raises(ValueError, match="stale"):
        manifest(tmp_path, None, dict(main, builds={"run": "b"}))


def test_post_timing_parity_preserves_batched_divergence():
    from receipts import compare_outputs

    def record(group, digest, token=7):
        row = {"sha256": digest * 32, "output": 128, "token_ids": [token]}
        case = {"input": 128, "output": 128, "runs": [[2.5, [row]]]}
        return {
            "model": "3B",
            "group": group,
            "pair": 0,
            "prompts": ["fixed"],
            group: [case],
            "context": [],
            "prose": [],
            "mixed": [],
        }

    a = record("single", "01")
    (same,) = compare_outputs(a, a)
    assert same["changed"] == 0
    for b in (record("single", "02"), record("single", "01", 9)):
        with pytest.raises(ValueError, match="response drift"):
            list(compare_outputs(a, b))
    (batch,) = compare_outputs(record("multi", "01"), record("multi", "02"))
    assert batch["changed"] == 1


def test_new_experiment_keeps_build_metadata_outside_results(tmp_path):
    from receipts import manifest

    current = {"builds": {"base": "a", "run": "b"}}
    (tmp_path / "builds.json").write_text("{}")
    root = tmp_path / "output"
    root.mkdir()
    assert manifest(root, None, current) == current
    assert manifest(root, None) == current
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "3B-single-0-run.json").write_text("{}")
    with pytest.raises(ValueError, match="without original manifest"):
        manifest(stale, None, current)
