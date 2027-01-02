"""Rebuild the Phase 9.2 context table without writing to the archive."""

import csv
import json
from pathlib import Path

import pytest
import regression

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/phase-9.2"


def check_table(root, table):
    expected = list(regression.context(root))
    actual = list(csv.reader(table.splitlines()))
    assert actual[0] == list(expected[0])
    for record, cells in zip(expected, actual[1:], strict=True):
        assert cells == [
            "" if v is None else str(round(v, 6) if isinstance(v, float) else v)
            for v in record.values()
        ]


def test_published_context():
    table = (ARCHIVE / "context.csv").read_text()
    check_table(ARCHIVE, table)
    rows = table.splitlines()
    cells = rows[1].split(",")
    cells[rows[0].split(",").index("p95_first_ms")] = "0"
    rows[1] = ",".join(cells)
    with pytest.raises(AssertionError):
        check_table(ARCHIVE, "\n".join(rows))


@pytest.mark.parametrize(
    "build,mode,field,value",
    [
        ("before", "normal", "extra", None),
        ("after", "normal", "gaps_ms", None),
        ("after", "events", "truncate", None),
        ("before", "mixed", "gaps_ms", None),
        ("after", "mixed", "events", 32.0),
        ("after", "mixed", "gap", -1),
        ("after", "mixed", "gap", float("inf")),
        ("after", "mixed", "gap", float("nan")),
        ("after", "mixed", "gap", False),
        ("after", "mixed", "gap", 1e6),
        ("after", "mixed", "first", 0),
        ("after", "mixed", "last", float("inf")),
        ("after", "mixed", "total", 0),
        ("after", "mixed", "seconds", float("nan")),
        ("after", "mixed", "completed", 7),
        ("after", "mixed", "prompt_tokens", 0),
        ("after", "mixed", "output_tokens", 0),
        ("after", "mixed", "replayed_tokens", 1),
    ],
)
def test_damaged_context(tmp_path, build, mode, field, value):
    for prefix in ("before", "after"):
        name = f"{prefix}-ctx.jsonl"
        raw = (ARCHIVE / name).read_text()
        if prefix == build:
            runs = [json.loads(line) for line in raw.splitlines()]
            run = next(r for r in runs if r["mode"] == mode and r["trial"] == 1)
            row = run["rows"][-1]
            if field == "extra":
                row["gaps_ms"] = [1000 * (row["last"] - row["first"]) / 31] * 31
            elif field == "truncate":
                row["gaps_ms"].pop()
            elif field == "gaps_ms":
                del row[field]
            elif field == "gap":
                row["gaps_ms"][0] = value
            elif field == "seconds":
                run[field] = value
            elif field in row:
                row[field] = value
            else:
                run["metrics"][field] = value
            raw = "\n".join(map(json.dumps, runs))
        (tmp_path / name).write_text(raw)
    phase = "9.1" if build == "before" else "9.2"
    with pytest.raises(ValueError, match=rf"{phase} .*trial 1") as err:
        list(regression.context(tmp_path))
    if field in {"truncate", "gaps_ms", "gap", "first", "last", "total"}:
        assert f"request {run['clients'] - 1}" in str(err.value)
