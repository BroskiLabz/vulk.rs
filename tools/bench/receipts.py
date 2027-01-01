"""Experiment identity and post-timing parity checks for recovery.py."""

import hashlib
import json
import platform
from pathlib import Path

from telemetry import cuda_version


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def snapshot(bench, models, inputs, contexts, seed, same_head):
    builds = ["base", "run"] if same_head else ["base", "run", "llama"]
    settings = json.loads(Path("builds.json").read_text())
    if set(settings) != set(builds):
        raise ValueError("missing or unexpected build metadata")
    files = {}
    for model in models:
        folder = Path("models") / model
        weights = sorted(folder.glob("*.safetensors"))
        if not weights:
            raise ValueError("missing model weights")
        paths = set(weights + list(folder.glob("*.json")))
        paths.update([folder / "tokenizer.json", folder / "config.json"])
        if not same_head:
            paths.add(Path(model + ".gguf"))
        files[model] = {str(p): file_hash(p) for p in sorted(paths)}
    for label, info in settings.items():
        cmd = bench.command(
            "llama" if label == "llama" else "vulk", models[0], "single"
        )
        path = cmd[0] if label == "llama" else f"{label}/target/release/vulk-server"
        if (
            file_hash(path) != info["binary"]
            or not info["revision"]
            or not info["flags"]
        ):
            raise ValueError(f"changed executable or missing provenance: {label}")
    if same_head and (
        settings["base"]["revision"] != settings["run"]["revision"]
        or settings["base"]["experiment"] != "baseline"
        or settings["run"]["experiment"] is not None
        or settings["base"]["flags"] != settings["run"]["flags"]
    ):
        raise ValueError("expected baseline and unset on the same head")
    return {
        "same_head": same_head,
        "seed": seed,
        "builds": settings,
        "models": files,
        "workloads": digest([inputs, contexts]),
        "scripts": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
        "python": platform.python_version(),
        "driver": bench.nv.nvmlSystemGetDriverVersion(),
        "cuda": cuda_version(),
    }


def check_parent(parent, current):
    # Confirmation may repeat just one model on an independent card.
    expected = dict(parent)
    expected["models"] = {k: parent["models"][k] for k in current["models"]}
    if expected != current:
        raise ValueError("confirmation differs from main experiment")


def manifest(root, confirm, current=None):
    path = root / "manifest.json"
    if current is not None:
        if confirm:
            check_parent(json.loads((root.parent / path.name).read_text()), current)
        if not path.exists():
            if any(root.glob("*.json")):
                raise ValueError("cannot resume without original manifest")
            with path.open("x") as f:
                json.dump(current, f, sort_keys=True, indent=2)
                f.write("\n")
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if current is not None and current != saved:
        raise ValueError("stale experiment manifest")
    if confirm:
        check_parent(json.loads((root.parent / path.name).read_text()), saved)
    return saved


def match_receipt(record, saved):
    if saved is None or record.get("manifest") != digest(saved):
        raise ValueError("missing or mismatched experiment manifest")
    if record["binary"] != saved["builds"][record["build"]]["binary"]:
        raise ValueError("binary differs from manifest")
    if record["model"] not in saved["models"] or record["seed"] != saved["seed"]:
        raise ValueError("model or seed differs from manifest")


def signature(row):
    value = row["sha256"]
    if len(bytes.fromhex(value)) != 32:
        raise ValueError("invalid response hash")
    return value, row.get("token_ids")


def compare_outputs(a, b):
    if a["pair"] != b["pair"] or a["prompts"] != b["prompts"]:
        raise ValueError("unmatched requests")
    group = a["group"]
    for profile in ["single"] if group == "single" else ["multi", "prose"]:
        for x, y in zip(a[profile], b[profile], strict=True):
            for i, ((_, left), (_, right)) in enumerate(
                zip(x["runs"], y["runs"], strict=True)
            ):
                yield parity(a, profile, x["input"], x["output"], i, left, right)
    key = "context" if group == "single" else "mixed"
    for x, y in zip(a[key], b[key], strict=True):
        if x["prompt_hash"] != y["prompt_hash"] or x["trial"] != y["trial"]:
            raise ValueError("unmatched context request")
        yield parity(
            a, key, x.get("input", "mixed"), 32, x["trial"], x["rows"], y["rows"]
        )


def parity(record, profile, length, output, trial, left, right):
    changes = sum(
        signature(x) != signature(y) for x, y in zip(left, right, strict=True)
    )
    if profile in ("single", "context") and changes:
        raise ValueError(
            f"response drift {record['model']} pair {record['pair']} {profile} {length} trial {trial}"
        )
    return {
        "model": record["model"],
        "pair": record["pair"],
        "profile": profile,
        "prompt": length,
        "output": output,
        "trial": trial,
        "clients": len(left),
        "changed": changes,
    }
