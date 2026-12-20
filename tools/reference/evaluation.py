"""Score pinned Phase 8 and selected Phase 8.1 weights against FP16."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from corpus import digest, manifest, sequences


def gate(stats, bits):
    if bits == "4+8":
        bits = 4
    limit, minimum = {8: (0.01, 0.98), 4: (0.05, 0.90)}[bits]
    return (
        "pass"
        if stats["relative_increase"] <= limit and stats["top1"] >= minimum
        else "miss"
    )


def contributions(ref, actual, labels):
    """Sums for one token block, including disagreements by FP16 logit gap."""
    ref, actual = ref.float(), actual.float()
    p, q = ref.log_softmax(-1), actual.log_softmax(-1)
    same = ref.argmax(-1) == actual.argmax(-1)
    values, a = ref.topk(5)
    b = actual.topk(5).indices
    overlap = (a[..., None] == b[:, None]).any(-1)
    gap = values[:, 0] - values[:, 1]
    terms = [
        -p.gather(1, labels[:, None]).sum(dtype=torch.float64),
        -q.gather(1, labels[:, None]).sum(dtype=torch.float64),
        same.sum(),
        overlap.sum(),
        (p.exp() * (p - q)).sum(-1).sum(dtype=torch.float64),
        torch.cosine_similarity(ref, actual, dim=1).sum(dtype=torch.float64),
    ]
    for mask in (gap < 0.1, (gap >= 0.1) & (gap < 1), gap >= 1):
        terms.extend((mask.sum(), (mask & ~same).sum()))
    return torch.stack(terms)


def metrics(total):
    n = total[6::2].sum(axis=0)
    return {
        "tokens": n,
        "fp16_perplexity": np.exp(total[0] / n),
        "perplexity": np.exp(total[1] / n),
        "relative_increase": np.expm1((total[1] - total[0]) / n),
        "top1": total[2] / n,
        "top5_overlap": total[3] / (5 * n),
        "kl": total[4] / n,
        "cosine": total[5] / n,
    }


def summarize(rows, details):
    rows = torch.stack(rows).cpu().numpy()
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite logits or score")
    total = rows.sum(axis=0)
    score = {k: float(v) for k, v in metrics(total).items()}
    score["tokens"] = int(score["tokens"])
    if details:
        # Paired document bootstrap retains the number of scored positions per draw.
        rng = np.random.default_rng(81)
        draws = rng.integers(len(rows), size=(1000, len(rows)))
        sample = metrics(rows[draws].sum(axis=1).T)
        score["document_ci95"] = {
            key: np.quantile(values, [0.025, 0.975]).tolist()
            for key, values in sample.items()
            if key != "tokens"
        }
        score["margin"] = {
            label: {"tokens": int(n), "disagreements": int(errors)}
            for label, (n, errors) in zip(
                ("<0.1", "[0.1,1)", ">=1"), total[6:].reshape(3, 2)
            )
        }
    return score


@torch.inference_mode()
def cache_reference(model, batch):
    """Only for the small dev split, reused across many candidate models."""
    return [
        model(torch.tensor([ids[:-1]], device=model.device), use_cache=False)
        .logits[0]
        .cpu()
        for ids in batch
    ]


@torch.inference_mode()
def evaluate(cached_logits, model, batch):
    rows = []
    for ref, ids in zip(cached_logits, batch, strict=True):
        ids = torch.tensor(ids, device=model.device)
        actual = model(ids[None, :-1], use_cache=False).logits[0]
        rows.append(contributions(ref.to(model.device), actual, ids[1:]))
    return summarize(rows, details=False)


def hidden_states(model, ids):
    # Sample one token in 64 for each attention and residual block, in layer order.
    samples, handles = [], []

    def capture(module, inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        samples.append(output[0, ::64].clone())

    try:
        for layer in model.model.layers:
            handles.append(layer.self_attn.register_forward_hook(capture))
            handles.append(layer.register_forward_hook(capture))
        hidden = model.model(ids[None, :-1], use_cache=False).last_hidden_state[0]
        return hidden, torch.stack(samples)
    finally:
        for handle in handles:
            handle.remove()


def head_hash(model):
    if model.lm_head.bias is not None:
        raise ValueError("expected bias-free projection")
    return digest(model.lm_head.weight.detach().cpu().numpy())


@torch.inference_mode()
def hidden_cache(model, batch):
    """Store hidden states instead of 15+ GB of Qwen logits on the host."""
    cache = []
    for ids in batch:
        hidden, samples = hidden_states(model, torch.tensor(ids, device=model.device))
        cache.append((hidden.cpu(), samples.cpu()))
    return head_hash(model), cache


@torch.inference_mode()
def compare(cache, model, batch):
    head, records = cache
    if head != head_hash(model):
        raise ValueError("cannot reuse FP16 output projection")
    rows = []
    error = norm = 0
    for (ref, baseline), ids in zip(records, batch, strict=True):
        ids = torch.tensor(ids, device=model.device)
        hidden, samples = hidden_states(model, ids)
        baseline = baseline.to(model.device).float()
        error += (samples.float() - baseline).square().sum((1, 2))
        norm += baseline.square().sum((1, 2))
        ref = ref.to(model.device)
        row = 0
        for start in range(0, len(hidden), 128):
            block = slice(start, start + 128)
            row += contributions(
                model.lm_head(ref[block]), model.lm_head(hidden[block]), ids[1:][block]
            )
        rows.append(row)
    score = summarize(rows, details=True)
    relative = (error / norm.clamp_min(1e-12)).sqrt()
    if not torch.isfinite(relative).all():
        raise ValueError("nonfinite layer output")
    score["attention_relative_l2"] = relative[::2].tolist()
    score["layer_relative_l2"] = relative[1::2].tolist()
    return score


def task_cases(tokenizer, long):
    # Original probes with exact answers. Never execute generated code.
    questions = [
        (
            "language",
            "A pear is a fruit or a tool? Reply with just one of those words.",
            "fruit",
        ),
        ("factual", "What is the capital of Peru? Give only the city name.", "Lima"),
        (
            "math",
            "Four workers each fill 3 crates with 8 apples per crate. How many apples in total? Reply with only the number.",
            "96",
        ),
        ("arithmetic", "What is 38 + 46? Give only the number.", "84"),
        (
            "code",
            "Complete this Python line with a single built-in function name. Output only the missing word.\ncount = ___(items)  # length of the list",
            "len",
        ),
        (
            "multilingual",
            "¿Cuál es la capital de Italia? Responde con una sola palabra en español.",
            "Roma",
        ),
        ("multilingual", "二加三等于几？只输出一个阿拉伯数字。", "5"),
        ("instruction", "Write only the last word of this phrase: sea glass", "glass"),
        (
            "json",
            'Return only a JSON object with exactly one key "n" whose value is the number three.',
            '{"n":3}',
        ),
        (
            "repetition",
            "Output the word lime exactly five times separated by spaces.",
            "lime lime lime lime lime",
        ),
        ("multi_turn", "What was the label? Reply with just the label.", "violet"),
    ]
    document = tokenizer.decode(long[0][:3500])
    questions.append(
        (
            "retrieval",
            "The archive code is CITRUS.\n"
            + document
            + "\nReturn only the archive code from the first line.",
            "CITRUS",
        )
    )
    cases = []
    for category, prompt, expected in questions:
        messages = []
        if category == "multi_turn":
            messages = [
                {"role": "user", "content": "Remember the label violet."},
                {"role": "assistant", "content": "Understood."},
            ]
        messages.append({"role": "user", "content": prompt})
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        cases.append((category, ids, expected))
    return cases


def correct(category, actual, expected):
    if category == "json":
        try:
            return json.dumps(json.loads(actual), separators=(",", ":")) == expected
        except ValueError:
            return False
    return actual.strip() == expected


@torch.inference_mode()
def task_accuracy(model, tokenizer, cases):
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    results = []
    for category, prompt, expected in cases:
        ids = torch.tensor([prompt], device=model.device)
        output, cache = [], None
        for _ in range(24):
            step = model(ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
            cache = step.past_key_values
            if not torch.isfinite(step.logits).all():
                raise ValueError(f"nonfinite {category} logits")
            ids = step.logits.argmax(-1)
            if ids.item() in stops:
                break
            output.append(ids.item())
        actual = tokenizer.decode(output)
        results.append(
            {
                "category": category,
                "prompt_tokens": len(prompt),
                "expected": expected,
                "actual": actual,
                "correct": correct(category, actual, expected),
            }
        )
    return {
        "accuracy": sum(r["correct"] for r in results) / len(results),
        "cases": results,
    }


@torch.inference_mode()
def run(args, size, output):
    from generate import examples
    from quality import PASSAGES, REVISIONS, load_model, measure, reference, validate
    from transformers import AutoTokenizer

    source = validate(args.models, size, False)
    path = args.models / size
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if args.packs:
        from candidates import calibration_ids, fingerprint, load_pack

        calibration = fingerprint(calibration_ids(args.corpus, tokenizer, args.quick))
    heldout = sequences(args.corpus, tokenizer, "heldout")
    long = sequences(args.corpus, tokenizer, "long")
    cases = task_cases(tokenizer, long)
    case = examples(tokenizer)[0]
    passages = [
        tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        for text in PASSAGES
    ]
    baseline, measurements, greedy = [], {}, {}
    historical = {
        "revision": REVISIONS[size],
        "corpus_sha256": digest(json.dumps(PASSAGES).encode()),
        "input": case,
        "greedy": greedy,
        "measurements": measurements,
    }
    report = {
        "revision": REVISIONS[size],
        "corpus": manifest(args.corpus),
        "heldout_ids_sha256": digest(json.dumps(heldout).encode()),
        "long_ids_sha256": digest(json.dumps(long).encode()),
        "task_sha256": digest(json.dumps(cases).encode()),
        "measurements": {},
    }
    caches = {}
    modes = {"mixed": "4+8"} if args.mixed else {"int8": 8, "int4": 4}
    for precision, bits in {"fp16": None, **modes}.items():
        model = load_model(path, "fp16" if args.packs else precision)
        config = {}
        if bits and args.packs:
            pack = args.packs / f"{size}-{precision}.safetensors"
            load_pack(model, pack, size, bits, source, calibration, config)
        elif bits:
            config = {"group": 128, "recipe": "rtn"}
        greedy[precision] = reference(
            model,
            case["ids"],
            output / f"quality-{size}-{precision}.safetensors",
            packed=bits is not None,
        )
        stats = measurements[precision] = measure(model, passages, baseline)
        stats.update(config)
        if bits:
            stats["relative_increase"] = (
                stats["perplexity"] / measurements["fp16"]["perplexity"] - 1
            )
            stats["gate"] = gate(stats, bits)

        entry = report["measurements"][precision] = dict(
            config, tasks=task_accuracy(model, tokenizer, cases)
        )
        for split, batch in (("heldout", heldout), ("long", long)):
            if bits:
                scores = entry[split] = compare(caches[split], model, batch)
                report["measurements"]["fp16"][split] = {
                    "tokens": scores["tokens"],
                    "perplexity": scores["fp16_perplexity"],
                }
            else:
                caches[split] = hidden_cache(model, batch)
        if bits:
            entry["gate"] = gate(entry["heldout"], bits)
        del model
        gc.collect()
        print(size, precision, json.dumps(entry, allow_nan=False), flush=True)
    for name, data in (("quality", historical), ("evaluation", report)):
        (output / f"{name}-{size}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )


def check_output(output, mixed):
    for name in ("quality-3B.json", "evaluation-3B.json"):
        path = output / name
        if path.exists():
            previous = json.loads(path.read_text())["measurements"]
            if ("mixed" in previous) != mixed:
                raise ValueError(
                    "mixed and uniform evaluation require separate outputs"
                )


if __name__ == "__main__":
    from quality import REVISIONS
    from quantization import packing_fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Require 32-token calibration prefixes instead of 128",
    )
    parser.add_argument("--model", choices=REVISIONS, action="append")
    parser.add_argument(
        "--packs",
        type=Path,
        help="Use selected packs instead of the Phase 8 RTN baseline",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="score FP16 and the 3B INT4+INT8 pack in a separate output directory",
    )
    args = parser.parse_args()
    if args.mixed:
        if not args.packs or args.quick or args.model not in (None, ["3B"]):
            parser.error("--mixed requires --packs, 3B and full calibration")
        args.model = ["3B"]
    if "3B" in (args.model or REVISIONS):
        try:
            check_output(args.output, args.mixed)
        except ValueError as exc:
            parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    packing_fixture(args.output)
    for size in args.model or REVISIONS:
        # Keep all previous results if a device fails during either precision.
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            run(args, size, Path(tmp))
            for result in Path(tmp).iterdir():
                result.replace(args.output / result.name)
