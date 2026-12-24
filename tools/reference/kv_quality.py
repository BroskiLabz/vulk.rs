"""Generate INT8 KV references and compare them with FP16 on a fixed corpus."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import long_context
import torch
from quality import REVISIONS, load_model, validate
from transformers import AutoTokenizer, DynamicCache


def quantize(vectors, valid=None):
    """Scale each key or value independently along the head dimension."""
    if vectors.dtype != torch.float16:
        raise ValueError("expected FP16 KV vectors")
    x = vectors.float()
    peak = x.abs().amax(-1, keepdim=True)
    finite = torch.isfinite(peak).all()
    if valid is not None:
        # Accumulate on the device to avoid a host sync on every layer and chunk.
        valid.logical_and_(finite)
    elif not finite:
        raise ValueError("nonfinite KV vector")
    # 516 * 127 overflows binary16, so the preceding FP16 scale is the largest safe one.
    scale = torch.where(peak == 0, 1.0, (peak / 127).clamp(2**-24, 515.5)).half()
    codes = (x / scale).round().clamp_(-127, 127).to(torch.int8)
    return codes, scale


def attention_fixture(dim, length=32768):
    """Keep the projections identical on both sides of the attention comparison."""
    if dim not in (64, 128) or not 1 <= length <= 32768:
        raise ValueError("invalid attention shape")
    ends = [
        n for n in (15, 16, 17, 128, 4096, 8192, 16384, 32767, 32768) if n <= length
    ]
    if length not in ends:
        ends.append(length)
    rng = torch.Generator().manual_seed(dim)
    q = torch.randn(len(ends), 4, dim, generator=rng).half()
    raw = torch.randn(2, length, 2, dim, generator=rng).half()
    codes, scales = quantize(raw)
    k, v = (codes * scales).float().repeat_interleave(2, dim=2)
    scores = torch.einsum("rhd,thd->rht", q.float(), k) / dim**0.5
    future = torch.arange(length) >= torch.tensor(ends)[:, None]
    weights = scores.masked_fill(future[:, None], -torch.inf).softmax(-1)
    expected = torch.einsum("rht,thd->rhd", weights, v)
    return {
        "ends": torch.tensor(ends, dtype=torch.int32),
        "queries": q,
        "keys": raw[0].clone(),
        "values": raw[1].clone(),
        "expected": expected.contiguous(),
    }


class Int8Cache(DynamicCache):
    """Transform only newly projected values and post-RoPE keys, once per append."""

    def __init__(
        self,
        device,
        *,
        group=None,
        component="both",
        keep=(),
        clip=1.0,
        key_divisors=None,
    ):
        if (
            group not in (None, 32, 64)
            or component not in ("both", "key", "value")
            or not 0 < clip <= 1
        ):
            raise ValueError("invalid KV candidate")
        self.key_divisors = key_divisors
        self.group, self.component, self.keep, self.clip = group, component, keep, clip
        super().__init__()
        self.valid = torch.ones((), dtype=torch.bool, device=device)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx in self.keep:
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        divisor = (
            self.key_divisors[layer_idx] if self.key_divisors is not None else None
        )
        x = torch.stack(
            (key_states if divisor is None else key_states / divisor, value_states)
        )
        if self.group:
            x = x.unflatten(-1, (-1, self.group))
        if self.clip < 1:
            limit = x.abs().amax(-1, keepdim=True) * self.clip
            x = x.clamp(-limit, limit)
        codes, scales = quantize(x, self.valid)
        keys, values = (codes * scales).view(2, *key_states.shape)
        if divisor is not None:
            keys = keys * divisor
        if self.component == "key":
            values = value_states
        if self.component == "value":
            keys = key_states
        return super().update(keys, values, layer_idx, cache_kwargs)

    def check(self):
        if not self.valid:
            raise ValueError("nonfinite KV vector")


def fixture(model, ids, path, **candidate):
    cache = Int8Cache(model.device, **candidate)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        long_context.reference(model, ids, pending, cache=cache)
        cache.check()
        pending.replace(path)


@torch.inference_mode()
def score(model, documents, *, candidate_model=None, **candidate):
    from evaluation import contributions, summarize

    compressed = model if candidate_model is None else candidate_model
    rows = []
    for doc in documents:
        ids = torch.tensor(doc, device=model.device)
        dense = DynamicCache()
        quantized = Int8Cache(model.device, **candidate)
        total = 0
        for start in range(0, len(doc) - 1, 128):
            stop = min(start + 128, len(doc) - 1)
            x = ids[None, start:stop]
            fp = model(x, use_cache=True, past_key_values=dense).logits[0]
            actual = compressed(x, use_cache=True, past_key_values=quantized).logits[0]
            total += contributions(fp, actual, ids[start + 1 : stop + 1])
        quantized.check()
        rows.append(total)
    return summarize(rows, details=True)


def retrieval_cases(tokenizer, documents, length):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    import random

    rng = random.Random(9)
    regions = ("beginning", "middle", "end")
    records = {r: [] for r in regions}
    cases = []
    for i in range(60):
        region = regions[i // 20]
        tag = f"Key{i:03d}"
        digit = str(rng.randrange(10))
        (answer,) = encode(digit)
        records[region].extend(encode(f"\n{tag} = {digit}"))
        question = encode(f"\nLook up {tag}. Reply with its single digit.\n{tag} = ")
        cases.append((region, tag, question, answer))
    width = max(len(q) for _, _, q, _ in cases)
    pad = encode("\n")[-1]
    for _, _, q, _ in cases:
        q[:0] = [pad] * (width - len(q))
    remaining = length - width - sum(map(len, records.values()))
    if remaining < 0:
        raise ValueError("document does not fit retrieval records")
    background = [t for doc in documents for t in doc]
    filler = (background * (remaining // len(background) + 1))[:remaining]
    prefix = records["beginning"] + filler[: remaining // 2] + records["middle"]
    prefix += filler[remaining // 2 :] + records["end"]
    return prefix, cases


@torch.inference_mode()
def query_rows(model, prefix, questions, cache):
    for chunk in prefix.split(128):
        model(chunk[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    rows = []
    for question in questions:
        if cache.get_seq_length() != len(prefix):
            raise ValueError("retrieval document length mismatch")
        out = model(
            question[None], past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        rows.append(out.logits[0, -1].clone())
        cache.crop(len(prefix))
    if isinstance(cache, Int8Cache):
        cache.check()
    rows = torch.stack(rows)
    if not torch.isfinite(rows).all():
        raise ValueError("nonfinite retrieval scores")
    return rows


def retrieval(model, tokenizer, docs, length, candidate_model=None, **candidate):
    prefix, cases = retrieval_cases(tokenizer, docs, length)
    x = torch.tensor(prefix, device=model.device)
    q = torch.tensor([c[2] for c in cases], device=model.device)
    answers = torch.tensor([c[3] for c in cases], device=model.device)
    result = {"context": length, "questions": len(cases)}
    compressed = model if candidate_model is None else candidate_model
    for name, target, cache in [
        ("fp16", model, DynamicCache()),
        ("int8", compressed, Int8Cache(model.device, **candidate)),
    ]:
        best = query_rows(target, x, q, cache).argmax(-1)
        successes = (best == answers).reshape(3, -1).sum(-1).tolist()
        result[name] = dict(zip(("beginning", "middle", "end"), successes, strict=True))
        result[name + "_correct"] = sum(successes)
    result["degradation_pp"] = (
        100 * (result["fp16_correct"] - result["int8_correct"]) / len(cases)
    )
    return result


def corpus_passes(s):
    return s["relative_increase"] <= 0.01 and s["top1"] >= 0.98 and s["cosine"] >= 0.999


def gate(heldout, long, lookups):
    quality = corpus_passes(heldout) and corpus_passes(long)
    return (
        "pass"
        if quality and lookups and all(x["degradation_pp"] <= 2 for x in lookups)
        else "miss"
    )


def evaluate(model, tokenizer, args, size, *, candidate_model=None, **candidate):
    from corpus import digest, manifest, sequences

    variant = "int8-balanced" if candidate_model is not None else "int8"
    report = {
        "kv": variant,
        "model": size,
        "revision": REVISIONS[size],
        "corpus": manifest(args.corpus),
    }
    for split in ("heldout", "long"):
        docs = sequences(args.corpus, tokenizer, split)
        report[split + "_ids_sha256"] = digest(json.dumps(docs).encode())
        report[split] = score(model, docs, candidate_model=candidate_model, **candidate)
        print(size, split, report[split]["tokens"], flush=True)
    report["retrieval"] = []
    for length in (4096, 8192, 16384, 32768):
        if length <= model.config.max_position_embeddings:
            row = retrieval(
                model, tokenizer, docs, length, candidate_model, **candidate
            )
            report["retrieval"].append(row)
            print(size, row, flush=True)
    report["gate"] = gate(report["heldout"], report["long"], report["retrieval"])
    prefix = "kv-quality-balanced" if candidate_model is not None else "kv-quality"
    path = args.output / f"{prefix}-{size}.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(size, report["gate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=REVISIONS, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixtures-only", action="store_true")
    mode.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.evaluation_only:
        from safetensors.torch import save_file

        for dim in (64, 128):
            save_file(
                attention_fixture(dim), args.output / f"kv-attention-{dim}.safetensors"
            )
    for size in args.model or REVISIONS:
        validate(args.models, size, download=False)
        path = args.models / size
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = load_model(path, "fp16")
        if not args.evaluation_only:
            ids = long_context.prompt(tokenizer, model.config.max_position_embeddings)
            fixture(model, ids, args.output / f"long-int8-{size}.safetensors")
            print(size, "INT8 KV reference through", len(ids), "tokens", flush=True)
        if not args.fixtures_only:
            evaluate(model, tokenizer, args, size)
        del model
        gc.collect()
