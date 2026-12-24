"""Ablate KV errors on development documents only, before changing device layout."""

import argparse
import json
from pathlib import Path

import torch
from candidates import calibration_ids, fingerprint
from corpus import sequences
from kv_quality import score
from quality import REVISIONS, load_model, validate
from transformers import AutoTokenizer


def trials(layers, width):
    yield "current", {}
    for component in ("key", "value"):
        yield component, {"component": component}
    if width == 128:
        yield "group64", {"group": 64}
    yield "group32", {"group": 32}
    for clip in (0.995, 0.98):
        yield f"clip{clip}", {"clip": clip}
    for i in range(layers):
        yield f"keep{i}", {"keep": (i,)}


@torch.inference_mode()
def divisors(model, calibration):
    # Both dimensions of a rotary pair share a multiplier. Then the inverse can be
    # folded into K and the multiplier into Q before rotation, without cache metadata.
    layers = model.model.layers
    width = layers[0].self_attn.head_dim
    sums = [
        torch.zeros(model.config.num_key_value_heads, width, device=model.device)
        for _ in layers
    ]

    def hook(i):
        def record(_, args, result):
            row = result.float().reshape(-1, *sums[i].shape)
            sums[i].add_(row.square().sum(0))

        return record

    handles = [
        layer.self_attn.k_proj.register_forward_hook(hook(i))
        for i, layer in enumerate(layers)
    ]
    try:
        for doc in calibration:
            model(
                torch.tensor([doc[:128]], device=model.device),
                use_cache=False,
                logits_to_keep=1,
            )
    finally:
        for h in handles:
            h.remove()
    energy = torch.stack(sums).unflatten(-1, (2, -1)).mean(-2).clamp_min(1e-10)
    rms = (energy / energy.mean(-1, keepdim=True)).sqrt()
    return rms.repeat(1, 1, 2).unsqueeze(2)


@torch.inference_mode()
def fold(model, powers):
    for layer, exponents in zip(model.model.layers, powers, strict=True):
        attn = layer.self_attn
        scale = exponents.float().exp2().repeat(1, 2)
        repeats = attn.q_proj.out_features // attn.k_proj.out_features
        for proj, s in (
            (attn.q_proj, scale.repeat_interleave(repeats, 0)),
            (attn.k_proj, scale.reciprocal()),
        ):
            proj.weight.mul_(s.reshape(-1, 1))
            if proj.bias is not None:
                proj.bias.mul_(s.flatten())


def export(args, model, tokenizer, source, calibration):
    from kv_quality import fixture
    from long_context import prompt

    path = args.export or args.evaluate
    path.mkdir(exist_ok=True, parents=True)
    scale = divisors(model, calibration)
    exponents = (scale.log2() * 0.75).round().clamp(-6, 6).to(torch.int8)
    exponents = exponents[:, :, :1, : scale.size(-1) // 2].squeeze(2)
    profile = {
        "format": "vulk-kv-v1",
        "revision": REVISIONS[args.model],
        "source_sha256": source,
        "calibration_sha256": fingerprint(calibration),
        "exponents": exponents.flatten().tolist(),
    }
    keep = (0,)
    if args.evaluate:
        from kv_quality import evaluate

        installed = args.models / args.model / "vulk-kv.json"
        if json.loads(installed.read_text()) != profile:
            raise ValueError("installed profile differs from calibrated exponents")
        fold(model, exponents)
        dense = load_model(args.models / args.model, "fp16")
        args.output = path
        return evaluate(
            dense, tokenizer, args, args.model, candidate_model=model, keep=keep
        )

    # Refuse to overwrite an installed profile or a previous calibration.
    with (path / f"{args.model}-kv.json").open("x") as f:
        json.dump(profile, f, allow_nan=False)
    fold(model, exponents)
    ids = prompt(tokenizer, model.config.max_position_embeddings)
    fixture(
        model, ids, path / f"long-int8-balanced-{args.model}.safetensors", keep=keep
    )


def balanced(model, calibration):
    scale = divisors(model, calibration)
    for power in (1.0, 0.75, 0.5):
        # Round to powers of two for exact rescaling of normal half values.
        s = (scale.log2() * power).round().clamp(-6, 6).exp2().half()
        yield f"balance{power}", {"key_divisors": s}
        yield f"balance{power}-keep0", {"key_divisors": s, "keep": (0,)}


def savings(layers, width, options):
    size = 1 + 2 / (options.get("group") or width)
    kept = len(options.get("keep", ())) / layers
    return (1 - kept) * (1 - size / 2) * (0.5 if "component" in options else 1)


@torch.inference_mode()
def main(args):
    size = args.model
    source = validate(args.models, size, False)
    path = args.models / size
    model = load_model(path, "fp16")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if args.export or args.evaluate:
        return export(
            args,
            model,
            tokenizer,
            source,
            calibration_ids(args.corpus, tokenizer, False),
        )
    docs = sequences(args.corpus, tokenizer, "dev")
    layers = len(model.model.layers)
    width = model.model.layers[0].self_attn.head_dim
    choices = trials(layers, width)
    if args.balance:
        choices = balanced(model, calibration_ids(args.corpus, tokenizer, False))
    for name, options in choices:
        if name.startswith("keep") and not args.layers:
            continue
        stats = score(model, docs, **options)
        saving = savings(layers, width, options)
        print(
            json.dumps(
                dict(
                    model=size,
                    variant=name,
                    saving=saving,
                    **{
                        k: stats[k]
                        for k in ("tokens", "relative_increase", "top1", "cosine")
                    },
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("model", choices=REVISIONS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument(
        "--evaluate", type=Path, help="evaluate installed balance against FP16"
    )
    mode.add_argument("--layers", action="store_true")
    mode.add_argument("--balance", action="store_true")
    main(p.parse_args())
