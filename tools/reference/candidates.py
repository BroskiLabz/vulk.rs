"""Select weight recipes on development documents and independently check winners."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from quality import REVISIONS, validate
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj")
PROJECTIONS = (*QKV, "self_attn.o_proj", *MLP, "mlp.down_proj")
NORMS = {"input_layernorm": QKV, "post_attention_layernorm": MLP}
RECIPES = ("rtn", "clip", "weighted", "awq", "gptq", "sequential", "matched")
CALIBRATED = ("weighted", "awq", "gptq", "sequential", "matched")


def inverse_factor(x, damping=0.01):
    # Block-diagonal GPTQ. Independent groups avoid an 11008 x 11008 Hessian.
    h = x.mT @ x / len(x[0])
    diag = h.diagonal(dim1=1, dim2=2)
    diag.add_(damping * diag.mean(-1, keepdim=True).clamp_min(1e-8))
    # Reversing columns before Cholesky gives the upper factor U of H^-1 = U.T @ U.
    lower = torch.linalg.cholesky(h.flip((1, 2)))
    eye = torch.eye(x.size(-1), device=x.device).expand_as(lower)
    return torch.linalg.solve_triangular(lower, eye, upper=False).flip((1, 2))


def compensate(w, scale, limit, upper):
    work = w.clone()
    codes = torch.empty_like(w, dtype=torch.int8)
    for j in range(w.size(-1)):
        col = work[..., j]
        step = (
            scale
            if scale.ndim == 2
            else scale[..., j // (w.size(-1) // scale.size(-1))]
        )
        code = (col / step).round().clamp_(-limit, limit)
        codes[..., j] = code
        err = (col - (code * step).half().float()) / upper[:, j, j]
        work[..., j + 1 :].addcmul_(err[..., None], upper[:, j, j + 1 :], value=-1)
    return codes


def quantize(
    weight, bits, group, recipe, x=None, reference=None, *, block=None, damping=0.01
):
    """Reference groups in [output row, input group, column] order."""
    rows, width = weight.shape
    pad = -width % group
    w = F.pad(weight.float(), (0, pad)).view(rows, -1, group)
    weighted = recipe in CALIBRATED
    if weighted:
        x = F.pad(x.float(), (0, pad)) if pad else x.float()
        importance = x.square().mean(0).view(-1, group)
    if recipe in ("gptq", "sequential", "matched"):
        block = group if block is None else block
        if (
            block not in (32, 64, 128)
            or block % group
            or not 0 < damping <= 1
            or (recipe == "matched" and block != group)
        ):
            raise ValueError("invalid compensation parameters")
        extra = -x.size(1) % block
        x = F.pad(x, (0, extra)) if extra else x
        x = x.view(len(x), -1, block).transpose(0, 1)
        upper = inverse_factor(x, damping)
        if recipe == "matched":
            # Ridge correction to fit FP16 outputs after upstream quantization.
            ref = F.pad(reference, (0, pad)).view(-1, w.size(1), group).transpose(0, 1)
            cross = x.mT @ (ref - x) / x.size(1)
            correction = upper.mT @ (upper @ cross)
            w.add_((w.transpose(0, 1) @ correction.mT).transpose(0, 1))
    limit = 2 ** (bits - 1) - 1
    asym = recipe == "asymmetric"
    if asym:
        low, high = torch.aminmax(w, dim=-1)
        peak = high.clamp_min(0) - low.clamp_max(0)
        limit = 2**bits - 1
    else:
        peak = w.abs().amax(-1)
    clips = (1.0,)
    if weighted or recipe == "clip":
        clips = (
            (1.0, 0.997, 0.994, 0.99)
            if bits == 8
            else (1.0, 0.98, 0.95, 0.9, 0.85, 0.8)
        )
    best = None
    for alpha in clips:
        s = (peak * alpha / limit).clamp_min_(2**-24).half()
        s.masked_fill_(peak == 0, 1.0)
        if not asym:
            # Match Phase 8 when rounding a finite extreme up would overflow FP16.
            overflow = (s.float() * limit).half().isinf()
            s.view(torch.int16).sub_(overflow.short())
        scale = s.float()[..., None]
        if asym:
            zero = (-low / s.float()).round().clamp_(0, limit)[..., None]
            codes = ((w / scale).round() + zero).clamp_(0, limit) - zero
        if len(clips) == 1:
            selected = s
            break
        codes = (w / scale).round().clamp_(-limit, limit)
        err = ((codes * scale).half().float() - w).square_()
        if weighted:
            err.mul_(importance)
        loss = err.sum(-1)
        if best is None:
            best, selected = loss, s
        else:
            selected = torch.where(loss < best, s, selected)
            best = torch.minimum(best, loss)
    scale = selected.float()[..., None]
    if recipe in ("gptq", "sequential", "matched"):
        if block == group:
            codes = compensate(w, scale[..., 0], limit, upper)
        else:
            # Couple errors across storage groups while preserving the sidecar layout.
            work = F.pad(w.flatten(1), (0, extra)).view(rows, -1, block)
            steps = F.pad(selected.float(), (0, extra // group), value=1.0).view(
                rows, -1, block // group
            )
            codes = (
                compensate(work, steps, limit, upper)
                .flatten(1)[:, : w.size(1) * group]
                .reshape_as(w)
            )
    elif not asym:
        codes = (w / scale).round().clamp_(-limit, limit).to(torch.int8)
    restored = (codes * scale).half().reshape(rows, -1)[:, :width]
    return codes.reshape(rows, -1)[:, :width], selected, restored


def pack_bytes(codes, bits):
    if bits == 8:
        return codes.to(torch.uint8)
    padded = F.pad(codes.byte(), (0, codes.size(1) % 2))
    return (padded[:, ::2] & 15) | (padded[:, 1::2] << 4)


def sample_inputs(x):
    # Avoid sampling just the first token of every equal-length document.
    indices = torch.linspace(0, len(x) - 1, min(128, len(x)), device=x.device).long()
    return x[indices].float()


def awq(norm, weights, x, bits, group):
    # Search one shared transform for each fan-out, retaining all projection biases.
    sample = torch.cat([w[:: max(1, len(w) // 64)] for w in weights]).float()
    amplitude = x.float().abs().mean(0).clamp_min_(1e-5)
    x = sample_inputs(x)
    losses, scales = [], []
    for power in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = amplitude.pow(power)
        s = (s / (s.max() * s.min()).sqrt()).clamp_(1 / 16, 16)
        restored = quantize((sample * s).half(), bits, group, "rtn")[2]
        losses.append((x @ (restored.float() / s - sample).T).square().mean())
        scales.append(s)
    scale = torch.stack(scales)[torch.stack(losses).argmin()]
    norm.copy_(norm.float() / scale)
    for w in weights:
        w.copy_(w.float() * scale)


def profile(w, restored, x):
    maximum = x.abs().max().item()
    variance = x.float().var(0, unbiased=False)
    x = sample_inputs(x)
    w = w.float()
    delta = restored.float() - w
    out = x @ w.T

    def relative(error, base):
        return (error.norm() / base.norm().clamp_min(1e-12)).item()

    return {
        "weight_max": w.abs().max().item(),
        "weight_std": w.std().item(),
        "activation_max": maximum,
        "channel_variance_mean": variance.mean().item(),
        "channel_variance_max": variance.max().item(),
        "outlier_channel": variance.argmax().item(),
        "weight_error": relative(delta, w),
        "output_error": relative(x @ delta.T, out),
    }


def layer_inputs(layer, modules, hidden, valid, args):
    inputs = {}

    def capture(module, args):
        inputs[module] = args[0][valid]

    hooks = [m.register_forward_pre_hook(capture) for m in modules.values()]
    try:
        return layer(hidden, **args), inputs
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def calibrate(
    model,
    bits,
    group,
    recipe,
    sequences,
    tensors=None,
    profiles=None,
    promoted=(),
    *,
    block=None,
    damping=0.01,
):
    """Replay calibration one layer at a time. Padding is to the right and excluded from statistics."""
    core = model.model
    if sequences:
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(s) for s in sequences], batch_first=True
        ).to(model.device)
        hidden = core.embed_tokens(ids)
        fp16_hidden = hidden
        positions = torch.arange(ids.size(1), device=ids.device)
        valid = positions[None] < ids.new_tensor(list(map(len, sequences)))[:, None]
        mask = hidden.new_full(
            (len(positions), len(positions)), torch.finfo(hidden.dtype).min
        )
        args = {
            "attention_mask": mask.triu_(1)[None, None],
            "position_embeddings": core.rotary_emb(hidden, positions[None]),
        }
    resident = 2 * sum(p.numel() for p in model.parameters())
    max_awq_error = 0.0
    for index, layer in enumerate(core.layers):
        prefix = f"model.layers.{index}."
        modules = {k: layer.get_submodule(k) for k in PROJECTIONS}
        inputs = {}
        references = {}
        if sequences:
            target, inputs = layer_inputs(layer, modules, hidden, valid, args)
            if recipe == "matched":
                fp16_hidden, references = layer_inputs(
                    layer, modules, fp16_hidden, valid, args
                )
            if recipe == "awq":
                for norm_name, keys in NORMS.items():
                    norm = getattr(layer, norm_name).weight
                    awq(
                        norm,
                        [modules[k].weight for k in keys],
                        inputs[modules[keys[0]]],
                        bits,
                        group,
                    )
                    if tensors is not None:
                        tensors[prefix + norm_name + ".weight"] = norm.cpu().clone()
                # Recollect statistics in the transformed coordinates before clipping.
                transformed, inputs = layer_inputs(layer, modules, hidden, valid, args)
                ratio = (
                    transformed.float() - target
                ).norm() / target.float().norm().clamp_min(1e-12)
                if not ratio < 0.01:
                    raise ValueError(
                        f"invalid AWQ FP16 transform in layer {index}: {ratio}"
                    )
                max_awq_error = max(max_awq_error, ratio.item())
        for name, module in modules.items():
            key = prefix + name
            b = bits * 2 if key in promoted else bits
            if b == 16:
                continue
            w = module.weight
            codes, scales, restored = quantize(
                w,
                b,
                group,
                recipe,
                inputs.get(module),
                references.get(module),
                block=block,
                damping=damping,
            )
            resident += (
                w.size(0) * math.ceil(w.size(1) * b / 8)
                + scales.numel() * (3 if recipe == "asymmetric" else 2)
                - 2 * w.numel()
            )
            if profiles is not None:
                profiles[key] = profile(w, restored, inputs[module])
                if block is not None and bits == 4:
                    _, _, finer = quantize(
                        w,
                        8,
                        group,
                        recipe,
                        inputs[module],
                        block=block,
                        damping=damping,
                    )
                    profiles[key]["promoted_error"] = profile(w, finer, inputs[module])[
                        "output_error"
                    ]
            w.copy_(restored)
            if tensors is not None:
                tensors[key + ".codes"] = pack_bytes(codes, b).cpu().contiguous()
                tensors[key + ".scales"] = scales.cpu().contiguous()
        if sequences:
            hidden = (
                layer(hidden, **args) if recipe in ("sequential", "matched") else target
            )
    return {"resident_bytes": resident, "awq_fp16_relative_error": max_awq_error}


def calibration_ids(corpus, tokenizer, quick):
    from corpus import sequences

    return [
        s[: 32 if quick else 128] for s in sequences(corpus, tokenizer, "calibration")
    ]


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def mixed_promotions():
    profile = json.loads(Path(__file__).with_name("mixed-3b.json").read_text())
    # Freeze the 3B awq-32-mixed development winner independently of JSON formatting.
    if fingerprint(dict(sorted(profile.items()))) != (
        "b15fb0b4e46435186ed524c26f8a9dfba1a46d1d766d033b282887e705ab67b0"
    ):
        raise ValueError("unexpected 3B mixed projection profile")
    return {
        f"model.layers.{index}.{name}"
        for name in PROJECTIONS
        for index in profile[name]
    }


def save_pack(
    tensors, path, size, bits, group, recipe, source_sha256, calibration_sha256
):
    meta = {
        "format": "vulk-v1",
        "revision": REVISIONS[size],
        "bits": str(bits),
        "group": str(group),
        "recipe": recipe,
        "source_sha256": source_sha256,
        "calibration_sha256": calibration_sha256,
    }
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata=meta)
    tmp.replace(path)


@torch.inference_mode()
def load_pack(model, path, size, bits, source_sha256, calibration_sha256, config=None):
    """Independent evaluation of the exact codes consumed by Rust."""
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        recipe = meta.get("recipe")
        mixed = bits == "4+8"
        if (
            len(meta) != 7
            or meta.get("calibration_sha256") != calibration_sha256
            or meta.get("format") != "vulk-v1"
            or meta.get("revision") != REVISIONS[size]
            or meta.get("source_sha256") != source_sha256
            or not re.fullmatch("[0-9a-f]{64}", meta.get("calibration_sha256", ""))
            or meta.get("bits") != str(bits)
            or bits not in (4, 8, "4+8")
            or (mixed and (size, meta.get("group"), recipe) != ("3B", "32", "awq"))
            or (mixed and len(model.model.layers) != 36)
            or meta.get("group") not in ("32", "64", "128")
            or recipe not in RECIPES
        ):
            raise ValueError("incompatible packed checkpoint")
        group = int(meta["group"])
        promoted = mixed_promotions() if mixed else set()
        base = 4 if mixed else bits
        count = sum(p.numel() for p in model.parameters())
        resident = 2 * count
        expected = set()

        def read(key, shape, dtype):
            expected.add(key)
            if f.get_slice(key).get_shape() != list(shape):
                raise ValueError(f"invalid shape: {key}")
            tensor = f.get_tensor(key)
            if tensor.dtype != dtype or (
                dtype == torch.float16 and not tensor.isfinite().all()
            ):
                raise ValueError(f"invalid packed tensor: {key}")
            return tensor.to(model.device)

        for index, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{index}."
            if recipe == "awq":
                for name in NORMS:
                    norm = getattr(layer, name).weight
                    norm.copy_(
                        read(prefix + name + ".weight", norm.shape, torch.float16)
                    )
            for name in PROJECTIONS:
                w = layer.get_submodule(name).weight
                key = prefix + name
                b = 8 if key in promoted else base
                rows, width = w.shape
                codes = read(
                    key + ".codes", (rows, math.ceil(width * b / 8)), torch.uint8
                )
                scales = read(
                    key + ".scales", (rows, math.ceil(width / group)), torch.float16
                )
                resident += codes.nbytes + scales.nbytes - 2 * w.numel()
                if b == 4:
                    if width % 2 and (codes[:, -1] >> 4).any():
                        raise ValueError("nonzero padding nibble")
                    codes = torch.stack(
                        ((codes << 4).char() >> 4, codes.char() >> 4), -1
                    )
                    codes = codes.reshape(rows, -1)[:, :width]
                else:
                    codes = codes.char()
                limit = 2 ** (b - 1) - 1
                if (
                    (codes == -limit - 1).any()
                    or (scales <= 0).any()
                    or (scales.float() * limit).half().isinf().any()
                ):
                    raise ValueError(f"invalid packed values: {key}")
                w.copy_(
                    codes * scales.repeat_interleave(group, dim=1)[:, :width].float()
                )
                if not w.isfinite().all():
                    raise ValueError(f"nonfinite decoded weight: {key}")
        if expected != set(f.keys()):
            raise ValueError("unexpected packed tensors")
        if config is not None:
            config.update(
                group=group,
                recipe=recipe,
                source_sha256=source_sha256,
                calibration_sha256=calibration_sha256,
            )
            if mixed:
                config.update(
                    bits=bits,
                    resident_bytes=resident,
                    effective_bits=8 * resident / count,
                    weight_reduction=1 - resident / (2 * count),
                )
    return model


def rank(row, bits):
    """Maximize the smaller development margin, breaking ties by cost."""
    ppl, disagreement = (0.01, 0.02) if bits == 8 else (0.05, 0.1)
    error = max(row["relative_increase"] / ppl, (1 - row["top1"]) / disagreement)
    return (
        not row["memory_gate"],
        not row["quality_gate"],
        error,
        RECIPES.index(row["recipe"]),
        row["resident_bytes"],
        row["kl"],
    )


def promotions(model, profiles, bits, group, budget):
    """Spend spare bytes on the largest measured relative projection loss per extra byte."""
    costs = {}
    for name in profiles:
        rows, cols = model.get_submodule(name).weight.shape
        costs[name] = rows * (
            cols * bits // 8 - (2 * math.ceil(cols / group) if bits == 8 else 0)
        )

    def benefit(name):
        p = profiles[name]
        return (p["output_error"] ** 2 - p.get("promoted_error", 0) ** 2) / costs[name]

    selected = []
    for name in sorted(costs, key=benefit, reverse=True):
        if benefit(name) <= 0:
            break
        if costs[name] <= budget:
            budget -= costs[name]
            selected.append(name)
    return selected


@torch.inference_mode()
def screen(args, size):
    from corpus import sequences
    from evaluation import cache_reference, evaluate

    model_dir = args.models / size
    source = validate(args.models, size, False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    calibration = calibration_ids(args.corpus, tokenizer, args.quick)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()

    def export(bits, group, recipe, promoted=()):
        tensors = {}
        cal = calibration if recipe in CALIBRATED else []
        calibrate(model, bits, group, recipe, cal, tensors=tensors, promoted=promoted)
        name = "mixed" if promoted else f"int{bits}"
        save_pack(
            tensors,
            args.output / f"{size}-{name}.safetensors",
            size,
            "4+8" if promoted else bits,
            group,
            recipe,
            source,
            fingerprint(calibration),
        )

    if args.mixed:
        if torch.cuda.is_available():
            model.cuda()
        export(4, 32, "awq", mixed_promotions())
        return

    dev = sequences(args.corpus, tokenizer, "dev")
    run = {
        "revision": REVISIONS[size],
        "source_sha256": source,
        "calibration_sha256": fingerprint(calibration),
        "dev_sha256": fingerprint(dev),
        "calibration_tokens": sum(map(len, calibration)),
        "dev_tokens": sum(len(s) - 1 for s in dev),
    }
    original = model.model.layers.state_dict()
    if torch.cuda.is_available():
        model.cuda()
    else:
        original = {k: w.clone() for k, w in original.items()}
    count = sum(w.numel() for w in model.parameters())
    baseline = cache_reference(model, dev)

    def reset():
        model.model.layers.load_state_dict(original)

    def screen_precision(bits):
        target = 0.3 if bits == 8 else 0.5
        path = args.output / f"candidates-{size}-int{bits}.json"
        report = {
            "run": run,
            "bits": bits,
            "profiles": {},
            "trials": {},
            "isolated": {},
        }
        if args.stage == "recovery":
            path = path.with_name("recovery-" + path.name)
        if path.exists():
            report = json.loads(path.read_text())
            if report["run"] != run or report["bits"] != bits:
                raise ValueError(f"incompatible prior experiment: {path}")
        profiles, trials = report["profiles"], report["trials"]

        def checkpoint():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(path)

        def trial(
            recipe, group, promoted=(), *, block=None, damping=0.01, longer=False
        ):
            key = f"{recipe}-{group}" + ("-mixed" if promoted else "")
            if block is not None:
                key += f"-block{block}-damp{damping}"
            if longer:
                key += "-longer"
            if key in trials:
                return
            reset()
            start = time.perf_counter()
            profile_run = key in ("rtn-128", "sequential-32-block128-damp0.01")
            cal = calibration if profile_run or recipe in CALIBRATED else []
            if longer:
                cal = long_cal
            result = calibrate(
                model,
                bits,
                group,
                recipe,
                cal,
                profiles=profiles if profile_run else None,
                promoted=promoted,
                block=block,
                damping=damping,
            )
            metrics = evaluate(baseline, model, dev)
            quality = metrics["relative_increase"] <= (
                0.01 if bits == 8 else 0.05
            ) and metrics["top1"] >= (0.98 if bits == 8 else 0.90)
            reduction = 1 - result["resident_bytes"] / (count * 2)
            row = dict(
                recipe=recipe,
                group=group,
                promoted=promoted,
                weight_reduction=reduction,
                effective_bits=8 * result["resident_bytes"] / count,
                memory_gate=reduction >= target,
                quality_gate=quality,
                seconds=time.perf_counter() - start,
                **result,
                **metrics,
            )
            trials[key] = row
            if block is not None:
                row.update(
                    block=block, damping=damping, calibration_sha256=fingerprint(cal)
                )
            checkpoint()
            print(
                size,
                bits,
                key,
                "ppl_delta",
                row["relative_increase"],
                "top1",
                row["top1"],
                "seconds",
                round(row["seconds"], 2),
                flush=True,
            )

        if args.stage == "recovery":
            # Compare longer prefixes at the same total calibration token budget.
            long_cal = [
                s[:256] for s in sequences(args.corpus, tokenizer, "calibration")[::2]
            ]
            for recipe in ("gptq", "sequential"):
                for block, damping in [(32, 0.01), (128, 0.01), (128, 0.03)]:
                    trial(recipe, 32, block=block, damping=damping)
            trial("sequential", 32, block=128, longer=True)
            base = trials["sequential-32-block128-damp0.01"]
            budget = int(2 * count * (1 - target)) - base["resident_bytes"]
            selected = promotions(model, profiles, bits, 32, budget)
            if selected:
                trial("sequential", 32, selected, block=128)
            key = min(trials, key=lambda k: rank(trials[k], bits))
            winner = trials[key]
            if report.get("selected") != key:
                report.pop("confirmation", None)
                report.pop("validation", None)
            report["selected"] = key
            checkpoint()

            def apply_winner():
                cal = long_cal if key.endswith("-longer") else calibration
                if fingerprint(cal) != winner["calibration_sha256"]:
                    raise ValueError("calibration changed since development")
                calibrate(
                    model,
                    bits,
                    32,
                    winner["recipe"],
                    cal,
                    promoted=winner["promoted"],
                    block=winner["block"],
                    damping=winner["damping"],
                )

            if "confirmation" not in report:
                docs = sequences(args.corpus, tokenizer, "confirmation")
                reset()
                reference = cache_reference(model, docs)
                apply_winner()
                report["confirmation"] = dict(
                    trial=key,
                    ids_sha256=fingerprint(docs),
                    **evaluate(reference, model, docs),
                )
                checkpoint()
            from evaluation import compare, gate, hidden_cache
            from quality import PASSAGES

            if (
                winner["memory_gate"]
                and winner["quality_gate"]
                and gate(report["confirmation"], bits) == "pass"
                and "validation" not in report
            ):
                reset()
                batches = {
                    "original": [
                        tokenizer.encode(t, add_special_tokens=False) for t in PASSAGES
                    ],
                    "heldout": sequences(args.corpus, tokenizer, "heldout"),
                    "long": sequences(args.corpus, tokenizer, "long"),
                }
                caches = {k: hidden_cache(model, batch) for k, batch in batches.items()}
                apply_winner()
                report["validation"] = {
                    k: dict(
                        ids_sha256=fingerprint(batch),
                        **compare(caches[k], model, batch),
                    )
                    for k, batch in batches.items()
                }
                checkpoint()
            return
        trial("rtn", 128)
        if not args.quick and args.stage in ("all", "basic"):
            # Isolate each family and the layer with highest measured projection error.
            layer = max(profiles, key=lambda k: profiles[k]["output_error"]).split(".")[
                2
            ]
            for key in (*PROJECTIONS, "model.layers." + layer + "."):
                if key in report["isolated"]:
                    continue
                reset()
                for name in profiles:
                    if name.endswith(key) or name.startswith(key):
                        w = model.get_submodule(name).weight
                        w.copy_(quantize(w, bits, 128, "rtn")[2])
                report["isolated"][key] = evaluate(baseline, model, dev)
                checkpoint()
        if args.stage in ("all", "basic"):
            for group in (64, 32):
                trial("rtn", group)
            for recipe in ("asymmetric", "clip", "weighted"):
                trial(recipe, 32)
        if args.stage in ("all", "calibrated"):
            for recipe in ("awq", "gptq", "sequential"):
                for group in (32,) if args.quick else (32, 64, 128):
                    trial(recipe, group)
        if args.stage == "matched" or (
            args.stage == "all"
            and not any(
                v["quality_gate"]
                and v["memory_gate"]
                and not v["promoted"]
                and v["recipe"] in RECIPES
                for v in trials.values()
            )
        ):
            trial("matched", 32)
        eligible = {
            k: v
            for k, v in trials.items()
            if v["recipe"] in RECIPES and not v["promoted"]
        }
        key = min(eligible, key=lambda k: rank(eligible[k], bits))
        winner = eligible[key]
        recipe, group = winner["recipe"], winner["group"]
        report["selected"] = key
        checkpoint()
        print(size, bits, "selected", key, flush=True)
        if args.pack:
            reset()
            export(bits, group, recipe)
        if args.stage != "basic":
            budget = int(2 * count * (1 - target)) - winner["resident_bytes"]
            selected = promotions(model, profiles, bits, group, budget)
            if selected:
                trial(recipe, group, selected)
                mixed = trials[key + "-mixed"]
                extra = mixed["resident_bytes"] - winner["resident_bytes"]
                mixed["top1_gain_per_mib"] = (
                    (mixed["top1"] - winner["top1"]) * 2**20 / extra
                )
                mixed["ppl_delta_recovered_per_mib"] = (
                    (winner["relative_increase"] - mixed["relative_increase"])
                    * 2**20
                    / extra
                )
                checkpoint()

    for bits in args.bits or (8, 4):
        screen_precision(bits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=REVISIONS, action="append")
    parser.add_argument("--bits", type=int, choices=(4, 8), action="append")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="32 tokens per calibration document, skip isolated ablations, calibrated methods at group 32",
    )
    parser.add_argument(
        "--stage",
        choices=("basic", "calibrated", "matched", "recovery", "all"),
        default="all",
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="save the best measured compatible uniform recipe",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="export only the selected 3B AWQ group-32 INT4+INT8 pack",
    )
    args = parser.parse_args()
    if args.stage == "recovery" and (args.pack or args.quick):
        parser.error("recovery requires full calibration and cannot export packs")
    if args.mixed:
        if (
            args.model not in (None, ["3B"])
            or args.quick
            or args.pack
            or args.bits
            or args.stage != "all"
        ):
            parser.error(
                "--mixed requires 3B and full calibration, without screening options"
            )
        args.model = ["3B"]
    args.output.mkdir(parents=True, exist_ok=True)
    for size in args.model or REVISIONS:
        screen(args, size)
