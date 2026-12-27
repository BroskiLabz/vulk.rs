"""Make byte-identical teacher-forced inputs and small independent layer traces."""

import argparse
import json
from pathlib import Path

import torch
from corpus import extended_sequences, sequences
from kv_quality import Int8Cache, quantize, retrieval_cases
from long_context import prompt
from quality import PASSAGES, REVISIONS, load_model, validate
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


@torch.inference_mode()
def trace(model, ids, path):
    """Capture only the last row of each progressive chunk. Never adjust reference math."""
    data = {"ids": ids}
    cache = Int8Cache(model.device)
    hooks = []
    current = {}

    def save(name, value):
        current[name] = value[0, -1].float().reshape(1, -1).clone()

    def hook(name):
        def observe(module, args, result):
            if name.endswith(("_q", "_k", "_v")):
                index, operation = name.split("_")
                save(
                    f"{index}_raw_{operation}",
                    torch.nn.functional.linear(args[0], module.weight),
                )
            if name.endswith("_context"):
                save(name, args[0])
            else:
                save(name, result[0] if isinstance(result, tuple) else result)

        return observe

    for i, layer in enumerate(model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        for name, module in {
            "norm": layer.input_layernorm,
            "q": attn.q_proj,
            "k": attn.k_proj,
            "v": attn.v_proj,
            "context": attn.o_proj,
            "post": layer.post_attention_layernorm,
            "gate": mlp.gate_proj,
            "up": mlp.up_proj,
            "down": mlp.down_proj,
            "layer": layer,
        }.items():
            hooks.append(module.register_forward_hook(hook(f"{i}_{name}")))
    try:
        start = 0
        for end in (15, 16, 17, 127, 128, 129, 255):
            x = ids[None, start:end].to(model.device)
            out = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            if cache.get_seq_length() != end:
                raise ValueError("unexpected cache length")
            save("logits", out.logits)
            # Reconstruct the input to the independent cache from the biased projections.
            cos, sin = model.model.rotary_emb(
                out.logits, torch.tensor([[end - 1]], device=x.device)
            )
            for i, layer in enumerate(model.model.layers):
                dim = layer.self_attn.head_dim
                q, k, v = (
                    current[f"{i}_{t}"].half().view(1, -1, 1, dim) for t in "qkv"
                )
                qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
                for name, t in [("q_rope", qr), ("k_rope", kr)]:
                    current[f"{i}_{name}"] = t.reshape(1, -1).float()
                for name, t in [("k", kr), ("v", v)]:
                    codes, scales = quantize(t, cache.valid)
                    current[f"{i}_{name}_codes"] = codes.reshape(1, -1)
                    current[f"{i}_{name}_scale"] = scales.reshape(1, -1)
            if end in (15, 16, 17, 129, 255):
                data.update({f"{end}_{name}": t.cpu() for name, t in current.items()})
            start = end
    finally:
        for h in hooks:
            h.remove()
    cache.check()
    save_file(data, path)


def main(args):
    for size in args.model or REVISIONS:
        path = args.models / size
        validate(args.models, size, False)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        docs = {s: sequences(args.corpus, tok, s) for s in ("dev", "heldout", "long")}
        docs["original"] = [
            tok.encode(text, add_special_tokens=False) for text in PASSAGES
        ]
        (args.output / f"score-{size}.json").write_text(json.dumps(docs))
        if args.extended and size != "SmolLM2":
            windows = extended_sequences(args.corpus, tok)
            (args.output / f"windows-{size}.json").write_text(json.dumps(windows))
            retrieval = retrieval_cases(tok, docs["heldout"], 4096)
            (args.output / f"retrieval-{size}.json").write_text(json.dumps(retrieval))
        if args.trace and size != "SmolLM2":
            model = load_model(path, "fp16")
            ids = prompt(tok, model.config.max_position_embeddings)[:255].clone()
            trace(model, ids, args.output / f"trace-{size}.safetensors")
            del model
        print(
            size, {k: sum(len(x) - 1 for x in v) for k, v in docs.items()}, flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=REVISIONS, action="append")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    main(args)
