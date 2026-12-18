"""Generate small regression fixtures from a pinned, local Qwen snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from decode import generate_cached
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REVISIONS = {
    "0.5B": "7ae557604adf67be50417f59c2c2f167def9a775",
    "3B": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
}


def examples(tokenizer):
    chat = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "And 3 + 3?"},
    ]
    rendered = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    texts = [
        rendered,
        "Hello, world!",
        "  A\t B\n\n",
        "नमस्ते 世界 🌍 e\u0301",
        "<|im_end|>",
    ]
    cases = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        cases.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids)})
    assert cases[0]["ids"] == tokenizer.apply_chat_template(
        chat, add_generation_prompt=True
    )
    return cases


def check_conversion(path, model):
    # BF16 values fit exactly in normal FP16 range. Subnormals may round by half a step.
    weights = model.state_dict()
    worst = torch.zeros((), device="cuda")
    for shard in sorted(path.glob("model*.safetensors")):
        with safe_open(shard, framework="pt") as file:
            for name in sorted(file.keys()):
                source = file.get_tensor(name).flatten()
                actual = weights[name].flatten()
                for start in range(0, source.numel(), 1 << 23):
                    part = slice(start, start + (1 << 23))
                    delta = source[part].float().cuda() - actual[part].float()
                    worst = torch.maximum(worst, delta.abs().amax())
    error = worst.item()
    if not error <= 2**-25:
        raise ValueError(f"excessive conversion error {error}")
    print(path.name, "max BF16 to FP16 absolute error", error)


def forward_reference(model, ids, cases, file):
    """Keep the full first block and later checkpoints outside Git."""
    core = model.model
    layer = core.layers[0]
    attn = layer.self_attn
    context = []
    hook = attn.o_proj.register_forward_pre_hook(
        lambda _, args: context.append(args[0])
    )
    try:
        result = model(
            ids, use_cache=False, output_hidden_states=True, output_attentions=True
        )
    finally:
        hook.remove()
    x = result.hidden_states[0]
    positions = torch.arange(x.size(1), device=x.device)[None, :]
    cos, sin = core.rotary_emb(x, positions)
    norm = layer.input_layernorm(x)
    q, k, v = attn.q_proj(norm), attn.k_proj(norm), attn.v_proj(norm)

    def heads(t):
        return t.view(1, x.size(1), -1, attn.head_dim).transpose(1, 2)

    qr, kr = apply_rotary_pos_emb(heads(q), heads(k), cos, sin)
    residual = x + attn.o_proj(context[0])
    post = layer.post_attention_layernorm(residual)
    gate, up = layer.mlp.gate_proj(post), layer.mlp.up_proj(post)
    product = layer.mlp.act_fn(gate) * up
    torch.testing.assert_close(
        residual + layer.mlp.down_proj(product), result.hidden_states[1], rtol=0, atol=0
    )
    values = {
        "embedding": x,
        "norm": norm,
        "q": q,
        "k": k,
        "v": v,
        "q_rope": qr.transpose(1, 2).reshape_as(q),
        "k_rope": kr.transpose(1, 2).reshape_as(k),
        "context": context[0],
        "residual": residual,
        "post": post,
        "gate": gate,
        "up": up,
        "product": product,
        "layer": result.hidden_states[1],
        "middle": result.hidden_states[len(core.layers) // 2],
        "final": result.hidden_states[-1][:, -1],
        "logits": result.logits[:, -1],
    }
    for i, case in enumerate(cases[1:], 1):
        prompt = torch.tensor([case["ids"]], device=x.device)
        values[f"case_{i}"] = model(prompt, use_cache=False, logits_to_keep=1).logits
    for length in (1, 15, 16, 17, 31, 32, 33, 100, 256):
        prompt = ids.repeat(1, 1 + length // ids.size(1))[:, :length]
        values[f"length_{length}"] = model(
            prompt, use_cache=False, logits_to_keep=1
        ).logits
    tensors = {
        name: t[0].reshape(-1, t.size(-1)).float().cpu().contiguous()
        for name, t in values.items()
    }
    if any(not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("nonfinite forward reference")
    save_file(tensors, file)
    return result


@torch.inference_mode()
def generate(path, out):
    size = path.name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cases = examples(tokenizer)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.float16,
            attn_implementation="eager",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    check_conversion(path, model)
    prompt = torch.tensor([cases[0]["ids"]], device="cuda")
    out.mkdir(parents=True, exist_ok=True)
    result = forward_reference(
        model, prompt, cases, out / f"forward-{size}.safetensors"
    )
    values = {
        "embedding": result.hidden_states[0][0, -1],
        "layer_0": result.hidden_states[1][0, -1],
        "attention_0": result.attentions[0][0, 0, -1],
        "logits": result.logits[0, -1].float(),
    }
    if not all(torch.isfinite(t).all() for t in values.values()):
        raise ValueError("nonfinite reference")
    greedy = []
    for _ in range(8):
        token = model(prompt, use_cache=False).logits[0, -1].argmax().item()
        greedy.append(token)
        if token in model.generation_config.eos_token_id:
            break
        prompt = torch.cat((prompt, prompt.new_tensor([[token]])), dim=1)
    weight = model.model.layers[0].self_attn.q_proj.bias
    top = values["logits"].topk(8)
    fixture = {
        "revision": REVISIONS[size],
        "cases": cases,
        "greedy": greedy,
        "bias_bits": weight[:32].cpu().view(torch.uint16).tolist(),
        "top_ids": top.indices.tolist(),
        "top_logits": top.values.tolist(),
        "samples": {k: v[:16].tolist() for k, v in values.items()},
    }
    save_file(
        {k: v.cpu().contiguous() for k, v in values.items()},
        out / f"{size}.safetensors",
    )
    (out / f"{size}.json").write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
    )
    generate_cached(model, tokenizer, cases[0]["ids"], out, size)
    print(size, greedy, tokenizer.decode(greedy))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="parent of the 0.5B and 3B snapshots")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--download", action="store_true", help="fetch the pinned snapshots first"
    )
    args = parser.parse_args()
    manifest = Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    if args.download:
        for name, revision in REVISIONS.items():
            snapshot_download(
                f"Qwen/Qwen2.5-{name}-Instruct",
                revision=revision,
                local_dir=args.models / name,
                allow_patterns=["*.json", "*.safetensors"],
            )
    for entry in manifest:
        expected, relative = entry.split()
        with (args.models / relative).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"snapshot checksum mismatch for {relative}")
    for name in REVISIONS:
        generate(args.models / name, args.output)
