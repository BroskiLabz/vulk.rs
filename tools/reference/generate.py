"""Generate small regression fixtures from a pinned, local Qwen snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    result = model(
        prompt, use_cache=False, output_hidden_states=True, output_attentions=True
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
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.cpu().contiguous() for k, v in values.items()},
        out / f"{size}.safetensors",
    )
    (out / f"{size}.json").write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
    )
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
