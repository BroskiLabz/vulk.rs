"""Generate just the CPU parity tensors, without the CUDA evaluation suite."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from model_snapshot import REVISIONS
from quality import load_model
from quantization import packing_fixture
from safetensors.torch import save_file
from transformers import AutoTokenizer


def short_logits(model):
    ids = torch.tensor([[1, 10, 42]])
    scores = model(ids, use_cache=False, logits_to_keep=1).logits[0].float()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite CPU reference logits")
    return scores


def check_greedy(model, path):
    fixture = (
        Path(__file__).resolve().parents[2] / "tests/fixtures/reference/SmolLM2.json"
    )
    case = json.loads(fixture.read_text())
    if case["revision"] != REVISIONS["SmolLM2"]:
        raise ValueError("stale SmolLM2 generation fixture")
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": case["prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    output = model.generate(
        prompt,
        do_sample=False,
        max_new_tokens=8,
        use_cache=False,
        attention_mask=torch.ones_like(prompt),
        pad_token_id=tokenizer.eos_token_id,
    )
    ids = output[0, prompt.shape[1] :].tolist()
    if (
        ids != case["ids"]
        or tokenizer.decode(ids, skip_special_tokens=True) != case["text"]
    ):
        raise ValueError(f"SmolLM2 greedy generation changed: {ids}")


@torch.inference_mode()
def generate(path, output):
    print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}")
    output.mkdir(parents=True, exist_ok=True)
    packing_fixture(output)
    for precision in ("fp16", "int8", "int4"):
        model = load_model(path, precision, device="cpu")
        if precision == "fp16":
            check_greedy(model, path)
        scores = short_logits(model)
        save_file(
            {"short": scores}, output / f"quality-SmolLM2-{precision}.safetensors"
        )
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.path, args.output)
