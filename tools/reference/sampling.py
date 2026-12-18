"""Independent FP64 probability reference for the Rust and NVRTC samplers."""

import json
import sys
from pathlib import Path

import torch


def fixture():
    x = torch.arange(513, dtype=torch.int64)
    logits = ((x * 91 % 127) / 13 - 5).half().float()
    legal = x % 7 != 0
    prompt, generated, banned = [5, 11, 13], [11, 11, 13], [19, 57]
    scores = logits.clone()
    for i in set(prompt + generated):
        scores[i] = scores[i] / 1.25 if scores[i] > 0 else scores[i] * 1.25
    counts = torch.bincount(torch.tensor(generated), minlength=len(x))
    scores -= counts * 0.5 + (counts > 0) * 0.25
    scores[~legal] = -torch.inf
    scores[banned] = -torch.inf
    order = torch.argsort(scores, descending=True, stable=True)[:75]
    ranked = scores[order].double() / 0.75
    mass = ranked.softmax(dim=0).cumsum(dim=0)
    end = int(torch.searchsorted(mass, 0.875)) + 1
    lp = ranked[:end].log_softmax(dim=0)
    draw = 0.625
    chosen = int(torch.searchsorted(lp.exp().cumsum(dim=0), draw, right=True))
    return {
        "logits": logits.tolist(),
        "legal": legal.int().tolist(),
        "prompt": prompt,
        "output": generated,
        "options": {
            "temperature": 0.75,
            "top_k": 75,
            "top_p": 0.875,
            "repetition_penalty": 1.25,
            "presence_penalty": 0.25,
            "frequency_penalty": 0.5,
            "banned_tokens": banned,
            "logprobs": True,
            "top_logprobs": 10,
        },
        "draw": draw,
        "selected": int(order[chosen]),
        "logprob": float(lp[chosen]),
        "top": order[:10].tolist(),
        "scores": lp[:10].tolist(),
    }


if __name__ == "__main__":
    path = Path(sys.argv[1]) / "sampling.json"
    path.write_text(json.dumps(fixture(), allow_nan=False), encoding="utf-8")
