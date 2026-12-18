"""Build dense, independent PyTorch outputs for the packed CUDA attention test."""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def attention(dim, heads):
    torch.manual_seed(dim)
    # Two independent 64-position contexts. Unmapped pages are poisoned.
    pages = torch.tensor([[2, 8, 5, 17], [0, 6, 4, 9]])
    kv = torch.randn(2, 2, 64, 2, dim).half()
    pool = torch.full((2, 18, 16, 2, dim), float("nan"), dtype=torch.float16)
    pool[:, pages] = kv.reshape(2, 2, 4, 16, 2, dim)
    # Initial prefill, decode, cached prefill across a boundary, verification.
    rows = [
        (0, 0),
        (0, 1),
        (1, 63),
        (0, 15),
        (0, 16),
        (0, 17),
        (1, 31),
        (1, 32),
        (1, 33),
        (1, 34),
    ]
    query = torch.randn(len(rows), heads, dim).half()
    expected = []
    for q, (request, pos) in zip(query, rows):
        k, v = kv[:, request, : pos + 1].float().repeat_interleave(heads // 2, dim=2)
        scores = torch.einsum("hd,thd->ht", q.float(), k) / dim**0.5
        expected.append(torch.einsum("ht,thd->hd", scores.softmax(-1), v))
    return {
        "query": query,
        "keys": pool[0].clone(),
        "values": pool[1].clone(),
        "expected": torch.stack(expected).contiguous(),
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for dim, heads in [(64, 14), (128, 16)]:
        save_file(attention(dim, heads), out / f"attention-{dim}.safetensors")
