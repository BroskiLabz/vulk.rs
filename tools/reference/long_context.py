"""Generate FP16 prefix logits from pinned local snapshots with bounded prefill."""

import argparse
import gc
from pathlib import Path

import torch
from quality import REVISIONS, load_model, validate
from safetensors.torch import save_file
from transformers import AutoTokenizer


def prompt(tokenizer, length):
    # Avoid padding rows in the model vocabulary and keep inputs independent of logits.
    vocab = set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    indices = torch.randint(
        len(vocab), (length,), generator=torch.Generator().manual_seed(9)
    )
    return torch.tensor(sorted(vocab))[indices]


@torch.inference_mode()
def reference(model, ids, path, *, cache=None):
    data = {"ids": ids}
    tokens = ids[None].to(model.device)
    start = 0
    for boundary in (16, 128, 256, 4096, 8192, 16384, 32768):
        for end in range(boundary - 1, min(boundary + 1, len(ids)) + 1):
            while start < end:
                stop = min(start + 128, end)
                result = model(
                    tokens[:, start:stop],
                    use_cache=True,
                    past_key_values=cache,
                    logits_to_keep=1,
                )
                cache = result.past_key_values
                if cache.get_seq_length() != stop:
                    raise ValueError(f"wrong cache length at {stop}")
                start = stop
            row = result.logits[:, -1].float().cpu()
            if not torch.isfinite(row).all():
                raise ValueError(f"nonfinite logits at {end}")
            data[f"logits_{end}"] = row
    save_file(data, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=REVISIONS, action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for size in args.model or REVISIONS:
        validate(args.models, size, download=False)
        path = args.models / size
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = load_model(path, "fp16")
        ids = prompt(tokenizer, model.config.max_position_embeddings)
        reference(model, ids, args.output / f"long-{size}.safetensors")
        print(size, "FP16 reference through", len(ids), "tokens", flush=True)
        del model
        gc.collect()
