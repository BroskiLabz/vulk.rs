"""Fixed input replay and greedy generation for the cached Rust worker."""

import json

import torch
from safetensors.torch import save_file


def chat(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids == tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    return {"messages": messages, "text": text, "ids": ids}


def generate_cached(model, tokenizer, ids, directory, size):
    # Change only the step boundaries. The sequence itself never depends on predictions.
    source = (ids * (513 // len(ids) + 1))[:513]
    tokens = torch.tensor([source], device="cuda")
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else stops
    data = {}
    cache = None
    start = 0
    boundaries = [15, 16, 17, 31, 32, 33, 100, 255, 256, 257, 511, 512, 513]
    layers = model.model.layers
    context = []
    hook = layers[0].self_attn.o_proj.register_forward_pre_hook(
        lambda _, args: context.append(args[0][:, -1].clone())
    )
    try:
        for end in boundaries:
            result = model(
                tokens[:, start:end],
                use_cache=True,
                past_key_values=cache,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            cache = result.past_key_values
            assert cache.get_seq_length() == end
            data[f"context_{end}"] = context.pop()
            data[f"hidden_{end}"] = result.hidden_states[-1][:, -1]
            data[f"cached_{end}"] = result.logits[:, -1]
            start = end
    finally:
        hook.remove()
    # Store the actual post-RoPE keys and biased values, in token-major order.
    for i in (0, len(layers) // 2, len(layers) - 1):
        for kind, tensor in zip(("k", "v"), cache[i], strict=True):
            data[f"{kind}_{i}"] = tensor[0].transpose(0, 1).reshape(start, -1)

    for end in boundaries:
        data[f"cold_{end}"] = model(
            tokens[:, :end], use_cache=False, logits_to_keep=1
        ).logits[:, -1]

    cases = []
    for content in [
        "Count from 1 to 10, separated by commas.",
        "Write a Python function that adds two numbers.",
        "नमस्ते 世界 🌍",
        "What is the capital of France?",
    ]:
        case = chat(tokenizer, [{"role": "user", "content": content}])
        prompt = torch.tensor([case["ids"]], device="cuda")
        generated = []
        margins = []
        for _ in range(12):
            row = model(prompt, use_cache=False, logits_to_keep=1).logits[0, -1]
            best = row.topk(2).values
            margins.append((best[0] - best[1]).item())
            token = row.argmax().item()
            generated.append(token)
            if token in stops:
                break
            prompt = torch.cat([prompt, prompt.new_tensor([[token]])], dim=1)
        case.update(greedy=generated, margins=margins)
        cases.append(case)
    # The repeated arithmetic chat has an unambiguous continuation at the
    # context boundary. One cold pass checks both prefill and the last decode.
    long_input = (ids * (4095 // len(ids) + 1))[:4095]
    last = model(
        torch.tensor([long_input], device="cuda"), use_cache=False, logits_to_keep=2
    ).logits[0]
    assert torch.isfinite(last).all()
    long_greedy = last.argmax(dim=-1).tolist()
    assert long_greedy[0] == long_input[-1] and long_greedy[0] not in stops
    fixture = {
        "boundaries": boundaries,
        "tokens": source,
        "cases": cases,
        "eos": stops,
        "long_greedy": long_greedy,
    }
    (directory / f"decode-{size}.json").write_text(
        json.dumps(fixture, ensure_ascii=False, indent=2) + "\n"
    )
    tensors = {k: v.float().contiguous().cpu() for k, v in data.items()}
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("nonfinite decode reference")
    save_file(tensors, directory / f"decode-{size}.safetensors")
