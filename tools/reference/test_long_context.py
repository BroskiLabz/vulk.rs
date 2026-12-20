"""Offline checks for progressive FP16 long-context references."""

from types import SimpleNamespace

import long_context
import pytest
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM


@pytest.mark.parametrize("limit", [8192, 32768])
def test_checkpoints_and_cache_progression(tmp_path, limit):
    class Model:
        device = "cpu"
        seen = 0

        def __call__(self, tokens, *, use_cache, past_key_values, logits_to_keep):
            assert use_cache and logits_to_keep == 1
            assert not torch.is_grad_enabled()
            assert past_key_values is (self if self.seen else None)
            end = self.seen + tokens.shape[1]
            assert 0 < end - self.seen <= 128
            assert torch.equal(tokens, ids[None, self.seen : end])
            self.seen = end
            return SimpleNamespace(
                past_key_values=self, logits=torch.tensor([[[float(end)]]])
            )

        def get_seq_length(self):
            return self.seen

    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"a": 1, "b": 3, "c": 5, "stop": 7}, all_special_ids=[7]
    )
    ids = long_context.prompt(tokenizer, limit)
    assert set(ids.tolist()) == {1, 3, 5}
    assert torch.equal(long_context.prompt(tokenizer, limit), ids)
    path = tmp_path / "fixture.safetensors"
    long_context.reference(Model(), ids, path)
    data = load_file(path)
    assert data["ids"].shape == (limit,) and data["ids"].dtype == torch.int64
    assert torch.equal(data.pop("ids"), ids)
    for boundary in (16, 128, 256, 4096, 8192, 16384, 32768):
        for end in (boundary - 1, boundary, boundary + 1):
            if end > limit:
                continue
            row = data.pop(f"logits_{end}")
            assert row.shape == (1, 1) and row.dtype == torch.float32
            assert row.item() == end
    assert not data


@pytest.mark.parametrize("seen,reason", [(14, "cache length"), (15, "nonfinite")])
def test_rejects_bad_reference(tmp_path, seen, reason):
    def model(*args, **kwargs):
        return SimpleNamespace(
            past_key_values=SimpleNamespace(get_seq_length=lambda: seen),
            logits=torch.full((1, 1, 1), float("nan")),
        )

    model.device = "cpu"
    path = tmp_path / "fixture.safetensors"
    with pytest.raises(ValueError, match=reason):
        long_context.reference(model, torch.arange(16), path)
    assert not path.exists()


@pytest.mark.parametrize(
    "config,model_type",
    [(Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM)],
)
def test_cached_rows_match_full_attention(tmp_path, config, model_type):
    torch.manual_seed(9)
    model = model_type(
        config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            attn_implementation="eager",
        )
    ).eval()
    ids = torch.randint(32, (257,))
    path = tmp_path / "fixture.safetensors"
    long_context.reference(model, ids, path)
    with torch.inference_mode():
        cold = model(ids[None], use_cache=False).logits
    for name, row in load_file(path).items():
        if name != "ids":
            end = int(name.removeprefix("logits_"))
            torch.testing.assert_close(row, cold[:, end - 1])
