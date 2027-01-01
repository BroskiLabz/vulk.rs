import pytest
import torch
from cpu_reference import short_logits
from transformers import LlamaConfig, LlamaForCausalLM


def test_only_final_row_and_finite_scores():
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    ).eval()
    with torch.inference_mode():
        expected = model(torch.tensor([[1, 10, 42]])).logits[0, -1:]
        torch.testing.assert_close(short_logits(model), expected)
        model.lm_head.weight[0, 0] = float("nan")
        with pytest.raises(ValueError, match="nonfinite"):
            short_logits(model)
