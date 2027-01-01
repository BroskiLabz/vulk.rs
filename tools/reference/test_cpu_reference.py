import pytest
import torch
from cpu_reference import check_greedy, short_logits
from model_snapshot import REVISIONS
from transformers import LlamaConfig, LlamaForCausalLM


def test_reject_stale_generation_fixture(monkeypatch, tmp_path):
    monkeypatch.setitem(REVISIONS, "SmolLM2", "0" * 40)
    with pytest.raises(ValueError, match="stale SmolLM2"):
        check_greedy(None, tmp_path)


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
