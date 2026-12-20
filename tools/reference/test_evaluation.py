"""Numerical checks for the separate development and final scorers."""

import json
from types import SimpleNamespace

import pytest
import torch
from evaluation import cache_reference, evaluate, gate


@pytest.mark.parametrize("packed", [False, True])
def test_reference_reduction_is_scoped(monkeypatch, packed):
    import quality

    matmul = torch.backends.cuda.matmul
    old = (
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_fp16_reduced_precision_reduction_split_k,
    )

    def fail(*args):
        assert matmul.allow_fp16_reduced_precision_reduction == (old[0] and not packed)
        raise ValueError("fixture failed")

    monkeypatch.setattr(quality, "_reference", fail)
    with pytest.raises(ValueError, match="fixture failed"):
        quality.reference(None, [], None, packed=packed)
    assert matmul.allow_fp16_reduced_precision_reduction == old[0]
    assert matmul.allow_fp16_reduced_precision_reduction_split_k == old[1]


@pytest.mark.parametrize("existing", ["mixed", "int8"])
@pytest.mark.parametrize("prefix", ["quality", "evaluation"])
def test_reports_stay_separate(tmp_path, existing, prefix):
    from evaluation import check_output

    path = tmp_path / f"{prefix}-3B.json"
    text = json.dumps({"measurements": {existing: {}}})
    path.write_text(text)
    check_output(tmp_path, existing == "mixed")
    with pytest.raises(ValueError, match="separate"):
        check_output(tmp_path, existing != "mixed")
    assert path.read_text() == text


class Model:
    device = "cpu"

    def __init__(self, logits):
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def __call__(self, inputs, use_cache):
        assert use_cache is False
        return SimpleNamespace(logits=self.logits[inputs])


def test_development_metrics_match_full_softmax():
    batch = [[0, 1, 2], [1, 0]]
    fp16 = Model([[1.01, 1, -1, -2, -3, -4], [0, 2, 4, -1, -2, -3]])
    quant = Model([[1, 1.01, -1, -2, -4, -3], [0, 2, 4, -1, -2, -3]])
    cached = cache_reference(fp16, batch)
    score = evaluate(cached, quant, batch)
    assert score["tokens"] == 3
    assert score["top1"] == pytest.approx(2 / 3)
    assert score["top5_overlap"] == pytest.approx(14 / 15)
    assert score["kl"] > 0
    ref = fp16.logits[[0, 1, 1]].log_softmax(-1)
    actual = quant.logits[[0, 1, 1]].log_softmax(-1)
    labels = ([0, 1, 2], [1, 2, 0])
    expected = (ref[labels] - actual[labels]).mean().exp().item() - 1
    assert score["relative_increase"] == pytest.approx(expected, abs=1e-6)
    assert score["perplexity"] == pytest.approx((-actual[labels].mean()).exp().item())
    assert score["kl"] == pytest.approx((ref.exp() * (ref - actual)).sum().item() / 3)


def test_nonfinite_and_incomplete_reference_are_errors():
    batch = [[0, 1]]
    model = Model([[0, 1, 2, 3, 4]])
    cache = cache_reference(model, batch)
    with pytest.raises(ValueError):
        evaluate([], model, batch)
    model.logits[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate(cache, model, batch)


@pytest.mark.parametrize(
    "bits,limit,minimum", [(8, 0.01, 0.98), (4, 0.05, 0.90), ("4+8", 0.05, 0.90)]
)
def test_unchanged_acceptance_limits(bits, limit, minimum):
    def result(increase, top1):
        return gate({"relative_increase": increase, "top1": top1}, bits)

    assert result(limit, minimum) == "pass"
    assert result(limit + 0.00001, minimum) == "miss"
    assert result(limit, minimum - 0.00001) == "miss"


def test_cached_hidden_states_match_full_causal_logits():
    from evaluation import compare, hidden_cache
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(81)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            vocab_size=16,
        )
    ).eval()
    batch = [[0, 1, 2, 3], [3, 2, 1], [4, 5, 6]]
    cache = hidden_cache(model, batch)
    metrics = compare(cache, model, batch)
    assert metrics["tokens"] == 7
    assert metrics["top1"] == metrics["top5_overlap"] == 1
    assert metrics["relative_increase"] == metrics["kl"] == 0
    assert metrics["document_ci95"]["top1"] == [1, 1]
    assert metrics["layer_relative_l2"] == metrics["attention_relative_l2"] == [0, 0]
    assert sum(b["tokens"] for b in metrics["margin"].values()) == 7
    with torch.no_grad():
        model.model.layers[0].self_attn.o_proj.weight.zero_()
    changed = compare(cache, model, batch)
    assert changed["attention_relative_l2"][0] == pytest.approx(1)
    assert changed["layer_relative_l2"][0] > 0


def test_task_scores_require_correct_output_and_valid_json():
    from evaluation import correct

    assert correct("arithmetic", " 84\n", "84")
    assert not correct("arithmetic", "84 apples", "84")
    assert correct("json", '{ "n" : 3 }', '{"n":3}')
    assert not correct("json", "not JSON", '{"n":3}')
    assert not correct("json", '{"n":true}', '{"n":1}')
