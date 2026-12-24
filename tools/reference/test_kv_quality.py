"""Offline numerical checks for independent INT8 KV quality measurements."""

import kv_quality as kv
import pytest
import torch
from safetensors.torch import load_file
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM


@pytest.mark.parametrize("dim", [64, 128])
def test_compressed_causal_reference(dim):
    data = kv.attention_fixture(dim, 21)
    assert data["ends"].tolist() == [15, 16, 17, 21]
    k, v = (kv.quantize(data[name]) for name in ("keys", "values"))
    for i, end in enumerate(data["ends"]):
        for h in range(4):
            key, value = (
                (x[:end, h // 2] * s[:end, h // 2]).float() for x, s in (k, v)
            )
            scores = key @ data["queries"][i, h].float() / dim**0.5
            torch.testing.assert_close(
                data["expected"][i, h], scores.softmax(0) @ value
            )
    with pytest.raises(ValueError, match="shape"):
        kv.attention_fixture(dim, 32769)


def test_fp16_scales_rounding_and_extremes():
    tiny = 2**-24
    x = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0],
            [127, 0.5, 1.5, 2.5, -1.5, -2.5],
            [tiny, 2 * tiny, 0, 0, -tiny, 0],
            [-65504, 65504, 0, 0, 0, 0],
            [1, 0.5, -0.5, 0, 0, 0],
        ],
        dtype=torch.float16,
    )
    codes, scales = kv.quantize(x)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float16
    assert scales.shape == (5, 1)
    assert scales[:, 0].tolist() == [1, 1, tiny, 515.5, 0.00787353515625]
    assert codes.tolist() == [
        [0, 0, 0, 0, 0, 0],
        [127, 0, 2, 2, -2, -2],
        [1, 2, 0, 0, -1, 0],
        [-127, 127, 0, 0, 0, 0],
        [127, 64, -64, 0, 0, 0],
    ]
    assert torch.isfinite(codes * scales).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_vectors_rejected(value):
    bad = torch.tensor([1, value], dtype=torch.float16)
    with pytest.raises(ValueError, match="nonfinite"):
        kv.quantize(bad)
    cache = kv.Int8Cache("cpu")
    cache.update(bad.reshape(1, 1, 1, 2), bad.reshape(1, 1, 1, 2), 0)
    with pytest.raises(ValueError, match="nonfinite"):
        cache.check()


@pytest.fixture()
def model():
    torch.manual_seed(9)
    return (
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
                max_position_embeddings=257,
                attn_implementation="eager",
            )
        )
        .half()
        .eval()
    )


@torch.inference_mode()
def test_int8_cache_matches_post_rope_and_preserves_history(model, tmp_path):
    ids = torch.randint(32, (257,))
    original, cache = DynamicCache(), kv.Int8Cache(model.device)
    for target in (original, cache):
        model(ids[None, :15], past_key_values=target, use_cache=True)
    previous = []
    for source, restored in zip(original[0], cache[0], strict=True):
        codes, scales = kv.quantize(source)
        assert torch.equal(restored, codes * scales)
        assert not torch.equal(restored, source)
        previous.append(restored.clone())
    model(ids[None, 15:17], past_key_values=cache, use_cache=True)
    for tensor, snapshot in zip(cache[0], previous, strict=True):
        assert torch.equal(tensor[:, :, :15], snapshot)
    path = tmp_path / "long-int8-test.safetensors"
    kv.fixture(model, ids, path)
    data = load_file(path)
    assert torch.equal(data["ids"], ids)
    assert data["logits_257"].shape == (1, 32)
    assert torch.isfinite(data["logits_257"]).all()


@torch.inference_mode()
def test_quality_scores_every_held_out_label(model):
    ids = torch.randint(32, (257,))
    result = kv.score(model, [ids.tolist()])
    expected = []
    for cache in (DynamicCache(), kv.Int8Cache(model.device)):
        logits = model(ids[None, :-1], past_key_values=cache, use_cache=True).logits[0]
        loss = torch.nn.functional.cross_entropy(logits.float(), ids[1:])
        expected.append(loss.exp().item())
    assert result["tokens"] == 256
    assert result["fp16_perplexity"] == pytest.approx(expected[0], rel=2e-5)
    assert result["perplexity"] == pytest.approx(expected[1], rel=2e-5)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def encode(self, text, **kwargs):
        return list(text.encode())


def test_retrieval_is_fixed_and_covers_the_context():
    documents = [[ord("_")] * 32]
    fixture = kv.retrieval_cases(Tokenizer(), documents, 4096)
    assert kv.retrieval_cases(Tokenizer(), documents, 4096) == fixture
    prefix, cases = fixture
    assert len(cases) == 60
    for region, tag, question, answer in cases:
        assert len(prefix) + len(question) == 4096
        assert tag in bytes(question).decode()
        document = bytes(prefix).decode()
        assert document.count(tag) == 1
        location = document.index(f"{tag} = {chr(answer)}") / 4096
        assert abs(location - {"beginning": 0, "middle": 0.5, "end": 1}[region]) < 0.1


@torch.inference_mode()
@pytest.mark.parametrize("quantized", [False, True])
def test_retrieval_suffixes_share_only_the_document(model, quantized):
    def cache():
        return kv.Int8Cache(model.device) if quantized else DynamicCache()

    prefix = torch.randint(32, (130,))
    queries = torch.randint(32, (3, 9))
    rows = kv.query_rows(model, prefix, queries, cache())
    for row, suffix in zip(rows, queries, strict=True):
        prompt = torch.cat((prefix, suffix))
        cold = model(prompt[None], past_key_values=cache(), use_cache=True)
        torch.testing.assert_close(row, cold.logits[0, -1], atol=0.0002, rtol=0.001)


def test_unchanged_gates():
    score = {"relative_increase": 0.01, "top1": 0.98, "cosine": 0.999}
    assert kv.gate(score, score, [{"degradation_pp": 2}]) == "pass"
    assert kv.gate(score, score, [{"degradation_pp": 2.1}]) == "miss"
    for key, change in (
        ("relative_increase", 0.001),
        ("top1", -0.001),
        ("cosine", -0.001),
    ):
        failed = dict(score)
        failed[key] += change
        assert kv.gate(score, failed, [{"degradation_pp": 0}]) == "miss"


def test_development_group_and_key_value_ablation():
    x = torch.zeros(1, 1, 1, 64).half()
    x[..., 0], x[..., -1] = 127, 0.125
    dense = kv.Int8Cache("cpu")
    assert dense.update(x, x, 0)[0][..., -1].item() == 0
    fine = kv.Int8Cache("cpu", group=32)
    assert fine.update(x, x, 0)[0][..., -1].item() == pytest.approx(0.125, abs=0.001)
    for component, index in (("key", 0), ("value", 1)):
        pair = kv.Int8Cache("cpu", component=component).update(x, x, 0)
        assert torch.equal(pair[1 - index], x)
        assert not torch.equal(pair[index], x)
    assert torch.equal(kv.Int8Cache("cpu", keep=(0,)).update(x, x, 0)[0], x)
    with pytest.raises(ValueError):
        kv.Int8Cache("cpu", group=17).update(x, x, 0)


def test_trace_uses_progressive_cache_and_removes_hooks(tmp_path):
    from runtime_quality import trace
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=128,
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=128,
                attn_implementation="eager",
            )
        )
        .half()
        .eval()
    )
    path = tmp_path / "trace.safetensors"
    trace(model, torch.arange(255) % 128, path)
    rows = load_file(path)
    assert rows["15_0_q"].shape == (1, 64)
    assert rows["129_1_v_codes"].shape == (1, 32)
    assert rows["255_logits"].shape == (1, 128)
    assert not any(m._forward_hooks for m in model.modules())


def test_candidate_uses_an_unchanged_fp16_reference(model):
    from copy import deepcopy

    ids = [list(range(32))]
    altered = deepcopy(model)
    with torch.no_grad():
        altered.lm_head.weight.neg_()
    dense = kv.score(model, ids)
    alternate = kv.score(model, ids, candidate_model=altered)
    assert alternate["fp16_perplexity"] == dense["fp16_perplexity"]
    assert alternate["cosine"] < -0.99


def test_rotary_balance_pairs_and_grouped_heads():
    from kv_screen import divisors, fold
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = (
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=128,
                attn_implementation="eager",
            )
        )
        .half()
        .eval()
    )
    ids = torch.arange(32)[None]
    before = model(ids).logits
    scale = divisors(model, ids.tolist())
    assert scale.shape == (1, 2, 1, 32)
    assert torch.equal(scale[..., :16], scale[..., 16:])
    powers = torch.tensor([[[1] * 16, [-1] * 16]])
    fold(model, powers)
    torch.testing.assert_close(before, model(ids).logits, atol=0.001, rtol=0.001)
