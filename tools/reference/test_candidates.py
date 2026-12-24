"""CPU differential and integration checks for Phase 8.1 offline calibration."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import candidates
import torch
from candidates import calibrate, load_pack, pack_bytes, promotions, quantize, save_pack
from quality import validate
from quantization import quantize as reference
from transformers import Qwen2Config, Qwen2ForCausalLM


class QuantizationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.w = torch.randn(7, 135).half()
        self.x = torch.randn(100, 135)
        self.x[:, 1] = self.x[:, 0] * 3

    def test_ambiguous_weights_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            for size, extra in [
                ("3B", "model.safetensors"),
                ("0.5B", "model-00001-of-00002.safetensors"),
                ("SmolLM2", "adapter_config.json"),
            ]:
                directory = Path(tmp) / size
                directory.mkdir()
                (directory / extra).touch()
                with self.assertRaisesRegex(ValueError, "unexpected checkpoint"):
                    validate(Path(tmp), size, False)

    def test_phase8_equivalence(self):
        self.w[0].zero_()
        self.w[1, :2] = torch.tensor([65504, -65504])
        self.w[2].fill_(2**-24)
        for bits in (4, 8):
            expected = reference(self.w.numpy(), f"int{bits}")
            actual = quantize(self.w, bits, 128, "rtn")
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, torch.from_numpy(b), rtol=0, atol=0)
        self.assertEqual(pack_bytes(torch.tensor([[-1, 2, -7]]), 4).tolist(), [[47, 9]])

    def test_objectives(self):
        baseline = quantize(self.w, 4, 32, "rtn")[2]
        for recipe in ("clip", "weighted"):
            actual = quantize(self.w, 4, 32, recipe, self.x)[2]
            weights = self.x.square().mean(0) if recipe == "weighted" else 1

            def error(w, weights=weights):
                return ((self.w.float() - w).square() * weights).sum()

            self.assertLess(error(actual), error(baseline))

    def test_second_order(self):
        x = self.x[:, :32]
        w = self.w[:, :32]
        baseline = quantize(w, 4, 32, "rtn")[2]
        corrected = quantize(w, 4, 32, "gptq", x)[2]

        def loss(weights):
            return ((w.float() - weights) @ x.T).square().sum()

        self.assertLess(loss(corrected), loss(baseline))
        self.assertTrue(torch.isfinite(quantize(w, 4, 32, "gptq", x * 0)[2]).all())
        # Simulate upstream activations reduced by one half.
        matched = quantize(w, 4, 32, "matched", x / 2, x)[2]
        self.assertLess(loss(matched / 2), loss(corrected / 2))

    def test_wide_compensation_keeps_storage_groups(self):
        for bits in (4, 8):
            codes, scales, restored = quantize(
                self.w, bits, 32, "gptq", self.x, block=128, damping=0.03
            )
            self.assertEqual(scales.shape, (7, 5))
            self.assertEqual(codes.shape, self.w.shape)
            self.assertTrue(torch.isfinite(restored).all())
            torch.testing.assert_close(
                restored, (codes * scales.repeat_interleave(32, dim=1)[:, :135]).half()
            )
        for block, damping in [(48, 0.01), (128, 0), (128, float("nan"))]:
            with self.assertRaises(ValueError):
                quantize(self.w, 4, 32, "gptq", self.x, block=block, damping=damping)

    def test_mixed_promotion_budget(self):
        model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.Linear(32, 8))
        profiles = {"0": {"output_error": 0.1}, "1": {"output_error": 0.09}}
        self.assertEqual(promotions(model, profiles, 4, 32, 512), ["1"])
        self.assertEqual(promotions(model, profiles, 8, 32, 239), [])
        self.assertEqual(promotions(model, profiles, 8, 32, 240), ["1"])
        profiles["1"]["promoted_error"] = 0.12
        self.assertEqual(promotions(model, profiles, 4, 32, 640), ["0"])

    @torch.inference_mode()
    def test_frozen_mixed_pack(self):
        promoted = candidates.mixed_promotions()
        # Sorted projection keys from the 3B awq-32-mixed development trial.
        self.assertEqual(len(promoted), 208)
        self.assertEqual(
            candidates.fingerprint(sorted(promoted)),
            "b6f7d86cb732586167acf168f4634de454ac1673aca9f4f13bf0cc013c596f82",
        )
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=21,
            num_hidden_layers=36,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(config).half().eval()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        tensors = {}
        ids = [[1, 2, 3], [4, 5]]
        result = calibrate(model, 4, 32, "awq", ids, tensors, promoted=promoted)
        expected = model(torch.tensor([ids[0]])).logits
        model.load_state_dict(original)
        self.assertEqual(tensors["model.layers.0.mlp.down_proj.codes"].size(1), 21)
        self.assertEqual(tensors["model.layers.1.mlp.down_proj.codes"].size(1), 11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "3B-mixed.safetensors"
            digests = ("a" * 64, "b" * 64)
            stats = {}
            save_pack(tensors, path, "3B", "4+8", 32, "awq", *digests)
            load_pack(model, path, "3B", "4+8", *digests, config=stats)
            actual = model(torch.tensor([ids[0]])).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(stats["resident_bytes"], result["resident_bytes"])
            count = sum(p.numel() for p in model.parameters())
            self.assertEqual(
                stats["effective_bits"], 8 * result["resident_bytes"] / count
            )
            with self.assertRaisesRegex(ValueError, "incompatible packed"):
                load_pack(model, path, "3B", 4, *digests)
            for size, group, recipe in [
                ("0.5B", 32, "awq"),
                ("3B", 64, "awq"),
                ("3B", 32, "rtn"),
            ]:
                save_pack(tensors, path, size, "4+8", group, recipe, *digests)
                with self.assertRaisesRegex(ValueError, "incompatible packed"):
                    load_pack(model, path, size, "4+8", *digests)
            a, b = (
                "model.layers.0.mlp.down_proj.codes",
                "model.layers.1.mlp.down_proj.codes",
            )
            tensors[a], tensors[b] = tensors[b], tensors[a]
            save_pack(tensors, path, "3B", "4+8", 32, "awq", *digests)
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                load_pack(model, path, "3B", "4+8", *digests)

    @torch.inference_mode()
    def test_packed_model_roundtrip(self):
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(config).half().eval()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        ids = [[1, 2, 3], [4, 5]]
        for bits, recipe in ((4, "awq"), (8, "sequential"), (4, "matched")):
            model.load_state_dict(original)
            tensors = {}
            calibrate(model, bits, 32, recipe, ids, tensors=tensors)
            expected = model(torch.tensor([ids[0]])).logits
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "weights.safetensors"
                save_pack(tensors, path, "0.5B", bits, 32, recipe, "a" * 64, "b" * 64)
                model.load_state_dict(original)
                with self.assertRaises(ValueError):
                    load_pack(model, path, "3B", bits, "a" * 64, "b" * 64)
                with self.assertRaises(ValueError):
                    load_pack(model, path, "0.5B", bits, "c" * 64, "b" * 64)
                load_pack(model, path, "0.5B", bits, "a" * 64, "b" * 64)
                with self.assertRaisesRegex(ValueError, "incompatible packed"):
                    load_pack(model, path, "0.5B", bits, "a" * 64, "d" * 64)
                actual = model(torch.tensor([ids[0]])).logits
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)
                key = "model.layers.0.self_attn.q_proj.scales"
                tensors[key][0, 0] = float("nan")
                save_pack(tensors, path, "0.5B", bits, 32, recipe, "a" * 64, "b" * 64)
                with self.assertRaises(ValueError):
                    load_pack(model, path, "0.5B", bits, "a" * 64, "b" * 64)


def test_recovery_selects_before_confirmation_and_cannot_overwrite_packs(
    monkeypatch, tmp_path
):
    import corpus

    torch.manual_seed(6)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(cfg).half().eval()
    monkeypatch.setattr(candidates, "validate", lambda *_: "a" * 64)
    tokenizer = SimpleNamespace(encode=lambda *a, **k: [21, 22, 23])
    monkeypatch.setattr(
        candidates.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer
    )
    monkeypatch.setattr(
        candidates.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "recovery-candidates-0.5B-int4.json"

    def sequences(directory, tokenizer, split):
        if split == "confirmation":
            assert "selected" in json.loads(path.read_text())
            return [[12, 13, 14]]
        if split in ("heldout", "long"):
            assert "confirmation" in json.loads(path.read_text())
            return [[16, 17, 18]]
        assert split in ("dev", "calibration")
        return [[1, 2, 3], [4, 5]]

    monkeypatch.setattr(corpus, "sequences", sequences)
    args = SimpleNamespace(
        models=tmp_path,
        corpus=tmp_path,
        output=tmp_path,
        quick=False,
        mixed=False,
        bits=[4],
        stage="recovery",
        pack=False,
    )
    candidates.screen(args, "0.5B")
    report = json.loads(path.read_text())
    assert report["confirmation"]["trial"] == report["selected"]
    assert set(report["validation"]) == {"original", "heldout", "long"}
    assert len(report["trials"]) == 8
    assert set(tmp_path.iterdir()) == {path}


if __name__ == "__main__":
    unittest.main()
