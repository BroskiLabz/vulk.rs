"""Measure weight conversion quality and produce independent Phase 8 fixtures."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from generate import REVISIONS as QWEN_REVISIONS
from generate import examples
from huggingface_hub import snapshot_download
from quantization import packing_fixture, quantize
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

REVISIONS = {**QWEN_REVISIONS, "SmolLM2": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
SMOL_HASHES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}

# Score every position after the first token of each independent passage.
# Keep these passages out of calibration, prompt fixtures and kernel tuning.
PASSAGES = (
    "As the mountain train left the tunnel, the passengers could see a narrow blue lake far below them. A single sailboat crossed from the shaded bank toward the village on the opposite shore.",
    "When a liquid evaporates, some of its most energetic molecules escape from the surface. The average kinetic energy of the remaining molecules decreases, which is why evaporation can cool a surface.",
    "A box contains six blue pencils, four green pencils and two red pencils. If you choose a pencil without looking, the probability that it is green is four divided by twelve, or one third.",
    "Question: Which ocean lies between Africa and Australia?\nAnswer: The Indian Ocean.\nQuestion: Which ocean lies between the Americas and Europe?\nAnswer: The Atlantic Ocean.",
    "def moving_average(values, n):\n    if n < 1:\n        raise ValueError('positive window required')\n    return [sum(values[i:i+n]) / n for i in range(len(values) - n + 1)]",
    "fn first_even(xs: &[u32]) -> Option<u32> {\n    xs.iter().copied().find(|x| x % 2 == 0)\n}\n\nassert_eq!(first_even(&[1, 7, 14]), Some(14));",
    '{"order": 318, "items": [{"part": "hinge", "count": 4}, {"part": "bolt", "count": 16}], "delivered": false, "notes": null}',
    "To make the dressing, whisk the lemon juice with a pinch of salt. Slowly pour in olive oil and keep whisking until the mixture thickens. Add the chopped herbs just before serving.",
    "The museum opens at ten on weekdays and at noon on Sundays. Groups of eight or more should reserve tickets in advance. Admission to the sculpture garden is free throughout the year.",
    "The referee blew the whistle just as the ball rolled over the line. The players paused, waiting for the decision. Then a cheer rose from the crowd behind the goal.",
    "¿Cómo puedo llegar a la biblioteca desde aquí? Siga recto hasta el segundo semáforo, gire a la izquierda y cruce la plaza. La entrada está al lado de la fuente.",
    "Les jours de pluie, nous prenions un livre et une couverture pour nous installer près de la fenêtre. De là, on voyait les lumières de la ville se refléter dans le canal.",
    "城市里的树木可以提供阴凉，降低夏天的地面温度。规划公园时，设计师还需要考虑附近居民的步行路线和儿童的活动空间。",
    "सुबह की पहली बस गाँव के चौराहे पर रुकी। यात्री अपना सामान लेकर उतरे और बाज़ार की ओर चल पड़े।",
    "春になると、川沿いの桜が一斉に咲き始めます。週末にはたくさんの家族がお弁当を持って公園に集まります。",
    "Dataset A contains 235 rows and dataset B contains 184 rows. Each has the same columns. To combine the observations, append the rows and check for duplicate identifiers before calculating the total.",
)


def validate(models, size, download):
    if size == "SmolLM2":
        files = SMOL_HASHES
        repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    else:
        repo = f"Qwen/Qwen2.5-{size}-Instruct"
        files = {}
        for entry in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
            digest, relative = entry.split()
            if relative.startswith(size + "/"):
                files[Path(relative).name] = digest
        if not files:
            raise ValueError(f"no checksums for {size}")
    if download:
        snapshot_download(
            repo,
            revision=REVISIONS[size],
            local_dir=models / size,
            allow_patterns=list(files),
        )
    # Transformers may prefer a single stale file over the requested index,
    # or follow an adapter configuration to a different base model.
    folder = models / size
    actual = {p.name for p in folder.glob("model*.safetensors*")}
    if actual - files.keys() or (folder / "adapter_config.json").exists():
        raise ValueError(f"unexpected checkpoint or adapter in {folder}")
    source = hashlib.sha256()
    for name, digest in sorted(files.items()):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or nonregular {size}/{name}")
        checksum = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                checksum.update(chunk)
                if name.endswith(".safetensors"):
                    source.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {size}/{name}")
    return source.hexdigest()


def load_model(path, precision):
    # Each precision starts from the original pinned checkpoint.
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16, attn_implementation="eager", local_files_only=True
    ).eval()
    if precision != "fp16":
        for layer in model.model.layers:
            a, m = layer.self_attn, layer.mlp
            for projection in (
                a.q_proj,
                a.k_proj,
                a.v_proj,
                a.o_proj,
                m.gate_proj,
                m.up_proj,
                m.down_proj,
            ):
                # Bound host temporaries independently of the number of output rows.
                for part in projection.weight.split(512):
                    _, _, restored = quantize(part.detach().numpy(), precision)
                    part.copy_(torch.from_numpy(restored))
    return model.cuda()


def reference(model, ids, file, *, packed):
    # Match the reconstructed GEMM handle only during execution parity checks.
    # Leave the original FP16 oracle and every corpus measurement unchanged.
    if not packed:
        return _reference(model, ids, file)
    matmul = torch.backends.cuda.matmul
    previous = (
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_fp16_reduced_precision_reduction_split_k,
    )
    try:
        matmul.allow_fp16_reduced_precision_reduction = (False, previous[1])
        return _reference(model, ids, file)
    finally:
        matmul.allow_fp16_reduced_precision_reduction = previous


def _reference(model, ids, file):
    prompt = torch.tensor([ids], device="cuda")
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    greedy, tensors = [], {}
    for step in range(8):
        result = model(
            prompt, use_cache=False, logits_to_keep=1, output_hidden_states=step == 0
        )
        if step == 0:
            tensors["layer"] = result.hidden_states[1][0].float().cpu()
            tensors["final"] = result.hidden_states[-1][0, -1:].float().cpu()
        logits = result.logits[0, -1:].float().cpu()
        tensors[f"step_{step}"] = logits
        token = logits.argmax().item()
        greedy.append(token)
        if token in stops:
            break
        prompt = torch.cat([prompt, prompt.new_tensor([[token]])], dim=1)
    short = torch.tensor([[1, 10, 42]], device="cuda")
    tensors["short"] = (
        model(short, use_cache=False, logits_to_keep=1).logits[0].float().cpu()
    )
    if not all(torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError(f"nonfinite scores in {file}")
    save_file(tensors, file)
    return greedy


def measure(model, batches, baseline):
    record = not baseline
    if not record and len(baseline) != len(batches):
        raise ValueError("incomplete FP16 reference")
    nll = cosine = kl = top = overlap = count = 0
    for i, ids in enumerate(batches):
        logits = model(ids[:, :-1], use_cache=False).logits[0]
        if record:
            baseline.append(logits.cpu())
        ref = baseline[i].cuda().float()
        actual = logits.float()
        if not torch.isfinite(actual).all():
            raise ValueError(f"nonfinite logits for passage {i}")
        p, q = ref.log_softmax(-1), actual.log_softmax(-1)
        nll -= q.gather(1, ids[0, 1:, None]).double().sum().item()
        kl += (p.exp() * (p - q)).sum(-1).double().sum().item()
        cosine += torch.cosine_similarity(ref, actual, dim=1).double().sum().item()
        top += (ref.argmax(-1) == actual.argmax(-1)).sum().item()
        a, b = ref.topk(5).indices, actual.topk(5).indices
        overlap += (a[..., None] == b[:, None]).any(-1).sum().item()
        count += len(actual)
    return {
        "tokens": count,
        "perplexity": math.exp(nll / count),
        "top1": top / count,
        "top5_overlap": overlap / (5 * count),
        "kl": kl / count,
        "cosine": cosine / count,
    }


@torch.inference_mode()
def evaluate(path, out):
    size = path.name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    case = examples(tokenizer)[0]
    batches = [
        tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        for text in PASSAGES
    ]
    measurements, greedy, baseline = {}, {}, []
    for precision in ("fp16", "int8", "int4"):
        model = load_model(path, precision)
        greedy[precision] = reference(
            model,
            case["ids"],
            out / f"quality-{size}-{precision}.safetensors",
            packed=precision != "fp16",
        )
        stats = measure(model, batches, baseline)
        del model
        # Release cyclic module references before the next 3B upload on a T4.
        gc.collect()
        measurements[precision] = stats
        if precision != "fp16":
            increase = stats["perplexity"] / measurements["fp16"]["perplexity"] - 1
            limit, minimum = (0.01, 0.98) if precision == "int8" else (0.05, 0.90)
            stats["relative_increase"] = increase
            stats["gate"] = (
                "pass" if increase <= limit and stats["top1"] >= minimum else "miss"
            )
        print(size, precision, json.dumps(stats, allow_nan=False), flush=True)
    report = {
        "revision": REVISIONS[size],
        "corpus_sha256": hashlib.sha256(json.dumps(PASSAGES).encode()).hexdigest(),
        "input": case,
        "greedy": greedy,
        "measurements": measurements,
    }
    (out / f"quality-{size}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model", choices=REVISIONS, action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    packing_fixture(args.output)
    for size in args.model or REVISIONS:
        validate(args.models, size, args.download)
        evaluate(args.models / size, args.output)
