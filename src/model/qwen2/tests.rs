#[path = "../../../tests/common/precision.rs"]
mod precision;
use super::*;
use safetensors::SafeTensors;
#[path = "../../../tests/common/mod.rs"]
mod common;
use std::{error::Error, fs, path::PathBuf};

#[test]
#[ignore = "requires T4 and generated Qwen intermediate references"]
fn layer_parity() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let reference = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let fixture: serde_json::Value =
            serde_json::from_slice(&fs::read(reference.join(format!("{size}.json")))?)?;
        let ids: Vec<u32> = serde_json::from_value(fixture["cases"][0]["ids"].clone())?;
        let bytes = fs::read(reference.join(format!("forward-{size}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let mut model = Qwen2::load(&gpu, &dir)?;
        let mut seen = std::collections::BTreeSet::new();
        println!("{size} intermediate activations");
        model.execute(&ids, 0, true, |name, view| {
            let actual = stream.clone_dtoh(&view).unwrap();
            stream.synchronize().unwrap();
            let (abs, rel) = match name {
                "embedding" => (0., 0.),
                "norm" | "q" | "k" | "v" | "q_rope" | "k_rope" => (0.04, 0.0005),
                "context" => (0.05, 0.02),
                "layer" => (0.06, 0.012),
                "middle" => (3., 0.002),
                "final" => (0.35, 0.006),
                _ => (0.2, 0.02),
            };
            let rows = if name == "final" { 1 } else { ids.len() };
            common::compare(&data, name, &actual, rows, abs, rel);
            assert!(seen.insert(name.to_owned()));
        })?;
        assert_eq!(seen.len(), 16);

        // Changing token 16 must leave the entire first page unchanged after the full stack.
        let h = model.config.0.hidden_size;
        let read = |model: &Qwen2<'_>| stream.clone_dtoh(&model.workspace.hidden.slice(..17 * h));
        let before = read(&model)?;
        let mut altered = ids.clone();
        altered[16] = (altered[16] + 1) % model.config.0.vocab_size as u32;
        model.forward(&altered)?;
        let after = read(&model)?;
        stream.synchronize()?;
        assert_eq!(&before[..16 * h], &after[..16 * h]);
        assert_ne!(&before[16 * h..], &after[16 * h..]);
    }
    Ok(())
}

#[test]
#[ignore = "requires T4 and fixed-token decode references"]
fn cached_replay() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let path = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let fixture: serde_json::Value =
            serde_json::from_slice(&fs::read(path.join(format!("decode-{size}.json")))?)?;
        let ids: Vec<u32> = serde_json::from_value(fixture["tokens"].clone())?;
        let ends: Vec<usize> = serde_json::from_value(fixture["boundaries"].clone())?;
        let bytes = fs::read(path.join(format!("decode-{size}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let mut model = Qwen2::open(&gpu, &dir, Config::load(&dir)?, Some(ids.len()))?;
        assert!(model.append(&[1], ids.len(), true).is_err());
        assert!(model.append(&[1], usize::MAX, true).is_err());
        println!("{size} replay");
        let mut start = 0;
        let mut prefix = Vec::new();
        let mut rows = Vec::new();
        for end in ends {
            let t = end - start;
            let h = model.config.0.hidden_size;
            model.execute(&ids[start..end], start, true, |name, view| {
                if name == "context" || name == "final" {
                    let actual = stream.clone_dtoh(&view.slice(view.len() - h..)).unwrap();
                    stream.synchronize().unwrap();
                    let key = if name == "context" {
                        "context"
                    } else {
                        "hidden"
                    };
                    let (abs, rel) = if key == "context" {
                        (0.05, 0.03)
                    } else {
                        (1.5, 0.015)
                    };
                    common::compare(&data, &format!("{key}_{end}"), &actual, 1, abs, rel);
                }
            })?;
            let w = &model.workspace;
            let logits = stream.clone_dtoh(&model.head.as_ref().unwrap().logits)?;
            stream.synchronize()?;
            for mode in ["cached", "cold"] {
                common::compare_logits(
                    &data,
                    &format!("{mode}_{end}"),
                    &logits,
                    if mode == "cached" { 0.55 } else { 0.35 },
                    0.025,
                );
            }
            // Every earlier key and value, in every layer, must stay bit identical.
            let mut current = Vec::new();
            for layer in &w.cache {
                let crate::cuda::LayerKv::Fp16 { k, v } = layer else {
                    panic!("expected FP16")
                };
                for buf in [k, v] {
                    if start != 0 {
                        let old = stream.clone_dtoh(&buf.slice(w.layout.range(0, start)?))?;
                        stream.synchronize()?;
                        assert_eq!(old, prefix[current.len()]);
                    }
                    current.push(stream.clone_dtoh(&buf.slice(w.layout.range(0, start + t)?))?);
                }
            }
            stream.synchronize()?;
            prefix = current;
            rows.push((end, logits));
            start = end;
        }
        let layers = model.layers.len();
        for i in [0, layers / 2, layers - 1] {
            for (j, kind) in ["k", "v"].iter().enumerate() {
                common::compare(
                    &data,
                    &format!("{kind}_{i}"),
                    &prefix[2 * i + j],
                    ids.len(),
                    0.15,
                    0.015,
                );
            }
        }
        // A new request starts at zero, even with a full allocation of old KV.
        for (end, row) in rows.iter().filter(|(n, _)| *n <= 256) {
            let cold = stream.clone_dtoh(model.forward(&ids[..*end])?)?;
            stream.synchronize()?;
            let max = row
                .iter()
                .zip(cold)
                .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
                .fold(0f32, f32::max);
            println!("recomputed {end} delta {max}");
            assert!(max < 0.2);
        }
        for (i, chunk) in ids.chunks(256).enumerate() {
            let start = i * 256;
            let last = start + chunk.len() == ids.len();
            let scores = model.append(chunk, start, last)?;
            assert_eq!(last, scores.is_some());
            if let Some(view) = scores {
                let result = stream.clone_dtoh(view)?;
                stream.synchronize()?;
                common::compare_logits(&data, "cold_513", &result, 0.35, 0.025);
            }
        }
    }
    Ok(())
}

/// Fixed inputs keep the workload identical when a model would otherwise emit EOS.
#[test]
#[ignore = "opt-in T4 latency measurements"]
fn replay_latency() -> Result<(), Box<dyn Error>> {
    use std::time::Instant;
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let ms = |start: Instant| start.elapsed().as_secs_f64() * 1000.;
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let mut model = Qwen2::open(&gpu, &dir, Config::load(&dir)?, Some(4096))?;
        let input: Vec<_> = (0..4096).map(|n| n % 256 + 100).collect();
        model.forward(&input[..256])?;
        stream.synchronize()?;
        for (prompt, generated) in [
            (16, 32),
            (128, 64),
            (256, 128),
            (512, 128),
            (1024, 128),
            (2048, 128),
            (3072, 256),
        ] {
            let mut prefill = Vec::new();
            let mut decode = Vec::new();
            let mut cold = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                for (i, chunk) in input[..prompt].chunks(256).enumerate() {
                    let offset = 256 * i;
                    model.append(chunk, offset, offset + chunk.len() == prompt)?;
                    stream.synchronize()?;
                }
                prefill.push(ms(start));
                for pos in prompt..prompt + generated - 1 {
                    let start = Instant::now();
                    model.append(&input[pos..=pos], pos, true)?;
                    stream.synchronize()?;
                    decode.push(ms(start));
                }
                if prompt + generated <= 256 {
                    for end in prompt + 1..prompt + generated {
                        let start = Instant::now();
                        model.forward(&input[..end])?;
                        stream.synchronize()?;
                        cold.push(ms(start));
                    }
                }
            }
            prefill.sort_by(f64::total_cmp);
            decode.sort_by(f64::total_cmp);
            cold.sort_by(f64::total_cmp);
            println!(
                "replay {size} {prompt}+{generated} prefill={:.2}ms decode p50={:.2}ms p95={:.2}ms cold={}",
                prefill[1],
                decode[decode.len() / 2],
                decode[(decode.len() * 95).div_ceil(100) - 1],
                cold.get(cold.len() / 2)
                    .map_or_else(|| "-".into(), |x| format!("{x:.2}ms"))
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires T4, both pinned models and Transformers references"]
fn packed_isolation() -> Result<(), Box<dyn Error>> {
    use crate::batch::Batch;
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let path = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let fixture: serde_json::Value =
            serde_json::from_slice(&fs::read(path.join(format!("decode-{size}.json")))?)?;
        let ids: Vec<u32> = serde_json::from_value(fixture["tokens"].clone())?;
        let bytes = fs::read(path.join(format!("forward-{size}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let required = ids.len().div_ceil(crate::model::cache::BLOCK) as u32;
        for options in [ExecutionOptions::default(), ExecutionOptions::optimized()] {
            stream.synchronize()?;
            let (mut model, pages) = Qwen2::pooled(
                &gpu,
                &dir,
                Config::load(&dir)?,
                4096,
                (4, 4),
                Some(required),
                options,
            )?;
            assert_eq!(pages, required);
            let mut b = Batch::default();
            b.push(&[1], 0, [pages], true)?;
            assert!(model.packed(&b).is_err());
            let mut baseline = None;
            for neighbour in [12, 345] {
                b.clear();
                b.push(&ids[..16], 0, [8], false)?;
                b.push(&ids[..32], 0, [4, 1], false)?;
                b.push(&[neighbour; 12], 0, [6], false)?;
                assert!(model.packed(&b)?.is_none());
                b.clear();
                b.push(&ids[16..17], 16, [8, 3], true)?;
                b.push(&[neighbour; 6], 12, [6, 9], false)?;
                b.push(&ids[32..33], 32, [4, 1, 7], true)?;
                b.push(&ids[..31], 0, [10, 0], true)?;
                let logits = stream.clone_dtoh(&model.packed(&b)?.unwrap())?;
                stream.synchronize()?;
                for (n, row) in [17, 33, 31]
                    .into_iter()
                    .zip(logits.as_chunks::<151936>().0.iter())
                {
                    common::compare_logits(&data, &format!("length_{n}"), row, 0.35, 0.03);
                }
                if let Some(prev) = baseline.take() {
                    assert_eq!(logits, prev);
                }
                baseline = Some(logits);
            }
            if options.fused {
                let bytes = fs::read(path.join(format!("decode-{size}.safetensors")))?;
                let reference = SafeTensors::deserialize(&bytes)?;
                let ends: Vec<usize> = serde_json::from_value(fixture["boundaries"].clone())?;
                let mut start = 0;
                for end in ends {
                    b.clear();
                    b.push(
                        &ids[start..end],
                        start,
                        0..end.div_ceil(crate::model::cache::BLOCK) as u32,
                        true,
                    )?;
                    let logits = stream.clone_dtoh(&model.packed(&b)?.unwrap())?;
                    stream.synchronize()?;
                    common::compare_logits(
                        &reference,
                        &format!("cached_{end}"),
                        &logits,
                        0.55,
                        0.025,
                    );
                    start = end;
                }
                let w = &model.workspace;
                for i in [0, model.layers.len() / 2, model.layers.len() - 1] {
                    let crate::cuda::LayerKv::Fp16 { k, v } = &w.cache[i] else {
                        panic!("expected FP16")
                    };
                    for (kind, buf) in [("k", k), ("v", v)] {
                        let data = stream.clone_dtoh(&buf.slice(w.layout.range(0, ids.len())?))?;
                        stream.synchronize()?;
                        common::compare(
                            &reference,
                            &format!("{kind}_{i}"),
                            &data,
                            ids.len(),
                            0.15,
                            0.015,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn stage_fixture(layers: Range<usize>) -> Stage {
    Stage {
        layers,
        context: 256,
        capacities: (4, 8),
        pages: 16,
        options: ExecutionOptions::optimized(),
    }
}

#[test]
fn stage_ownership_rejects_gaps_and_invalid_capacities() {
    let c = Config::parse(include_bytes!("../../../tests/fixtures/3B.json")).unwrap();
    for range in [0..0, 36..36, 0..36, 1..35, 2..37, 0..37] {
        assert!(Qwen2::stage_required(&c, &stage_fixture(range)).is_err());
    }
    let mut s = stage_fixture(0..1);
    s.pages = 0;
    assert!(Qwen2::stage_required(&c, &s).is_err());
    s.pages = 1;
    s.capacities = (4, 257);
    assert!(Qwen2::stage_required(&c, &s).is_err());
}

#[test]
fn stage_budget_counts_tied_head_once_and_only_local_kv() {
    let c = Config::parse(include_bytes!("../../../tests/fixtures/3B.json")).unwrap();
    for split in [1, 17, 35] {
        let mut first = stage_fixture(0..split);
        let mut last = stage_fixture(split..c.layers());
        assert_eq!(
            first.weight_bytes(&c).unwrap() + last.weight_bytes(&c).unwrap(),
            6_171_877_376
        );
        for s in [&mut first, &mut last] {
            let base = Qwen2::stage_required(&c, s).unwrap();
            s.pages += 1;
            let delta = Qwen2::stage_required(&c, s).unwrap() - base;
            assert_eq!(delta, (s.layers.len() * 4 * 256 * 16) as u64);
        }
        // Extra score rows add one gather index on each GPU. Only the
        // embedding owner allocates logit and sampler rows.
        let a = Qwen2::stage_required(&c, &first).unwrap();
        let b = Qwen2::stage_required(&c, &last).unwrap();
        first.capacities.1 += 1;
        last.capacities.1 += 1;
        assert_eq!(Qwen2::stage_required(&c, &last).unwrap() - b, 4);
        let sampler = |n| crate::cuda::Sampler::bytes(c.vocab_size(), n, first.context);
        assert_eq!(
            Qwen2::stage_required(&c, &first).unwrap() - a,
            4 + 2 * c.vocab_size() as u64 + sampler(9) - sampler(8)
        );
    }
}

/// Isolate partition math from the inter-device transport. Both partitions
/// use the same stream so every FP16 result should be bit-identical.
#[test]
#[ignore = "requires T4 and the 0.5B Qwen checkpoint"]
fn stage_forward_parity() -> Result<(), Box<dyn Error>> {
    use crate::{batch::Batch, cuda::Graphs, engine::ExecutionMetrics};

    let owner = Cuda::new(0)?;
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("0.5B");
    let c = Config::load(&dir)?;
    let mut prefill = Batch::default();
    prefill.push(&[7; 16], 0, [3], false)?;
    prefill.push(&[5, 4], 0, [1], false)?;
    let mut decode = Batch::default();
    decode.push(&[20], 16, [3, 2], true)?;
    decode.push(&[21], 2, [1], true)?;
    let mut verify = Batch::default();
    verify.verify(&[16, 17, 18], 3, [1])?;
    verify.push(&[9, 3], 17, [3, 2], true)?;
    for options in [ExecutionOptions::default(), ExecutionOptions::optimized()] {
        let (gpu, lease) = owner.acquire(options.graphs)?;
        let s = gpu.stream();
        let spec = |layers| Stage {
            options,
            ..stage_fixture(layers)
        };
        let a = spec(0..1);
        let b = spec(1..c.layers());
        assert_eq!(
            Checkpoint::open(&dir, &c)?.weight_bytes(),
            a.weight_bytes(&c)? + b.weight_bytes(&c)?
        );
        let (mut full, _) = Qwen2::pooled(
            gpu,
            &dir,
            c.clone(),
            a.context,
            a.capacities,
            Some(a.pages),
            options,
        )?;
        let mut first = Qwen2::stage(gpu, &dir, c.clone(), &a)?;
        let mut last = Qwen2::stage(gpu, &dir, c.clone(), &b)?;
        assert!(last.head.is_none());
        assert_eq!(first.workspace.cache.len(), 1);
        assert_eq!(last.workspace.cache.len(), c.layers() - 1);
        assert!(first.stage_input(1).is_err());
        assert!(last.stage_output(1).is_err());
        assert!(last.stage_input(257).is_err());
        assert!(first.return_rows(a.capacities.1 + 1).is_err());
        assert!(first.project(0).is_err());
        let mut ag = Graphs::default();
        let mut bg = Graphs::default();
        if lease.is_some() {
            for (model, graphs) in [(&mut first, &mut ag), (&mut last, &mut bg)] {
                graphs.capture(
                    gpu,
                    model,
                    2,
                    a.context,
                    a.pages,
                    &mut ExecutionMetrics::default(),
                )?;
            }
        }

        let timeline = Timeline::default();
        for batch in [&prefill, &decode, &verify] {
            let rows = batch.ids.len();
            let expected = full.packed(batch)?;
            let activations = first.forward_stage(batch, &timeline, ag.find(batch))?;
            let outgoing = s.clone_dtoh(&activations)?;
            s.memcpy_dtod(&activations, &mut last.stage_input(rows)?)?;
            let selected = last.finish_stage(batch, &timeline, bg.find(batch))?;
            assert_eq!(selected.is_none(), expected.is_none());
            if let (Some(selected), Some(expected)) = (selected, expected) {
                let scores = batch.scores.len();
                assert_eq!(selected.len(), scores * c.hidden_size());
                s.memcpy_dtod(&selected, &mut first.return_rows(scores)?)?;
                let output = s.clone_dtoh(&first.project(scores)?)?;
                let reference = s.clone_dtoh(&expected)?;
                let saved = s.clone_dtoh(&first.stage_output(rows)?)?;
                s.synchronize()?;
                assert!(output.iter().all(|x| x.is_finite()));
                assert_eq!(output.len(), reference.len());
                assert!(
                    output
                        .iter()
                        .zip(reference)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                assert_eq!(outgoing, saved, "projection changed outgoing activations");
            }
        }
        s.synchronize()?;
    }
    Ok(())
}

#[test]
fn mixed_fuses_qkv_without_allocating_a_double_gate_up_buffer() {
    let c = Config::parse(include_bytes!("../../../tests/fixtures/3B.json")).unwrap();
    let options = ExecutionOptions {
        precision: WeightPrecision::Mixed,
        ..ExecutionOptions::optimized()
    };
    let fused = Qwen2::pooled_layout(&c, 256, options).unwrap();
    let split = Qwen2::pooled_layout(
        &c,
        256,
        ExecutionOptions {
            fused: false,
            ..options
        },
    )
    .unwrap();
    assert!(fused.fused);
    assert_eq!(fused.scratch, c.hidden_size() * c.intermediate_size());
    assert_eq!(fused.bytes(), split.bytes());
}

#[test]
#[ignore = "requires T4, pinned snapshots and Phase 8 Transformers references"]
fn phase8_quality_layers() -> Result<(), Box<dyn Error>> {
    quality_layers(
        "VULK_REFERENCE",
        &["0.5B", "3B", "SmolLM2"],
        &["fp16", "int8", "int4"],
    )
}

#[test]
#[ignore = "requires T4, packed Qwen 3B and mixed Transformers references"]
fn phase81_mixed_quality_layers() -> Result<(), Box<dyn Error>> {
    quality_layers("VULK_MIXED_REFERENCE", &["3B"], &["mixed"])
}

fn quality_layers(
    reference: &str,
    sizes: &[&str],
    precisions: &[&str],
) -> Result<(), Box<dyn Error>> {
    use crate::{
        batch::Batch,
        engine::ExecutionMetrics,
        model::{Tokenizer, cache::BLOCK},
    };
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let root = PathBuf::from(std::env::var(reference)?);
    let models = PathBuf::from(std::env::var("VULK_MODELS")?);
    for &size in sizes {
        let dir = models.join(size);
        let config = Config::load(&dir)?;
        let tokenizer = Tokenizer::load(&dir, &config)?;
        let q: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join(format!("quality-{size}.json")))?)?;
        let ids: Vec<u32> = serde_json::from_value(q["input"]["ids"].clone())?;
        assert_eq!(tokenizer.encode(q["input"]["text"].as_str().unwrap())?, ids);
        for &precision in precisions {
            let selected = if precision == "mixed" {
                WeightPrecision::Mixed
            } else {
                precision::selected(size, precision)?.parse()?
            };
            let mut model = Qwen2::load_with_precision(&gpu, &dir, selected)?;
            let bytes = fs::read(root.join(format!("quality-{size}-{precision}.safetensors")))?;
            let data = SafeTensors::deserialize(&bytes)?;
            println!("{size} {precision} reference parity");
            let mut observed = Vec::new();
            model.execute(&ids, 0, true, |name, view| {
                let (rows, abs, rel) = match name {
                    // Eager attention rounds scores and probabilities separately.
                    // Scale-sensitive intermediate limits are calibrated on T4.
                    "layer" => (ids.len(), 0.0625, 0.012),
                    "final" if selected == WeightPrecision::Fp16 => (1, 0.35, 0.006),
                    "final" => (1, 0.625, 0.0075),
                    _ => return,
                };
                let actual = stream.clone_dtoh(&view).unwrap();
                stream.synchronize().unwrap();
                common::compare(&data, name, &actual, rows, abs, rel);
                observed.push(name.to_owned());
            })?;
            assert_eq!(observed, ["layer", "final"]);
            let greedy: Vec<u32> = serde_json::from_value(q["greedy"][precision].clone())?;
            assert!((1..=8).contains(&greedy.len()));
            let check = |i: usize, logits: &[f16]| {
                assert_eq!(logits.len(), config.vocab_size());
                let name = format!("step_{i}");
                let reference = common::compare(&data, &name, logits, 1, 0.35, 0.03);
                let top =
                    (0..logits.len()).fold(0, |a, b| if logits[b] > logits[a] { b } else { a });
                let want = greedy[i] as usize;
                assert!(reference.iter().all(|&v| v <= reference[want]));
                assert_eq!(top, want, "{size} {precision} greedy step {i}");
            };
            let input = [ids.as_slice(), &greedy].concat();
            for i in 0..greedy.len() {
                let logits = stream.clone_dtoh(model.forward(&input[..ids.len() + i])?)?;
                stream.synchronize()?;
                check(i, &logits);
            }
            drop(model);
            println!(
                "{size} {precision} {} greedy decisions matched",
                greedy.len()
            );
            if !selected.is_prepacked() {
                continue;
            }

            println!("{size} {selected} optimized prefill and decode");
            let options = ExecutionOptions {
                precision: selected,
                ..ExecutionOptions::optimized()
            };
            let (mut model, _) = Qwen2::pooled(
                &gpu,
                &dir,
                config.clone(),
                input.len(),
                (1, 1),
                None,
                options,
            )?;
            let mut stats = ExecutionMetrics::default();
            model.count_projections(1, &mut stats);
            let per_layer = if selected == WeightPrecision::Mixed {
                5
            } else {
                4
            };
            assert_eq!(
                stats.quantized_projections,
                per_layer * config.layers() as u64
            );
            assert_eq!(stats.projection_fallbacks, 0);
            let mut batch = Batch::default();
            let mut start = 0;
            for i in 0..greedy.len() {
                let end = ids.len() + i;
                batch.clear();
                batch.push(
                    &input[start..end],
                    start,
                    0..end.div_ceil(BLOCK) as u32,
                    true,
                )?;
                let logits = stream.clone_dtoh(&model.packed(&batch)?.unwrap())?;
                stream.synchronize()?;
                check(i, &logits);
                start = end;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires T4 and long_context.py fixtures"]
fn phase9_long_context() -> Result<(), Box<dyn Error>> {
    let kv_precision = std::env::var("VULK_KV_PRECISION")
        .unwrap_or_else(|_| "fp16".to_owned())
        .parse()?;
    check_contexts(kv_precision, None)
}

#[test]
#[ignore = "T4, Phase 8.1 calibrated weights and long_context.py fixtures"]
fn phase9_combined_precision() -> Result<(), Box<dyn Error>> {
    use crate::model::KvPrecision;
    for weight in [
        "fp16",
        "packed-int8-g32",
        "packed-int4-g32",
        "mixed-int4-int8",
    ] {
        for kv in [KvPrecision::Fp16, KvPrecision::Int8] {
            check_contexts(kv, Some(weight.parse()?))?;
        }
    }
    Ok(())
}

// Compare implementations at every boundary, or measure combined drift
// against a single, uncompressed oracle through the default window.
fn check_contexts(
    kv_precision: crate::model::KvPrecision,
    combined: Option<WeightPrecision>,
) -> Result<(), Box<dyn Error>> {
    use crate::{batch::Batch, model::cache::BLOCK};
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let fixtures = PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let suffix = if combined.is_none() && kv_precision != crate::model::KvPrecision::Fp16 {
        format!("{kv_precision}-")
    } else {
        String::new()
    };
    let mut checked = 0;
    let mut misses = Vec::new();
    for (size, capacity) in [("SmolLM2", 8192), ("0.5B", 32768), ("3B", 32768)] {
        if combined == Some(WeightPrecision::Mixed) && size != "3B" {
            continue;
        }
        if combined.is_none() && std::env::var("VULK_LONG_MODEL").is_ok_and(|s| s != size) {
            continue;
        }
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        checked += 1;
        let bytes = fs::read(fixtures.join(format!("long-{suffix}{size}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let input = data.tensor("ids")?;
        assert_eq!(input.dtype(), safetensors::Dtype::I64);
        assert_eq!(input.shape(), [capacity]);
        let ids = input
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&x| u32::try_from(i64::from_le_bytes(x)))
            .collect::<Result<Vec<_>, _>>()?;
        let options = ExecutionOptions {
            precision: combined.unwrap_or(WeightPrecision::Fp16),
            kv_precision,
            ..ExecutionOptions::optimized()
        };
        let limit = if combined.is_some() { 4096 } else { capacity };
        let cfg = Config::load(&dir)?;
        let pages = capacity.div_ceil(BLOCK) as u32;
        let (mut model, count) =
            Qwen2::pooled(&gpu, &dir, cfg, capacity, (1, 1), Some(pages), options)?;
        assert_eq!(count, pages);
        let mut b = Batch::new(capacity);
        let mut start = 0;
        println!(
            "{size} shuffled physical pages, workspace {} bytes",
            model.workspace_bytes
        );
        for boundary in [16usize, 128, 256, 4096, 8192, 16384, 32768] {
            for end in boundary - 1..=(boundary + 1).min(limit) {
                while start < end {
                    let stop = (start + 128).min(end);
                    b.clear();
                    b.push(
                        &ids[start..stop],
                        start,
                        (0..stop.div_ceil(BLOCK) as u32).map(|i| (i * 17 + 7) % pages),
                        stop == end,
                    )?;
                    let time = std::time::Instant::now();
                    let result = model.packed(&b)?;
                    if stop == end {
                        let logits = stream.clone_dtoh(&result.unwrap())?;
                        stream.synchronize()?;
                        println!(
                            "{size} end={end} rows={} elapsed={:?}",
                            stop - start,
                            time.elapsed()
                        );
                        let (reference, peak, relative) =
                            common::measure(&data, &format!("logits_{end}"), &logits, 1);
                        if let Some(weight) = combined {
                            let agree = common::top(&reference) == common::top(&logits);
                            println!(
                                "combined {size} {weight} {kv_precision} {end} {peak} {relative} {agree}"
                            );
                        } else {
                            println!("boundary,{size},{kv_precision},{end},{peak},{relative}");
                            if peak > 0.55 || relative > 0.025 {
                                misses.push((size, end, peak, relative));
                            }
                        }
                    } else {
                        assert!(result.is_none());
                    }
                    start = stop;
                }
            }
        }
        assert_eq!(start, limit);
        b.clear();
        assert!(b.push(&[1], capacity, 0..pages, true).is_err());
    }
    assert!(checked > 0, "unknown long-context model");
    assert!(misses.is_empty(), "logit parity misses {misses:?}");
    Ok(())
}

mod quality;

mod decode_profile;
