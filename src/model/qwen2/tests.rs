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
            let logits = stream.clone_dtoh(&w.logits)?;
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
                for buf in [&layer.k, &layer.v] {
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
                    for (kind, buf) in [("k", &w.cache[i].k), ("v", &w.cache[i].v)] {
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
