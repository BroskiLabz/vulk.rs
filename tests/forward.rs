//! End-to-end prefill with real checkpoints and independently generated HF logits.
#![cfg(feature = "cuda")]
use half::f16;
use safetensors::SafeTensors;
mod common;
use serde::Deserialize;
use std::{error::Error, fs, path::PathBuf, time::Instant};
use vulk::{
    cuda::Cuda,
    model::{Config, Qwen2, Tokenizer},
};

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    greedy: Vec<u32>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn top(scores: &[f32]) -> usize {
    (1..scores.len()).fold(0, |best, i| if scores[i] > scores[best] { i } else { best })
}

fn compare(name: &str, data: &SafeTensors<'_>, logits: &[f16]) -> u32 {
    assert_eq!(logits.len(), 151936);
    let reference = common::compare(data, name, logits, 1, 0.35, 0.03);
    let actual: Vec<_> = logits.iter().map(|v| v.to_f32()).collect();
    let best = top(&actual);
    assert_eq!(best, top(&reference), "{name} top token");
    best as u32
}

#[test]
#[ignore = "requires a T4, both pinned models and forward references"]
fn full_prefill() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let free = || -> Result<usize, Box<dyn Error>> {
        stream.synchronize()?;
        Ok(stream.context().mem_get_info()?.0)
    };
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let path = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let tokenizer = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let fixture: Fixture =
            serde_json::from_slice(&fs::read(path.join(format!("{size}.json")))?)?;
        let data = fs::read(path.join(format!("forward-{size}.safetensors")))?;
        let reference = SafeTensors::deserialize(&data)?;
        let before = free()?;
        let start = Instant::now();
        let mut model = Qwen2::load(&gpu, &dir)?;
        let loaded = free()?;
        println!(
            "{size} load={:?} resident={} MiB",
            start.elapsed(),
            before.saturating_sub(loaded) >> 20
        );
        for invalid in [&[][..], &[151936], &[u32::MAX], &[0; 257]] {
            assert!(model.forward(invalid).is_err());
        }
        let mut run = |ids: &[u32]| -> Result<_, Box<dyn Error>> {
            let result = stream.clone_dtoh(model.forward(ids)?)?;
            stream.synchronize()?;
            Ok(result)
        };
        let input = tokenizer.encode(&fixture.cases[0].text)?;
        assert_eq!(input, fixture.cases[0].ids);
        let ids = &input;
        let first = run(ids)?;
        let token = compare("logits", &reference, &first);
        assert_eq!(token, fixture.greedy[0]);
        assert_eq!(tokenizer.decode(&[token])?, "6");
        for (i, case) in fixture.cases.iter().enumerate().skip(1) {
            let input = tokenizer.encode(&case.text)?;
            assert_eq!(input, case.ids);
            compare(&format!("case_{i}"), &reference, &run(&input)?);
        }
        let long: Vec<_> = ids.iter().copied().cycle().take(256).collect();
        for n in [1, 15, 16, 17, 31, 32, 33, 100, 256] {
            compare(&format!("length_{n}"), &reference, &run(&long[..n])?);
        }
        assert!(run(&[21; 33])?.iter().all(|v| v.is_finite()));
        assert_eq!(run(ids)?, first);
        let warm = free()?;
        const RUNS: u32 = 5;
        let start = Instant::now();
        for _ in 0..RUNS {
            model.forward(&long)?;
        }
        stream.synchronize()?;
        let ms = start.elapsed().as_secs_f64() * 1000. / f64::from(RUNS);
        let after = free()?;
        println!(
            "{size} warm={} MiB 256 tokens {ms:.2} ms {:.1} tok/s",
            before.saturating_sub(warm) >> 20,
            256000. / ms
        );
        assert!(after + (2 << 20) >= warm);
        drop(model);
        assert!(free()? + (64 << 20) >= before);
    }
    Ok(())
}
