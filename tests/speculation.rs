#![cfg(feature = "cuda")]
use std::{error::Error, path::PathBuf, time::Instant};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions, SpeculationConfig},
    model::{Config, Message, Tokenizer, render_chat},
    sampling::GenerationConfig,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn prompt(dir: &std::path::Path) -> Result<Vec<u32>> {
    let tokenizer = Tokenizer::load(dir, &Config::load(dir)?)?;
    Ok(tokenizer.encode(&render_chat(&[Message::User(
        "Repeat exactly 16 times: red green blue red green blue red green blue".into(),
    )])?)?)
}

#[test]
#[ignore = "requires both T4 checkpoints"]
fn history_parity() -> Result<()> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir)?;
        let mut expected = None;
        for width in [0, 1, 2, 4, 8] {
            let cfg = EngineConfig {
                max_active: 4,
                pages: Some(20),
                ..Default::default()
            };
            let spec = if width == 0 {
                SpeculationConfig::Off
            } else {
                SpeculationConfig::History { width }
            };
            let mut e =
                Engine::load_speculative(&gpu, &dir, cfg, ExecutionOptions::optimized(), spec)?;
            let mut result = Vec::new();
            for n in [1, 3] {
                let mut requests = Vec::new();
                for i in 0..n {
                    let config = GenerationConfig {
                        max_new_tokens: 48 - i,
                        logprobs: true,
                        top_logprobs: 3,
                        ..Default::default()
                    };
                    requests.push(e.submit_ids_with(ids.clone(), config, None)?);
                }
                while e.step()? {}
                for r in requests {
                    let g = r.result.try_recv()??;
                    assert_eq!(g.logprobs.len(), g.request.output().len());
                    for (id, score) in g.request.output().iter().zip(g.logprobs) {
                        assert_eq!(*id, score.id);
                        assert!(score.logprob <= 0.);
                    }
                    assert_eq!(
                        g.request.valid_kv() + 1,
                        ids.len() + g.request.output().len()
                    );
                    result.push((
                        g.request.output().to_vec(),
                        r.text.try_iter().collect::<String>(),
                    ));
                }
            }
            let m = e.metrics();
            println!(
                "{size} width {width} steps {} committed {} {:?}",
                m.steps, m.committed, m.speculation
            );
            assert_eq!(m.pages.free, 20);
            if width > 0 {
                assert!(m.speculation.proposed > 0);
                assert_eq!(
                    m.speculation.proposed + m.speculation.terminal_accepts,
                    m.speculation.accepted + m.speculation.rolled_back
                );
                assert_eq!(m.committed, m.scored - m.speculation.rolled_back);
                assert_eq!(expected.as_ref(), Some(&result));
            } else {
                expected = Some(result);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires both T4 checkpoints"]
fn draft_parity() -> Result<()> {
    let gpu = Cuda::new(0)?;
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let dir = root.join("3B");
    let ids = prompt(&dir)?;
    let cfg = EngineConfig {
        max_active: 4,
        context: 512,
        pages: Some(32),
        ..Default::default()
    };
    let mut expected = None;
    let mut corrections = 0;
    for width in [0, 1, 2, 4, 8] {
        let spec = if width == 0 {
            SpeculationConfig::Off
        } else {
            SpeculationConfig::Model {
                width,
                model: root.join("0.5B"),
            }
        };
        let mut engine =
            Engine::load_speculative(&gpu, &dir, cfg, ExecutionOptions::optimized(), spec)?;
        let mut sampled = None;
        for round in 0..3 {
            let mut jobs = Vec::new();
            for i in 0..3 {
                let mut config = GenerationConfig {
                    max_new_tokens: 32 + i,
                    logprobs: true,
                    top_logprobs: 3,
                    ..Default::default()
                };
                if round > 0 && i != 1 {
                    config.seed = Some(100 + i as u64);
                    config.temperature = 0.85;
                    config.top_k = Some(24);
                    config.top_p = 0.92;
                    config.frequency_penalty = 0.2;
                    config.presence_penalty = 0.1;
                    config.repetition_penalty = 1.05;
                    config.banned_tokens = vec![0, 1];
                }
                jobs.push(engine.submit_ids_with(ids.clone(), config, None)?);
            }
            let start = Instant::now();
            while engine.step()? {}
            let mut outputs = Vec::new();
            for job in jobs {
                let g = job.result.try_recv()??;
                assert_eq!(g.request.output().len(), g.logprobs.len());
                assert_eq!(
                    g.request.valid_kv() + 1,
                    ids.len() + g.request.output().len()
                );
                for (id, score) in g.request.output().iter().zip(g.logprobs) {
                    assert_eq!(*id, score.id);
                    assert!(score.logprob.is_finite() && score.logprob <= 0.);
                }
                outputs.push((
                    g.request.output().to_vec(),
                    job.text.try_iter().collect::<String>(),
                ));
            }
            let oracle = if round == 0 {
                &mut expected
            } else {
                &mut sampled
            };
            if let Some(reference) = oracle {
                assert_eq!(*reference, outputs, "width {width} round {round}");
            } else {
                *oracle = Some(outputs);
            }
            println!(
                "draft width {width} round {round} elapsed {:?} {:?}",
                start.elapsed(),
                engine.metrics().speculation
            );
        }
        let m = engine.metrics();
        assert_eq!(m.pages.free, 32);
        assert_eq!(m.speculation.draft_used, 0);
        if width > 0 {
            assert!(m.speculation.model > 0);
            corrections += m.speculation.corrections;
            assert_eq!(
                m.speculation.proposed + m.speculation.terminal_accepts,
                m.speculation.accepted + m.speculation.rolled_back
            );
            assert_eq!(m.committed, m.scored - m.speculation.rolled_back);
        }
    }
    assert!(corrections > 0);
    Ok(())
}

fn mode(kind: &str, root: &std::path::Path, width: usize) -> SpeculationConfig {
    let model = root.join("0.5B");
    match kind {
        "off" => SpeculationConfig::Off,
        "history" => SpeculationConfig::History { width },
        "model" | "pressure" => SpeculationConfig::Model { width, model },
        "auto" => SpeculationConfig::Auto {
            width,
            model: Some(model),
        },
        _ => panic!("unknown mode {kind}"),
    }
}

#[test]
#[ignore = "requires T4, duration set by VULK_SPEC_SECONDS"]
fn speculation_soak() -> Result<()> {
    let seconds = std::env::var("VULK_SPEC_SECONDS")?.parse::<u64>()?;
    let size = std::env::var("VULK_SPEC_TARGET")?;
    let kind = std::env::var("VULK_SPEC_MODE")?;
    let gpu = Cuda::new(0)?;
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let dir = root.join(&size);
    let pressure = kind == "pressure";
    let pages = if pressure { 6 } else { 128 };
    let cfg = EngineConfig {
        pages: Some(pages),
        max_active: 8,
        context: 512,
        prefill_chunk: 32,
        ..Default::default()
    };
    let mut engine = Engine::load_speculative(
        &gpu,
        &dir,
        cfg,
        ExecutionOptions::optimized(),
        mode(&kind, &root, 4),
    )?;
    let ids = prompt(&dir)?;
    let start = Instant::now();
    let mut report = 0;
    let mut rounds = 0;
    let mut oracle = None;
    let free = || gpu.stream().context().mem_get_info().map(|m| m.0);
    let mut baseline = None;
    while rounds == 0 || start.elapsed().as_secs() < seconds {
        let count = if pressure {
            8
        } else {
            [1, 2, 4, 8][rounds % 4]
        };
        let mut jobs = Vec::new();
        for i in 0..count {
            let mut c = GenerationConfig {
                max_new_tokens: if pressure { 20 } else { 48 - i },
                ..Default::default()
            };
            if i % 2 == 1 {
                c.temperature = if pressure { 1.8 } else { 0.85 };
                c.top_k = Some(64);
                c.top_p = 0.9;
                c.frequency_penalty = 0.2;
                c.seed = Some((rounds + i) as u64);
                c.logprobs = true;
                c.top_logprobs = 2;
            }
            let mut input = ids.clone();
            if pressure {
                input.resize(40, 198);
            }
            jobs.push(engine.submit_ids_with(input, c, None)?);
        }
        for step in 0.. {
            if !engine.step()? {
                break;
            }
            assert!(step < 2048);
            if step == 3 && count == 8 {
                jobs[7].cancel();
            }
        }
        for (i, job) in jobs.into_iter().enumerate() {
            let g = job.result.try_recv()??;
            if i == 7 {
                continue;
            }
            let text = job.text.try_iter().collect::<String>();
            let tokens = g.request.output();
            assert!(!tokens.is_empty());
            if i == 0 {
                let output = (tokens.to_vec(), text);
                assert_eq!(&output, oracle.get_or_insert_with(|| output.clone()));
            } else if i % 2 == 1 {
                assert_eq!(g.logprobs.len(), tokens.len());
            }
        }
        let m = engine.metrics();
        assert_eq!(m.pages.free, pages as usize);
        assert_eq!(
            m.pages.reserved + m.pages.live + m.speculation.draft_used,
            0
        );
        assert_eq!(m.failed + m.invalid_rows, 0);
        let available = free()?;
        if rounds >= 4 {
            assert!(
                available + (64 << 20) >= *baseline.get_or_insert(available),
                "VRAM growth >64 MiB"
            );
        }
        rounds += 1;
        if start.elapsed().as_secs() >= report {
            println!(
                "{kind} {size} {:?} rounds {rounds} free {available} committed {} preemptions {} cancelled {} {:?}",
                start.elapsed(),
                m.committed,
                m.preemptions,
                m.cancelled,
                m.speculation
            );
            report += 60;
        }
    }
    let m = engine.metrics();
    println!(
        "{kind} {size} {:?} rounds {rounds} committed {} preemptions {} cancelled {} {:?}",
        start.elapsed(),
        m.committed,
        m.preemptions,
        m.cancelled,
        m.speculation
    );
    assert!(m.speculation.proposed > 0);
    if pressure {
        assert!(m.speculation.corrections > 0 && m.preemptions > 0);
    }
    Ok(())
}

#[test]
#[ignore = "paired T4 benchmark, opt in with VULK_BENCH"]
fn speculation_latency() -> Result<()> {
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = root.join(size);
        let tokenizer = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let repeat = tokenizer.encode(&" red green blue".repeat(40))?;
        let chat = prompt(&dir)?;
        let mut long = vec![198; 1024 - chat.len()];
        long.extend(&chat);
        let mut oracle = std::collections::HashMap::new();
        for kind in ["off", "history", "model", "auto"] {
            if size == "0.5B" && kind == "model" {
                continue;
            }
            let mut spec = mode(kind, &root, 4);
            if size == "0.5B" && kind == "auto" {
                spec = SpeculationConfig::Auto {
                    width: 4,
                    model: None,
                };
            }
            let cfg = EngineConfig {
                context: 1536,
                output_capacity: 256,
                ..Default::default()
            };
            let mut e =
                Engine::load_speculative(&gpu, &dir, cfg, ExecutionOptions::optimized(), spec)?;
            for (case, input, limit, loads) in [
                ("repeated", &repeat, 128, &[1, 2, 4, 8, 16, 32][..]),
                ("chat", &chat, 32, &[1, 4, 32][..]),
                ("long", &long, 256, &[1][..]),
            ] {
                for &active in loads {
                    let mut rates = Vec::new();
                    let mut first = Vec::new();
                    let mut gaps = Vec::new();
                    let before = e.metrics().speculation;
                    for trial in 0..=5 {
                        let start = Instant::now();
                        let jobs = (0..active)
                            .map(|_| e.submit_ids(input.clone(), limit))
                            .collect::<std::result::Result<Vec<_>, _>>()?;
                        let mut last = vec![None; active];
                        while e.step()? {
                            let now = start.elapsed();
                            for (i, job) in jobs.iter().enumerate() {
                                if job.text.try_recv().is_ok() && trial > 0 {
                                    if let Some(prev) = last[i].replace(now) {
                                        gaps.push(now - prev);
                                    } else {
                                        first.push(now);
                                    }
                                }
                            }
                        }
                        let elapsed = start.elapsed();
                        let mut n = 0;
                        for job in jobs {
                            let g = job.result.try_recv()??;
                            let ids = g.request.output();
                            assert_eq!(
                                ids,
                                oracle.entry((case, active)).or_insert_with(|| ids.to_vec()),
                                "{size} {case} {kind} active {active}"
                            );
                            n += ids.len();
                        }
                        if trial > 0 {
                            rates.push(n as f64 / elapsed.as_secs_f64());
                        }
                    }
                    rates.sort_by(f64::total_cmp);
                    first.sort_unstable();
                    gaps.sort_unstable();
                    let after = e.metrics();
                    assert_eq!(after.failed + after.cancelled + after.rejected, 0);
                    let d = after.speculation;
                    if kind == "auto" && case == "long" {
                        assert_eq!(d.draft_positions, before.draft_positions);
                    }
                    if kind == "auto" && active >= 8 {
                        assert_eq!(d.proposed, before.proposed);
                    }
                    let p95 = |v: &[std::time::Duration]| {
                        v.get((v.len() * 95).div_ceil(100).saturating_sub(1))
                            .copied()
                            .unwrap_or_default()
                    };
                    println!(
                        "spec {size} {case} {kind} n={active} median={:.2} low={:.2} high={:.2} first={:?} gap={:?} proposed={} accepted={} fallbacks={} drafting={:?} verify={:?}",
                        rates[2],
                        rates[0],
                        rates[4],
                        p95(&first),
                        p95(&gaps),
                        d.proposed - before.proposed,
                        d.accepted - before.accepted,
                        d.fallbacks - before.fallbacks,
                        d.draft_time - before.draft_time,
                        d.verification_time - before.verification_time
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and the pinned tokenizer files"]
fn draft_rejects_token_id_mismatches_before_weights() -> Result<()> {
    use std::fs;
    use vulk::{generation::GenerationError, model::ModelError};
    let gpu = Cuda::new(0)?;
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let source = root.join("0.5B");
    let dir = std::env::temp_dir().join(format!("vulk-incompatible-draft-{}", std::process::id()));
    fs::create_dir(&dir)?;
    for name in ["config.json", "generation_config.json"] {
        fs::copy(source.join(name), dir.join(name))?;
    }
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("tokenizer.json"))?)?;
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let zero = vocab.iter().find(|(_, id)| **id == 0).unwrap().0.clone();
    let one = vocab.iter().find(|(_, id)| **id == 1).unwrap().0.clone();
    vocab.insert(zero, 1.into());
    vocab.insert(one, 0.into());
    fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    let result = Engine::load_speculative(
        &gpu,
        &root.join("3B"),
        EngineConfig::default(),
        ExecutionOptions::optimized(),
        SpeculationConfig::Model {
            width: 4,
            model: dir.clone(),
        },
    );
    fs::remove_dir_all(dir)?;
    assert!(matches!(
        result,
        Err(GenerationError::Model(ModelError::Config(
            "draft tokenizer, vocabulary and EOS IDs must match target"
        )))
    ));
    Ok(())
}
