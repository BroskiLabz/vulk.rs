#![cfg(feature = "cuda")]
use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig},
    generation::Finish,
    model::{Config, Message, Tokenizer},
    sampling::GenerationConfig,
};

fn config(seed: u64) -> GenerationConfig {
    GenerationConfig {
        temperature: 0.8,
        top_k: Some(40),
        top_p: 0.9,
        repetition_penalty: 1.1,
        frequency_penalty: 0.1,
        presence_penalty: 0.05,
        seed: Some(seed),
        max_new_tokens: 12,
        logprobs: true,
        top_logprobs: 3,
        ..Default::default()
    }
}
fn models() -> Result<PathBuf, Box<dyn Error>> {
    Ok(std::env::var("VULK_MODELS")?.into())
}

#[test]
#[ignore = "opt-in sustained T4 exercise"]
fn serving_soak() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let model = std::env::var("VULK_SOAK_MODEL").unwrap_or_else(|_| "0.5B".into());
    let pages = std::env::var("VULK_SOAK_PAGES")
        .unwrap_or_else(|_| "32".into())
        .parse::<u32>()?;
    let dir = models()?.join(&model);
    let mut e = Engine::load_with(
        &gpu,
        &dir,
        EngineConfig {
            max_active: 8,
            pages: Some(pages),
            ..Default::default()
        },
        vulk::engine::ExecutionOptions::optimized(),
    )?;
    let c = e.client();
    let duration = Duration::from_secs(
        std::env::var("VULK_SOAK_SECONDS")
            .unwrap_or_else(|_| "1800".to_string())
            .parse()?,
    );
    let free = || gpu.stream().context().mem_get_info().unwrap().0;
    let start = Instant::now();
    let mut next = 0;
    let mut rounds = 0;
    let mut baseline = None;
    let mut low = usize::MAX;
    while start.elapsed() < duration || rounds < 3 {
        let mut streams = Vec::new();
        for i in 0..8 {
            let mut cfg = config(rounds * 8 + i);
            if i % 3 == 0 {
                cfg = GenerationConfig {
                    max_new_tokens: 12,
                    ..Default::default()
                };
            }
            if i == 5 {
                cfg.top_k = None;
            }
            let mut ids = vec![100 + (rounds % 100) as u32; 39];
            ids.push(i as u32);
            streams.push(c.submit_ids_with(ids, cfg, Some(4))?);
        }
        while e.step()? {}
        for s in streams {
            let g = s.result.try_recv()??;
            assert!(matches!(g.finish, Finish::Length | Finish::Eos));
            assert_eq!(
                s.text.try_iter().map(|v| v.len()).sum::<usize>(),
                g.request.visible_bytes()
            );
        }
        let m = e.metrics();
        assert_eq!(m.pages.live + m.pages.reserved + m.waiting, 0);
        assert_eq!(m.pages.idle + m.pages.free, pages as usize);
        rounds += 1;
        if rounds >= 3 {
            let now = free();
            let base = *baseline.get_or_insert(now);
            low = low.min(now);
            assert!(
                now + (16 << 20) >= base,
                "device memory drift: {base} -> {now}"
            );
            if start.elapsed().as_secs() >= next {
                println!(
                    "elapsed {:?} rounds {rounds}, IDs {}, free {now} minimum {low}",
                    start.elapsed(),
                    m.committed
                );
                next += 60;
            }
        }
    }
    let stats = e.metrics();
    assert!(stats.execution.graph_replays > 0 && stats.execution.overlapped > 0);
    assert_eq!(stats.completed, rounds * 8);
    assert_eq!(stats.cancelled + stats.failed + stats.rejected, 0);
    println!(
        "{model} pages {pages} preemptions {} IDs {} {:?}",
        stats.preemptions, stats.committed, stats.execution
    );
    println!(
        "elapsed {:?} rounds {rounds} free at warmup {baseline:?} minimum {low} final {}",
        start.elapsed(),
        free()
    );
    Ok(())
}

#[test]
#[ignore = "requires both pinned models on T4"]
fn mixed_sampling_and_replay() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = models()?.join(size);
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let mut e = Engine::load(
            &gpu,
            &dir,
            EngineConfig {
                pages: Some(6),
                prefill_chunk: 16,
                ..Default::default()
            },
        )?;
        let c = e.client();
        let text = "Count from 1 to 10, separated by commas.";
        let messages = [Message::User(text.into())];
        let ids = tok.encode(&vulk::model::render_chat(&messages)?)?;
        assert_eq!(ids.len(), 42);
        let run =
            |engine: &mut Engine<'_>, options: GenerationConfig| -> Result<_, Box<dyn Error>> {
                let r = c.submit_with(&messages, options)?;
                while engine.step()? {}
                Ok((r.result.try_recv()??, r.text.try_iter().collect::<String>()))
            };
        let (single, _) = run(&mut e, config(17))?;
        let a = c.submit(&messages, 12)?;
        let b = c.submit_with(&messages, config(17))?;
        while e.step()? {}
        let r = b.result.try_recv()??;
        assert_eq!(r.logprobs.len(), r.request.output().len());
        assert_eq!(r.request.output(), single.request.output());
        for (score, &id) in r.logprobs.iter().zip(r.request.output()) {
            assert_eq!(id, score.id);
            assert!(score.logprob.is_finite() && score.logprob <= 0. && score.top.len() <= 3);
        }
        let greedy = a.result.try_recv()??;
        assert_eq!(
            greedy.request.output(),
            [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220]
        );
        let (stopped, s) = run(
            &mut e,
            GenerationConfig {
                stop: vec![", 2".into()],
                max_new_tokens: 12,
                ..Default::default()
            },
        )?;
        assert_eq!(stopped.finish, Finish::Stop);
        assert_eq!(s, "1");
        assert!(e.metrics().preemptions > 0);
        assert_eq!(e.metrics().pages.free, 6);
    }
    Ok(())
}

#[test]
#[ignore = "opt-in concurrent sampling benchmark"]
fn sampling_latency() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = models()?.join(size);
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let ids = tok.encode(&vulk::model::render_chat(&[Message::User(
            "Count from 1 to 10, separated by commas.".into(),
        )])?)?;
        let mut engine = Engine::load(&gpu, &dir, EngineConfig::default())?;
        let c = engine.client();
        let greedy = GenerationConfig {
            max_new_tokens: 12,
            ..Default::default()
        };
        let temp = GenerationConfig {
            temperature: 0.8,
            seed: Some(9),
            ..greedy.clone()
        };
        let top = GenerationConfig {
            top_k: Some(40),
            ..temp.clone()
        };
        let modes = [
            ("greedy", greedy.clone()),
            ("temperature", temp.clone()),
            ("top_k", top.clone()),
            (
                "top_p",
                GenerationConfig {
                    top_p: 0.9,
                    ..temp.clone()
                },
            ),
            (
                "top_k_p",
                GenerationConfig {
                    top_p: 0.9,
                    ..top.clone()
                },
            ),
            (
                "penalty",
                GenerationConfig {
                    repetition_penalty: 1.1,
                    frequency_penalty: 0.1,
                    presence_penalty: 0.2,
                    ..greedy.clone()
                },
            ),
            (
                "scores",
                GenerationConfig {
                    logprobs: true,
                    top_logprobs: 5,
                    ..top
                },
            ),
            ("mixed", config(10)),
        ];
        let warm = c.submit_ids_with(ids.clone(), temp, None)?;
        while engine.step()? {}
        warm.result.try_recv()??;
        for (name, cfg) in &modes {
            for count in [1, 2, 4, 8, 16, 32] {
                let before = engine.metrics();
                let start = Instant::now();
                let streams = (0..count)
                    .map(|i| {
                        let mut options = if *name == "mixed" {
                            modes[i % modes.len()].1.clone()
                        } else {
                            cfg.clone()
                        };
                        options.seed = Some(i as u64);
                        c.submit_ids_with(ids.clone(), options, None)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut first = vec![None; count];
                let mut last = vec![None; count];
                let mut gaps = Vec::new();
                while engine.step()? {
                    for (i, stream) in streams.iter().enumerate() {
                        for _ in stream.text.try_iter() {
                            let time = start.elapsed();
                            first[i].get_or_insert(time);
                            if let Some(prev) = last[i].replace(time) {
                                gaps.push(time - prev);
                            }
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let mut committed = 0;
                for r in streams {
                    let g = r.result.try_recv()??;
                    assert!(matches!(g.finish, Finish::Length | Finish::Eos));
                    committed += g.request.output().len();
                }
                let after = engine.metrics();
                assert_eq!(after.committed - before.committed, committed as u64);
                assert_eq!(
                    after.failed
                        + after.cancelled
                        + after.rejected
                        + after.pages.live as u64
                        + after.pages.reserved as u64,
                    0
                );
                let percentile = |mut values: Vec<Duration>| {
                    values.sort_unstable();
                    values
                        .get((values.len() * 95).div_ceil(100).saturating_sub(1))
                        .copied()
                };
                let missing = first.iter().filter(|v| v.is_none()).count();
                println!(
                    "{size} {name} n={count} {:.1} IDs/s first95={:?} gap95={:?} no_text={missing}",
                    committed as f64 / elapsed,
                    percentile(first.into_iter().flatten().collect()),
                    percentile(gaps)
                );
            }
        }
    }
    Ok(())
}
