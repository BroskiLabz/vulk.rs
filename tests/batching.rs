#![cfg(feature = "cuda")]
use serde::Deserialize;
use std::{error::Error, fs, path::PathBuf};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, Response},
    generation::{Finish, GenerationError},
    model::{Config, Message, Tokenizer},
};

#[derive(Deserialize)]
struct Case {
    ids: Vec<u32>,
    messages: Vec<Message>,
    greedy: Vec<u32>,
}
#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
    eos: Vec<u32>,
    long_greedy: [u32; 2],
    tokens: Vec<u32>,
}

fn check(
    stream: &Response,
    case: &Case,
    tok: &Tokenizer,
    eos: &[u32],
) -> Result<(), Box<dyn Error>> {
    let done = stream.result.try_recv()??;
    let stopped = eos.contains(case.greedy.last().unwrap());
    let r = done.request;
    assert_eq!(
        done.finish,
        if stopped { Finish::Eos } else { Finish::Length }
    );
    assert_eq!(r.output(), case.greedy);
    assert_eq!(r.valid_kv(), case.ids.len() + case.greedy.len() - 1);
    let text = stream.text.try_iter().collect::<String>();
    assert_eq!(r.visible_bytes(), text.len());
    assert_eq!(
        text,
        tok.decode(&case.greedy[..case.greedy.len() - usize::from(stopped)])?
    );
    assert!(stream.result.try_recv().is_err());
    Ok(())
}

fn paths(size: &str) -> Result<(PathBuf, Reference), Box<dyn Error>> {
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
    let path = PathBuf::from(std::env::var("VULK_REFERENCE")?).join(format!("decode-{size}.json"));
    Ok((dir, serde_json::from_slice(&fs::read(path)?)?))
}

#[test]
#[ignore = "requires both T4 snapshots and independent Transformers references"]
fn packed_generation() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let (dir, reference) = paths(size)?;
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let cfg = EngineConfig {
            max_active: 8,
            pages: Some(270),
            prefill_chunk: 32,
            ..Default::default()
        };
        let mut engine = Engine::load(&gpu, &dir, cfg)?;
        let cases = &reference.cases;
        let client = engine.client();
        let first = client.submit_scoped(cases[0].ids.clone(), 12, 42)?;
        assert!(engine.step()?);
        assert!(engine.step()?);
        let mut streams = vec![first];
        for case in &cases[1..] {
            streams.push(engine.submit(&case.messages, 12)?);
        }
        let reused = client.submit_scoped(cases[0].ids.clone(), 12, 42)?;
        let cancelled = engine.submit_ids(cases[1].ids.clone(), 12)?;
        assert!(engine.step()?);
        cancelled.cancel();
        while engine.step()? {}
        assert_eq!(cancelled.result.try_recv()??.finish, Finish::Cancelled);
        for (stream, case) in streams.iter().zip(cases) {
            check(stream, case, &tok, &reference.eos)?;
        }
        check(&reused, &cases[0], &tok, &reference.eos)?;
        let stats = engine.metrics();
        assert_eq!(stats.reused_positions, 32);
        assert_eq!(stats.peak_batch, 6);
        assert_eq!(stats.pages.live + stats.pages.reserved, 0);
        assert!(stats.mixed_steps >= 1);
        println!("{size} mixed {} steps {} IDs", stats.steps, stats.committed);
        // A previously cached prompt must also work after its owner exits.
        let exact = client.submit_scoped(cases[0].ids.clone(), 12, 42)?;
        while engine.step()? {}
        check(&exact, &cases[0], &tok, &reference.eos)?;
        assert_eq!(engine.metrics().reused_positions, 64);
        let other = client.submit_scoped(cases[0].ids.clone(), 12, 43)?;
        while engine.step()? {}
        check(&other, &cases[0], &tok, &reference.eos)?;
        assert_eq!(engine.metrics().reused_positions, 64);
        let history = reference.tokens[..42]
            .iter()
            .copied()
            .cycle()
            .take(4094)
            .collect();
        let long = engine.submit_ids(history, 2)?;
        assert!(engine.step()?);
        let short = engine.submit_ids(cases[0].ids.clone(), 12)?;
        while engine.step()? {}
        check(&short, &cases[0], &tok, &reference.eos)?;
        let result = long.result.try_recv()??;
        assert_eq!(result.request.valid_kv(), 4095);
        assert_eq!(result.request.output(), reference.long_greedy);
        println!("{size} packed 4094+2 {:?}", result.request.output());
        drop(engine);

        // Two 42-token prompts fill six pages, then compete for page seven.
        let mut tiny = Engine::load(
            &gpu,
            &dir,
            EngineConfig {
                pages: Some(6),
                ..cfg
            },
        )?;
        let a = tiny.submit_ids(cases[0].ids.clone(), 12)?;
        let b = tiny.submit_ids(cases[0].ids.clone(), 12)?;
        for _ in 0..64 {
            if !tiny.step()? {
                break;
            }
        }
        let stats = tiny.metrics();
        assert!(stats.preemptions > 0 && stats.replayed_positions > 0);
        assert_eq!(stats.pages.free, 6);
        for stream in [&a, &b] {
            check(stream, &cases[0], &tok, &reference.eos)?;
        }
        let client = tiny.client();
        std::thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let job = scope.spawn(move || {
                let response = client.submit_ids(cases[3].ids.clone(), 12).unwrap();
                client.shutdown();
                response
            });
            tiny.run()?;
            let reply = job.join().unwrap();
            check(&reply, &cases[3], &tok, &reference.eos)
        })?;
        assert!(matches!(
            tiny.submit_ids(vec![1], 1),
            Err(GenerationError::Closed)
        ));
    }
    Ok(())
}

/// All 32 requests arrive together, including those waiting outside a fixed cohort.
#[derive(Default)]
struct Burst {
    last: [Option<std::time::Duration>; 32],
    first: Vec<std::time::Duration>,
    gaps: Vec<std::time::Duration>,
}

impl Burst {
    fn visible(&mut self, index: usize, elapsed: std::time::Duration) {
        if let Some(last) = self.last[index].replace(elapsed) {
            self.gaps.push(elapsed - last);
        } else {
            self.first.push(elapsed);
        }
    }
    fn report(mut self, size: &str, mode: &str) {
        assert_eq!(self.first.len(), 32);
        self.first.sort_unstable();
        self.gaps.sort_unstable();
        println!(
            "{size} {mode} p95 first {:?} visible gap {:?}",
            self.first[30],
            self.gaps[(self.gaps.len() * 95).div_ceil(100) - 1]
        );
    }
}

/// Burst, no prefix sharing, same deterministic limits and prompts for each mode.
/// Fixed cohorts refill only after every member finishes.
#[test]
#[ignore = "opt-in T4 generation benchmark"]
fn batching_latency() -> Result<(), Box<dyn Error>> {
    use std::{sync::atomic::AtomicBool, time::Instant};
    use vulk::generation::Generator;
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let (dir, reference) = paths(size)?;
        let case = &reference.cases[0];
        let limits = [1, 4, 8, 12];
        let mut seq = Generator::load(&gpu, &dir, 4096)?;
        let cancel = AtomicBool::new(false);
        let mut generate = |limit| seq.generate_ids(case.ids.clone(), limit, &cancel, |_| Ok(()));
        generate(12)?;
        let start = Instant::now();
        for _ in 0..5 {
            generate(12)?;
        }
        let isolated = start.elapsed().as_secs_f64();
        println!("{size} isolated {:.1} IDs/s", 60. / isolated);
        let mut trace = Burst::default();
        let start = Instant::now();
        for i in 0..32 {
            let n = limits[i % 4];
            let done = seq.generate_ids(case.ids.clone(), n, &cancel, |_| {
                trace.visible(i, start.elapsed());
                Ok(())
            })?;
            assert_eq!(done.request.output(), &case.greedy[..n]);
        }
        let sequential = start.elapsed().as_secs_f64();
        println!("{size} sequential 200 IDs {:.1} IDs/s", 200. / sequential);
        trace.report(size, "sequential");
        drop(seq);
        let cfg = EngineConfig {
            max_active: 8,
            ..Default::default()
        };
        let mut engine = Engine::load(&gpu, &dir, cfg)?;
        let warm = engine.submit_ids(case.ids.clone(), 12)?;
        while engine.step()? {}
        warm.result.try_recv()??;
        let start = Instant::now();
        for _ in 0..5 {
            let one = engine.submit_ids(case.ids.clone(), 12)?;
            while engine.step()? {}
            assert_eq!(one.result.try_recv()??.request.output(), case.greedy);
        }
        let packed = start.elapsed().as_secs_f64();
        println!(
            "{size} packed single {:.1} IDs/s {:.3}x isolated",
            60. / packed,
            isolated / packed
        );
        for (mode, group) in [("fixed", 8), ("continuous", 32)] {
            let mut trace = Burst::default();
            let before = engine.metrics();
            let mut streams = Vec::new();
            let start = Instant::now();
            for i in 0..32 {
                streams.push(engine.submit_ids(case.ids.clone(), limits[i % 4])?);
                if (i + 1) % group == 0 {
                    while engine.step()? {
                        for (index, stream) in streams.iter().enumerate() {
                            for _ in stream.text.try_iter() {
                                trace.visible(index, start.elapsed());
                            }
                        }
                    }
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            for (i, s) in streams.iter().enumerate() {
                assert_eq!(
                    s.result.try_recv()??.request.output(),
                    &case.greedy[..limits[i % 4]]
                );
            }
            trace.report(size, mode);
            let stats = engine.metrics();
            assert_eq!(stats.committed - before.committed, 200);
            assert_eq!(stats.rejected + stats.failed + stats.cancelled, 0);
            println!(
                "{size} {mode} 200 IDs {:.1} IDs/s {:.2}x sequential {} steps",
                200. / elapsed,
                sequential / elapsed,
                stats.steps - before.steps
            );
        }
        drop(engine);

        let mut engine = Engine::load(
            &gpu,
            &dir,
            EngineConfig {
                gap_target: Some(std::time::Duration::from_millis(100)),
                output_capacity: 256,
                ..Default::default()
            },
        )?;
        let warm = engine.submit_ids(case.ids.clone(), 12)?;
        while engine.step()? {}
        warm.result.try_recv()??;
        for count in [1, 2, 4, 8, 16, 32] {
            let start = Instant::now();
            let streams = (0..count)
                .map(|_| engine.submit_ids(case.ids.clone(), 12))
                .collect::<Result<Vec<_>, _>>()?;
            while engine.step()? {}
            let elapsed = start.elapsed().as_secs_f64();
            for s in streams {
                assert_eq!(s.result.try_recv()??.request.output(), case.greedy);
            }
            println!(
                "{size} burst {count} {:.1} IDs/s",
                12. * count as f64 / elapsed
            );
        }
        let before = engine.metrics();
        let start = Instant::now();
        let mut streams = Vec::new();
        for (n, limit) in [
            (16, 32),
            (128, 64),
            (256, 128),
            (512, 128),
            (1024, 128),
            (2048, 128),
            (3072, 256),
        ] {
            let input = (0..n).map(|i| 100 + i % 256).collect();
            streams.push(engine.submit_ids(input, limit)?);
            engine.step()?;
        }
        while engine.step()? {}
        let elapsed = start.elapsed().as_secs_f64();
        let mut committed = 0;
        for s in streams {
            let done = s.result.try_recv()??;
            let r = done.request;
            assert_eq!(r.valid_kv() + 1, r.prompt().len() + r.output().len());
            committed += r.output().len();
        }
        let m = engine.metrics();
        assert_eq!(m.committed - before.committed, committed as u64);
        assert_eq!(m.pages.live + m.pages.reserved, 0);
        println!(
            "{size} mixed steps {} gaps above target {}",
            m.mixed_steps - before.mixed_steps,
            m.gap_misses - before.gap_misses
        );
        println!(
            "{size} staggered {committed} IDs {:.1} IDs/s, total p95 first {:?} ITL {:?} visible {:?}",
            committed as f64 / elapsed,
            m.ttft.percentile(95),
            m.itl.percentile(95),
            m.visible_gap.percentile(95)
        );
    }
    Ok(())
}
