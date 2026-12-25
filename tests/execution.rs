#![cfg(feature = "cuda")]
#[path = "common/precision.rs"]
mod precision;
use std::{error::Error, path::PathBuf, time::Instant};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions, Profiling},
    model::{Config, Message, Tokenizer, WeightPrecision},
    sampling::GenerationConfig,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn prompt(path: &std::path::Path) -> Result<Vec<u32>> {
    let tok = Tokenizer::load(path, &Config::load(path)?)?;
    Ok(tok.encode(&tok.render_chat(&[Message::User(
        "Count from 1 to 10, separated by commas.".into(),
    )])?)?)
}
const EXPECTED: [u32; 12] = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220];

#[test]
#[ignore = "opt-in T4 benchmark, all three pinned models"]
fn phase8_precision_latency() -> Result<()> {
    precision_latency(false)
}

#[test]
#[ignore = "T4 comparison with the Phase 8.1 FP16 baseline"]
fn phase9_default_latency() -> Result<()> {
    precision_latency(true)
}

fn precision_latency(default_only: bool) -> Result<()> {
    use WeightPrecision::*;
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B", "SmolLM2"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir)?;
        for precision in precision::modes(size, [Fp16, Int8, Int4], Mixed) {
            if default_only && precision != Fp16 {
                continue;
            }
            let precision = precision::selected(size, precision)?.parse::<WeightPrecision>()?;
            let options = ExecutionOptions {
                precision,
                ..ExecutionOptions::optimized()
            };
            let start = Instant::now();
            let mut e = Engine::load_with(&gpu, &dir, EngineConfig::default(), options)?;
            let load = start.elapsed();
            let c = e.client();
            for batch in [1, 8, 32] {
                let mut rates = Vec::new();
                for trial in 0..=5 {
                    let start = Instant::now();
                    let requests = (0..batch)
                        .map(|_| c.submit_ids(ids.clone(), 12))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    while e.step()? {}
                    let elapsed = start.elapsed().as_secs_f64();
                    for r in requests {
                        assert_eq!(r.result.try_recv()??.request.output().len(), 12);
                    }
                    if trial > 0 {
                        rates.push((batch * 12) as f64 / elapsed);
                    }
                }
                rates.sort_by(f64::total_cmp);
                println!(
                    "precision {size} {precision} batch={batch} median={:.2} IDs/s range={:.2}..{:.2}",
                    rates[2], rates[0], rates[4]
                );
            }
            let m = e.metrics();
            assert_eq!(m.completed, 6 * (1 + 8 + 32));
            assert_eq!(m.failed + m.rejected + m.cancelled + m.invalid_rows, 0);
            println!(
                "summary {size} {precision} load={load:?} rolling p95 first={:?} ITL={:?} {:?}",
                m.ttft.percentile(95),
                m.itl.percentile(95),
                m.execution
            );
            // Process the entire context including an unaligned last prefill chunk.
            let req = c.submit_ids(vec![198; 4094], 2)?;
            while e.step()? {}
            assert!(!req.result.try_recv()??.request.output().is_empty());
            assert_eq!(e.metrics().pages.live + e.metrics().pages.reserved, 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "opt-in 3B context and capacity benchmark on T4"]
fn phase81_context_latency() -> Result<()> {
    use WeightPrecision::*;
    let gpu = Cuda::new(0)?;
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("3B");
    let cfg = EngineConfig {
        output_capacity: 256,
        ..Default::default()
    };
    for mode in precision::modes("3B", [Fp16, Int8, Int4], Mixed) {
        let precision = precision::selected("3B", mode)?.parse()?;
        let options = ExecutionOptions {
            precision,
            ..ExecutionOptions::optimized()
        };
        let mut engine = Engine::load_with(&gpu, &dir, cfg, options)?;
        let client = engine.client();
        let pages = engine.metrics().pages.free;
        // No sharing between rows. Suppress both Qwen end tokens to fix the workload.
        for (batch, length, output) in [
            (1, 128, 12),
            (1, 512, 128),
            (1, 2048, 128),
            (1, 3840, 256),
            (32, 2048, 128),
        ] {
            let config = GenerationConfig {
                banned_tokens: vec![151643, 151645],
                max_new_tokens: output,
                ..Default::default()
            };
            let before = engine.metrics();
            let start = Instant::now();
            let requests = (0..batch)
                .map(|i| {
                    client.submit_ids_with(vec![1000 + i as u32; length], config.clone(), None)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            // With one request the first committed ID separates prefill and decode.
            if batch == 1 {
                while engine.metrics().committed == before.committed {
                    assert!(engine.step()?);
                }
            }
            let first = start.elapsed();
            while engine.step()? {}
            let elapsed = start.elapsed();
            for request in requests {
                assert_eq!(request.result.try_recv()??.request.output().len(), output);
            }
            let m = engine.metrics();
            assert_eq!(m.failed + m.rejected + m.invalid_rows + m.cancelled, 0);
            assert_eq!(m.pages.live + m.pages.reserved, 0);
            assert_eq!(m.completed - before.completed, batch as u64);
            if batch == 1 {
                assert_eq!(m.prefilled - before.prefilled, length as u64);
                println!(
                    "{precision} length={length} prefill={:.2} prompt IDs/s decode={:.2} output IDs/s",
                    length as f64 / first.as_secs_f64(),
                    (output - 1) as f64 / (elapsed - first).as_secs_f64()
                );
            }
            println!(
                "{precision} pages={pages} batch={batch} prompt={length} output={output} rate={:.2} IDs/s preemptions={} peak_batch={}",
                (batch * output) as f64 / elapsed.as_secs_f64(),
                m.preemptions - before.preemptions,
                m.peak_batch
            );
        }
        let m = engine.metrics();
        for p in [50, 95, 99] {
            println!(
                "{precision} rolling p{p} first={:?} ITL={:?}",
                m.ttft.percentile(p).ok_or("missing first token")?,
                m.itl.percentile(p).ok_or("missing decode")?,
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires both checkpoints on T4"]
fn execution_parity() -> Result<()> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir)?;
        let mut baseline = None;
        let full = ExecutionOptions::optimized();
        let direct = ExecutionOptions::default();
        for options in [
            ExecutionOptions {
                profile: Profiling::Detailed,
                ..direct
            },
            ExecutionOptions {
                overlap: true,
                ..direct
            },
            ExecutionOptions {
                graphs: false,
                overlap: false,
                ..full
            },
            ExecutionOptions {
                overlap: false,
                ..full
            },
            ExecutionOptions {
                profile: Profiling::Summary,
                ..full
            },
        ] {
            let cfg = EngineConfig {
                pages: Some(48),
                max_active: 4,
                ..Default::default()
            };
            let mut e = Engine::load_with(&gpu, &dir, cfg, options)?;
            let c = e.client();
            let mut result = Vec::new();
            for n in [1, 2, 3, 4] {
                let requests = (0..n)
                    .map(|_| c.submit_ids(ids.clone(), 12))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                while e.step()? {}
                for r in requests {
                    let g = r.result.try_recv()??;
                    assert_eq!(g.request.output(), EXPECTED);
                    assert_eq!(g.request.valid_kv(), ids.len() + 11);
                }
            }
            for len in [15, 16, 17, 127, 128, 129, 256] {
                let mut input = vec![198; len];
                input[len - 1] = 16;
                let r = c.submit_ids(input, 4)?;
                while e.step()? {}
                result.extend_from_slice(r.result.try_recv()??.request.output());
            }
            let opts = GenerationConfig {
                temperature: 0.8,
                top_k: Some(40),
                top_p: 0.9,
                seed: Some(9),
                logprobs: true,
                top_logprobs: 3,
                max_new_tokens: 12,
                ..Default::default()
            };
            let a = c.submit_ids_with(ids.clone(), opts, None)?;
            let b = c.submit_ids(ids.clone(), 12)?;
            while e.step()? {}
            let g = a.result.try_recv()??;
            assert_eq!(g.request.output().len(), g.logprobs.len());
            result.extend_from_slice(g.request.output());
            assert_eq!(b.result.try_recv()??.request.output(), EXPECTED);
            let m = e.metrics();
            assert_eq!(m.pages.free, 48);
            assert_eq!(m.cancelled + m.failed + m.rejected, 0);
            let x = m.execution;
            println!("{size} {options:?} {x:?}");
            assert_eq!(m.steps, x.direct + x.graph_replays);
            if options.overlap {
                assert!(x.overlapped > 0 && x.reused > 0)
            }
            if options.graphs {
                assert_eq!(x.capture_failures, 0);
                // 48 pages fit the 512-token partition in addition to the two short buckets.
                assert_eq!(x.captures, 9);
                assert!(x.graph_bytes <= 128 << 20);
                assert!(x.graph_replays > 0 && x.graph_fallbacks > 0)
            }
            if options.profile != Profiling::Off {
                assert!(x.device_ms["sampling"] > 0.0)
            }
            if let Some(prev) = &baseline {
                assert_eq!(&result, prev, "{size} {options:?}");
            } else {
                baseline = Some(result);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "opt-in T4 benchmark"]
fn execution_latency() -> Result<()> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir)?;
        for (label, options) in [
            ("direct", ExecutionOptions::default()),
            ("optimized", ExecutionOptions::optimized()),
        ] {
            for active in [8, 32] {
                let cfg = EngineConfig {
                    max_active: active,
                    ..Default::default()
                };
                let mut e = Engine::load_with(&gpu, &dir, cfg, options)?;
                let c = e.client();
                let mut rates = Vec::with_capacity(5);
                for trial in 0..=5 {
                    let start = Instant::now();
                    let mut requests = Vec::new();
                    for i in 0..32 {
                        let n = if active == 8 {
                            [1, 4, 8, 12][i % 4]
                        } else {
                            12
                        };
                        requests.push((n, c.submit_ids(ids.clone(), n)?));
                    }
                    while e.step()? {}
                    let elapsed = start.elapsed().as_secs_f64();
                    let mut count = 0;
                    for (n, r) in requests {
                        assert_eq!(r.result.try_recv()??.request.output(), &EXPECTED[..n]);
                        count += n;
                    }
                    if trial > 0 {
                        let rate = count as f64 / elapsed;
                        rates.push(rate);
                        println!("bench {size} {label} {active} {trial} {rate:.2}");
                    }
                }
                rates.sort_by(f64::total_cmp);
                let m = e.metrics();
                assert_eq!(m.failed + m.rejected + m.cancelled + m.no_text, 0);
                assert_eq!(m.completed, 192);
                println!(
                    "{size} {label} active={active} median {:.2} IDs/s range {:.2}..{:.2}, rolling p95 first {:?} ITL {:?} gap {:?} {:?}",
                    rates[2],
                    rates[0],
                    rates[4],
                    m.ttft.percentile(95),
                    m.itl.percentile(95),
                    m.visible_gap.percentile(95),
                    m.execution
                );
            }
        }
    }
    Ok(())
}
