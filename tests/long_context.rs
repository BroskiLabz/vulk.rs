#![cfg(feature = "cuda")]
//! Opt-in full-window runs. Drive the worker locally so cancellation always
//! lands after the same prefill chunk and long GPU runs have no RPC timeout.
#[allow(dead_code)]
#[path = "common/deployment.rs"]
mod deployment;
use deployment::{GPUS, Result, answer};
use std::{env, path::PathBuf, time::Instant};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions, Profiling},
    generation::{Finish, GenerationError},
    model::{Config, KvFootprint, KvLayout},
    sampling::GenerationConfig,
};

const OUTPUT: usize = 32;

fn windows(default: &str) -> Result<Vec<usize>> {
    let lengths = env::var("VULK_LONG_CONTEXT")
        .unwrap_or_else(|_| default.into())
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert!((1..=32).contains(&lengths.len()));
    assert!(
        lengths
            .iter()
            .all(|&n| (128..=KvLayout::MAX_CONTEXT).contains(&n))
    );
    Ok(lengths)
}

#[test]
#[ignore = "T4, concurrent windows, duration set by VULK_LONG_SECONDS"]
fn phase9_long_soak() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let seconds = env::var("VULK_LONG_SECONDS")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let lengths = windows("8192")?;
    assert!(lengths.iter().any(|&n| n >= 256));
    run(&Cuda::new(0)?, &lengths, Some(seconds), None)
}

#[test]
#[ignore = "T4, serial window sweep, optional VULK_LONG_BATCH and VULK_LONG_KV_MIB"]
fn phase9_long_latency() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let batch = env::var("VULK_LONG_BATCH")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    assert!((1..=32).contains(&batch));
    let budget = env::var_os("VULK_LONG_KV_MIB")
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()?;
    let gpu = Cuda::new(0)?;
    for n in windows("128,512,2048,4096,8192")? {
        run(&gpu, &vec![n; batch], None, budget)?;
    }
    Ok(())
}

fn run(gpu: &Cuda, lengths: &[usize], seconds: Option<u64>, budget: Option<usize>) -> Result<()> {
    let size = env::var("VULK_LONG_MODEL").unwrap_or_else(|_| "0.5B".into());
    let dir = PathBuf::from(env::var("VULK_MODELS")?).join(&size);
    let mode = env::var("VULK_LONG_MODE").unwrap_or_else(|_| "optimized".into());
    let options = ExecutionOptions {
        profile: if env::var("VULK_LONG_PROFILE").as_deref() == Ok("1") {
            Profiling::Detailed
        } else {
            Profiling::Off
        },
        precision: env::var("VULK_WEIGHT_PRECISION")
            .unwrap_or_else(|_| "fp16".into())
            .parse()?,
        kv_precision: env::var("VULK_KV_PRECISION")
            .unwrap_or_else(|_| "fp16".into())
            .parse()?,
        ..match mode.as_str() {
            "direct" => ExecutionOptions::default(),
            "optimized" => ExecutionOptions::optimized(),
            _ => return Err("expected direct or optimized".into()),
        }
    };
    let context = *lengths.iter().max().unwrap();
    let total: usize = lengths.iter().sum();
    let batch = lengths.len();
    let model = Config::load(&dir)?;
    let page = KvFootprint::new(&model, options.kv_precision, model.layers(), 1)?.bytes();
    let pages = match budget {
        Some(mib) => mib.checked_mul(1 << 20).ok_or("invalid KV budget")? / page,
        None => lengths.iter().map(|n| n.div_ceil(16)).sum(),
    };
    assert!(pages >= context.div_ceil(16));
    let cfg = EngineConfig {
        context,
        max_active: batch,
        max_waiting_tokens: total,
        pages: Some(pages.try_into()?),
        ..Default::default()
    };
    let mut engine = Engine::load_with(gpu, &dir, cfg, options)?;
    let settings = GenerationConfig {
        banned_tokens: match size.as_str() {
            "SmolLM2" => vec![2],
            "0.5B" | "3B" => vec![151643, 151645],
            _ => return Err("unknown long-context model".into()),
        },
        max_new_tokens: OUTPUT,
        seed: Some(9),
        ..Default::default()
    };
    let inputs: Vec<Vec<u32>> = lengths
        .iter()
        .enumerate()
        .map(|(i, n)| {
            (0..n - OUTPUT)
                .map(|j| 1000 + ((j * 37 + i) % 4093) as u32)
                .collect()
        })
        .collect();
    let mut expected = None;
    let mut baseline = None;
    let mut rounds = 0u64;
    let output = OUTPUT * batch;
    let prompt = total - output;
    println!(
        "long {size} {mode} weights={} kv={} windows={lengths:?} pages={pages} page_bytes={page} workspace_bytes={}",
        options.precision,
        options.kv_precision,
        engine.metrics().execution.workspace_bytes
    );
    let start = Instant::now();
    while rounds < 2 || seconds.is_some_and(|s| start.elapsed().as_secs() < s) {
        if seconds.is_some() {
            let cancelled = engine.submit_ids(vec![100; 240], 1)?;
            assert!(engine.step()?);
            assert!(engine.metrics().pages.live > 0);
            cancelled.cancel();
            assert!(!engine.step()?);
            assert_eq!(cancelled.result.try_recv()??.finish, Finish::Cancelled);
            assert!(cancelled.text.try_recv().is_err());
        }
        let before = engine.metrics();
        assert_eq!(before.pages.live + before.pages.reserved, 0);
        let trial = Instant::now();
        let requests = inputs
            .iter()
            .map(|ids| engine.submit_ids_with(ids.clone(), settings.clone(), None))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut first = None;
        let mut steps = 0;
        while engine.step()? {
            steps += 1;
            // With one request, no speculation or preemption, the final prefill
            // produces exactly the first ID. Read one snapshot at the transition.
            if batch == 1 && seconds.is_none() && steps == prompt.div_ceil(cfg.prefill_chunk) {
                first = Some(trial.elapsed());
                assert_eq!(engine.metrics().committed - before.committed, 1);
            }
            assert!(steps <= total * batch, "worker did not drain");
        }
        let elapsed = trial.elapsed();
        if let Some(prefill) = first {
            let decode = elapsed - prefill;
            println!(
                "window {}",
                serde_json::json!({"model":size,"context":context,"weights":options.precision.to_string(),
                "kv":options.kv_precision.to_string(),"round":rounds+1,"prompt":prompt,"prefill_ms":prefill.as_secs_f64()*1000.,
                "decode_ms":decode.as_secs_f64()*1000.,"decode_ids_s":(OUTPUT-1) as f64/decode.as_secs_f64(),
                "ids_s":output as f64/elapsed.as_secs_f64()})
            );
        }
        let responses = requests
            .into_iter()
            .map(|r| answer(r, false))
            .collect::<Result<Vec<_>>>()?;
        for response in &responses {
            assert_eq!(response.finish, Finish::Length);
            assert_eq!(response.ids.len(), OUTPUT);
        }
        if let Some(reference) = &expected {
            assert_eq!(reference, &responses);
        } else {
            expected = Some(responses);
        }
        rounds += 1;
        let m = engine.metrics();
        assert_eq!(m.completed, rounds * batch as u64);
        assert_eq!(m.cancelled, if seconds.is_some() { rounds } else { 0 });
        assert_eq!(m.failed + m.rejected + m.invalid_rows, 0);
        assert_eq!(
            m.pages.live + m.pages.reserved + m.active + m.waiting + m.paused,
            0
        );
        assert_eq!(m.pages.free + m.pages.idle, pages);
        if budget.is_none() {
            assert_eq!(m.preemptions, 0);
            assert_eq!(m.prefilled - before.prefilled, prompt as u64);
        }
        assert_eq!(m.committed - before.committed, output as u64);
        let free = gpu.stream().context().mem_get_info()?.0;
        let warm = *baseline.get_or_insert(free);
        assert!(
            free + (64 << 20) >= warm,
            "GPU memory drift {warm} -> {free}"
        );
        println!(
            "context={context} batch={batch} round={rounds} elapsed={:?} trial={elapsed:?} completed={} cancelled={} failed={} free={free} first_p95={:?} itl_p95={:?} replayed={} preemptions={} tokens_s={:.2}",
            start.elapsed(),
            m.completed,
            m.cancelled,
            m.failed,
            m.ttft.percentile(95),
            m.itl.percentile(95),
            m.replayed_positions - before.replayed_positions,
            m.preemptions - before.preemptions,
            output as f64 / elapsed.as_secs_f64()
        );
    }
    if options.profile == Profiling::Detailed {
        println!(
            "cumulative_device_ms {}",
            serde_json::to_string(&engine.metrics().execution.device_ms)?
        );
    }
    engine.shutdown();
    assert!(!engine.step()?);
    assert!(matches!(
        engine.submit_ids(vec![1], 1),
        Err(GenerationError::Closed)
    ));
    Ok(())
}

#[test]
#[ignore = "T4, both Qwen snapshots, direct launches versus graph transitions"]
fn phase9_long_graph_transitions() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Cuda::new(0)?;
    let settings = GenerationConfig {
        max_new_tokens: 12,
        banned_tokens: vec![151643, 151645],
        ..Default::default()
    };
    let cfg = EngineConfig {
        context: 4160,
        max_active: 2,
        pages: Some(320),
        ..Default::default()
    };
    for size in ["0.5B", "3B"] {
        let path = PathBuf::from(env::var("VULK_MODELS")?).join(size);
        let mut expected = None;
        for (attention, graphs) in [(false, false), (true, false), (true, true)] {
            let mut engine = Engine::load_with(
                &gpu,
                &path,
                cfg,
                ExecutionOptions {
                    attention,
                    graphs,
                    ..ExecutionOptions::optimized()
                },
            )?;
            let mut results = vec![];
            for n in [509, 2045, 3965, 4093] {
                let ids = (0..n)
                    .map(|i| 1000 + (i * 37 + n) % 4093)
                    .collect::<Vec<_>>();
                let client = engine.client();
                let run =
                    |scope| client.submit_ids_with(ids.clone(), settings.clone(), Some(scope));
                let cancelled = run(1)?;
                for _ in 0..3 {
                    assert!(engine.step()?);
                }
                cancelled.cancel();
                assert!(!engine.step()?);
                assert_eq!(cancelled.result.try_recv()??.finish, Finish::Cancelled);

                // Check threshold crossings and reuse of the same graph as history grows.
                let before = engine.metrics();
                let isolated = run(2)?;
                while engine.step()? {}
                let reference = answer(isolated, false)?;
                assert_eq!(reference.ids.len(), settings.max_new_tokens);
                let after = engine.metrics();
                assert_eq!(
                    after.execution.graph_replays - before.execution.graph_replays,
                    if graphs { 11 } else { 0 }
                );
                let cached = run(2)?;
                while engine.step()? {}
                assert!(engine.metrics().reused_positions > after.reused_positions);
                let reused = answer(cached, false)?;

                let long = run(3)?;
                assert!(engine.step()?);
                let short = client.submit_ids_with(vec![42; 17], settings.clone(), None)?;
                while engine.step()? {}
                let short = answer(short, false)?;
                let mixed = answer(long, false)?;
                for result in [&reused, &mixed, &short] {
                    assert_eq!(result.ids.len(), settings.max_new_tokens);
                    assert_eq!(result.finish, Finish::Length);
                }
                // Keep the original cross-shape fixtures. A prefix hit changes
                // the final GEMM row count (125 to 13 at 4093). Even the frozen
                // 0.5B control produces different text there. Compare every path
                // to the same workload with both optimized routes disabled.
                if matches!(n, 509 | 2045) {
                    assert_eq!(reused, reference);
                    assert_eq!(mixed, reference);
                }
                // Compare IDs across builds only for identical schedules.
                use sha2::{Digest, Sha256};
                for (schedule, row) in [
                    ("cold", &reference),
                    ("reused", &reused),
                    ("mixed", &mixed),
                    ("short", &short),
                ] {
                    let mut hash = Sha256::new();
                    for id in &row.ids {
                        hash.update(id.to_le_bytes());
                    }
                    let digest: [u8; 32] = hash.finalize().into();
                    println!("id_parity {size} {n} {attention} {graphs} {schedule} {digest:?}");
                }
                println!(
                    "cold_path {size} {n} attention={attention} graphs={graphs} direct_steps={} graph_replays={}",
                    after.execution.direct - before.execution.direct,
                    after.execution.graph_replays - before.execution.graph_replays
                );
                results.push((reference, reused, mixed, short));
                let m = engine.metrics();
                assert!(m.mixed_steps > before.mixed_steps);
                assert_eq!(m.pages.live + m.pages.reserved, 0);
                assert_eq!(m.failed + m.rejected, 0);
            }
            if let Some(reference) = &expected {
                assert_eq!(&results, reference);
            } else {
                expected = Some(results);
            }
        }
    }
    Ok(())
}
