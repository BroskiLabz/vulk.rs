#![cfg(feature = "cuda")]
//! Real cache pressure. All inputs are fixed before the first model step.
#[allow(dead_code)]
#[path = "common/deployment.rs"]
mod deployment;
use deployment::*;
use std::{
    env,
    path::PathBuf,
    time::{Duration, Instant},
};
use vulk::{
    cuda::Cuda,
    distributed::{Parallelism, Placement},
    engine::{
        Engine, EngineConfig, ExecutionOptions, OffloadConfig, OffloadPolicy, SpeculationConfig,
    },
    generation::Finish,
    model::{Config, KvFootprint, KvPrecision, Tokenizer, WeightPrecision},
    sampling::GenerationConfig,
};

fn settings() -> GenerationConfig {
    GenerationConfig {
        banned_tokens: vec![151643, 151645],
        max_new_tokens: 12,
        ..Default::default()
    }
}
fn pressure_options(kv_precision: KvPrecision, policy: OffloadPolicy) -> ExecutionOptions {
    ExecutionOptions {
        kv_precision,
        offload: OffloadConfig {
            policy,
            host_bytes: if policy == OffloadPolicy::Off {
                0
            } else {
                64 << 20
            },
        },
        ..ExecutionOptions::optimized()
    }
}

fn pressure_median(mut times: [Duration; 4]) -> Duration {
    times.sort();
    times[1] + (times[2] - times[1]) / 2
}

#[test]
fn pressure_median_averages_middle_samples() {
    let ms = Duration::from_millis;
    assert_eq!(pressure_median([ms(8), ms(1), ms(9), ms(2)]), ms(5));
    assert_eq!(pressure_median([ms(0); 4]), ms(0));
}

#[test]
#[ignore = "T4 with pinned Qwen snapshots"]
fn phase9_pressure() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(env::var("VULK_MODELS")?);
    let size = env::var("VULK_LONG_MODEL").unwrap_or_else(|_| "0.5B".into());
    let dir = root.join(&size);
    let config = Config::load(&dir)?;
    let gpu = Cuda::new(0)?;
    let prompt = prompt(&dir, COUNT)?;
    let ids = prompt.iter().cycle().take(512).copied().collect::<Vec<_>>();
    let cfg = EngineConfig {
        context: 1024,
        gap_target: env::var("VULK_GAP_TARGET_MS")
            .ok()
            .map(|ms| ms.parse().map(std::time::Duration::from_millis))
            .transpose()?,
        max_active: 2,
        pages: Some(64),
        ..Default::default()
    };
    for kv in [KvPrecision::Fp16, KvPrecision::Int8] {
        let mut expected = None;
        for (pages, policy) in [
            (68, OffloadPolicy::Off),
            (64, OffloadPolicy::Off),
            (64, OffloadPolicy::Always),
            (64, OffloadPolicy::Auto),
        ] {
            let cfg = EngineConfig {
                pages: Some(pages),
                ..cfg
            };
            let mut options = pressure_options(kv, policy);
            options.overlap = policy != OffloadPolicy::Always;
            let mut engine = Engine::load_with(&gpu, &dir, cfg, options)?;
            let memory = KvFootprint::new(&config, kv, config.layers(), pages as usize)?;
            let m = engine.metrics().kv;
            assert_eq!(m.page_bytes * pages as usize, memory.bytes());
            assert_eq!(m.payload_bytes, memory.payload());
            assert_eq!(m.scale_bytes, memory.scales());
            let mut times = Vec::new();
            let mut warmup = None;
            for round in 0..5 {
                let before = engine.metrics();
                let a = engine.submit_ids_with(ids.clone(), settings(), None)?;
                let b = engine.submit_ids_with(
                    ids.clone(),
                    GenerationConfig {
                        banned_tokens: settings().banned_tokens,
                        ..seeded()
                    },
                    None,
                )?;
                let start = Instant::now();
                while engine.step()? {}
                let elapsed = start.elapsed();
                let rows = [answer(a, false)?, answer(b, true)?];
                let end = engine.metrics();
                if round == 0 {
                    warmup = Some(end);
                } else {
                    times.push(elapsed);
                    let full = rows
                        .iter()
                        .filter(|row| row.ids.len() == 12 && row.finish == Finish::Length)
                        .count();
                    let short = rows
                        .iter()
                        .filter(|row| row.ids.len() < 12 && row.finish == Finish::Length)
                        .count();
                    println!(
                        "pressure_round {}",
                        serde_json::json!({
                            "model":size, "pages":pages, "kv":kv.to_string(), "policy":format!("{policy:?}"),
                            "round":round, "elapsed_us":elapsed.as_micros(), "completed":end.completed-before.completed,
                            "full":full, "early_length":short, "preemptions":end.preemptions-before.preemptions,
                            "replay":end.replayed_positions-before.replayed_positions,
                            "capacity_misses":end.kv.capacity_misses-before.kv.capacity_misses,
                            "offload_bytes":end.kv.offload_bytes-before.kv.offload_bytes,
                            "restore_bytes":end.kv.restore_bytes-before.kv.restore_bytes,
                            "transfer_us":(end.kv.transfer_time-before.kv.transfer_time).as_micros()
                        })
                    );
                    assert_eq!(full, 2);
                }
                assert!(rows.iter().all(|r| r.ids.len() == 12));
                if let Some(old) = &expected {
                    assert_eq!(old, &rows);
                } else {
                    expected = Some(rows);
                }
            }
            let median = pressure_median(times.try_into().unwrap());
            let m = engine.metrics();
            let warm = warmup.unwrap();
            // At most 120 events, below the 1,024-sample retention limit.
            let mut gaps: Vec<_> = m
                .visible_gap
                .samples()
                .skip(warm.visible_gap.samples().len())
                .collect();
            gaps.sort();
            let gap95 = (!gaps.is_empty()).then(|| gaps[(95 * gaps.len()).div_ceil(100) - 1]);
            assert_eq!(m.completed - warm.completed, 8);
            assert_eq!(
                (m.completed, m.preemptions, m.failed, m.rejected),
                (10, if pages == 64 { 5 } else { 0 }, 0, 0)
            );
            assert_eq!(m.pages.free, pages as usize);
            assert_eq!(
                m.kv.host_used + m.kv.inflight_pages + m.kv.saved_requests,
                0
            );
            assert_eq!(m.kv.transfer_failures, 0);
            assert_eq!(m.kv.offload_bytes, m.kv.restore_bytes);
            if pages == 68 {
                assert_eq!(
                    m.replayed_positions + m.kv.offloads + m.kv.capacity_misses,
                    0
                );
                for (n, reused) in [(256, 240), (257, 256)] {
                    let mut first = None;
                    for (scope, saved) in [
                        (Some(n as u64), 0),
                        (Some(n as u64), reused),
                        (Some(n as u64 + 2), 0),
                        (None, 0),
                    ] {
                        let before = engine.metrics();
                        let request = engine.submit_ids_with(
                            ids[..n].to_vec(),
                            GenerationConfig {
                                max_new_tokens: 1,
                                ..settings()
                            },
                            scope,
                        )?;
                        while engine.step()? {}
                        let row = answer(request, false)?;
                        assert_eq!(row.ids.len(), 1);
                        assert_eq!(first.get_or_insert(row.ids[0]), &row.ids[0]);
                        let after = engine.metrics();
                        assert_eq!(after.reused_positions - before.reused_positions, saved);
                        assert_eq!(after.prefilled - before.prefilled, n as u64 - saved);
                        println!(
                            "prefix_scope {}",
                            serde_json::json!({
                                "model":size, "kv":kv.to_string(), "prompt":n, "scope":scope,
                                "skipped":after.reused_positions-before.reused_positions,
                                "prefilled":after.prefilled-before.prefilled
                            })
                        );
                    }
                }
            } else if policy == OffloadPolicy::Off {
                assert_eq!(m.replayed_positions, 5 * 512);
                assert_eq!(m.kv.capacity_misses, 0);
            } else {
                assert!(m.kv.restores > 0);
                assert!(m.replayed_positions <= 4 * 512);
            }
            if let Some(target) = cfg.gap_target
                && policy == OffloadPolicy::Auto
            {
                assert!(gap95.unwrap() <= target);
            }
            println!(
                "pressure_summary {}",
                serde_json::json!({
                    "model":size, "pages":pages, "kv":kv.to_string(), "policy":format!("{policy:?}"),
                    "median_ns":median.as_nanos(), "measured_rounds":4, "gap95_ns":gap95.map(|t|t.as_nanos()),
                    "replay":m.replayed_positions-warm.replayed_positions,
                    "preemptions":m.preemptions-warm.preemptions, "completed":m.completed-warm.completed
                })
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "T4 with the pinned 0.5B checkpoint"]
fn phase9_fixed_arrival_burst() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env::var("VULK_MODELS")?).join("0.5B");
    let gpu = Cuda::new(0)?;
    let ids = Tokenizer::load(&dir, &Config::load(&dir)?)?.encode(&" hello".repeat(64))?;
    assert_eq!(ids.len(), 64);
    let cfg = EngineConfig {
        context: 256,
        max_active: 4,
        pages: Some(16),
        ..Default::default()
    };
    // Near-tied logits can change the eighth token across batch shapes.
    // Fix arrivals and compare each ticket with its synchronous counterpart.
    for kv in [KvPrecision::Fp16, KvPrecision::Int8] {
        let mut baseline = None;
        for (overlap, graphs) in [(false, true), (true, true), (true, false)] {
            let mut options = pressure_options(kv, OffloadPolicy::Always);
            options.graphs = graphs;
            options.overlap = overlap;
            let mut engine = Engine::load_with(&gpu, &dir, cfg, options)?;
            for _ in 0..4 {
                let requests = (0..8)
                    .map(|_| {
                        let generation = GenerationConfig {
                            max_new_tokens: 8,
                            ..settings()
                        };
                        engine.submit_ids_with(ids.clone(), generation, None)
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                while engine.step()? {}
                let rows = requests
                    .into_iter()
                    .map(|r| answer(r, false))
                    .collect::<Result<Vec<_>>>()?;
                assert!(
                    rows.iter()
                        .all(|a| a.finish == Finish::Length && a.ids.len() == 8)
                );
                if let Some(expected) = &baseline {
                    assert_eq!(expected, &rows);
                } else {
                    baseline = Some(rows);
                }
            }
            let m = engine.metrics();
            assert_eq!(m.completed, 32);
            assert_eq!(m.replayed_positions + m.kv.transfer_failures, 0);
            assert!(m.kv.restores > 0 && m.kv.restores == m.kv.offloads);
            assert_eq!(m.pages.free, 16);
        }
    }
    Ok(())
}

#[test]
#[ignore = "T4 with the pinned 0.5B checkpoint"]
fn phase9_private_transfer_beside_a_shared_prefix() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(env::var("VULK_MODELS")?).join("0.5B");
    let gpu = Cuda::new(0)?;
    let cfg = EngineConfig {
        context: 64,
        max_active: 3,
        pages: Some(4),
        ..Default::default()
    };
    let generation = |max_new_tokens| GenerationConfig {
        max_new_tokens,
        ..settings()
    };
    let mut baseline = None;
    for policy in [OffloadPolicy::Off, OffloadPolicy::Always] {
        let options = pressure_options(KvPrecision::Int8, policy);
        let mut e = Engine::load_with(&gpu, &root, cfg, options)?;
        for cancel in [false, true] {
            let scope = Some(u64::from(cancel));
            let a = e.submit_ids_with(vec![42; 28], generation(4), scope)?;
            assert!(e.step()?);
            let b = e.submit_ids_with(vec![42; 28], generation(2), scope)?;
            let private = e.submit_ids_with(vec![198; 16], generation(2), None)?;
            assert!(e.step()?);
            assert!(e.step()?);
            let copying = usize::from(policy == OffloadPolicy::Always);
            assert_eq!(e.metrics().kv.inflight_pages, copying);
            assert!(e.step()?);
            assert_eq!(e.metrics().kv.inflight_pages, copying);
            if cancel {
                private.cancel();
            }
            while e.step()? {}
            let x = answer(a, false)?;
            let y = answer(b, false)?;
            assert_eq!(&x.ids[..2], y.ids);
            if cancel {
                let out = private.result.try_recv()??;
                assert_eq!(out.finish, Finish::Cancelled);
                assert_eq!(out.request.output().len(), 1);
            } else {
                let out = answer(private, false)?;
                if let Some(expected) = &baseline {
                    assert_eq!(expected, &out);
                } else {
                    baseline = Some(out);
                }
            }
            let m = e.metrics();
            assert_eq!(
                m.kv.host_used + m.kv.inflight_pages + m.kv.saved_requests,
                0
            );
            assert_eq!(m.pages.live + m.pages.reserved, 0);
            assert_eq!(m.failed + m.rejected + m.kv.transfer_failures, 0);
        }
        let m = e.metrics();
        assert_eq!(m.reused_positions, 32);
        if policy == OffloadPolicy::Always {
            assert_eq!((m.kv.overlaps, m.kv.offloads, m.kv.restores), (4, 2, 1));
            assert_eq!(m.replayed_positions, 0);
        }
    }
    Ok(())
}

// Device-wide free memory includes unrelated workers on a shared T4.
fn process_memory(devices: usize) -> Result<Vec<u64>> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    assert!(output.status.success());
    let text = std::str::from_utf8(&output.stdout)?;
    let mut used = std::collections::BTreeMap::new();
    for row in text.lines() {
        let mut fields = row.split(',').map(str::trim);
        let gpu = fields.next().ok_or("missing GPU")?;
        if fields.next().ok_or("missing PID")?.parse::<u32>()? == std::process::id() {
            let mib = fields
                .next()
                .ok_or("missing device usage")?
                .parse::<u64>()?;
            assert!(mib > 0 && used.insert(gpu, mib).is_none());
        }
    }
    assert_eq!(used.len(), devices);
    let mut usage: Vec<_> = used.into_values().collect();
    let status = std::fs::read_to_string("/proc/self/status")?;
    let rss = status
        .lines()
        .find_map(|s| s.strip_prefix("VmRSS:"))
        .ok_or("missing RSS")?;
    usage.push(
        rss.split_whitespace()
            .next()
            .ok_or("invalid RSS")?
            .parse::<u64>()?
            .div_ceil(1024),
    );
    Ok(usage)
}

#[test]
#[ignore = "T4 and the calibrated 0.5B balanced KV profile"]
fn phase9_balanced_arrivals() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env::var("VULK_MODELS")?).join("0.5B");
    let gpu = Cuda::new(0)?;
    let ids: Vec<_> = prompt(&dir, COUNT)?.into_iter().cycle().take(64).collect();
    // The third token is a close call. Compare all scores within a fixed schedule.
    for (policy, pages) in [(OffloadPolicy::Off, 32), (OffloadPolicy::Always, 16)] {
        let cfg = EngineConfig {
            context: 1024,
            max_active: 4,
            pages: Some(pages),
            prefill_chunk: 64,
            ..Default::default()
        };
        let mut opts = pressure_options(KvPrecision::Int8Balanced, policy);
        opts.graphs = false;
        opts.overlap = false;
        let mut engine = Engine::load_with(&gpu, &dir, cfg, opts)?;
        for count in 1..=4 {
            let mut expected = None;
            for _ in 0..3 {
                let pending = (0..count)
                    .map(|_| {
                        engine.submit_ids_with(
                            ids.clone(),
                            GenerationConfig {
                                logprobs: true,
                                top_logprobs: 2,
                                ..settings()
                            },
                            None,
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                while engine.step()? {}
                let mut rows = Vec::new();
                for response in pending {
                    let g = response.result.try_recv()??;
                    assert_eq!(g.finish, Finish::Length);
                    assert_eq!(g.request.output().len(), 12);
                    assert_eq!(g.logprobs.len(), 12);
                    if expected.is_none() && rows.is_empty() {
                        println!(
                            "balanced {policy:?} batch={count} slot={} first={:?} third={:?}",
                            rows.len(),
                            &g.request.output()[..3],
                            g.logprobs[2].top
                        );
                    }
                    rows.push((
                        g.request.output().to_vec(),
                        response.text.try_iter().collect::<String>(),
                        g.logprobs,
                    ));
                }
                if let Some(previous) = &expected {
                    assert_eq!(&rows, previous);
                } else {
                    expected = Some(rows);
                }
            }
        }
        let m = engine.metrics();
        assert_eq!(m.completed, 30);
        assert_eq!(
            m.failed + m.rejected + m.replayed_positions + m.kv.transfer_failures,
            0
        );
        assert_eq!(m.pages.free, pages as usize);
        assert_eq!(m.kv.restores > 0, policy == OffloadPolicy::Always);
        assert_eq!(m.kv.restores, m.kv.offloads);
        assert_eq!(m.kv.host_used + m.kv.inflight_pages, 0);
    }
    Ok(())
}

#[test]
#[ignore = "T4, VULK_RESIDENCY_MODE and optional VULK_DUAL_SECONDS"]
fn phase9_residency_soak() -> Result<()> {
    let _guard = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(env::var("VULK_MODELS")?);
    let kind = env::var("VULK_RESIDENCY_MODE")?;
    let seconds: u64 = env::var("VULK_DUAL_SECONDS")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let (mode, policy) = match kind.as_str() {
        "data" => (Parallelism::Data, OffloadPolicy::Always),
        "pipeline" => (Parallelism::Pipeline, OffloadPolicy::Always),
        "auto" => (Parallelism::Single, OffloadPolicy::Auto),
        "always" | "spec" | "graphs" | "history" | "spec-auto" => {
            (Parallelism::Single, OffloadPolicy::Always)
        }
        _ => return Err("unknown residency mode".into()),
    };
    let devices = if mode == Parallelism::Single {
        vec![0]
    } else {
        vec![0, 1]
    };
    let placement = Placement {
        devices: devices.clone(),
        parallelism: mode,
        ..Default::default()
    };
    let size = if kind == "spec" { "3B" } else { "0.5B" };
    let dir = root.join(size);
    let spec = match kind.as_str() {
        "spec" => SpeculationConfig::Model {
            model: root.join("0.5B"),
            width: 4,
        },
        "history" => SpeculationConfig::History { width: 4 },
        "spec-auto" => SpeculationConfig::Auto {
            width: 4,
            model: None,
        },
        _ => SpeculationConfig::Off,
    };
    let mut options = ExecutionOptions {
        precision: env::var("VULK_WEIGHT_PRECISION")
            .unwrap_or_else(|_| "fp16".into())
            .parse::<WeightPrecision>()?,
        ..pressure_options(
            env::var("VULK_KV_PRECISION")
                .unwrap_or_else(|_| "int8".into())
                .parse()?,
            policy,
        )
    };
    if mode == Parallelism::Data {
        // A per-replica split in whole MiB loses half a MiB on each device.
        options.offload.host_bytes = 63 << 20;
    }
    if kind == "always" {
        options.graphs = false;
        options.overlap = false;
    }
    let pages = if kind == "auto" { 64 } else { 16 };
    let cfg = EngineConfig {
        context: 1024,
        max_active: 4,
        pages: Some(pages),
        prefill_chunk: 64,
        ..Default::default()
    };
    let worker = launch(&dir, placement, cfg, options, spec)?;
    let router = worker.client();
    // The balanced cross-schedule oracle matches the HTTP pressure test.
    // phase9_balanced_arrivals retains the original near-tie input.
    let balanced = options.kv_precision == KvPrecision::Int8Balanced;
    let prompt = if balanced {
        let tokens = Tokenizer::load(&dir, &Config::load(&dir)?)?
            .encode(&(" 1, 2, 3, 4,".repeat(5) + " 1, "))?;
        assert_eq!(tokens.len(), 64);
        tokens
    } else {
        prompt(&dir, COUNT)?
    };
    let input = prompt
        .iter()
        .cycle()
        .take(pages as usize * 4)
        .copied()
        .collect::<Vec<_>>();
    let mut expected = None;
    let mut baseline = None;
    let mut submitted = 0;
    let mut rounds = 0;
    let start = Instant::now();
    let mut report = 0;
    while rounds < 4 || start.elapsed().as_secs() < seconds {
        let requests = (0..4 * router.replica_count())
            .map(|_| router.submit_ids_with(input.clone(), settings(), None))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        submitted += requests.len() as u64;
        for request in requests {
            let answer = answer(request, false)?;
            assert_eq!(answer.finish, Finish::Length);
            if balanced {
                assert!(answer.text.starts_with("2, 3, 4,"), "{answer:?}");
            }
            if let Some(reference) = &expected {
                assert_eq!(reference, &answer);
            } else {
                expected = Some(answer);
            }
        }
        let cancelled = router.submit_ids(input.clone(), 24)?;
        cancelled.cancel();
        submitted += 1;
        assert_eq!(
            cancelled.result.recv_timeout(TIMEOUT)??.finish,
            Finish::Cancelled
        );
        let m = idle(&router, submitted);
        assert_eq!(m.kv.host_capacity, options.offload.host_bytes);
        if rounds == 0 && mode == Parallelism::Data {
            for owner in router.replica_metrics() {
                assert_eq!(owner.kv.host_capacity, 63 << 19);
            }
        }
        assert_eq!(
            m.kv.host_used + m.kv.inflight_pages + m.kv.saved_requests,
            0
        );
        assert_eq!(m.kv.transfer_failures + m.rejected, 0);
        assert_eq!(m.kv.offload_bytes, m.kv.restore_bytes);
        rounds += 1;
        if seconds > 0
            && rounds >= 4
            && (start.elapsed().as_secs() >= report || start.elapsed().as_secs() >= seconds)
        {
            let usage = process_memory(devices.len())?;
            let warm = baseline.get_or_insert_with(|| usage.clone());
            for (now, initial) in usage.iter().zip(warm.iter()) {
                assert!(
                    *now <= initial + 64,
                    "memory growth above 64 MiB {warm:?} -> {usage:?}"
                );
            }
            println!(
                "{kind} elapsed={:?} completed={} cancelled={} replay={} gpu_then_rss_mib={usage:?} gap_p95={:?} kv={:?}",
                start.elapsed(),
                m.completed,
                m.cancelled,
                m.replayed_positions,
                m.visible_gap.percentile(95),
                m.kv
            );
            report = start.elapsed().as_secs() + 60;
        }
    }
    let m = drain(worker, pages as usize)?;
    assert_eq!(m.completed + m.cancelled, submitted);
    assert_eq!(m.failed + m.invalid_rows, 0);
    assert!(m.kv.offloads > 0 && m.kv.restores == m.kv.offloads);
    if kind == "graphs" {
        assert!(m.execution.graph_replays > 0);
    }
    if kind == "always" {
        assert_eq!(m.execution.graph_replays + m.kv.overlaps, 0);
    }
    if kind == "spec" {
        assert!(m.speculation.proposed > 0 && m.kv.draft_bytes > 0);
    }
    if mode == Parallelism::Pipeline {
        assert!(m.execution.pipeline_batches > 0);
    }
    println!(
        "final {kind} elapsed={:?} completed={} cancelled={} failed={} replay={} replays={} draft={} kv={:?}",
        start.elapsed(),
        m.completed,
        m.cancelled,
        m.failed,
        m.replayed_positions,
        m.execution.graph_replays,
        m.speculation.proposed,
        m.kv
    );
    Ok(())
}
