#![cfg(feature = "cuda")]
//! Real checkpoints and CUDA contexts. Serialize these tests even under the
//! default test runner so unrelated deployments never compete for VRAM.
use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Duration,
};
use vulk::{
    cuda::TransferMode,
    distributed::{Parallelism, Placement, PlacementPlan},
    engine::{
        Deployment, EngineConfig, ExecutionOptions, Metrics, Response, Routing, SpeculationConfig,
    },
    generation::{Finish, GenerationError},
    model::{Config, Message, Tokenizer, render_chat},
    sampling::GenerationConfig,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
static GPUS: Mutex<()> = Mutex::new(());
const TIMEOUT: Duration = Duration::from_secs(120);
const COUNT: &str = "Count from 1 to 10, separated by commas.";
const EXPECTED: [u32; 12] = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220];

fn config() -> EngineConfig {
    EngineConfig {
        context: 256,
        max_active: 4,
        prefill_chunk: 16,
        pages: Some(32),
        ..Default::default()
    }
}

fn pipeline(split: Option<usize>, reverse: bool) -> Placement {
    Placement {
        devices: if reverse { vec![1, 0] } else { vec![0, 1] },
        parallelism: Parallelism::Pipeline,
        split_layer: split,
        transfer: if reverse {
            TransferMode::Host
        } else {
            TransferMode::Auto
        },
    }
}

fn launch(
    dir: &Path,
    placement: Placement,
    cfg: EngineConfig,
    options: ExecutionOptions,
    spec: SpeculationConfig,
) -> Result<Deployment> {
    let plan = PlacementPlan::new(dir, cfg, options, spec, placement.clone())?;
    assert_eq!(
        plan.devices().flatten().copied().collect::<Vec<_>>(),
        placement.devices
    );
    assert_eq!(plan.pages(), cfg.pages);
    if let Some(layer) = placement.split_layer {
        assert_eq!(plan.split_layer(), Some(layer));
    }
    let replicas = plan.devices().count();
    let deployment = Deployment::launch(plan, Routing::RoundRobin)?;
    let router = deployment.client();
    assert_eq!(router.replica_count(), replicas);
    assert_eq!(router.replica_health(), vec![true; replicas]);
    Ok(deployment)
}

fn prompt(dir: &Path, content: &str) -> Result<Vec<u32>> {
    let tok = Tokenizer::load(dir, &Config::load(dir)?)?;
    Ok(tok.encode(&render_chat(&[Message::User(content.to_owned())])?)?)
}

#[derive(Debug, PartialEq, Eq)]
struct Answer {
    ids: Vec<u32>,
    text: String,
    finish: Finish,
}

fn answer(r: Response, details: bool) -> Result<Answer> {
    let g = r.result.recv_timeout(TIMEOUT)??;
    let req = g.request;
    assert_eq!(req.id(), r.id);
    assert_eq!(req.valid_kv() + 1, req.prompt().len() + req.output().len());
    let text = r.text.try_iter().collect::<String>();
    assert_eq!(text.len(), req.visible_bytes());
    if details {
        assert_eq!(g.logprobs.len(), req.output().len());
        for (score, &id) in g.logprobs.iter().zip(req.output()) {
            assert_eq!(score.id, id);
            assert!(score.logprob.is_finite() && score.logprob <= 0.);
            // Nucleus filtering can retain fewer than three alternatives.
            assert!((1..=3).contains(&score.top.len()));
            assert!(score.top.windows(2).all(|w| w[0].logprob >= w[1].logprob));
        }
    }
    assert!(r.result.try_recv().is_err());
    Ok(Answer {
        ids: req.output().to_vec(),
        text,
        finish: g.finish,
    })
}

fn drain(deployment: Deployment, pages: usize) -> Result<Metrics> {
    let router = deployment.client();
    deployment.join()?;
    let workload = router.metrics();
    assert!(router.is_closed());
    assert!(matches!(
        router.submit_ids(vec![1], 1),
        Err(GenerationError::Closed)
    ));
    for m in router.replica_metrics() {
        assert_eq!(m.pages.live + m.pages.reserved, 0);
        assert_eq!(m.pages.free + m.pages.idle, pages);
        assert_eq!(m.active + m.paused + m.waiting + m.waiting_tokens, 0);
        assert_eq!(m.execution.pipeline_errors, 0);
    }
    assert_eq!(router.metrics().rejected, workload.rejected + 1);
    Ok(workload)
}

fn seeded() -> GenerationConfig {
    GenerationConfig {
        temperature: 0.8,
        top_k: Some(40),
        top_p: 0.9,
        seed: Some(9),
        logprobs: true,
        top_logprobs: 3,
        max_new_tokens: 12,
        ..Default::default()
    }
}

#[test]
#[ignore = "requires two T4s and both Qwen checkpoints"]
fn dual_deployment_parity() -> Result<()> {
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir, COUNT)?;
        let layers = Config::load(&dir)?.layers();
        let direct = ExecutionOptions {
            profile: vulk::engine::Profiling::Detailed,
            ..Default::default()
        };
        let optimized = ExecutionOptions::optimized();
        let mut baseline = None;
        for (placement, options) in [
            (
                Placement {
                    parallelism: Parallelism::Single,
                    ..Default::default()
                },
                direct,
            ),
            (
                Placement {
                    parallelism: Parallelism::Data,
                    devices: vec![1, 0],
                    ..Default::default()
                },
                optimized,
            ),
            (pipeline(Some(1), true), direct),
            (pipeline(Some(layers - 1), false), optimized),
            #[cfg(feature = "nccl")]
            (
                Placement {
                    transfer: TransferMode::Nccl,
                    ..pipeline(None, false)
                },
                optimized,
            ),
        ] {
            let mode = placement.parallelism;
            let deployment = launch(&dir, placement, config(), options, SpeculationConfig::Off)?;
            let router = deployment.client();
            let count = router.submit_ids(ids.clone(), 12)?;
            let long = router.submit_ids(ids.repeat(3), 4)?;
            let random = router.submit_ids_with(ids.clone(), seeded(), None)?;
            let short = router.submit_ids(ids.clone(), 5)?;
            assert_eq!(count.replica, 0);
            assert_eq!(long.replica, usize::from(mode == Parallelism::Data));
            let outputs = [
                answer(count, false)?,
                answer(long, false)?,
                answer(random, true)?,
                answer(short, false)?,
            ];
            assert_eq!(outputs[0].ids, EXPECTED);
            assert_eq!(outputs[3].ids, EXPECTED[..5]);
            if let Some(ref expected) = baseline {
                assert_eq!(&outputs, expected, "{size} {mode:?} {options:?}");
            } else {
                baseline = Some(outputs);
            }
            let m = drain(deployment, 32)?;
            assert_eq!(m.completed, 4);
            assert_eq!(m.cancelled + m.failed + m.rejected, 0);
            let x = m.execution;
            if mode == Parallelism::Pipeline {
                assert!(m.mixed_steps > 0 && x.pipeline_batches > 0 && x.transfer_bytes > 0);
                assert!(x.stage_direct > 0);
                let width = Config::load(&dir)?.hidden_size() as u64;
                assert_eq!(x.transfer_bytes, 2 * width * (m.positions + m.scored));
                if options.profile == vulk::engine::Profiling::Detailed {
                    for key in ["stage0", "stage1", "attention", "qkv"] {
                        assert!(x.device_ms[key] > 0.0);
                    }
                }
                if options.graphs {
                    assert!(x.captures > 0 && x.stage_replays > 0);
                    assert!(x.pipeline_overlaps > 0);
                } else {
                    assert_eq!(x.stage_replays + x.pipeline_overlaps, 0);
                }
            } else {
                assert_eq!(x.pipeline_batches + x.transfer_bytes, 0);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires two T4s and both Qwen checkpoints"]
fn dual_speculative_parity() -> Result<()> {
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    for (size, spec) in [
        ("0.5B", SpeculationConfig::History { width: 4 }),
        (
            "3B",
            SpeculationConfig::Model {
                width: 2,
                model: root.join("0.5B"),
            },
        ),
    ] {
        let dir = root.join(size);
        let ids = prompt(
            &dir,
            "Repeat exactly 16 times: red green blue red green blue red green blue",
        )?;
        let mut baseline = None;
        for placement in [Placement::default(), pipeline(None, true)] {
            let d = launch(
                &dir,
                placement,
                config(),
                ExecutionOptions::optimized(),
                spec.clone(),
            )?;
            let router = d.client();
            let greedy = router.submit_ids(ids.clone(), 32)?;
            let random = router.submit_ids_with(ids.clone(), seeded(), None)?;
            let outputs = [answer(greedy, false)?, answer(random, true)?];
            let m = drain(d, 32)?;
            assert!(m.speculation.proposed > 0);
            assert_eq!(
                m.speculation.proposed + m.speculation.terminal_accepts,
                m.speculation.accepted + m.speculation.rolled_back
            );
            assert_eq!(m.committed + m.speculation.rolled_back, m.scored);
            assert_eq!(m.speculation.draft_used, 0);
            if let Some(ref expected) = baseline {
                assert_eq!(&outputs, expected, "{size} {spec:?}");
            } else {
                baseline = Some(outputs);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires two T4s and both Qwen checkpoints"]
fn dual_page_pressure_and_scope_isolation() -> Result<()> {
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let ids = prompt(&dir, COUNT)?;
        let cfg = EngineConfig {
            pages: Some(6),
            ..config()
        };
        let d = launch(
            &dir,
            pipeline(None, false),
            cfg,
            ExecutionOptions::optimized(),
            SpeculationConfig::Off,
        )?;
        let router = d.client();

        // Two 42-token prefills occupy six pages. Decoding across the
        // next boundary forces eviction and replay of a partial generation.
        assert_eq!(ids.len(), 42);
        let a = router.submit_ids(ids.clone(), 12)?;
        let b = router.submit_ids(ids.clone(), 12)?;
        for r in [a, b] {
            assert_eq!(answer(r, false)?.ids, EXPECTED);
        }

        // Only the second request may reuse the two complete prefix pages.
        for scope in [13, 13, 14] {
            let r = router.submit_scoped(ids.clone(), 12, scope)?;
            assert_eq!(answer(r, false)?.ids, EXPECTED);
        }
        let m = drain(d, 6)?;
        assert_eq!(m.completed, 5);
        assert!(m.preemptions > 0 && m.replayed_positions > 0);
        assert_eq!(m.reused_positions, 32);
        assert_eq!(m.failed + m.cancelled, 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires two T4s and the 0.5B Qwen checkpoint"]
fn dual_rejection_cancel_backpressure_and_abort() -> Result<()> {
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("0.5B");
    let ids = prompt(&dir, COUNT)?;
    let cfg = EngineConfig {
        output_capacity: 1,
        ..config()
    };
    let options = ExecutionOptions::optimized();
    let invalid = pipeline(Some(Config::load(&dir)?.layers()), false);
    assert!(matches!(
        PlacementPlan::new(&dir, cfg, options, SpeculationConfig::Off, invalid),
        Err(GenerationError::Deployment(_))
    ));
    for placement in [
        pipeline(None, true),
        Placement {
            devices: vec![0, 1],
            parallelism: Parallelism::Data,
            ..Default::default()
        },
    ] {
        let d = launch(&dir, placement, cfg, options, SpeculationConfig::Off)?;
        let router = d.client();
        assert!(matches!(
            router.submit_ids(ids.clone(), 256),
            Err(GenerationError::Budget { .. })
        ));
        let stalled = router.submit_ids(ids.clone(), 12)?;
        let cancelled = router.submit_ids(ids.repeat(4), 12)?;
        cancelled.cancel();
        let unaffected = router.submit_ids(ids.clone(), 1)?;
        assert_eq!(
            cancelled.result.recv_timeout(TIMEOUT)??.finish,
            Finish::Cancelled
        );
        assert!(matches!(
            stalled.result.recv_timeout(TIMEOUT)?,
            Err(GenerationError::Backpressure)
        ));
        assert_eq!(answer(unaffected, false)?.ids, EXPECTED[..1]);
        assert_eq!(router.replica_health(), vec![true; router.replica_count()]);

        let a = router.submit_ids(ids.repeat(4), 12)?;
        let b = router.submit_ids(ids.repeat(4), 12)?;
        d.abort();
        for r in [a, b] {
            assert_eq!(r.result.recv_timeout(TIMEOUT)??.finish, Finish::Cancelled);
        }
        let m = drain(d, 32)?;
        assert_eq!(
            (m.completed, m.failed, m.stalled, m.cancelled),
            (1, 1, 1, 3)
        );
    }
    Ok(())
}

fn idle(router: &vulk::engine::Router, submitted: u64) -> Metrics {
    let start = std::time::Instant::now();
    loop {
        let m = router.metrics();
        if m.completed + m.cancelled + m.failed == submitted && m.active + m.waiting + m.paused == 0
        {
            assert_eq!(
                m.pages.reserved + m.pages.live + m.speculation.draft_used,
                0
            );
            assert_eq!(m.failed + m.invalid_rows + m.execution.pipeline_errors, 0);
            return m;
        }
        assert!(
            start.elapsed() < TIMEOUT,
            "missing final worker snapshot {m:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "requires two T4s and VULK_DUAL_SECONDS"]
fn dual_soak() -> Result<()> {
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let seconds = std::env::var("VULK_DUAL_SECONDS")?.parse::<u64>()?;
    let size = std::env::var("VULK_DUAL_TARGET")?;
    let kind = std::env::var("VULK_DUAL_MODE")?;
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let dir = root.join(&size);
    let ids = prompt(&dir, COUNT)?;
    let data = matches!(kind.as_str(), "data" | "adaptive");
    let pressure = kind == "pressure";
    let spec = match kind.as_str() {
        "spec" => SpeculationConfig::Model {
            model: root.join("0.5B"),
            width: 4,
        },
        "pressure" => SpeculationConfig::History { width: 4 },
        "data" | "adaptive" | "pipeline" => SpeculationConfig::Off,
        _ => return Err("unknown dual workload".into()),
    };
    let placement = if data {
        Placement {
            devices: vec![0, 1],
            parallelism: Parallelism::Data,
            ..Default::default()
        }
    } else {
        pipeline(None, false)
    };
    let pages = if pressure { 6 } else { 128 };
    let cfg = EngineConfig {
        context: 512,
        max_active: 8,
        pages: Some(pages),
        prefill_chunk: 32,
        ..Default::default()
    };
    let plan = PlacementPlan::new(&dir, cfg, ExecutionOptions::optimized(), spec, placement)?;
    let deployment = Deployment::launch(plan, Routing::Adaptive)?;
    let router = deployment.client();
    let mut baseline = None;
    let (mut rounds, mut submitted, mut report) = (0, 0, 0);
    let start = std::time::Instant::now();
    while rounds == 0 || start.elapsed().as_secs() < seconds {
        let count = if pressure {
            8
        } else {
            [1, 4, 8, 16][rounds % 4]
        };
        let mut requests = Vec::new();
        for i in 0..count {
            let mut input = ids.clone();
            let random = i % 2 == 1;
            let mut c = if random {
                seeded()
            } else {
                GenerationConfig::default()
            };
            c.max_new_tokens = if random { 16 } else { 12 };
            if random {
                c.seed = Some((rounds + i) as u64);
            }
            let mut scope = None;
            if kind == "adaptive" {
                if random {
                    input = ids.repeat(8);
                }
                scope = Some((i % 3) as u64);
            }
            requests.push(router.submit_ids_with(input, c, scope)?);
        }
        submitted += count as u64;
        for (i, r) in requests.into_iter().enumerate() {
            if count >= 8 && i == 0 {
                r.cancel();
                assert_eq!(r.result.recv_timeout(TIMEOUT)??.finish, Finish::Cancelled);
            } else {
                let a = answer(r, i % 2 == 1)?;
                if i % 2 == 0 {
                    assert_eq!(a.ids, EXPECTED);
                }
            }
        }
        let m = idle(&router, submitted);
        assert_eq!(
            m.pages.free + m.pages.idle,
            pages as usize * router.replica_count()
        );
        rounds += 1;
        if rounds == 5 || start.elapsed().as_secs() >= report {
            let topo = vulk::cuda::Topology::discover(&[0, 1])?;
            let free: Vec<_> = topo.devices.iter().map(|d| d.free).collect();
            if rounds >= 5 {
                let initial = baseline.get_or_insert_with(|| free.clone());
                for (a, b) in initial.iter().zip(&free) {
                    assert!(*a <= b + (64 << 20), "device memory growth exceeds 64 MiB");
                }
            }
            println!(
                "{kind} {size} {:?} rounds={rounds} free={free:?} ids={} completed={} preemptions={} cancelled={} routing={:?}",
                start.elapsed(),
                m.committed,
                m.completed,
                m.preemptions,
                m.cancelled,
                router.routing_metrics()
            );
            report = start.elapsed().as_secs() + 60;
        }
    }
    let m = drain(deployment, pages as usize)?;
    assert_eq!(m.completed + m.cancelled, submitted);
    assert_eq!(m.failed + m.invalid_rows + m.execution.pipeline_errors, 0);
    if rounds >= 4 {
        assert!(m.cancelled > 0);
        if pressure {
            assert!(m.preemptions > 0);
        }
        if kind == "spec" {
            assert!(m.speculation.model > 0 && m.speculation.proposed > 0);
        }
        if kind == "adaptive" {
            assert!(m.reused_positions > 0);
        }
        if data {
            assert!(router.routing_metrics().assignments.iter().all(|&n| n > 0));
        } else {
            assert!(m.execution.pipeline_overlaps > 0 && m.execution.transfer_bytes > 0);
        }
    }
    println!(
        "final {kind} {size} {:?} rounds={rounds} ids={} completed={} cancelled={} failed={} preemptions={} proposed={} reuse={} transfer={} routing={:?}",
        start.elapsed(),
        m.committed,
        m.completed,
        m.cancelled,
        m.failed,
        m.preemptions,
        m.speculation.proposed,
        m.reused_positions,
        m.execution.transfer_bytes,
        router.routing_metrics()
    );
    Ok(())
}

#[test]
#[ignore = "paired two-T4 benchmark with both checkpoints"]
fn dual_throughput() -> Result<()> {
    use Parallelism::*;
    use Routing::*;
    use vulk::engine::Profiling;
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    for size in ["0.5B", "3B"] {
        let dir = root.join(size);
        let ids = prompt(&dir, COUNT)?;
        for (mode, policy, skew, overlap) in [
            (Single, Adaptive, false, true),
            (Data, Adaptive, false, true),
            (Data, RoundRobin, true, true),
            (Data, LeastLoaded, true, true),
            (Data, Adaptive, true, true),
            (Pipeline, Adaptive, false, false),
            (Pipeline, Adaptive, false, true),
        ] {
            let placement = Placement {
                parallelism: mode,
                devices: if mode == Single { vec![0] } else { vec![0, 1] },
                ..Default::default()
            };
            let options = ExecutionOptions {
                overlap,
                profile: if mode == Pipeline {
                    Profiling::Summary
                } else {
                    Profiling::Off
                },
                ..ExecutionOptions::optimized()
            };
            let cfg = EngineConfig {
                context: 512,
                max_active: if skew { 8 } else { 32 },
                ..Default::default()
            };
            let plan = PlacementPlan::new(&dir, cfg, options, SpeculationConfig::Off, placement)?;
            let d = Deployment::launch(plan, policy)?;
            let router = d.client();
            let count = if skew || mode == Pipeline { 32 } else { 128 };
            let work: Vec<_> = (0..count)
                .map(|i| {
                    if skew && i % 2 == 0 {
                        ids.repeat(9)
                    } else {
                        ids.clone()
                    }
                })
                .collect();
            let mut rates = Vec::new();
            for trial in 0..=5 {
                let start = std::time::Instant::now();
                let jobs: Vec<_> = work
                    .iter()
                    .map(|input| router.submit_ids(input.clone(), 12))
                    .collect::<std::result::Result<_, _>>()?;
                let mut tokens = 0;
                for (i, job) in jobs.into_iter().enumerate() {
                    let a = answer(job, false)?;
                    if work[i] == ids {
                        assert_eq!(a.ids, EXPECTED);
                    }
                    tokens += a.ids.len();
                }
                let rate = tokens as f64 / start.elapsed().as_secs_f64();
                if trial != 0 {
                    rates.push(rate);
                }
                idle(&router, (trial + 1) * count);
            }
            d.join()?;
            rates.sort_by(f64::total_cmp);
            let m = router.metrics();
            let e = m.execution;
            println!(
                "dual {size} {mode:?} {policy:?} skew={skew} overlap={overlap} count={count} median={:.2} range={:.2}..{:.2} first_p95={:?} gap_p95={:?} ids={} stages={:?} bytes={} link_wait={:?} routing={:?}",
                rates[2],
                rates[0],
                rates[4],
                m.ttft.percentile(95),
                m.visible_gap.percentile(95),
                m.committed,
                e.device_ms,
                e.transfer_bytes,
                e.transfer_time,
                router.routing_metrics()
            );
            assert_eq!(m.completed, 6 * count);
            assert_eq!(m.failed + m.rejected + m.cancelled, 0);
            if mode == Pipeline {
                assert_eq!(e.pipeline_overlaps > 0, overlap);
            }
        }
    }
    Ok(())
}
