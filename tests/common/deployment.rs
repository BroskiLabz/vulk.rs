use std::{error::Error, path::Path, sync::Mutex, time::Duration};
use vulk::{
    distributed::{Parallelism, Placement, PlacementPlan},
    engine::{
        Deployment, EngineConfig, ExecutionOptions, Metrics, Response, Routing, SpeculationConfig,
    },
    generation::{Finish, GenerationError},
    model::{Config, Message, Tokenizer},
    sampling::GenerationConfig,
};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub static GPUS: Mutex<()> = Mutex::new(());
pub const TIMEOUT: Duration = Duration::from_secs(120);
pub const COUNT: &str = "Count from 1 to 10, separated by commas.";
pub fn launch(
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

pub fn prompt(dir: &Path, content: &str) -> Result<Vec<u32>> {
    let tok = Tokenizer::load(dir, &Config::load(dir)?)?;
    Ok(tok.encode(&tok.render_chat(&[Message::User(content.to_owned())])?)?)
}

#[derive(Debug, PartialEq, Eq)]
pub struct Answer {
    pub ids: Vec<u32>,
    pub text: String,
    pub finish: Finish,
}

pub fn answer(r: Response, details: bool) -> Result<Answer> {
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

pub fn drain(deployment: Deployment, pages: usize) -> Result<Metrics> {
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

pub fn seeded() -> GenerationConfig {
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

pub fn idle(router: &vulk::engine::Router, submitted: u64) -> Metrics {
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

pub fn soak(
    dir: &Path,
    kind: &str,
    placement: Placement,
    options: ExecutionOptions,
    spec: SpeculationConfig,
    expected: Option<&[u32]>,
) -> Result<Metrics> {
    let seconds = std::env::var("VULK_DUAL_SECONDS")?.parse::<u64>()?;
    let size = dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("model name")?;
    let ids = prompt(dir, COUNT)?;
    let devices = placement.devices.clone();
    let mode = placement.parallelism;
    let mut expected = expected.map(Vec::from);
    let pressure = kind == "pressure";
    let pages = if pressure { 6 } else { 128 };
    let cfg = EngineConfig {
        context: 512,
        max_active: 8,
        pages: Some(pages),
        prefill_chunk: 32,
        ..Default::default()
    };
    let plan = PlacementPlan::new(dir, cfg, options, spec, placement)?;
    let deployment = Deployment::launch(plan, Routing::Adaptive)?;
    let router = deployment.client();
    let mut baseline = None;
    let (mut rounds, mut submitted, mut report) = (0, 0, 0);
    let start = std::time::Instant::now();
    while rounds < 5 || start.elapsed().as_secs() < seconds {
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
                    assert!(!a.text.is_empty());
                    // Quantized outputs may differ from FP16. Compare every subsequent
                    // batch with the first greedy answer on the same checkpoint.
                    match &expected {
                        Some(ids) => assert_eq!(&a.ids, ids),
                        None => expected = Some(a.ids),
                    }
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
            let topo = vulk::cuda::Topology::discover(&devices)?;
            let free: Vec<_> = topo.devices.iter().map(|d| d.free).collect();
            if rounds >= 5 {
                let initial = baseline.get_or_insert_with(|| free.clone());
                for (a, b) in initial.iter().zip(&free) {
                    assert!(*a <= b + (64 << 20), "device memory growth exceeds 64 MiB");
                }
            }
            assert!(router.replica_health().into_iter().all(|r| r));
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
    if mode == Parallelism::Data {
        assert!(router.routing_metrics().assignments.iter().all(|&n| n > 0));
    } else if mode == Parallelism::Pipeline {
        assert!(m.execution.pipeline_overlaps > 0 && m.execution.transfer_bytes > 0);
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
    Ok(m)
}
