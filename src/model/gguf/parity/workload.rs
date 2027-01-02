//! Explicit T4 acceptance and measurements. Only invoked by the GGUF suite.
use super::*;
use crate::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions, OffloadConfig, OffloadPolicy},
    sampling::GenerationConfig,
};
use serde_json::{Value as Json, json};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const LONG_CONTEXT: usize = 16384 + 32;

pub(super) fn fixed(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        banned_tokens: vec![tokenizer::BOS, tokenizer::EOS],
        ..Default::default()
    }
}

fn sequence(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (1000 + (i * 37 + n) % 4093) as u32)
        .collect()
}

fn idle(engine: &Engine<'_>) {
    let m = engine.metrics();
    assert_eq!(m.active + m.waiting + m.paused, 0);
    assert_eq!(m.pages.live + m.pages.reserved, 0);
    assert_eq!(m.failed + m.rejected + m.invalid_rows, 0);
    assert_eq!(
        m.kv.host_used + m.kv.inflight_pages + m.kv.saved_requests,
        0
    );
    assert_eq!(m.kv.transfer_failures, 0);
}

fn stamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn measure(
    e: &mut Engine<'_>,
    ids: &[u32],
    batch: usize,
    settings: GenerationConfig,
    scope: Option<u64>,
) -> Result<Json> {
    let before = e.metrics();
    let limit = settings.max_new_tokens;
    let start_ns = stamp();
    let start = Instant::now();
    let mut requests = Vec::with_capacity(batch);
    for _ in 0..batch {
        requests.push(e.submit_ids_with(ids.to_vec(), settings.clone(), scope)?);
    }
    while e.step()? {}
    let elapsed = start.elapsed().as_nanos() as u64;
    let end_ns = stamp();
    // Everything below, including result comparisons, is outside the timer.
    let m = e.metrics();
    let mut outputs = Vec::new();
    let mut capacity_stops = 0;
    let mut length_stops = 0;
    for response in requests {
        let got = match response.result.try_recv()? {
            Err(generation::GenerationError::Budget { .. }) => {
                capacity_stops += 1;
                continue;
            }
            other => other?,
        };
        if got.finish == Finish::Length {
            length_stops += 1;
        }
        assert_eq!(got.request.output().len(), limit);
        outputs.push(got.request.output().to_vec());
    }
    assert_eq!(capacity_stops, 0, "post-admission budget errors");
    assert_eq!(length_stops, batch);
    idle(e);
    let completed = m.completed - before.completed;
    assert_eq!(completed, batch as u64);
    let visible = completed - (m.no_text - before.no_text);
    let committed = m.committed - before.committed;
    assert_eq!(committed, (batch * limit) as u64);
    let gaps = (committed - completed) as usize;
    let itl = m.itl.since_ns(&before.itl, gaps);
    let first = m.ttft.since_ns(&before.ttft, visible as usize);
    let (p, b) = (&m.probe, &before.probe);
    let first_token = p.first_token.since_ns(&b.first_token, batch);
    let end_to_end = p.end_to_end.since_ns(&b.end_to_end, batch);
    let checked_gaps = m.visible_gap.new_samples(&before.visible_gap);
    Ok(json!({
        "batch": batch, "input": ids.len(), "output": limit, "ids": outputs,
        "start_ns": start_ns, "end_ns": end_ns, "elapsed_ns": elapsed,
        "first_ns": first, "itl_ns": itl, "completed": completed,
        "first_token_ns": first_token,
        "end_to_end_ns": end_to_end, "visible_gap_ns": checked_gaps,
        "prefill_exec_ns": (p.prefill - b.prefill).as_nanos() as u64,
        "decode_exec_ns": (p.decode - b.decode).as_nanos() as u64,
        "replay_exec_ns": (p.replay - b.replay).as_nanos() as u64,
        "mixed_exec_ns": (p.mixed - b.mixed).as_nanos() as u64,
        "capacity_stops": capacity_stops, "length_stops": length_stops,
        "rejected": m.rejected - before.rejected, "failed": m.failed - before.failed,
        "cancelled": m.cancelled - before.cancelled,
        "prefilled": m.prefilled - before.prefilled,
        "skipped": m.reused_positions - before.reused_positions,
        "preemptions": m.preemptions - before.preemptions,
        "replay": m.replayed_positions - before.replayed_positions,
        "offload_bytes": m.kv.offload_bytes - before.kv.offload_bytes,
        "restore_bytes": m.kv.restore_bytes - before.kv.restore_bytes,
        "transfer_ns": (m.kv.transfer_time - before.kv.transfer_time).as_nanos() as u64,
        "host_capacity": m.kv.host_capacity, "pinned_bytes": m.kv.pinned_bytes,
        "page_bytes": m.kv.page_bytes, "pool_bytes": m.kv.payload_bytes,
        "graph_replays": m.execution.graph_replays - before.execution.graph_replays
    }))
}

fn prefix(e: &mut Engine<'_>, n: usize, scope: u64, steps: usize) -> Result<Vec<Json>> {
    let ids = sequence(n);
    let mut rows = Vec::new();
    for (i, key) in [Some(scope), Some(scope), Some(scope + 1), None]
        .into_iter()
        .enumerate()
    {
        let row = measure(e, &ids, 1, fixed(steps), key)?;
        let expected = if i == 1 { (n - 1) / 16 * 16 } else { 0 };
        assert_eq!(row["skipped"], expected);
        assert_eq!(row["prefilled"], n - expected);
        rows.push(row);
    }
    Ok(rows)
}

fn rss_kib(label: &str) -> Option<u64> {
    let data = fs::read_to_string("/proc/self/status").ok()?;
    let line = data.lines().find(|s| s.starts_with(label))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn descriptors() -> Option<usize> {
    Some(fs::read_dir("/proc/self/fd").ok()?.count())
}

fn boundary(gpu: &Cuda, path: &Path, graphs: bool) -> Result<Vec<Json>> {
    let cfg = EngineConfig {
        context: LONG_CONTEXT,
        max_active: 4,
        pages: Some((LONG_CONTEXT / 16) as u32),
        ..Default::default()
    };
    let options = ExecutionOptions {
        graphs,
        ..ExecutionOptions::optimized()
    };
    let mut e = Engine::load_with(gpu, path, cfg, options)?;
    let mut traces = Vec::new();
    for n in [509, 2045, 4093, 8192, 16384] {
        let rows = prefix(&mut e, n, n as u64 * 2, if n == 4093 { 3 } else { 6 })?;
        for (case, row) in rows.iter().enumerate() {
            traces.push(json!({
                "length": n, "case": case, "graphs": graphs,
                "skipped": row["skipped"], "prefilled": row["prefilled"],
                "ids": row["ids"]
            }));
        }
    }
    // One request is cancelled after a prefill chunk while three others finish.
    let cancelled = e.submit_ids_with(sequence(1024), fixed(8), None)?;
    let mut others = Vec::new();
    for n in [17, 128, 511] {
        others.push(e.submit_ids_with(sequence(n), fixed(8), None)?);
    }
    assert!(e.step()?);
    cancelled.cancel();
    while e.step()? {}
    assert_eq!(cancelled.result.try_recv()??.finish, Finish::Cancelled);
    for response in others {
        let got = response.result.try_recv()??;
        assert_eq!(got.finish, Finish::Length);
        assert_eq!(got.request.output().len(), 8);
        traces.push(json!({"concurrent_ids": got.request.output()}));
    }
    assert_eq!(e.metrics().cancelled, 1);
    let metrics = e.metrics().execution;
    assert_eq!(metrics.graph_replays > 0, graphs);
    assert_eq!(metrics.capture_failures, 0);
    idle(&e);
    Ok(traces)
}

#[test]
#[ignore = "requires the pinned models on a single T4"]
fn gguf_boundary_parity() -> Result<()> {
    let gpu = Cuda::new(0)?;
    for (size, hash) in PINS {
        let (dir, file, _) = inputs(size, hash)?;
        for graphs in [false, true] {
            let reference = boundary(&gpu, &dir, graphs)?;
            let candidate = boundary(&gpu, &file, graphs)?;
            assert_eq!(reference, candidate, "{size} graphs={graphs}");
            println!("GGUF_BOUNDARY {size} {graphs} {}", json!(candidate));
        }
        println!("GGUF_OK gguf_boundary_parity {size}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned models on a single T4"]
fn gguf_reload() -> Result<()> {
    let gpu = Cuda::new(0)?;
    for (size, hash) in PINS {
        let (_, path, _) = inputs(size, hash)?;
        let cfg = EngineConfig {
            max_active: 1,
            pages: Some(256),
            ..Default::default()
        };
        let mut samples = Vec::new();
        for cycle in 0..4 {
            let mut engine = Engine::load(&gpu, &path, cfg)?;
            measure(&mut engine, &[42; 32], 1, fixed(4), None)?;
            drop(engine);
            gpu.stream().synchronize()?;
            let (free, _) = gpu.stream().context().mem_get_info()?;
            let fd = descriptors();
            let rss = rss_kib("VmRSS:");
            println!("GGUF_RELOAD {size} {cycle} {free} {fd:?} {rss:?}");
            samples.push((free, fd, rss));
        }
        // Ignore the first allocator and CUDA library initialization.
        let (initial, handles, host) = samples[1];
        for &(free, fd, rss) in &samples[2..] {
            assert!(
                initial.saturating_sub(free) <= 64 << 20,
                "GPU memory growth"
            );
            if let (Some(a), Some(b)) = (handles, fd) {
                assert!(b <= a, "open file descriptors grew after unloading");
            }
            if let (Some(a), Some(b)) = (host, rss) {
                assert!(b.saturating_sub(a) <= 128 << 10, "resident memory growth");
            }
        }
        println!("GGUF_OK gguf_reload {size}");
    }
    Ok(())
}

fn profile_tokenizer(path: &Path) -> Result<(Vec<u32>, Json)> {
    let before = rss_kib("VmRSS:");
    let start = Instant::now();
    let cfg = Config::load(path)?;
    let metadata = start.elapsed();
    let tokenizer = Tokenizer::load(path, &cfg)?;
    let ready = start.elapsed();
    let text = tokenizer.render_chat(&[Message::User(
        "Count from 1 to 10, separated by commas.".into(),
    )])?;
    let ids = tokenizer.encode(&text)?;
    let mut encoding = Vec::new();
    for _ in 0..32 {
        let start = Instant::now();
        let actual = tokenizer.encode(&text)?;
        encoding.push(start.elapsed().as_nanos() as u64);
        assert_eq!(ids, actual);
    }
    let profile = json!({
        "metadata_ns": metadata.as_nanos() as u64,
        "tokenizer_ready_ns": ready.as_nanos() as u64,
        "encoding_ns": encoding, "rss_before_kib": before,
        "rss_ready_kib": rss_kib("VmRSS:"), "peak_kib": rss_kib("VmHWM:")
    });
    Ok((ids, profile))
}

fn pressure(gpu: &Cuda, path: &Path, ids: &[u32], pages: u32, auto: bool) -> Result<Vec<Json>> {
    let mut options = ExecutionOptions::optimized();
    if auto {
        options.offload = OffloadConfig {
            policy: OffloadPolicy::Auto,
            host_bytes: 64 << 20,
        };
    }
    let cfg = EngineConfig {
        context: 1088,
        max_active: 2,
        pages: Some(pages),
        ..Default::default()
    };
    let mut engine = Engine::load_with(gpu, path, cfg, options)?;
    // Admission must reject a request beyond the physical KV capacity.
    // A refusal is not an early stop of a request that was already admitted.
    let mut capacity_rejections = 0;
    if pages == 64 {
        assert!(matches!(
            engine.submit_ids(vec![42; 1024], 1),
            Err(generation::GenerationError::Budget { capacity: 1024, .. })
        ));
        capacity_rejections += 1;
    }
    let prompt: Vec<_> = ids.iter().copied().cycle().take(512).collect();
    let mut rows = Vec::new();
    for trial in 0..5 {
        let mut row = measure(&mut engine, &prompt, 2, fixed(12), None)?;
        row["admission_probe_rejections"] = json!(if trial == 0 { capacity_rejections } else { 0 });
        row["warmup"] = json!(trial == 0);
        row["trial"] = json!(trial);
        assert_eq!(row["preemptions"], u64::from(pages == 64));
        if !auto {
            assert_eq!(row["replay"], if pages == 64 { 512 } else { 0 });
        }
        rows.push(row);
    }
    Ok(rows)
}

#[test]
#[ignore = "driven by tools/bench/gguf_stage1.py after the correctness gates"]
fn gguf_measure() -> Result<()> {
    let size = env::var("VULK_GGUF_SIZE")?;
    let kind = env::var("VULK_GGUF_FORMAT")?;
    assert!(PINS.iter().any(|p| p.0 == size));
    let path = match kind.as_str() {
        "dir" => PathBuf::from(env::var("VULK_MODELS")?).join(&size),
        "gguf" => PathBuf::from(env::var("VULK_GGUF")?)
            .join(&size)
            .join(format!("{size}.gguf")),
        _ => return Err("unexpected format".into()),
    };
    let gpu = Cuda::new(0)?;
    let (ids, profile) = profile_tokenizer(&path)?;
    let start = Instant::now();
    let cfg = EngineConfig {
        pages: Some(1024),
        ..EngineConfig::default()
    };
    let mut e = Engine::load(&gpu, &path, cfg)?;
    e.synchronize_for_measurement()?;
    let load_ns = start.elapsed().as_nanos() as u64;
    let loaded_kib = rss_kib("VmRSS:");
    let mut groups = json!({});
    for batch in [1, 8, 32] {
        let mut rows = Vec::new();
        for trial in 0..=5 {
            let config = GenerationConfig {
                max_new_tokens: 12,
                ..Default::default()
            };
            let mut row = measure(&mut e, &ids, batch, config, None)?;
            row["trial"] = json!(trial);
            row["warmup"] = json!(trial == 0);
            rows.push(row);
        }
        groups[format!("batch-{batch}")] = json!(rows);
    }
    let m = e.metrics();
    let legacy = json!({
        "first_ns": m.ttft.percentile(95).unwrap().as_nanos() as u64,
        "itl_ns": m.itl.percentile(95).unwrap().as_nanos() as u64
    });
    let mut scopes = Vec::new();
    for n in [256, 257] {
        scopes.push(prefix(&mut e, n, n as u64 * 2, 4)?);
    }
    drop(e);
    let long = EngineConfig {
        context: LONG_CONTEXT,
        max_active: 1,
        pages: Some((LONG_CONTEXT / 16) as u32),
        ..Default::default()
    };
    let mut e = Engine::load(&gpu, &path, long)?;
    for n in [128, 512, 2048, 3968, 8192, 16384] {
        let prompt = sequence(n);
        let mut rows = Vec::new();
        for trial in 0..=2 {
            let mut row = measure(&mut e, &prompt, 1, fixed(32), None)?;
            row["trial"] = json!(trial);
            row["warmup"] = json!(trial == 0);
            rows.push(row);
        }
        groups[format!("context-{n}")] = json!(rows);
    }
    drop(e);
    for (pages, auto) in [(68, false), (64, false), (64, true)] {
        let rows = pressure(&gpu, &path, &ids, pages, auto)?;
        groups[format!("pressure-{pages}-{auto}")] = json!(rows);
    }
    let record = json!({
        "size": size, "format": kind, "load_ns": load_ns, "tokenizer": profile,
        "loaded_kib": loaded_kib, "capture_ns": m.execution.capture_time.as_nanos() as u64,
        "captures": m.execution.captures, "capture_failures": m.execution.capture_failures,
        "legacy_rolling_p95": legacy, "input_ids": ids, "groups": groups, "prefix": scopes,
        "weight_bytes": m.execution.weight_bytes, "workspace_bytes": m.execution.workspace_bytes,
        "peak_host_kib": rss_kib("VmHWM:")
    });
    let output = PathBuf::from(env::var("VULK_GGUF_OUTPUT")?);
    let file = File::create_new(output)?;
    serde_json::to_writer(file, &record)?;
    Ok(())
}
