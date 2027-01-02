//! Shared integration test for the two temporary CI builds. Keep the Phase 9
//! throughput and rolling counters, then emit the five measured trials per batch.
use std::{
    error::Error,
    path::PathBuf,
    time::{Instant, SystemTime},
};
use vulk::{
    cuda::Cuda,
    engine::{Engine, EngineConfig, ExecutionOptions},
    model::{Config, Message, Tokenizer, WeightPrecision},
};

#[test]
#[ignore = "Kaggle T4, all three pinned models"]
fn phase9_default_latency() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    for size in ["0.5B", "3B", "SmolLM2"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let ids = tok.encode(&tok.render_chat(&[Message::User(
            "Count from 1 to 10, separated by commas.".into(),
        )])?)?;
        let options = ExecutionOptions {
            precision: WeightPrecision::Fp16,
            ..ExecutionOptions::optimized()
        };
        let start = Instant::now();
        let mut engine = Engine::load_with(&gpu, &dir, EngineConfig::default(), options)?;
        let load = start.elapsed();
        let client = engine.client();
        let mut windows = Vec::new();
        for batch in [1, 8, 32] {
            let mut rates = Vec::new();
            for trial in 0..=5 {
                let wall = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?;
                let start = Instant::now();
                let requests = (0..batch)
                    .map(|_| client.submit_ids(ids.clone(), 12))
                    .collect::<Result<Vec<_>, _>>()?;
                while engine.step()? {}
                let elapsed = start.elapsed();
                let mut outputs = Vec::with_capacity(batch);
                for request in requests {
                    let result = request.result.try_recv()??;
                    let tokens = result.request.output();
                    assert_eq!(tokens.len(), 12);
                    outputs.push(tokens.to_vec());
                }
                if trial > 0 {
                    rates.push((batch * 12) as f64 / elapsed.as_secs_f64());
                    let metrics = engine.metrics();
                    assert_eq!(metrics.no_text, 0);
                    windows.push(serde_json::json!({
                        "model": size, "batch": batch, "trial": trial,
                        "start_ns": wall.as_nanos(), "elapsed_ns": elapsed.as_nanos(),
                        "first_ns": metrics.ttft.recent_ns(batch),
                        "itl_ns": metrics.itl.recent_ns(batch * 11),
                        "ids": outputs,
                    }));
                }
            }
            rates.sort_by(f64::total_cmp);
            println!(
                "precision {size} fp16 batch={batch} median={:.2} IDs/s range={:.2}..{:.2}",
                rates[2], rates[0], rates[4]
            );
        }
        let m = engine.metrics();
        assert_eq!(m.completed, 6 * (1 + 8 + 32));
        assert_eq!(m.failed + m.rejected + m.cancelled + m.invalid_rows, 0);
        println!(
            "summary {size} fp16 load={load:?} rolling p95 first={:?} ITL={:?} {:?}",
            m.ttft.percentile(95),
            m.itl.percentile(95),
            m.execution
        );
        for window in windows {
            println!("vulk_trial {window}");
        }
        let req = client.submit_ids(vec![198; 4094], 2)?;
        while engine.step()? {}
        assert!(!req.result.try_recv()??.request.output().is_empty());
        assert_eq!(
            engine.metrics().pages.live + engine.metrics().pages.reserved,
            0
        );
    }
    Ok(())
}
