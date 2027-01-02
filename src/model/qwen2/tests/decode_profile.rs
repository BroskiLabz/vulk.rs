//! Compare ordinary replay with per-stage timings on exactly the same resident history.
use super::*;
use crate::{
    batch::Batch,
    cuda::Graphs,
    engine::{ExecutionMetrics, Profiling},
    model::cache::BLOCK,
};

#[test]
#[ignore = "T4, Qwen 3B, sustained single-row direct and graph execution"]
fn phase922_decode_profile() -> Result<(), Box<dyn Error>> {
    let device = Cuda::new(0)?;
    let (gpu, _lease) = device.acquire(true)?;
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("3B");
    let capacity: usize = 4096;
    let pages = capacity.div_ceil(BLOCK);
    let (mut model, _) = Qwen2::pooled(
        gpu,
        &dir,
        Config::load(&dir)?,
        capacity,
        (1, 128),
        Some(pages.try_into()?),
        ExecutionOptions::optimized(),
    )?;
    let mut graphs = Graphs::default();
    graphs.capture(
        gpu,
        &mut model,
        1,
        capacity,
        pages as u32,
        &mut ExecutionMetrics::default(),
    )?;
    let timeline = Timeline::new(gpu, Profiling::Detailed, model.layers())?;
    let mut batch = Batch::new(capacity);
    let ids: Vec<_> = (0..capacity)
        .map(|i| 1000 + (i * 37 % 4093) as u32)
        .collect();
    for n in [2048, 3968] {
        for start in (0..n).step_by(128) {
            batch.clear();
            let end = start + 128;
            batch.push(
                &ids[start..end],
                start,
                (0..end.div_ceil(BLOCK)).map(|i| quality::mapped_page(i, pages)),
                false,
            )?;
            model.packed(&batch)?;
            // The graph worker disables event tracking. A scoreless prefill has
            // no readback to fence the pinned input before the next upload.
            gpu.stream().synchronize()?;
        }
        for pos in n..n + 31 {
            batch.clear();
            batch.push(
                &ids[pos..=pos],
                pos,
                (0..=pos / BLOCK).map(|i| quality::mapped_page(i, pages)),
                true,
            )?;
            let graph = graphs.find(&batch).ok_or("missing long decode graph")?;
            let mut stats = ExecutionMetrics::default();
            let mut first: Option<Vec<f16>> = None;
            // Overwrite the same KV slot. Alternate which route runs first.
            for replay in [pos % 2 == 0, pos % 2 != 0] {
                timeline.mark(gpu, "start")?;
                let logits = model
                    .dispatch(&batch, &timeline, replay.then_some(graph))?
                    .ok_or("missing logits")?;
                if !replay {
                    timeline.mark(gpu, "gather_head")?;
                }
                let data = gpu.stream().clone_dtoh(&logits)?;
                gpu.stream().synchronize()?;
                timeline.collect(&mut stats)?;
                assert!(data.iter().all(|x| x.is_finite()));
                if let Some(expected) = &first {
                    assert_eq!(data.len(), expected.len());
                    assert!(
                        data.iter()
                            .zip(expected)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "replay drift at {pos}"
                    );
                } else {
                    first = Some(data);
                }
            }
            for label in [
                "kv_scan",
                "attention",
                "gate_up",
                "down",
                "gather_head",
                "graph",
            ] {
                assert!(stats.device_ms[label] > 0.0, "missing timing for {label}");
            }
            println!(
                "decode_profile {pos} {}",
                serde_json::to_string(&stats.device_ms)?
            );
        }
    }
    Ok(())
}
