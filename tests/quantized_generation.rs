#![cfg(feature = "cuda")]
//! Compare packed weights with the ordinary decoder at the same precision.
#[path = "common/deployment.rs"]
mod deployment;
#[path = "common/precision.rs"]
mod precision;
use deployment::*;
use std::path::PathBuf;
use vulk::{
    distributed::{Parallelism, Placement},
    engine::{EngineConfig, ExecutionOptions, Metrics, SpeculationConfig},
    generation::Finish,
    model::{Config, WeightPrecision, quantization::WeightFootprint},
};

fn weights(
    config: &Config,
    options: ExecutionOptions,
    mode: Parallelism,
    draft: Option<&Config>,
    m: &Metrics,
) -> Result<()> {
    let replicas = if mode == Parallelism::Data { 2 } else { 1 };
    let stages = if mode == Parallelism::Pipeline { 2 } else { 1 };
    let weights =
        |c: &Config, precision| WeightFootprint::new(c, 0..c.layers(), precision, options.fused);
    let target = weights(config, options.precision)?;
    let (mut resident, mut scales, mut scratch) =
        (target.resident, target.scale_bytes, target.scratch * stages);
    if let Some(c) = draft {
        let w = weights(c, options.draft_precision)?;
        resident += w.resident;
        scales += w.scale_bytes;
        scratch += w.scratch;
    }
    let e = &m.execution;
    assert_eq!(e.precision, options.precision);
    assert_eq!(e.draft_precision, options.draft_precision);
    assert_eq!(e.weight_bytes, resident * replicas);
    assert_eq!(e.scale_bytes, scales * replicas);
    assert_eq!(
        e.quantization_workspace_bytes,
        2 * scratch as u64 * replicas
    );
    assert!(e.workspace_bytes >= e.quantization_workspace_bytes);
    assert_eq!(e.quantized_projections > 0, scales > 0);
    assert!(e.projection_fallbacks <= e.quantized_projections);
    if options.precision != WeightPrecision::Fp16 {
        if options.fused {
            // Decode is packed. Small prefill batches may be packed too.
            assert!(e.projection_fallbacks < e.quantized_projections);
        } else {
            assert!(e.projection_fallbacks > 0);
            assert_eq!(e.projection_fallbacks, e.quantized_projections);
        }
    }
    assert_eq!(e.direct + e.graph_replays, m.steps);
    if options.graphs {
        assert!(e.captures > 0);
        // An entire model-draft response can have non-capturable verify shapes.
        if draft.is_none() {
            assert!(e.graph_replays > 0);
        }
    } else {
        assert_eq!(e.captures as u64 + e.graph_replays, 0);
    }
    if mode == Parallelism::Pipeline {
        assert_eq!(
            e.transfer_bytes,
            2 * config.hidden_size() as u64 * (m.positions + m.scored)
        );
        assert_eq!(e.pipeline_batches, m.steps);
    } else {
        assert_eq!(e.transfer_bytes, 0);
    }
    println!(
        "{:?} {:?} graphs={} replicas={replicas} bytes={} scales={} scratch={} replays={} ids={}",
        options.precision,
        mode,
        options.graphs,
        e.weight_bytes,
        e.scale_bytes,
        e.quantization_workspace_bytes,
        e.graph_replays,
        m.committed
    );
    Ok(())
}

#[test]
#[ignore = "T4, VULK_DUAL_MODE and VULK_DUAL_SECONDS, two T4s for data and pipeline"]
fn phase8_soak() -> Result<()> {
    use WeightPrecision::*;
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let name = std::env::var("VULK_DUAL_MODE")?;
    let mut opts = ExecutionOptions {
        precision: Int4,
        ..ExecutionOptions::optimized()
    };
    let mut mode = Parallelism::Single;
    let mut size = "3B";
    let mut spec = SpeculationConfig::Off;
    match name.as_str() {
        "int8" => {
            opts.precision = Int8;
            opts.graphs = false;
        }
        "int4" => opts.graphs = false,
        "graphs" => {}
        "spec" => {
            opts.draft_precision = Int8;
            spec = SpeculationConfig::Model {
                model: root.join("0.5B"),
                width: 4,
            };
        }
        "data" => mode = Parallelism::Data,
        "pipeline" => mode = Parallelism::Pipeline,
        "pressure" => spec = SpeculationConfig::History { width: 4 },
        "small" => size = "0.5B",
        "mixed" => opts.precision = Mixed,
        "smol" => {
            size = "SmolLM2";
            opts.precision = Int8;
        }
        _ => return Err("unknown quantized workload".into()),
    }
    opts.precision = precision::selected(size, opts.precision)?.parse()?;
    opts.draft_precision = precision::selected("0.5B", opts.draft_precision)?.parse()?;
    let dir = root.join(size);
    let draft = if name == "spec" {
        Some(Config::load(&root.join("0.5B"))?)
    } else {
        None
    };
    let m = soak(&dir, &name, placement(mode), opts, spec, None)?;
    weights(&Config::load(&dir)?, opts, mode, draft.as_ref(), &m)
}

fn placement(mode: Parallelism) -> Placement {
    Placement {
        parallelism: mode,
        devices: if mode == Parallelism::Single {
            vec![0]
        } else {
            vec![0, 1]
        },
        ..Default::default()
    }
}

#[test]
#[ignore = "T4 and all pinned checkpoints"]
fn phase8_generation_single() -> Result<()> {
    generation(false)
}

#[test]
#[ignore = "two T4s and all pinned checkpoints"]
fn phase8_generation_dual() -> Result<()> {
    generation(true)
}

fn generation(dual: bool) -> Result<()> {
    use Parallelism::*;
    use WeightPrecision::*;
    let _lock = GPUS.lock().unwrap_or_else(|e| e.into_inner());
    let root = PathBuf::from(std::env::var("VULK_MODELS")?);
    let sizes = match std::env::var("VULK_DUAL_TARGET").as_deref() {
        Err(std::env::VarError::NotPresent) => vec!["0.5B", "3B", "SmolLM2"],
        Ok("0.5B") => vec!["0.5B"],
        Ok("3B") => vec!["3B"],
        Ok("SmolLM2") => vec!["SmolLM2"],
        _ => return Err("unknown checkpoint".into()),
    };
    for size in sizes {
        let dir = root.join(size);
        let config = Config::load(&dir)?;
        let prompt = prompt(&dir, COUNT)?;
        for precision in precision::modes(size, [Int8, Int4, Fp16], Mixed) {
            if precision == Fp16 && (dual || size == "0.5B") {
                continue;
            }
            let precision = precision::selected(size, precision)?.parse::<WeightPrecision>()?;
            let direct = ExecutionOptions {
                precision,
                ..Default::default()
            };
            let optimized = ExecutionOptions {
                precision,
                ..ExecutionOptions::optimized()
            };
            let cfg = EngineConfig {
                context: 512,
                max_active: 8,
                pages: Some(64),
                prefill_chunk: 32,
                ..Default::default()
            };
            let mut cases = vec![(Single, direct, None)];
            if dual {
                cases.extend([(Data, optimized, None), (Pipeline, optimized, None)]);
                if size == "3B" {
                    cases.push((Pipeline, optimized, Some(Int8)));
                }
            } else {
                if precision != Fp16 || size == "SmolLM2" {
                    cases.push((Single, optimized, None));
                }
                if size == "3B" {
                    cases.push((
                        Single,
                        optimized,
                        Some(if precision == Fp16 { Int8 } else { Fp16 }),
                    ));
                    cases.push((Single, optimized, Some(Int4)));
                }
            }
            let mut expected = None;
            for (mode, mut options, draft_precision) in cases {
                println!("checking {size} {precision} {mode:?} draft={draft_precision:?}");
                let mut draft = None;
                let spec = if let Some(p) = draft_precision {
                    options.draft_precision = precision::selected("0.5B", p)?.parse()?;
                    let model = root.join("0.5B");
                    draft = Some(Config::load(&model)?);
                    SpeculationConfig::Model { model, width: 4 }
                } else {
                    SpeculationConfig::Off
                };
                let d = launch(&dir, placement(mode), cfg, options, spec)?;
                let router = d.client();
                let greedy = answer(router.submit_scoped(prompt.clone(), 12, 17)?, false)?;
                assert!(!greedy.text.is_empty());
                assert!(matches!(greedy.finish, Finish::Eos | Finish::Length));
                if let Some(baseline) = &expected {
                    assert_eq!(&greedy, baseline);
                } else {
                    expected = Some(greedy);
                }
                let first = router.submit_ids_with(prompt.clone(), seeded(), None)?;
                let cached = router.submit_scoped(prompt.clone(), 12, 17)?;
                let cancelled = router.submit_ids(prompt.repeat(3), 48)?;
                cancelled.cancel();
                assert_eq!(
                    cancelled.result.recv_timeout(TIMEOUT)??.finish,
                    Finish::Cancelled
                );
                assert!(!answer(first, true)?.ids.is_empty());
                assert_eq!(&answer(cached, false)?, expected.as_ref().unwrap());
                assert!(router.replica_health().into_iter().all(|ready| ready));
                let m = drain(d, 64)?;
                assert_eq!(
                    (m.completed, m.cancelled, m.failed, m.invalid_rows),
                    (3, 1, 0, 0)
                );
                assert!(m.reused_positions > 0);
                if draft.is_some() {
                    assert!(m.speculation.model > 0 && m.speculation.proposed > 0);
                    assert_eq!(m.speculation.draft_used, 0);
                }
                weights(&config, options, mode, draft.as_ref(), &m)?;
            }
        }
    }
    Ok(())
}
