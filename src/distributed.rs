//! Plan a single checkpoint before starting any scheduler. Device order is rank order.
use crate::{
    cuda::{Cuda, CudaError, Topology, TransferMode},
    engine::{Client, Engine, EngineConfig, ExecutionOptions, SpeculationConfig},
    generation::GenerationError,
    model::{Config, KvFootprint, Qwen2, Stage, cache::BLOCK},
};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Parallelism {
    #[default]
    Auto,
    Single,
    Data,
    Pipeline,
}

#[derive(Debug, Clone)]
pub struct Placement {
    pub devices: Vec<usize>,
    pub parallelism: Parallelism,
    pub split_layer: Option<usize>,
    pub transfer: TransferMode,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            devices: vec![0],
            parallelism: Parallelism::Auto,
            split_layer: None,
            transfer: TransferMode::Auto,
        }
    }
}

impl Placement {
    pub fn check(&self) -> Result<(), GenerationError> {
        use Parallelism::*;
        let n = self.devices.len();
        let invalid = |msg: &str| GenerationError::Deployment(msg.into());
        if !match self.parallelism {
            Auto => (1..=2).contains(&n),
            Single => n == 1,
            Data | Pipeline => n == 2,
        } || n == 2 && self.devices[0] == self.devices[1]
            || self.devices.iter().any(|&i| i > i32::MAX as usize)
        {
            return Err(invalid(
                "expected one GPU for single or two distinct GPUs for data/pipeline",
            ));
        }
        if self.split_layer == Some(0)
            || (self.parallelism != Pipeline
                && (self.split_layer.is_some() || self.transfer != TransferMode::Auto))
        {
            return Err(invalid(
                "a positive split layer and explicit transfers require pipeline mode",
            ));
        }
        if self.transfer == TransferMode::Nccl && !cfg!(feature = "nccl") {
            return Err(invalid("NCCL requires --features nccl"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct PlacementPlan {
    pub(crate) replicas: Vec<ReplicaPlan>,
    topology: Topology,
}

#[derive(Debug)]
pub(crate) struct ReplicaPlan {
    devices: Vec<usize>,
    dir: PathBuf,
    config: Config,
    cfg: EngineConfig,
    options: ExecutionOptions,
    spec: SpeculationConfig,
    pipeline: Option<Partition>,
}

#[derive(Debug)]
pub(crate) struct Partition {
    pub stages: [Stage; 2],
    pub transfer: TransferMode,
}

// Preserve the requested rank order even when only the second device fits.
fn full(mode: Parallelism, free: &[u64], need: u64) -> Option<Vec<usize>> {
    let fits: Vec<_> = (0..free.len()).filter(|&i| free[i] >= need).collect();
    (!fits.is_empty()
        && mode != Parallelism::Pipeline
        && (mode == Parallelism::Auto || fits.len() == free.len()))
    .then_some(fits)
}

fn deficit(devices: &[usize], free: &[u64], need: &[u64]) -> GenerationError {
    let msg = devices
        .iter()
        .zip(free)
        .zip(need)
        .map(|((&id, &have), &want)| {
            format!(
                "GPU {id} needs {want} bytes, {have} free, deficit {}",
                want.saturating_sub(have)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    GenerationError::Deployment(msg)
}

impl PlacementPlan {
    pub fn new(
        dir: &Path,
        cfg: EngineConfig,
        options: ExecutionOptions,
        spec: SpeculationConfig,
        placement: Placement,
    ) -> Result<Self, GenerationError> {
        placement.check()?;
        cfg.check()?;
        options.check(&spec)?;
        let config = Config::load(dir)?;
        spec.check_target(&config, options, placement.devices.len() == 1)?;
        let minimum = cfg.pages.unwrap_or(cfg.context.div_ceil(BLOCK) as u32);
        let capacities = (cfg.max_active, spec.scores(cfg));
        let target = Qwen2::required(dir, &config, cfg.context, capacities, minimum, options)?;
        let draft = match spec.model() {
            Some(path) => spec.draft_required(cfg, options, &Config::load(path)?)?,
            None => 0,
        };
        let topology = Topology::discover(&placement.devices)?;
        let free: Vec<_> = topology.devices.iter().map(|d| d.free as u64).collect();
        // Graph capture has its own 128 MiB ceiling. Reserve it in addition to
        // the loader's 512 MiB for libraries, allocator rounding and scratch.
        let margin = (512 + 128 * u64::from(options.graphs)) << 20;
        let replica = |devices, pipeline| ReplicaPlan {
            devices,
            dir: dir.to_owned(),
            config: config.clone(),
            cfg,
            options,
            spec: spec.clone(),
            pipeline,
        };
        let mandatory = if matches!(spec, SpeculationConfig::Model { .. }) {
            draft
        } else {
            0
        };
        let need = target
            .checked_add(margin + mandatory)
            .ok_or(CudaError::Layout)?;
        let ids = &placement.devices;
        let mode = placement.parallelism;
        let mut replicas: Vec<_> = if let Some(indices) = full(mode, &free, need) {
            indices
                .into_iter()
                .map(|i| replica(vec![ids[i]], None))
                .collect()
        } else if free.len() == 2 && matches!(mode, Parallelism::Pipeline | Parallelism::Auto) {
            if placement.transfer == TransferMode::Peer
                && !(topology.can_access(ids[0], ids[1]) && topology.can_access(ids[1], ids[0]))
            {
                return Err(GenerationError::Deployment(
                    "peer access unavailable in both directions".into(),
                ));
            }
            let stage = Stage {
                layers: 0..0,
                context: cfg.context,
                capacities,
                pages: minimum,
                options,
            };
            let limit = cfg.pages.unwrap_or(minimum * cfg.max_active as u32);
            let split = partition(
                &config,
                &placement,
                &free,
                stage,
                limit,
                [margin + mandatory + (128 << 20), margin + (128 << 20)],
            )?;
            let pages = split.stages[0].pages;
            let mut r = replica(ids.clone(), Some(split));
            r.cfg.pages = Some(pages);
            vec![r]
        } else {
            return Err(deficit(ids, &free, &vec![need; ids.len()]));
        };
        let count = replicas.len();
        let budget = options.offload.bytes()?;
        for (rank, plan) in replicas.iter_mut().enumerate() {
            plan.options.offload.host_bytes = budget / count + usize::from(rank < budget % count);
            plan.options.offload.bytes()?;
        }
        Ok(Self { replicas, topology })
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }
    pub fn devices(&self) -> impl Iterator<Item = &[usize]> {
        self.replicas.iter().map(|r| r.devices.as_slice())
    }
    pub fn split_layer(&self) -> Option<usize> {
        self.replicas
            .first()?
            .pipeline
            .as_ref()
            .map(|p| p.stages[1].layers.start)
    }
    pub fn pages(&self) -> Option<u32> {
        self.replicas.first()?.cfg.pages
    }
}

// One logical block reserves a block on both cards. The smaller remaining
// stage capacity bounds the pool. Never add free bytes from different GPUs.
fn partition(
    config: &Config,
    placement: &Placement,
    free: &[u64],
    stage: Stage,
    limit: u32,
    margin: [u64; 2],
) -> Result<Partition, GenerationError> {
    let layers = config.layers();
    if layers < 2 || placement.split_layer.is_some_and(|i| i >= layers) {
        return Err(GenerationError::Deployment(format!(
            "split must be inside {layers} layers"
        )));
    }
    let mut best = None;
    let mut closest = [u64::MAX; 2];
    let mut missing = u64::MAX;
    for mid in (1..layers).filter(|&m| placement.split_layer.is_none_or(|s| s == m)) {
        let mut stages = [
            Stage {
                layers: 0..mid,
                ..stage.clone()
            },
            Stage {
                layers: mid..layers,
                ..stage.clone()
            },
        ];
        let mut need = margin;
        let mut pages = limit;
        let mut deficit = 0;
        for (i, s) in stages.iter().enumerate() {
            need[i] = need[i]
                .checked_add(Qwen2::stage_required(config, s)?)
                .ok_or(CudaError::Layout)?;
            deficit = deficit.max(need[i].saturating_sub(free[i]));
            let page =
                KvFootprint::for_layers(config, s.options.kv_precision, s.layers.clone(), 1)?;
            let spare = free[i].saturating_sub(need[i]) / page.bytes() as u64;
            pages = pages.min(s.pages.saturating_add(spare.min(limit as u64) as u32));
        }
        if deficit < missing {
            closest = need;
            missing = deficit;
        }
        if deficit != 0 {
            continue;
        }
        // Prefer balanced execution among splits with equal usable capacity.
        let rank = (
            limit - pages,
            mid.abs_diff(layers - mid),
            need[0].max(need[1]),
        );
        if best.as_ref().is_none_or(|(key, _)| rank < *key) {
            for s in &mut stages {
                s.pages = pages;
            }
            best = Some((
                rank,
                Partition {
                    stages,
                    transfer: placement.transfer,
                },
            ));
        }
    }
    best.map(|(_, p)| p)
        .ok_or_else(|| deficit(&placement.devices, free, &closest))
}

impl ReplicaPlan {
    pub(crate) fn run(
        self,
        ready: impl FnOnce(Client) -> Result<(), GenerationError>,
    ) -> Result<(), GenerationError> {
        let gpu = Cuda::new(self.devices[0])?;
        let second;
        let pipeline = if let Some(p) = self.pipeline {
            second = Cuda::new(self.devices[1])?;
            Some((&second, p))
        } else {
            None
        };
        let mut engine = Engine::load_inner(
            &gpu,
            &self.dir,
            self.config,
            self.cfg,
            self.options,
            self.spec,
            pipeline,
        )?;
        ready(engine.client())?;
        engine.run()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_cards_constrain_each_stage_and_shared_page_budget() {
        let c = Config::parse(include_bytes!("../tests/fixtures/3B.json")).unwrap();
        let split = 11;
        let p = Placement {
            parallelism: Parallelism::Pipeline,
            devices: vec![3, 1],
            ..Default::default()
        };
        let a = Stage {
            layers: 0..split,
            context: 256,
            capacities: (4, 4),
            pages: 16,
            options: ExecutionOptions::optimized(),
        };
        let b = Stage {
            layers: split..c.layers(),
            ..a.clone()
        };
        let margins = [100, 200];
        let mut free = [
            Qwen2::stage_required(&c, &a).unwrap() + margins[0],
            Qwen2::stage_required(&c, &b).unwrap() + margins[1],
        ];
        let plan = |placement: &Placement, free: &[u64]| {
            partition(&c, placement, free, a.clone(), 64, margins)
        };
        let part = plan(&p, &free).unwrap();
        assert_eq!(part.stages[0].layers, 0..split);
        assert_eq!(part.stages.map(|s| s.pages), [16, 16]);
        let forced = Placement {
            split_layer: Some(18),
            ..p.clone()
        };
        assert!(plan(&forced, &free).is_err());
        free[1] -= 1;
        let err = plan(&p, &free).unwrap_err().to_string();
        assert!(err.contains("GPU 1") && err.contains("deficit 1"));
        free[1] += 1;
        let page = (c.kv_bytes() / c.layers() * BLOCK) as u64;
        free[0] += page * split as u64 * 7;
        free[1] += page * (c.layers() - split) as u64 * 3;
        assert_eq!(plan(&p, &free).unwrap().stages.map(|s| s.pages), [19, 19]);
        let balanced = plan(&p, &[u64::MAX; 2]).unwrap();
        assert_eq!(balanced.stages[0].layers, 0..18);
        assert_eq!(balanced.stages.map(|s| s.pages), [64, 64]);
    }

    #[test]
    fn reject_invalid_placements_before_cuda() {
        for (devices, parallelism, split_layer, transfer) in [
            (vec![], Parallelism::Auto, None, TransferMode::Auto),
            (vec![0, 0], Parallelism::Data, None, TransferMode::Auto),
            (vec![0, 1], Parallelism::Single, None, TransferMode::Auto),
            (vec![0], Parallelism::Data, None, TransferMode::Auto),
            (vec![0], Parallelism::Pipeline, None, TransferMode::Host),
            (vec![0, 1], Parallelism::Auto, Some(5), TransferMode::Auto),
            (vec![0, 1], Parallelism::Data, None, TransferMode::Peer),
            (
                vec![0, 1],
                Parallelism::Pipeline,
                Some(0),
                TransferMode::Host,
            ),
        ] {
            assert!(
                Placement {
                    devices,
                    parallelism,
                    split_layer,
                    transfer
                }
                .check()
                .is_err()
            );
        }
        assert!(Placement::default().check().is_ok());
    }

    #[test]
    fn choose_only_working_replicas_and_respect_explicit_mode() {
        use Parallelism::*;
        assert_eq!(full(Auto, &[80, 79], 80), Some(vec![0]));
        assert_eq!(full(Auto, &[80, 81], 80), Some(vec![0, 1]));
        assert_eq!(full(Auto, &[79, 78], 80), None);
        assert_eq!(full(Pipeline, &[80, 81], 80), None);
        assert_eq!(full(Data, &[80, 79], 80), None);
        assert_eq!(full(Single, &[80], 80), Some(vec![0]));
    }
}
