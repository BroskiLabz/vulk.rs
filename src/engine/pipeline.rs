//! Both stages run on one owner thread. Each GPU has its own nonblocking
//! stream, workspace and graph cache. Only the scheduler publishes KV lengths.
use super::*;
use crate::cuda::{DeviceLink, Graphs, Timeline, TransferMode};
use crate::distributed::Partition;

pub(super) struct Pipeline<'gpu> {
    first: &'gpu Cuda,
    pub(super) second: &'gpu Cuda,
    graphs: Graphs,
    pub(super) tail: Qwen2<'gpu>,
    link: DeviceLink,
    width: usize,
    overlap: bool,
    parts: [Batch; 2],
    clocks: [[Timeline; 2]; 2],
    _owner: Option<MutexGuard<'gpu, ()>>,
}

impl<'gpu> Pipeline<'gpu> {
    pub fn load(
        first: &'gpu Cuda,
        second: &'gpu Cuda,
        dir: &Path,
        config: Config,
        partition: Partition,
        max_positions: usize,
        stats: &mut ExecutionMetrics,
    ) -> Result<(Qwen2<'gpu>, Self), GenerationError> {
        let [a, b] = partition.stages;
        let options = a.options;
        let (second, owner) = second.acquire(options.graphs)?;
        let width = config.hidden_size();
        let capacity = width.checked_mul(max_positions).ok_or(CudaError::Layout)?;
        let link = DeviceLink::new(first, second, partition.transfer, capacity)?;
        if link.mode() == TransferMode::Host {
            stats.pinned_bytes += capacity * 2;
        }
        #[cfg(feature = "server")]
        tracing::info!(transfer=?link.mode(),split=b.layers.start,pages=b.pages,"pipeline ready for model load");
        let head = Qwen2::stage(first, dir, config.clone(), &a)?;
        let mut tail = Qwen2::stage(second, dir, config, &b)?;
        stats.account_weights(&tail);
        stats.workspace_bytes += tail.workspace_bytes;
        stats.pinned_bytes += tail.pinned_bytes();
        let mut graphs = Graphs::default();
        if owner.is_some() {
            graphs.capture(second, &mut tail, b.capacities.0, b.context, b.pages, stats)?;
        }
        let pair = || {
            Ok::<_, CudaError>([
                Timeline::new(first, options.profile, a.layers.len())?,
                Timeline::new(second, options.profile, b.layers.len())?,
            ])
        };
        let clocks = [pair()?, pair()?];
        Ok((
            head,
            Self {
                first,
                second,
                graphs,
                tail,
                link,
                width,
                overlap: options.overlap,
                parts: Default::default(),
                clocks,
                _owner: owner,
            },
        ))
    }

    // Submit the next independent prefix before waiting for the current
    // suffix. No dependent decode is admitted until both have completed.
    pub fn execute(
        &mut self,
        head: &mut Qwen2<'gpu>,
        graphs: &Graphs,
        batch: &Batch,
        stats: &mut ExecutionMetrics,
    ) -> Result<bool, GenerationError> {
        let result = self.run(head, graphs, batch, stats);
        if result.is_err() {
            stats.pipeline_errors += 1;
        }
        result
    }

    fn run(
        &mut self,
        head: &mut Qwen2<'gpu>,
        graphs: &Graphs,
        batch: &Batch,
        stats: &mut ExecutionMetrics,
    ) -> Result<bool, GenerationError> {
        let parts = if self.overlap && batch.can_pipeline() {
            batch.split(&mut self.parts)?;
            stats.pipeline_overlaps += 1;
            &self.parts[..]
        } else {
            std::slice::from_ref(batch)
        };
        let direct = stats.stage_direct;
        let launch = |head: &mut Qwen2<'gpu>, i: usize| -> Result<(), GenerationError> {
            let clock = &self.clocks[i][0];
            clock.mark(self.first, "start")?;
            let graph = graphs.find(&parts[i]);
            head.forward_stage(&parts[i], clock, graph)?;
            clock.mark(self.first, "boundary")?;
            Ok(())
        };
        launch(head, 0)?;
        let mut returned = 0;
        for (i, part) in parts.iter().enumerate() {
            let n = part.ids.len();
            head.count_projections(n, stats);
            self.tail.count_projections(n, stats);
            let started = Instant::now();
            self.link
                .forward(head.stage_output(n)?, self.tail.stage_input(n)?)?;
            stats.transfer_time += started.elapsed();
            stats.transfer_bytes += (n * self.width * 2) as u64;
            let graph = self.graphs.find(part);
            for replay in [graphs.find(part).is_some(), graph.is_some()] {
                stats.stage_replays += u64::from(replay);
                stats.stage_direct += u64::from(!replay);
            }
            let clock = &self.clocks[i][1];
            clock.mark(self.second, "start")?;
            let rows = self.tail.finish_stage(part, clock, graph)?;
            clock.mark(self.second, "gather")?;
            if i + 1 < parts.len() {
                launch(head, i + 1)?;
            }
            if let Some(src) = rows {
                // Q is dead after the final prefix launch. A subsequent
                // transfer of its hidden states cannot overwrite these rows.
                let end = returned + part.scores.len();
                let mut dest = head.return_rows(end)?;
                let started = Instant::now();
                self.link
                    .backward(src, dest.slice_mut(returned * self.width..))?;
                stats.transfer_time += started.elapsed();
                stats.transfer_bytes += ((end - returned) * self.width * 2) as u64;
                returned = end;
            } else {
                self.second
                    .stream()
                    .synchronize()
                    .map_err(CudaError::from)?;
            }
            self.clocks[i][0].collect_stage(stats, "stage0")?;
            self.clocks[i][1].collect_stage(stats, "stage1")?;
        }
        if returned != batch.scores.len() {
            return Err(CudaError::Layout.into());
        }
        stats.pipeline_batches += 1;
        Ok(stats.stage_direct == direct)
    }
}

#[test]
#[ignore = "requires two T4s and the 0.5B checkpoint"]
fn dual_return_failure_quarantines_both_stages() -> Result<(), Box<dyn std::error::Error>> {
    use crate::model::Stage;
    let path = std::path::PathBuf::from(std::env::var("VULK_MODELS")?).join("0.5B");
    let first = Cuda::new(0)?;
    let second = Cuda::new(1)?;
    let cfg = EngineConfig {
        max_active: 2,
        pages: Some(8),
        context: 64,
        ..Default::default()
    };
    let options = ExecutionOptions::optimized();
    let a = Stage {
        layers: 0..12,
        pages: 8,
        context: 64,
        capacities: (2, 2),
        options,
    };
    let b = Stage {
        layers: 12..24,
        ..a.clone()
    };
    let partition = Partition {
        stages: [a, b],
        transfer: TransferMode::Host,
    };
    let mut engine = Engine::load_inner(
        &first,
        &path,
        Config::load(&path)?,
        cfg,
        options,
        SpeculationConfig::Off,
        Some((&second, partition)),
    )?;
    // Inject a bad return offset. The second transfer must reject the mismatched
    // destination span after both suffixes have launched and before sampling.
    engine.pipeline.as_mut().unwrap().width -= 1;
    let client = engine.client();
    let jobs = [
        client.submit_ids(vec![1; 17], 4)?,
        client.submit_ids(vec![2; 17], 4)?,
    ];
    assert!(matches!(
        engine.step(),
        Err(GenerationError::Cuda(CudaError::Layout))
    ));
    assert!(client.is_closed());
    assert!(matches!(engine.step(), Err(GenerationError::Unhealthy)));
    for response in jobs {
        assert!(matches!(
            response.result.try_recv()?,
            Err(GenerationError::Unhealthy)
        ));
        assert!(response.text.try_recv().is_err() && response.result.try_recv().is_err());
    }
    let m = client.metrics();
    assert_eq!(
        (m.committed, m.failed, m.execution.pipeline_errors),
        (0, 2, 1)
    );
    assert_eq!(m.execution.pipeline_overlaps, 1);
    Ok(())
}
