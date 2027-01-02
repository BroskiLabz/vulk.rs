//! Continuous batching for one model replica. Create and drive the engine on
//! the GPU owner thread. Clone its Client for concurrent producers.
pub use crate::kv::PageStats;
use crate::{
    batch::Batch,
    cuda::{Cuda, CudaError, Sampler},
    generation::{self, Finish, Generation, GenerationError},
    kv::{Pool, Table},
    model::{Config, KvLayout, Message, ModelError, Qwen2, Tokenizer, cache::BLOCK},
    request::{Request, RequestError, Ticket},
};
use crate::{
    completion::StopMatcher,
    sampling::{Draws, GenerationConfig, TokenLogprob},
};
use std::{
    collections::VecDeque,
    fs,
    path::Path,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc as channel;
mod execution;
mod pipeline;
pub use execution::{ExecutionMetrics, ExecutionOptions, OffloadConfig, OffloadPolicy, Profiling};
mod speculation;
pub use speculation::{SpeculationConfig, SpeculationMetrics};
mod router;
mod scheduler;
pub use router::{Deployment, Router, Routing, RoutingMetrics};
use scheduler::Scheduler;
#[cfg(all(test, feature = "server"))]
mod http_tests;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub context: usize,
    pub max_active: usize,
    pub max_waiting: usize,
    pub max_waiting_tokens: usize,
    pub max_positions: usize,
    pub prefill_chunk: usize,
    /// Limit the physical cache for testing or co-tenancy. None sizes it at load.
    pub pages: Option<u32>,
    pub output_capacity: usize,
    /// Optional time budget between nonempty output updates.
    pub gap_target: Option<Duration>,
}
impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context: KvLayout::DEFAULT_CONTEXT,
            max_active: 32,
            max_waiting: 128,
            max_waiting_tokens: 65536,
            max_positions: 256,
            prefill_chunk: 128,
            pages: None,
            output_capacity: 64,
            gap_target: None,
        }
    }
}
impl EngineConfig {
    /// Validate the scheduling bounds before allocating a worker or loading a model.
    pub fn check(self) -> Result<(), GenerationError> {
        if !(2..=KvLayout::MAX_CONTEXT).contains(&self.context)
            || !(1..=256).contains(&self.max_positions)
            || !(1..=self.max_positions).contains(&self.max_active)
            || self.prefill_chunk == 0
            || self.max_waiting == 0
            || self.max_waiting_tokens == 0
            || self.pages == Some(0)
            || !(1..=KvLayout::MAX_GENERATED).contains(&self.output_capacity)
            || self.gap_target == Some(Duration::ZERO)
        {
            return Err(ModelError::Config("invalid scheduler bounds").into());
        }
        Ok(())
    }
}

#[derive(Default, Clone, Debug)]
pub struct KvMetrics {
    pub payload_bytes: usize,
    pub scale_bytes: usize,
    pub draft_bytes: usize,
    pub page_bytes: usize,
    pub host_capacity: usize,
    pub host_used: usize,
    pub pinned_bytes: usize,
    pub inflight_pages: usize,
    pub saved_requests: usize,
    pub offloads: u64,
    pub restores: u64,
    pub offload_bytes: u64,
    pub restore_bytes: u64,
    /// Host time in submission and completion, excluding concurrent inference.
    pub transfer_time: Duration,
    /// Host time spent submitting and fencing successful transfers.
    pub transfer: Timings,
    pub ineligible: u64,
    pub capacity_misses: u64,
    pub deadline_skips: u64,
    pub cost_skips: u64,
    pub transfer_failures: u64,
    pub fallbacks: u64,
    pub overlaps: u64,
}

/// Durations measure host delivery to the request channel. Timing distributions
/// cover the most recent 1024 observations. Counters are lifetime totals.
#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub kv: KvMetrics,
    pub execution: ExecutionMetrics,
    pub speculation: SpeculationMetrics,
    pub steps: u64,
    pub positions: u64,
    pub committed: u64,
    pub sampled: u64,
    pub top_k: u64,
    pub top_p: u64,
    pub invalid_rows: u64,
    pub scored: u64,
    pub prefilled: u64,
    pub stalled: u64,
    pub logprob_rows: u64,
    pub sampling: Timings,
    pub mixed_steps: u64,
    pub peak_batch: usize,
    pub admitted: u64,
    pub rejected: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub no_text: u64,
    pub reused_positions: u64,
    pub preemptions: u64,
    pub replayed_positions: u64,
    pub gap_misses: u64,
    pub active: usize,
    pub paused: usize,
    pub waiting: usize,
    pub waiting_tokens: usize,
    pub oldest: Duration,
    pub pages: PageStats,
    pub ttft: Timings,
    #[cfg(test)]
    pub(crate) probe: TestTimings,
    pub itl: Timings,
    pub visible_gap: Timings,
    pub queue_delay: Timings,
}

/// Synchronized executor wall time. Never charge a mixed step to only one phase.
#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct TestTimings {
    pub first_token: Timings,
    pub end_to_end: Timings,
    pub prefill: Duration,
    pub decode: Duration,
    pub replay: Duration,
    pub mixed: Duration,
}

#[derive(Default, Clone, Debug)]
pub struct Timings(VecDeque<Duration>, #[cfg(test)] u64);
impl Timings {
    #[cfg(test)]
    pub(crate) fn new_samples(&self, before: &Self) -> Vec<u64> {
        self.since_ns(before, (self.1 - before.1) as usize)
    }

    #[cfg(test)]
    pub(crate) fn since_ns(&self, before: &Self, count: usize) -> Vec<u64> {
        assert_eq!(self.1 - before.1, count as u64);
        assert!(count <= self.0.len());
        self.0
            .iter()
            .skip(self.0.len() - count)
            .map(|d| d.as_nanos() as u64)
            .collect()
    }

    fn record(&mut self, value: Duration) {
        #[cfg(test)]
        {
            self.1 += 1;
        }
        if self.0.len() == 1024 {
            self.0.pop_front();
        }
        self.0.push_back(value);
    }
    pub fn percentile(&self, p: usize) -> Option<Duration> {
        if self.0.is_empty() || !(1..=100).contains(&p) {
            return None;
        }
        let mut times: Vec<_> = self.0.iter().copied().collect();
        let i = (p * times.len()).div_ceil(100) - 1;
        Some(*times.select_nth_unstable(i).1)
    }
}

type ResultTx = SyncSender<Result<Generation, GenerationError>>;

/// A bounded single-consumer stream with both blocking and async access.
pub struct Text(Mutex<channel::Receiver<String>>);
impl Text {
    pub fn try_recv(&self) -> Result<String, mpsc::TryRecvError> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv()
            .map_err(|e| match e {
                channel::error::TryRecvError::Empty => mpsc::TryRecvError::Empty,
                channel::error::TryRecvError::Disconnected => mpsc::TryRecvError::Disconnected,
            })
    }
    pub fn recv(&self) -> Result<String, mpsc::RecvError> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .blocking_recv()
            .ok_or(mpsc::RecvError)
    }
    pub fn try_iter(&self) -> impl Iterator<Item = String> + '_ {
        std::iter::from_fn(|| self.try_recv().ok())
    }
    pub fn iter(&self) -> impl Iterator<Item = String> + '_ {
        std::iter::from_fn(|| self.recv().ok())
    }
    pub async fn next(&mut self) -> Option<String> {
        self.0
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .recv()
            .await
    }
}
/// Drain text concurrently for long requests. A full stream fails independently
/// and the separate terminal channel always has room for one outcome.
pub struct Response {
    pub id: u64,
    /// Zero-based replica ordinal. This owner never changes after enqueue.
    pub replica: usize,
    pub text: Text,
    pub result: Receiver<Result<Generation, GenerationError>>,
    cancel: Arc<AtomicBool>,
}
impl Response {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}
impl Drop for Response {
    fn drop(&mut self) {
        self.cancel();
    }
}

struct Submission {
    request: Request,
    config: GenerationConfig,
    draws: Draws,
    logprobs: Vec<TokenLogprob>,
    scope: Option<u64>,
    arrival: Instant,
    cancel: Arc<AtomicBool>,
    text: channel::Sender<String>,
    result: ResultTx,
}

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Submission>,
    tokens: usize,
    load: router::Load,
    assigned: u64,
    closed: bool,
    rejected: u64,
    abort: bool,
    bypassed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    hints: crate::kv::PrefixHints,
    snapshot: Mutex<Metrics>,
    ready: Condvar,
    tokenizer: Tokenizer,
    legal: Vec<u8>,
    config: EngineConfig,
    capacity: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Clone)]
pub struct Client(Arc<Shared>, Option<Arc<router::Routes>>);
impl Client {
    pub fn family(&self) -> crate::model::ModelFamily {
        self.0.tokenizer.family()
    }
    fn single(shared: Arc<Shared>) -> Self {
        Self(shared, None)
    }

    pub fn submit(&self, messages: &[Message], limit: usize) -> Result<Response, GenerationError> {
        self.submit_with(
            messages,
            GenerationConfig {
                max_new_tokens: limit,
                ..Default::default()
            },
        )
    }
    pub fn submit_with(
        &self,
        messages: &[Message],
        config: GenerationConfig,
    ) -> Result<Response, GenerationError> {
        let arrival = Instant::now();
        config.validate(&self.0.legal)?;
        self.enqueue(
            self.0
                .tokenizer
                .encode(&self.0.tokenizer.render_chat(messages)?)?,
            config,
            None,
            arrival,
        )
    }
    pub fn submit_text(
        &self,
        text: &str,
        config: GenerationConfig,
    ) -> Result<Response, GenerationError> {
        let arrival = Instant::now();
        config.validate(&self.0.legal)?;
        self.enqueue(self.0.tokenizer.encode(text)?, config, None, arrival)
    }
    pub fn submit_ids(&self, ids: Vec<u32>, limit: usize) -> Result<Response, GenerationError> {
        self.submit_ids_with(
            ids,
            GenerationConfig {
                max_new_tokens: limit,
                ..Default::default()
            },
            None,
        )
    }
    /// Only use trusted scopes for cross-request sharing.
    pub fn submit_scoped(
        &self,
        ids: Vec<u32>,
        limit: usize,
        scope: u64,
    ) -> Result<Response, GenerationError> {
        self.submit_ids_with(
            ids,
            GenerationConfig {
                max_new_tokens: limit,
                ..Default::default()
            },
            Some(scope),
        )
    }
    pub fn submit_ids_with(
        &self,
        ids: Vec<u32>,
        config: GenerationConfig,
        scope: Option<u64>,
    ) -> Result<Response, GenerationError> {
        self.enqueue(ids, config, scope, Instant::now())
    }
    fn enqueue(
        &self,
        ids: Vec<u32>,
        config: GenerationConfig,
        scope: Option<u64>,
        arrival: Instant,
    ) -> Result<Response, GenerationError> {
        let limit = config.max_new_tokens;
        generation::validate(&ids, limit, self.0.capacity, &self.0.legal)?;
        config.validate(&self.0.legal)?;
        let draws = Draws::new(&config)?;
        let cfg = self.0.config;
        // Client clones and replicas share one non-wrapping process ID space.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| RequestError::InvalidStep)?;
        let request = Request::new(id, ids, 0)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let (text, parts) = channel::channel(cfg.output_capacity.min(limit));
        let (result, done) = mpsc::sync_channel(1);
        let submission = Submission {
            request,
            config,
            draws,
            logprobs: Vec::new(),
            scope,
            arrival,
            cancel: cancel.clone(),
            text,
            result,
        };
        let replica = if let Some(routes) = &self.1 {
            routes.dispatch(submission)?
        } else {
            let mut q = self.0.lock();
            if q.closed {
                return Err(GenerationError::Closed);
            }
            if !q.fits(&self.0, &submission) {
                q.rejected += 1;
                return Err(GenerationError::Overloaded);
            }
            q.push(&self.0, submission);
            0
        };
        Ok(Response {
            id,
            replica,
            text: Text(Mutex::new(parts)),
            result: done,
            cancel,
        })
    }

    pub fn is_closed(&self) -> bool {
        self.owners().iter().all(|s| s.lock().closed)
    }
    /// Cancel all outstanding work at the next safe step boundary.
    pub fn abort(&self) {
        self.close(true);
    }
    #[cfg(feature = "server")]
    pub(crate) fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.0.tokenizer.token_bytes(id)
    }
    /// Stop admission and wake each owner. Already accepted work drains normally.
    pub fn shutdown(&self) {
        self.close(false);
    }
    fn close(&self, abort: bool) {
        for owner in self.owners() {
            let mut q = owner.lock();
            q.closed = true;
            q.abort |= abort;
            owner.ready.notify_all();
        }
    }
}

pub struct Engine<'gpu> {
    gpu: &'gpu Cuda,
    graphs: crate::cuda::Graphs,
    draft: Option<scheduler::Draft<'gpu>>,
    // Transfer streams must drain before their device buffers are dropped.
    stages: Vec<crate::cuda::Staging>,
    model: Qwen2<'gpu>,
    pipeline: Option<pipeline::Pipeline<'gpu>>,
    picker: Sampler,
    readback: crate::cuda::Readback,
    timeline: crate::cuda::Timeline,
    options: ExecutionOptions,
    scheduler: Scheduler,
    _capture_owner: Option<MutexGuard<'gpu, ()>>,
}

impl<'gpu> Engine<'gpu> {
    pub fn load(gpu: &'gpu Cuda, dir: &Path, cfg: EngineConfig) -> Result<Self, GenerationError> {
        Self::load_with(gpu, dir, cfg, ExecutionOptions::optimized())
    }
    pub fn load_with(
        gpu: &'gpu Cuda,
        dir: &Path,
        cfg: EngineConfig,
        options: ExecutionOptions,
    ) -> Result<Self, GenerationError> {
        Self::load_speculative(gpu, dir, cfg, options, SpeculationConfig::Off)
    }
    pub fn load_speculative(
        gpu: &'gpu Cuda,
        dir: &Path,
        cfg: EngineConfig,
        options: ExecutionOptions,
        spec: SpeculationConfig,
    ) -> Result<Self, GenerationError> {
        Self::load_inner(gpu, dir, Config::load(dir)?, cfg, options, spec, None)
    }

    pub(crate) fn load_inner(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        cfg: EngineConfig,
        options: ExecutionOptions,
        spec: SpeculationConfig,
        split: Option<(&'gpu Cuda, crate::distributed::Partition)>,
    ) -> Result<Self, GenerationError> {
        cfg.check()?;
        options.check(&spec)?;
        spec.check_target(&config, options, split.is_none())?;
        let scores = spec.scores(cfg);
        let tokenizer = Tokenizer::load(dir, &config)?;
        let metadata = config.clone();
        let vocab = config.vocab_size();
        // Check the embedding extent before allocating a mask from untrusted metadata.
        crate::model::Checkpoint::open(dir, &config)?;
        let legal = tokenizer.legal_ids(vocab);
        let eos = generation::model_stops(dir, &config, &legal)?;
        let (gpu, owner) = gpu.acquire(options.graphs)?;
        let draft = if spec.model().is_some() {
            let bytes = match &split {
                Some((_, p)) => Qwen2::stage_required(&config, &p.stages[0])?,
                None => Qwen2::required(
                    dir,
                    &config,
                    cfg.context,
                    (cfg.max_active, scores),
                    cfg.pages.unwrap_or(cfg.context.div_ceil(BLOCK) as u32),
                    options,
                )?,
            };
            scheduler::Draft::load(gpu, dir, (&config, bytes), cfg, options, &spec, &eos)?
        } else {
            None
        };
        let mut execution = ExecutionMetrics {
            precision: options.precision,
            draft_precision: options.draft_precision,
            ..Default::default()
        };
        let (mut model, pages, pipeline) = if let Some((second, partition)) = split {
            let pages = partition.stages[0].pages;
            let (model, pipeline) = pipeline::Pipeline::load(
                gpu,
                second,
                dir,
                config,
                partition,
                cfg.max_positions,
                &mut execution,
            )?;
            (model, pages, Some(pipeline))
        } else {
            let (model, pages) = Qwen2::pooled(
                gpu,
                dir,
                config,
                cfg.context,
                (cfg.max_active, scores),
                cfg.pages,
                options,
            )?;
            (model, pages, None)
        };
        let mut picker = Sampler::new(gpu, &legal, scores, cfg.context)?;
        picker.compact(options.compact_sampling);
        let timeline = crate::cuda::Timeline::new(gpu, options.profile, model.layers())?;
        let words = Sampler::words(scores);
        let readback = crate::cuda::Readback::new(gpu, words)?;
        let mut scheduler = Scheduler::new(cfg, tokenizer, legal, eos, pages);
        scheduler.stats.speculation.draft_disabled = spec.model().is_some() && draft.is_none();
        scheduler.configure(spec);
        scheduler.configure_cache(options, &metadata, pages)?;
        let mut stages = Vec::new();
        if options.offload.policy != OffloadPolicy::Off {
            let budget = scheduler.stats.kv.host_capacity;
            stages.push(crate::cuda::Staging::new(
                gpu,
                pages,
                model.kv_page_bytes() / BLOCK,
                budget,
            )?);
            if let Some(p) = pipeline.as_ref() {
                stages.push(crate::cuda::Staging::new(
                    p.second,
                    pages,
                    p.tail.kv_page_bytes() / BLOCK,
                    budget,
                )?);
            }
            scheduler.stats.kv.pinned_bytes = stages.iter().map(crate::cuda::Staging::bytes).sum();
            execution.pinned_bytes += scheduler.stats.kv.pinned_bytes;
        }
        scheduler.stats.execution = execution;
        scheduler.stats.execution.account_weights(&model);
        scheduler.stats.execution.workspace_bytes +=
            model.workspace_bytes + picker.workspace_bytes();
        scheduler.stats.execution.pinned_bytes +=
            words * 4 + model.pinned_bytes() + picker.pinned_bytes();
        if let Some(d) = &draft {
            d.account(&mut scheduler.stats);
        }
        let mut graphs = crate::cuda::Graphs::default();
        if owner.is_some() {
            graphs.capture(
                gpu,
                &mut model,
                cfg.max_active,
                cfg.context,
                pages,
                &mut scheduler.stats.execution,
            )?;
        }
        Ok(Self {
            gpu,
            model,
            picker,
            pipeline,
            graphs,
            stages,
            draft,
            scheduler,
            _capture_owner: owner,
            readback,
            timeline,
            options,
        })
    }

    pub fn client(&self) -> Client {
        Client::single(self.scheduler.shared.clone())
    }
    #[cfg(test)]
    pub(crate) fn synchronize_for_measurement(&self) -> Result<(), CudaError> {
        // Graph-enabled workers can own a different CUDA stream from the caller.
        self.gpu.stream().synchronize()?;
        Ok(())
    }
    pub fn submit_ids(&self, ids: Vec<u32>, limit: usize) -> Result<Response, GenerationError> {
        self.client().submit_ids(ids, limit)
    }
    pub fn submit(&self, messages: &[Message], limit: usize) -> Result<Response, GenerationError> {
        self.client().submit(messages, limit)
    }
    pub fn submit_with(
        &self,
        messages: &[Message],
        config: GenerationConfig,
    ) -> Result<Response, GenerationError> {
        self.client().submit_with(messages, config)
    }
    pub fn submit_ids_with(
        &self,
        ids: Vec<u32>,
        config: GenerationConfig,
        scope: Option<u64>,
    ) -> Result<Response, GenerationError> {
        self.client().submit_ids_with(ids, config, scope)
    }
    pub fn metrics(&self) -> Metrics {
        self.scheduler.metrics()
    }
    pub fn shutdown(&self) {
        self.client().shutdown();
    }

    /// Execute at most one packed step. False means the replica is idle.
    pub fn step(&mut self) -> Result<bool, GenerationError> {
        let start = Instant::now();
        let prepared = if let Some(p) = self.pipeline.as_mut() {
            self.scheduler.prepare(&mut scheduler::offload::Banks {
                stages: &mut self.stages,
                layers: &mut [self.model.kv(), p.tail.kv()],
            })
        } else {
            self.scheduler.prepare(&mut scheduler::offload::Banks {
                stages: &mut self.stages,
                layers: &mut [self.model.kv()],
            })
        };
        self.scheduler.stats.execution.planning += start.elapsed();
        let result = self.scheduler.drive_with(
            start,
            prepared,
            self.draft.as_mut(),
            |batch, out, mut flight| {
                let gpu = self.gpu;
                self.timeline.mark(gpu, "start")?;
                let (logits, replayed) = if let Some(pipeline) = self.pipeline.as_mut() {
                    let replayed =
                        pipeline.execute(&mut self.model, &self.graphs, batch, flight.metrics)?;
                    let logits = if batch.scores.is_empty() {
                        None
                    } else {
                        Some(self.model.project(batch.scores.len())?)
                    };
                    (logits, replayed)
                } else {
                    let graph = self.graphs.find(batch);
                    self.model
                        .count_projections(batch.ids.len(), flight.metrics);
                    (
                        self.model.dispatch(batch, &self.timeline, graph)?,
                        graph.is_some(),
                    )
                };
                self.timeline.mark(gpu, "scoring")?;
                if replayed {
                    flight.metrics.graph_replays += 1
                } else {
                    flight.metrics.direct += 1;
                    flight.metrics.graph_fallbacks += u64::from(self.options.graphs);
                }
                let started = Instant::now();
                let result = logits
                    .map(|view| {
                        self.picker.enqueue(
                            gpu,
                            view,
                            &batch.sampling,
                            out.len(),
                            flight.distributions.take(),
                        )
                    })
                    .transpose()?;
                self.timeline.mark(gpu, "sampling")?;
                self.readback.submit(gpu, result.as_ref().map(|(v, _)| v))?;
                self.timeline.mark(gpu, "download")?;
                if self.options.overlap && self.readback.pending()? {
                    flight.preview();
                    flight.metrics.overlapped += u64::from(self.readback.pending()?);
                }
                let waiting = Instant::now();
                let host = self.readback.wait()?;
                flight.metrics.wait += waiting.elapsed();
                if let Some((_, stride)) = result {
                    batch.sampling.unpack(host, stride, out)?;
                    batch.elapsed = Some(started.elapsed());
                }
                self.timeline.collect(flight.metrics)?;
                Ok(())
            },
        );
        if result.is_err() {
            // The scheduler has quarantined the pool. Settle pending draft,
            // stage and sampler work before releasing private stream buffers.
            for stage in &self.stages {
                let _ = stage.fence();
            }
            let _ = self.gpu.stream().synchronize();
            if let Some(pipeline) = &self.pipeline {
                let _ = pipeline.second.stream().synchronize();
            }
        }
        result
    }

    /// Drive the owning thread until shutdown and all accepted work is resolved.
    pub fn run(&mut self) -> Result<(), GenerationError> {
        loop {
            if self.step()? {
                continue;
            }
            let shared = &self.scheduler.shared;
            let q = shared
                .ready
                .wait_while(shared.lock(), |q| !q.closed && q.waiting.is_empty())
                .unwrap_or_else(|e| e.into_inner());
            if q.closed && q.waiting.is_empty() {
                return Ok(());
            }
        }
    }
}
