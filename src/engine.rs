//! Continuous batching for one model replica. Create and drive the engine on
//! the GPU owner thread. Clone its Client for concurrent producers.
pub use crate::kv::PageStats;
use crate::{
    batch::Batch,
    cuda::{Cuda, CudaError, Greedy},
    generation::{self, Finish, Generation, GenerationError},
    kv::{Pool, Table},
    model::{Config, KvLayout, Message, ModelError, Qwen2, Tokenizer, cache::BLOCK, render_chat},
    request::{Request, RequestError, Ticket},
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
mod scheduler;
use scheduler::Scheduler;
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
            context: 4096,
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
    fn check(self) -> Result<(), GenerationError> {
        if !(2..=KvLayout::MAX_CONTEXT).contains(&self.context)
            || !(1..=256).contains(&self.max_positions)
            || !(1..=self.max_positions).contains(&self.max_active)
            || self.prefill_chunk == 0
            || self.max_waiting == 0
            || self.max_waiting_tokens == 0
            || self.pages == Some(0)
            || !(1..=KvLayout::MAX_CONTEXT).contains(&self.output_capacity)
            || self.gap_target == Some(Duration::ZERO)
        {
            return Err(ModelError::Config("invalid scheduler bounds").into());
        }
        Ok(())
    }
}

/// Durations measure host delivery to the request channel. Timing distributions
/// cover the most recent 1024 observations. Counters are lifetime totals.
#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub steps: u64,
    pub positions: u64,
    pub committed: u64,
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
    pub itl: Timings,
    pub visible_gap: Timings,
    pub queue_delay: Timings,
}
#[derive(Default, Clone, Debug)]
pub struct Timings(VecDeque<Duration>);
impl Timings {
    fn record(&mut self, value: Duration) {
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

/// Drain text concurrently for long requests. A full stream fails independently
/// and the separate terminal channel always has room for one outcome.
pub struct Response {
    pub id: u64,
    pub text: Receiver<String>,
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
    limit: usize,
    scope: Option<u64>,
    arrival: Instant,
    cancel: Arc<AtomicBool>,
    text: SyncSender<String>,
    result: ResultTx,
}

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Submission>,
    tokens: usize,
    next_id: u64,
    closed: bool,
    rejected: u64,
    bypassed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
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
pub struct Client(Arc<Shared>);
impl Client {
    pub fn submit(&self, messages: &[Message], limit: usize) -> Result<Response, GenerationError> {
        let arrival = Instant::now();
        let ids = self.0.tokenizer.encode(&render_chat(messages)?)?;
        self.enqueue(ids, limit, None, arrival)
    }

    pub fn submit_ids(&self, ids: Vec<u32>, limit: usize) -> Result<Response, GenerationError> {
        self.enqueue(ids, limit, None, Instant::now())
    }

    /// Only requests with the same trusted scope in this replica may share
    /// full prompt pages. Plain submit and submit_ids opt out of cross-request reuse.
    pub fn submit_scoped(
        &self,
        ids: Vec<u32>,
        limit: usize,
        scope: u64,
    ) -> Result<Response, GenerationError> {
        self.enqueue(ids, limit, Some(scope), Instant::now())
    }

    fn enqueue(
        &self,
        ids: Vec<u32>,
        limit: usize,
        scope: Option<u64>,
        arrival: Instant,
    ) -> Result<Response, GenerationError> {
        generation::validate(&ids, limit, self.0.capacity, &self.0.legal)?;
        let cfg = self.0.config;
        let mut queue = self.0.lock();
        if queue.closed {
            return Err(GenerationError::Closed);
        }
        if queue.waiting.len() >= cfg.max_waiting
            || ids.len() > cfg.max_waiting_tokens - queue.tokens
        {
            queue.rejected += 1;
            return Err(GenerationError::Overloaded);
        }
        let id = queue
            .next_id
            .checked_add(1)
            .ok_or(RequestError::InvalidStep)?;
        let request = Request::new(id, ids, 0)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let (text, parts) = mpsc::sync_channel(cfg.output_capacity.min(limit));
        let (result, done) = mpsc::sync_channel(1);
        queue.next_id = id;
        queue.tokens += request.prompt().len();
        queue.waiting.push_back(Submission {
            request,
            limit,
            scope,
            arrival,
            cancel: cancel.clone(),
            text,
            result,
        });
        self.0.ready.notify_one();
        Ok(Response {
            id,
            text: parts,
            result: done,
            cancel,
        })
    }

    /// Stop admission and wake the owner. Already accepted work drains normally.
    pub fn shutdown(&self) {
        self.0.lock().closed = true;
        self.0.ready.notify_all();
    }
}

pub struct Engine<'gpu> {
    gpu: &'gpu Cuda,
    model: Qwen2<'gpu>,
    picker: Greedy,
    scheduler: Scheduler,
}

impl<'gpu> Engine<'gpu> {
    pub fn load(gpu: &'gpu Cuda, dir: &Path, cfg: EngineConfig) -> Result<Self, GenerationError> {
        cfg.check()?;
        let config = Config::load(dir)?;
        let tokenizer = Tokenizer::load(dir, &config)?;
        let primary = config.eos_token_id();
        let vocab = config.vocab_size();
        let settings = fs::read(dir.join("generation_config.json")).map_err(ModelError::Io)?;
        let (model, pages) =
            Qwen2::pooled(gpu, dir, config, cfg.context, cfg.max_active, cfg.pages)?;
        let legal = tokenizer.legal_ids(vocab);
        let eos = generation::stop_ids(&settings, primary, &legal)?;
        let picker = Greedy::with_capacity(gpu, &legal, cfg.max_active)?;
        Ok(Self {
            gpu,
            model,
            picker,
            scheduler: Scheduler::new(cfg, tokenizer, legal, eos, pages),
        })
    }

    pub fn client(&self) -> Client {
        Client(self.scheduler.shared.clone())
    }
    pub fn submit_ids(&self, ids: Vec<u32>, limit: usize) -> Result<Response, GenerationError> {
        self.client().submit_ids(ids, limit)
    }
    pub fn submit(&self, messages: &[Message], limit: usize) -> Result<Response, GenerationError> {
        self.client().submit(messages, limit)
    }
    pub fn metrics(&self) -> Metrics {
        self.scheduler.metrics()
    }
    pub fn shutdown(&self) {
        self.client().shutdown();
    }

    /// Execute at most one packed step. False means the replica is idle.
    pub fn step(&mut self) -> Result<bool, GenerationError> {
        self.scheduler.step(|batch, out| {
            if let Some(logits) = self.model.packed(batch)? {
                self.picker.select_rows(self.gpu, logits, out)?;
            } else {
                self.gpu.stream().synchronize().map_err(CudaError::from)?;
            }
            Ok(())
        })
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
