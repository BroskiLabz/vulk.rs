//! A routing decision and the corresponding queue charge are serialized.
//! Schedulers stay independent and remain the only owners of cache admission.
use super::*;

mod deployment;
pub use deployment::Deployment;
mod metrics;
#[cfg(test)]
mod tests;

/// Both local and distributed callers use the same tokenization, validation,
/// response, and cancellation paths.
pub type Router = Client;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Routing {
    RoundRobin,
    LeastLoaded,
    #[default]
    Adaptive,
}

#[derive(Debug, Clone, Default)]
pub struct RoutingMetrics {
    pub assignments: Vec<u64>,
    pub rejected: u64,
    /// Cumulative estimated time to first token and host decision latency.
    pub predicted_ttft: Duration,
    pub decision_time: Duration,
    /// Estimated positions only. Actual hits appear in Metrics::reused_positions.
    pub prefix_tokens: u64,
}

/// Tiny per-step snapshot under the same lock as waiting work. The owner's
/// expensive timing distributions can still use their normal reporting cadence.
#[derive(Default)]
pub(super) struct Load {
    pub active: usize,
    pub paused: usize,
    pub remaining: usize,
    pub context: usize,
    pub oldest: Option<Instant>,
    pub pages: PageStats,
    pub step: Duration,
}

impl Load {
    pub fn observe(&mut self, step: Duration) {
        self.step = if self.step.is_zero() {
            step
        } else {
            (self.step * 7 + step) / 8
        };
    }
}

impl Queue {
    pub(super) fn fits(&self, owner: &Shared, s: &Submission) -> bool {
        self.waiting.len() < owner.config.max_waiting
            && s.request.prompt().len() <= owner.config.max_waiting_tokens - self.tokens
    }

    pub(super) fn push(&mut self, owner: &Shared, s: Submission) {
        self.assigned += 1;
        self.tokens += s.request.prompt().len();
        self.waiting.push_back(s);
        owner.ready.notify_one();
    }

    fn jobs(&self) -> usize {
        self.waiting.len() + self.load.active + self.load.paused
    }

    /// Work-equivalent step model. Estimate time until service, then charge
    /// the uncached suffix at chunk throughput. The context term approximates
    /// the extra attention traffic of live decodes. Cold owners start at 1ms.
    fn predict(&self, cfg: EngineConfig, suffix: usize) -> (f64, Duration) {
        let chunk = cfg.prefill_chunk.min(cfg.max_positions) as f64;
        let step = if self.load.step.is_zero() {
            0.001
        } else {
            self.load.step.as_secs_f64()
        };
        let prefill = (self.load.remaining as f64 + self.tokens as f64) / chunk;
        let context = self.load.context as f64 / cfg.context as f64;
        let contention = (self.jobs() as f64 + context) / cfg.max_active as f64;
        let delivery = 1.0 + (suffix - 1) as f64 / chunk;
        let work = prefill + contention + delivery;
        (work, Duration::from_secs_f64(step * work))
    }
}

struct State {
    metrics: RoutingMetrics,
    next: usize,
    candidates: Vec<(f64, usize, usize, Duration)>,
}

pub(super) struct Routes {
    owners: Vec<Arc<Shared>>,
    policy: Routing,
    state: Mutex<State>,
}

impl Routes {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn dispatch(&self, s: Submission) -> Result<usize, GenerationError> {
        let start = Instant::now();
        let ids = s.request.prompt();
        let total = ids.len() + s.config.max_new_tokens; // checked by generation::validate
        let mut state = self.state();
        state.candidates.clear();
        let mut available = false;
        let mut live_times = true;
        let n = self.owners.len();
        for offset in 0..n {
            let i = (state.next + offset) % n;
            let owner = &self.owners[i];
            if total > owner.capacity {
                continue;
            }
            let q = owner.lock();
            if q.closed {
                continue;
            }
            if !q.fits(owner, &s) {
                available = true;
                continue;
            }
            let prefix = owner.hints.estimate(ids, s.scope);
            let (work, delay) = q.predict(owner.config, ids.len() - prefix);
            live_times &= q.load.context != 0 && !q.load.step.is_zero();
            let score = match self.policy {
                Routing::RoundRobin => 0.0,
                Routing::LeastLoaded => q.jobs() as f64,
                Routing::Adaptive => work,
            };
            state.candidates.push((score, offset, prefix, delay));
        }
        // The last batch before idle can have a completely different shape.
        // Compare queue work until all candidates have current timings.
        if self.policy == Routing::Adaptive && live_times {
            for (score, _, _, delay) in &mut state.candidates {
                *score = delay.as_secs_f64();
            }
        }
        state
            .candidates
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(.., offset, prefix, delay) in &state.candidates {
            let i = (state.next + offset) % n;
            let owner = &self.owners[i];
            let mut q = owner.lock();
            // A worker could close or a direct producer fill its queue while
            // scoring. Ownership hasn't transferred, so fallback is safe.
            if q.closed {
                continue;
            }
            if !q.fits(owner, &s) {
                available = true;
                continue;
            }
            q.push(owner, s);
            drop(q);
            state.next = (i + 1) % n;
            state.metrics.assignments[i] += 1;
            state.metrics.predicted_ttft += delay;
            state.metrics.decision_time += start.elapsed();
            state.metrics.prefix_tokens += prefix as u64;
            return Ok(i);
        }
        state.metrics.rejected += 1;
        Err(if available {
            GenerationError::Overloaded
        } else {
            GenerationError::Closed
        })
    }
}

impl Client {
    /// Construction is internal. Placement guarantees one checkpoint,
    /// tokenizer and output configuration for all owners.
    pub(super) fn group(clients: Vec<Client>, policy: Routing) -> Result<Self, GenerationError> {
        let owners: Vec<_> = clients.into_iter().map(|c| c.0).collect();
        let anchor = owners
            .iter()
            .max_by_key(|s| s.capacity)
            .ok_or_else(|| GenerationError::Deployment("no replicas".into()))?
            .clone();
        let count = owners.len();
        let routes = Routes {
            owners,
            policy,
            state: Mutex::new(State {
                metrics: RoutingMetrics {
                    assignments: vec![0; count],
                    ..Default::default()
                },
                candidates: Vec::with_capacity(count),
                next: 0,
            }),
        };
        Ok(Client(anchor, Some(Arc::new(routes))))
    }

    pub(super) fn owners(&self) -> &[Arc<Shared>] {
        self.1
            .as_ref()
            .map_or(std::slice::from_ref(&self.0), |r| &r.owners)
    }

    pub fn replica_count(&self) -> usize {
        self.owners().len()
    }

    pub fn routing_metrics(&self) -> RoutingMetrics {
        if let Some(routes) = &self.1 {
            routes.state().metrics.clone()
        } else {
            let q = self.0.lock();
            RoutingMetrics {
                assignments: vec![q.assigned],
                rejected: q.rejected,
                ..Default::default()
            }
        }
    }
}
