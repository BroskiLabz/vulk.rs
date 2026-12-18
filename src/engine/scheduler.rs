use super::*;
#[path = "planning.rs"]
mod planning;
pub(super) use planning::InFlight;
use planning::Preview;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
enum SamplingCost {
    Greedy,
    Tile,
    Full,
}

impl SamplingCost {
    fn for_request(cfg: &GenerationConfig, vocab: usize) -> Self {
        if cfg.fast() {
            Self::Greedy
        } else if cfg.rank_limit(vocab) <= 256 {
            Self::Tile
        } else {
            Self::Full
        }
    }
}
type ServiceKey = (usize, usize, usize, SamplingCost);

// Bucket similar decoder counts and history lengths. Learn the p95 for
// progressively larger chunks without delaying a due decode to fill a batch.
#[derive(Default)]
struct Service {
    samples: HashMap<ServiceKey, Timings>,
    pending: Option<ServiceKey>,
}

impl Service {
    fn budget(
        &mut self,
        decoders: usize,
        longest: usize,
        cost: SamplingCost,
        remaining: Duration,
        available: usize,
    ) -> usize {
        self.pending = None;
        if remaining.is_zero() || available == 0 {
            return 0;
        }
        let shape = (decoders.next_power_of_two(), longest / 512);
        let mut chosen = 0;
        for chunk in [16, 32, 64, 128, 256] {
            let cap = chunk.min(available);
            let key = (shape.0, shape.1, cap.next_power_of_two(), cost);
            let sample = self.samples.get(&key);
            let p95 = sample.and_then(|times| times.percentile(95));
            if p95.is_some_and(|time| time >= remaining) {
                break;
            }
            chosen = cap;
            self.pending = Some(key);
            if cap == available
                || sample.is_none_or(|times| times.0.len() < 3)
                || p95.is_some_and(|time| time > remaining / 2)
            {
                break;
            }
        }
        chosen
    }
    fn record(&mut self, time: Duration) {
        if let Some(key) = self.pending.take() {
            self.samples.entry(key).or_default().record(time);
        }
    }
}

struct Job {
    sub: Submission,
    table: Table,
    decoder: tokenizers::DecodeStream,
    stops: StopMatcher,
    last_visible: Option<Instant>,
    last_token: Option<Instant>,
}

impl Job {
    fn decode(&self) -> bool {
        self.sub.request.pending_input().is_some()
    }
    fn replay(&self) -> bool {
        !self.sub.request.output().is_empty() && !self.decode()
    }
    fn target(&self) -> usize {
        let r = &self.sub.request;
        r.prompt().len() + r.output().len().saturating_sub(1)
    }

    fn pack(
        &mut self,
        pool: &mut Pool,
        batch: &mut Batch,
        step: u64,
        budget: usize,
    ) -> Result<Work, GenerationError> {
        let replay = self.replay();
        let decode = self.decode();
        let r = &mut self.sub.request;
        let start = r.valid_kv();
        let input = if decode {
            &r.output()[r.output().len() - 1..]
        } else if !r.remaining_prompt().is_empty() {
            r.remaining_prompt()
        } else {
            &r.output()[start - r.prompt().len()..r.output().len() - 1]
        };
        let n = input.len().min(budget);
        let score = !replay && n == input.len();
        pool.grow(&mut self.table, start + n)
            .ok_or(CudaError::Layout)?;
        let result = score.then_some(batch.scores.len());
        batch.push(&input[..n], start, self.table.indices(), score)?;
        let ticket = r.begin(step, n)?;
        Ok(Work {
            ticket,
            result,
            replay,
            n,
        })
    }
}

struct Work {
    ticket: Ticket,
    result: Option<usize>,
    replay: bool,
    n: usize,
}

pub(super) struct Scheduler {
    pub shared: Arc<Shared>,
    pool: Pool,
    active: Vec<Job>,
    paused: VecDeque<Job>,
    eos: Vec<u32>,
    batch: Batch,
    preview: Preview,
    work: Vec<Work>,
    results: Vec<u32>,
    healthy: bool,
    draining: bool,
    pub(super) stats: Metrics,
    mixed_service: Service,
    last_snapshot: Option<Instant>,
}

impl Submission {
    fn finish(mut self, reason: Result<Finish, GenerationError>, stats: &mut Metrics) {
        if self.request.visible_bytes() == 0 {
            stats.no_text += 1;
        }
        match reason {
            Ok(Finish::Cancelled) => {
                self.request.cancel();
                stats.cancelled += 1;
            }
            Ok(_) => stats.completed += 1,
            Err(_) => stats.failed += 1,
        }
        let _ = self.result.try_send(reason.map(|finish| Generation {
            request: self.request,
            logprobs: self.logprobs,
            finish,
        }));
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

impl Scheduler {
    pub fn new(
        config: EngineConfig,
        tokenizer: Tokenizer,
        legal: Vec<u8>,
        eos: Vec<u32>,
        pages: u32,
    ) -> Self {
        let capacity = config.context.min(pages as usize * BLOCK);
        let shared = Arc::new(Shared {
            queue: Mutex::default(),
            snapshot: Mutex::default(),
            ready: Condvar::new(),
            tokenizer,
            legal,
            config,
            capacity,
        });
        Self {
            shared,
            pool: Pool::new(pages),
            active: Vec::with_capacity(config.max_active),
            paused: VecDeque::new(),
            eos,
            batch: Batch::default(),
            preview: Preview::default(),
            work: Vec::with_capacity(config.max_active),
            results: vec![0; config.max_active],
            healthy: true,
            draining: false,
            stats: Metrics::default(),
            mixed_service: Service::default(),
            last_snapshot: None,
        }
    }

    pub fn metrics(&self) -> Metrics {
        let queue = self.shared.lock();
        let oldest = self
            .active
            .iter()
            .chain(&self.paused)
            .map(|a| a.sub.arrival)
            .chain(queue.waiting.iter().map(|w| w.arrival))
            .min();
        Metrics {
            pages: self.pool.stats(),
            active: self.active.len(),
            paused: self.paused.len(),
            waiting: queue.waiting.len(),
            waiting_tokens: queue.tokens,
            rejected: queue.rejected,
            oldest: oldest.map_or(Duration::ZERO, |t| t.elapsed()),
            ..self.stats.clone()
        }
    }

    fn retire_cancelled(&mut self) {
        let abort = self.shared.lock().abort;
        for i in (0..self.active.len()).rev() {
            if abort || self.active[i].sub.cancelled() {
                let job = self.active.swap_remove(i);
                self.pool.release(job.table);
                job.sub.finish(Ok(Finish::Cancelled), &mut self.stats);
            }
        }
        for _ in 0..self.paused.len() {
            if let Some(job) = self.paused.pop_front() {
                if abort || job.sub.cancelled() {
                    job.sub.finish(Ok(Finish::Cancelled), &mut self.stats);
                } else {
                    self.paused.push_back(job);
                }
            }
        }
        let mut q = self.shared.lock();
        for _ in 0..q.waiting.len() {
            if let Some(s) = q.waiting.pop_front() {
                if abort || s.cancelled() {
                    q.tokens -= s.request.prompt().len();
                    s.finish(Ok(Finish::Cancelled), &mut self.stats);
                } else {
                    q.waiting.push_back(s);
                }
            }
        }
    }

    // Reserve imminent crossings before admission. Under pressure drain the
    // survivors before resuming victims, so recomputation cannot livelock.
    fn protect_decodes(&mut self) -> Result<(), GenerationError> {
        loop {
            let shortage = self.active.iter_mut().any(|j| {
                j.decode()
                    && !self
                        .pool
                        .reserve(&mut j.table, j.sub.request.valid_kv() + 1)
            });
            if !shortage {
                return Ok(());
            }
            let victim = self
                .active
                .iter()
                .enumerate()
                .filter_map(|(i, j)| {
                    let freed = self.pool.exclusive(&j.table);
                    (freed > 0)
                        .then(|| (i, j.sub.request.valid_kv() * 65536 / freed, j.sub.arrival))
                })
                .min_by_key(|&(_, cost, time)| (cost, std::cmp::Reverse(time)));
            let (i, _, _) = victim.ok_or(CudaError::Layout)?;
            let mut job = self.active.swap_remove(i);
            self.pool.release(std::mem::take(&mut job.table));
            self.paused.push_back(job);
            self.draining = true;
            self.stats.preemptions += 1;
        }
    }

    fn admit(&mut self) -> Result<(), GenerationError> {
        if self.draining && !self.active.is_empty() {
            return Ok(());
        }
        if let Some(mut job) = self.paused.pop_front() {
            job.table = self
                .pool
                .admit(job.sub.request.prompt(), job.sub.scope, job.target())
                .ok_or(CudaError::Layout)?;
            job.sub.request.restart(job.table.cached())?;
            self.stats.reused_positions += job.table.cached() as u64;
            self.active.push(job);
            return Ok(());
        }

        self.draining = false;
        let cfg = self.shared.config;
        if self.active.len() >= cfg.max_active {
            return Ok(());
        }
        let mut q = self.shared.lock();
        while self.active.len() < cfg.max_active {
            // Permit one smaller request to pass a blocked head. Then drain
            // enough work for the head even under an endless stream of arrivals.
            let candidates = if q.bypassed { 1 } else { q.waiting.len() };
            let admission = q
                .waiting
                .iter()
                .take(candidates)
                .enumerate()
                .find_map(|(i, sub)| {
                    let prompt = sub.request.prompt();
                    self.pool
                        .admit(prompt, sub.scope, prompt.len())
                        .map(|table| (i, table))
                });
            let Some((index, table)) = admission else {
                break;
            };
            q.bypassed = index != 0;
            let mut sub = q.waiting.remove(index).ok_or(RequestError::InvalidStep)?;
            q.tokens -= sub.request.prompt().len();
            sub.request.restart(table.cached())?;
            self.stats.reused_positions += table.cached() as u64;
            self.stats.admitted += 1;
            self.stats.queue_delay.record(sub.arrival.elapsed());
            self.active.push(Job {
                sub,
                table,
                decoder: self.shared.tokenizer.stream(),
                stops: StopMatcher::default(),
                last_visible: None,
                last_token: None,
            });
        }
        Ok(())
    }

    fn plan(&mut self) -> Result<(), GenerationError> {
        self.batch.clear();
        self.work.clear();
        let cfg = self.shared.config;
        self.active.sort_by_key(|j| {
            let rank = if j.decode() {
                0
            } else if j.replay() {
                1
            } else {
                2
            };
            (
                rank,
                j.last_visible.unwrap_or(j.sub.arrival),
                j.sub.request.id(),
            )
        });
        let decodes = self.active.iter().take_while(|j| j.decode()).count();
        let mut budget = cfg.max_positions;
        if decodes > 0
            && let Some(target) = cfg.gap_target
        {
            let oldest = self.active[0]
                .last_visible
                .unwrap_or(self.active[0].sub.arrival);
            let left = target.saturating_sub(oldest.elapsed());
            let longest = self
                .active
                .iter()
                .map(|j| j.sub.request.valid_kv())
                .max()
                .unwrap_or(0);
            let optional = self.active[decodes..]
                .iter()
                .map(|j| (j.target() - j.sub.request.valid_kv()).min(cfg.prefill_chunk))
                .sum::<usize>();
            // A single full ranking determines the merge work for a mixed batch.
            let cost = self
                .active
                .iter()
                .map(|j| SamplingCost::for_request(&j.sub.config, self.shared.legal.len()))
                .max()
                .unwrap_or(SamplingCost::Greedy);
            budget = decodes
                + self.mixed_service.budget(
                    decodes,
                    longest,
                    cost,
                    left,
                    optional.min(budget - decodes),
                );
        }
        let step = self
            .stats
            .steps
            .checked_add(1)
            .ok_or(RequestError::InvalidStep)?;
        let reuse = !self.preview.owners.is_empty() && self.preview.matches(&self.active);
        if reuse {
            std::mem::swap(&mut self.batch, &mut self.preview.batch);
            self.stats.execution.reused += 1;
        } else if !self.preview.owners.is_empty() {
            self.stats.execution.rebuilt += 1;
        }
        self.preview.owners.clear();
        for (i, job) in self.active.iter_mut().enumerate() {
            if budget == 0 {
                break;
            }
            let work = if reuse {
                let r = &mut job.sub.request;
                self.batch.ids[i] = r.pending_input().ok_or(RequestError::InvalidStep)?.1;
                Work {
                    ticket: r.begin(step, 1)?,
                    result: Some(i),
                    replay: false,
                    n: 1,
                }
            } else {
                job.pack(
                    &mut self.pool,
                    &mut self.batch,
                    step,
                    budget.min(cfg.prefill_chunk),
                )?
            };
            budget -= work.n;
            if work.result.is_some() {
                let r = &job.sub.request;
                self.batch.sampling.push(
                    &job.sub.config,
                    r.prompt(),
                    r.output(),
                    job.sub.draws.at(r.output().len()),
                    self.shared.legal.len(),
                );
            }
            self.work.push(work);
        }
        if decodes != 0 && self.batch.ids.len() > decodes {
            self.stats.mixed_steps += 1;
        }
        self.stats.peak_batch = self.stats.peak_batch.max(self.work.len());
        self.stats.positions += self.batch.ids.len() as u64;
        self.stats.steps = step;
        Ok(())
    }

    fn commit(&mut self, i: usize, work: Work) -> Result<Option<Finish>, GenerationError> {
        let job = &mut self.active[i];
        if job.sub.cancelled() {
            return Ok(Some(Finish::Cancelled));
        }
        let r = &mut job.sub.request;
        let finish = if work.replay {
            r.replay(work.ticket)?;
            self.stats.replayed_positions += work.n as u64;
            None
        } else {
            let candidate = work.result.map(|row| self.results[row]);
            if candidate.is_some_and(|id| self.shared.legal.get(id as usize) != Some(&1)) {
                self.stats.invalid_rows += 1;
                return Err(CudaError::InvalidLogits.into());
            }
            let (finish, text) = generation::stage(
                &self.shared.tokenizer,
                &self.eos,
                job.sub.config.max_new_tokens,
                r,
                &mut job.decoder,
                candidate,
            )?;
            let prefill = !r.remaining_prompt().is_empty();
            let cfg = &job.sub.config;
            let (text, matched) = job.stops.push(&cfg.stop, text, finish.is_some());
            let finish = if matched { Some(Finish::Stop) } else { finish };
            let permit = if text.is_empty() {
                None
            } else {
                match job.sub.text.try_reserve() {
                    Ok(permit) => Some(permit),
                    Err(channel::error::TrySendError::Full(_)) => {
                        self.stats.stalled += 1;
                        return Err(GenerationError::Backpressure);
                    }
                    Err(channel::error::TrySendError::Closed(_)) => {
                        return Ok(Some(Finish::Cancelled));
                    }
                }
            };
            if job.sub.cancel.load(Ordering::Acquire) {
                return Ok(Some(Finish::Cancelled));
            }
            if !r.commit(work.ticket, candidate.as_slice(), &text, finish.is_some())? {
                return Err(RequestError::InvalidStep.into());
            }
            if prefill {
                self.stats.prefilled += work.n as u64;
            }
            let now = Instant::now();
            if let Some(row) = work.result {
                if let Some(detail) = self.batch.sampling.details[row].take() {
                    job.sub.logprobs.push(detail);
                    self.stats.logprob_rows += 1;
                }
                self.stats.committed += 1;
                self.stats.sampled += u64::from(cfg.temperature > 0.);
                self.stats.top_k += u64::from(cfg.top_k.is_some());
                self.stats.top_p += u64::from(cfg.top_p < 1.);
                if let Some(prev) = job.last_token.replace(now) {
                    self.stats.itl.record(now - prev);
                }
            }
            if let Some(permit) = permit {
                permit.send(text);
                if let Some(prev) = job.last_visible.replace(now) {
                    let gap = now - prev;
                    self.stats.visible_gap.record(gap);
                    if self.shared.config.gap_target.is_some_and(|t| gap > t) {
                        self.stats.gap_misses += 1;
                    }
                } else {
                    self.stats.ttft.record(now - job.sub.arrival);
                }
            }
            finish
        };
        self.pool.publish(&mut job.table, r.prompt(), r.valid_kv());
        Ok(finish)
    }

    fn advance(
        &mut self,
        execute: impl FnOnce(&mut Batch, &mut [u32], InFlight<'_>) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        let planning = Instant::now();
        self.retire_cancelled();
        self.protect_decodes()?;
        self.admit()?;
        if self.active.is_empty() {
            return Ok(false);
        }
        let start = Instant::now();
        let mixed = self.stats.mixed_steps;
        self.plan()?;
        let results = &mut self.results[..self.batch.scores.len()];
        results.fill(u32::MAX);
        self.stats.scored += results.len() as u64;
        // The executor synchronizes even when no logits are requested. Until
        // it returns all table pins, including cancelled readers, stay live.
        self.stats.execution.planning += planning.elapsed();
        execute(
            &mut self.batch,
            results,
            InFlight {
                jobs: &self.active,
                work: &self.work,
                next: &mut self.preview,
                metrics: &mut self.stats.execution,
            },
        )?;
        let commit = Instant::now();
        if let Some(t) = self.batch.elapsed {
            self.stats.sampling.record(t);
        }
        while let Some(work) = self.work.pop() {
            let i = self.work.len();
            let ticket = work.ticket;
            let outcome = match self.commit(i, work) {
                Ok(None) => continue,
                Ok(Some(reason)) => Ok(reason),
                Err(e) => {
                    self.active[i].sub.request.fail(ticket);
                    Err(e)
                }
            };
            let job = self.active.swap_remove(i);
            self.pool.release(job.table);
            job.sub.finish(outcome, &mut self.stats);
        }
        self.stats.execution.commit += commit.elapsed();
        if mixed != self.stats.mixed_steps {
            self.mixed_service.record(start.elapsed());
        }
        Ok(true)
    }

    #[cfg(test)]
    pub fn step(
        &mut self,
        execute: impl FnOnce(&mut Batch, &mut [u32]) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        self.drive(|batch, out, _| execute(batch, out))
    }

    pub fn drive(
        &mut self,
        execute: impl FnOnce(&mut Batch, &mut [u32], InFlight<'_>) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        if !self.healthy {
            return Err(GenerationError::Unhealthy);
        }
        let result = self.advance(execute);
        if (self.active.is_empty()
            || self
                .last_snapshot
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(100)))
            && let Ok(mut snapshot) = self.shared.snapshot.try_lock()
        {
            *snapshot = self.metrics();
            self.last_snapshot = Some(Instant::now());
        }
        if result.is_err() {
            self.stop();
        }
        result
    }

    fn stop(&mut self) {
        self.healthy = false;
        let mut q = self.shared.lock();
        q.closed = true;
        q.tokens = 0;
        for s in q.waiting.drain(..) {
            s.finish(Err(GenerationError::Closed), &mut self.stats);
        }
        for job in self.active.drain(..).chain(self.paused.drain(..)) {
            job.sub
                .finish(Err(GenerationError::Unhealthy), &mut self.stats);
        }
        // A failed synchronization leaves ownership uncertain. Quarantine
        // the entire replica, including its pool, until the owner drops it.
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

#[test]
fn deadline_calibration_separates_history_and_shape() {
    let mut service = Service::default();
    let ms = Duration::from_millis;
    for _ in 0..3 {
        assert_eq!(service.budget(3, 128, SamplingCost::Greedy, ms(50), 64), 16);
        service.record(ms(17));
    }
    assert_eq!(service.budget(3, 128, SamplingCost::Greedy, ms(50), 64), 32);
    service.record(ms(52));
    for (t, k, expected) in [
        (0., None, SamplingCost::Greedy),
        (0.8, Some(256), SamplingCost::Tile),
        (0.8, None, SamplingCost::Full),
    ] {
        let cfg = GenerationConfig {
            temperature: t,
            top_k: k,
            ..Default::default()
        };
        assert_eq!(SamplingCost::for_request(&cfg, 151936), expected);
    }
    assert_eq!(service.budget(3, 128, SamplingCost::Full, ms(12), 64), 16);
    assert_eq!(service.budget(3, 128, SamplingCost::Greedy, ms(50), 64), 16);
    assert_eq!(service.budget(3, 128, SamplingCost::Greedy, ms(12), 64), 0);
    assert_eq!(
        service.budget(3, 1024, SamplingCost::Greedy, ms(50), 64),
        16
    );
    assert_eq!(service.budget(16, 128, SamplingCost::Greedy, ms(50), 4), 4);
    assert_eq!(service.budget(16, 128, SamplingCost::Greedy, ms(0), 4), 0);
}
