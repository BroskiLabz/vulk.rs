use super::*;
#[path = "draft.rs"]
mod draft;
pub(super) use draft::Draft;
#[path = "offload.rs"]
pub(super) mod offload;
#[path = "planning.rs"]
mod planning;
use super::speculation::Proposal;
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
type DecodeKey = (usize, usize, SamplingCost);
const WIDTHS: [usize; 5] = [0, 1, 2, 4, 8];

#[derive(Default)]
struct Trial {
    samples: u64,
    cost: f64,
    time: Timings,
}

#[derive(Default)]
struct Tuning {
    drain_steps: usize,
    trials: HashMap<DecodeKey, [Trial; 5]>,
    pending: Option<(DecodeKey, usize)>,
}

impl Tuning {
    // Keep the ordinary shape while the last few requests of a saturated
    // batch drain. Starting a fresh draft prefill here delays the whole tail.
    fn busy(&mut self, decodes: usize) -> bool {
        if decodes == 0 {
            self.drain_steps = 0;
        }
        if decodes >= speculation::LANES {
            self.drain_steps = speculation::MAX_WIDTH;
            return true;
        }
        let busy = self.drain_steps != 0;
        self.drain_steps = self.drain_steps.saturating_sub(1);
        busy
    }

    // Compare wall time per committed token, including catch-up and failed proposals.
    fn choose(&mut self, key: DecodeKey, max: usize, slack: Option<Duration>) -> usize {
        let trials = self.trials.entry(key).or_default();
        let n = WIDTHS.partition_point(|&w| w <= max);
        let mut selected = 0;
        let count: u64 = trials[..n].iter().map(|t| t.samples).sum();
        for (i, t) in trials[..n].iter().enumerate() {
            if i > 0
                && let Some(left) = slack
            {
                let estimate = t
                    .time
                    .percentile(95)
                    .or_else(|| trials[0].time.percentile(95).map(|d| d.saturating_mul(2)));
                if estimate.is_none_or(|d| d >= left) {
                    continue;
                }
            }
            if t.samples < 2
                || (count > 0 && count.is_multiple_of(64) && (count / 64) as usize % n == i)
            {
                selected = i;
                break;
            }
            if t.cost < trials[selected].cost * 0.97 {
                selected = i;
            }
        }
        self.pending = Some((key, selected));
        WIDTHS[selected]
    }

    fn record(&mut self, elapsed: Duration, tokens: u64) {
        if let Some((key, i)) = self.pending.take()
            && tokens > 0
        {
            let trial = &mut self.trials.get_mut(&key).expect("selected bucket")[i];
            let cost = elapsed.as_secs_f64() / tokens as f64;
            trial.cost += (cost - trial.cost) / ((trial.samples + 1).min(8) as f64);
            trial.time.record(elapsed);
            trial.samples += 1;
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
    saved: Option<offload::History>,
    sub: Submission,
    table: Table,
    decoder: tokenizers::DecodeStream,
    proposal: Proposal,
    stops: StopMatcher,
    last_visible: Option<Instant>,
    last_token: Option<Instant>,
}

impl Job {
    // Timing-dependent row counts can move close FP16 logits across a
    // decision boundary. One sensitive row fixes the entire batch shape.
    fn needs_stable_shape(&self) -> bool {
        let c = &self.sub.config;
        c.seed.is_some()
            || c.logprobs
            || !c.banned_tokens.is_empty()
            || (c.temperature == 0. && c.penalized())
    }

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
            self.proposal.input[0] = *r.output().last().ok_or(CudaError::Layout)?;
            &self.proposal.input[..1 + self.proposal.len]
        } else if !r.remaining_prompt().is_empty() {
            r.remaining_prompt()
        } else {
            &r.output()[start - r.prompt().len()..r.output().len() - 1]
        };
        let n = if decode {
            input.len()
        } else {
            input.len().min(budget)
        };
        let score = !replay && n == input.len();
        pool.grow(&mut self.table, start + n)
            .ok_or(CudaError::Layout)?;
        let first = batch.scores.len();
        if decode && n > 1 {
            batch.verify(input, start, self.table.indices())?;
        } else {
            batch.push(&input[..n], start, self.table.indices(), score)?;
        }
        let ticket = r.begin(step, n)?;
        Ok(Work {
            ticket,
            scores: first..batch.scores.len(),
            replay,
            n,
        })
    }
}

struct Work {
    ticket: Ticket,
    scores: std::ops::Range<usize>,
    replay: bool,
    n: usize,
}

pub(super) struct Scheduler {
    pub shared: Arc<Shared>,
    pool: Pool,
    residency: offload::Residency,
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
    speculation: SpeculationConfig,
    mixed_service: Service,
    tuning: Tuning,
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
            Ok(_) => {
                stats.completed += 1;
                #[cfg(test)]
                stats.probe.end_to_end.record(self.arrival.elapsed());
            }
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
        let pool = Pool::new(pages);
        let shared = Arc::new(Shared {
            hints: pool.hints(),
            queue: Mutex::default(),
            snapshot: Mutex::default(),
            ready: Condvar::new(),
            tokenizer,
            legal,
            config,
            capacity,
        });
        shared.lock().load.pages = pool.stats();
        Self {
            shared,
            pool,
            residency: Default::default(),
            active: Vec::with_capacity(config.max_active),
            paused: VecDeque::new(),
            eos,
            batch: Batch::new(capacity),
            preview: Preview {
                batch: Batch::new(capacity),
                ..Preview::default()
            },
            work: Vec::with_capacity(config.max_active),
            results: vec![0; config.max_active],
            healthy: true,
            draining: false,
            stats: Metrics::default(),
            speculation: SpeculationConfig::Off,
            mixed_service: Service::default(),
            tuning: Tuning::default(),
            last_snapshot: None,
        }
    }

    pub fn configure(&mut self, spec: SpeculationConfig) {
        self.results.resize(spec.scores(self.shared.config), 0);
        self.speculation = spec;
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
            if let Some(mut job) = self.paused.pop_front() {
                if abort || job.sub.cancelled() {
                    job.discard(&mut self.stats.kv);
                    self.pool.release(job.table);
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
    fn protect_decodes(&mut self, io: &mut dyn offload::Transfer) -> Result<(), GenerationError> {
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
            if self.stats.kv.inflight_pages != 0 {
                self.settle(io)?;
                continue;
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
            let job = self.active.swap_remove(i);
            self.paused.push_back(job);
            self.save(io)?;
            self.draining = true;
            self.stats.preemptions += 1;
        }
    }

    fn publish_load(&self, q: &mut Queue) {
        let load = &mut q.load;
        load.pages = self.pool.stats();
        load.active = self.active.len();
        load.paused = self.paused.len();
        load.oldest = self
            .active
            .iter()
            .chain(&self.paused)
            .map(|j| j.sub.arrival)
            .min();
        load.context = self.active.iter().map(|j| j.sub.request.valid_kv()).sum();
        load.remaining = self
            .active
            .iter()
            .map(|j| j.target() - j.sub.request.valid_kv())
            .chain(self.paused.iter().map(|j| {
                if j.saved.is_some() || self.pool.charged(&j.table) > 0 {
                    self.shared.config.prefill_chunk.min(j.target())
                } else {
                    j.target()
                }
            }))
            .sum();
    }

    fn admit(&mut self) -> Result<(), GenerationError> {
        if self.draining && !self.active.is_empty() {
            return Ok(());
        }
        if self.paused.front().is_some_and(|j| j.saved.is_some()) {
            return Err(CudaError::Layout.into());
        }
        if let Some(mut job) = self.paused.pop_front() {
            if self.pool.charged(&job.table) > 0 {
                self.active.push(job);
                return Ok(());
            }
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
                saved: None,
                sub,
                table,
                decoder: self.shared.tokenizer.stream(),
                proposal: Proposal::default(),
                stops: StopMatcher::default(),
                last_visible: None,
                last_token: None,
            });
        }
        // Transfer waiting charges to active work before releasing the queue.
        self.publish_load(&mut q);
        Ok(())
    }

    fn propose(
        &mut self,
        decodes: usize,
        budget: usize,
        draft: Option<&mut Draft<'_>>,
    ) -> Result<usize, GenerationError> {
        if self.speculation.width() == 0 {
            return Ok(0);
        }
        let started = Instant::now();
        let auto = matches!(self.speculation, SpeculationConfig::Auto { .. });
        let mut selected = self.speculation.width();
        let cfg = self.shared.config;
        let blocked = auto
            && (self.tuning.busy(decodes)
                || !self.paused.is_empty()
                || decodes != self.active.len()
                || !self.shared.lock().waiting.is_empty()
                || self.active.iter().any(Job::needs_stable_shape));
        if decodes == 0 || blocked || (cfg.gap_target.is_some() && self.active.len() != decodes) {
            selected = 0;
        } else if auto || cfg.gap_target.is_some() {
            let jobs = &self.active[..decodes];
            let longest = jobs
                .iter()
                .map(|j| j.sub.request.valid_kv())
                .max()
                .unwrap_or(0);
            let cost = jobs
                .iter()
                .map(|j| SamplingCost::for_request(&j.sub.config, self.shared.legal.len()))
                .max()
                .unwrap_or(SamplingCost::Greedy);
            let slack = cfg.gap_target.map(|t| {
                t.saturating_sub(
                    jobs[0]
                        .last_visible
                        .unwrap_or(jobs[0].sub.arrival)
                        .elapsed(),
                )
            });
            selected = self.tuning.choose(
                (decodes.next_power_of_two(), longest / 512, cost),
                selected,
                slack,
            );
        }
        for job in &mut self.active {
            job.proposal = Proposal::default();
        }
        if selected == 0 {
            let stats = &mut self.stats.speculation;
            stats.fallbacks += decodes as u64;
            stats.widths[0] += decodes as u64;
            return Ok(0);
        }
        let mut left = budget
            .saturating_sub(decodes)
            .min(self.results.len() - self.shared.config.max_active);
        let mut lanes = if draft.is_some() {
            speculation::LANES
        } else {
            0
        };
        let jobs = &mut self.active[..decodes];
        for job in &mut *jobs {
            let r = &job.sub.request;
            let p = &mut job.proposal;
            let width = selected
                .min(left)
                .min(job.sub.config.max_new_tokens - r.output().len() - 1);
            if width == 0 {
                continue;
            }
            if !matches!(self.speculation, SpeculationConfig::Model { .. }) {
                p.history(r.prompt(), r.output(), width, &self.eos);
            }
            let model = p.len == 0 && lanes > 0;
            let mut n = if model { width } else { p.len };
            while n > 0 && !self.pool.reserve(&mut job.table, r.valid_kv() + 1 + n) {
                n -= 1;
            }
            if model && n > 0 {
                p.limit = n;
                lanes -= 1;
            } else {
                p.len = n;
            }
            left -= n;
        }
        let stats = &mut self.stats.speculation;
        if let Some(d) = draft {
            let catch_up = if auto { cfg.max_positions } else { usize::MAX };
            d.propose(
                jobs,
                &self.eos,
                self.shared.legal.len(),
                stats,
                &mut self.stats.execution,
                catch_up,
            )?;
        }
        let mut extra = 0;
        for job in jobs {
            let n = job.proposal.len;
            if job.proposal.lane.is_some() || job.proposal.limit > 0 {
                self.pool
                    .trim_decode(&mut job.table, job.sub.request.valid_kv() + 1 + n);
            }
            extra += n;
            stats.proposed += n as u64;
            stats.widths[n] += 1;
            stats.fallbacks += u64::from(n == 0);
            stats.history += u64::from(n > 0 && job.proposal.lane.is_none());
            stats.model += u64::from(n > 0 && job.proposal.lane.is_some());
        }
        stats.draft_time += started.elapsed();
        Ok(extra)
    }

    fn plan(&mut self, draft: Option<&mut Draft<'_>>) -> Result<(), GenerationError> {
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
        let extra = self.propose(
            decodes,
            if cfg.gap_target.is_some() && decodes == self.active.len() {
                cfg.max_positions
            } else {
                budget
            },
            draft,
        )?;
        if cfg.gap_target.is_some() && decodes == self.active.len() {
            budget = decodes + extra;
        }
        let step = self
            .stats
            .steps
            .checked_add(1)
            .ok_or(RequestError::InvalidStep)?;
        let reuse =
            extra == 0 && !self.preview.owners.is_empty() && self.preview.matches(&self.active);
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
                    scores: i..i + 1,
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
            let r = &job.sub.request;
            let sub = &mut job.sub.draws;
            for offset in 0..work.scores.len() {
                self.batch.sampling.push_prefix(
                    &job.sub.config,
                    r.prompt(),
                    r.output(),
                    &job.proposal.input[1..1 + offset],
                    sub.at(r.output().len() + offset),
                    self.shared.legal.len(),
                );
                if let Some(lane) = job.proposal.lane
                    && offset < job.proposal.len
                    && job.sub.config.temperature > 0.
                {
                    self.batch.sampling.verify(
                        lane * self.speculation.width() + offset,
                        job.proposal.input[1 + offset],
                        sub.speculative(r.output().len(), offset, 1),
                        sub.speculative(r.output().len(), offset, 2),
                    );
                }
            }
            self.work.push(work);
        }
        if decodes != 0 && self.batch.ids.len() > decodes + extra {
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
            let cfg = &job.sub.config;
            let prefill = !r.remaining_prompt().is_empty();
            let candidates = &self.results[work.scores.clone()];
            let mut text = String::new();
            let mut finish = None;
            let mut accepted = 0;
            let mut correction = false;
            let mut count = 0;
            for (j, &id) in candidates.iter().enumerate() {
                if self.shared.legal.get(id as usize) != Some(&1) {
                    self.stats.invalid_rows += 1;
                    return Err(CudaError::InvalidLogits.into());
                }
                let (end, part) = generation::stage(
                    &self.shared.tokenizer,
                    &self.eos,
                    cfg.max_new_tokens,
                    r,
                    &mut job.decoder,
                    Some(id),
                    (&candidates[..j], text.len()),
                )?;
                let (part, matched) = job.stops.push(&cfg.stop, part, end.is_some());
                text.push_str(&part);
                finish = if matched { Some(Finish::Stop) } else { end };
                count += 1;
                if j < job.proposal.len {
                    if id == job.proposal.input[j + 1] {
                        accepted += 1;
                    } else {
                        correction = true;
                    }
                }
                if correction || finish.is_some() {
                    break;
                }
            }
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
            if !r.commit(work.ticket, &candidates[..count], &text, finish.is_some())? {
                return Err(RequestError::InvalidStep.into());
            }
            if prefill {
                self.stats.prefilled += work.n as u64;
            }
            let now = Instant::now();
            if job.proposal.len > 0 {
                self.pool.trim_decode(&mut job.table, r.valid_kv());
                let stats = &mut self.stats.speculation;
                stats.accepted += accepted;
                stats.corrections += u64::from(correction);
                stats.bonuses += u64::from(count == work.n);
                stats.terminal_accepts += u64::from(!correction && count < work.n);
                stats.rolled_back += (work.n - count) as u64;
            }
            for row in work.scores.take(count) {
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
                } else {
                    #[cfg(test)]
                    self.stats.probe.first_token.record(now - job.sub.arrival);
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
        mut draft: Option<&mut Draft<'_>>,
        execute: impl FnOnce(&mut Batch, &mut [u32], InFlight<'_>) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        let planning = Instant::now();
        if self.active.is_empty() {
            if let Some(d) = draft {
                d.reconcile(&[], &mut self.stats.speculation);
            }
            return Ok(false);
        }
        let start = Instant::now();
        let committed = self.stats.committed;
        let mixed = self.stats.mixed_steps;
        self.plan(draft.as_deref_mut())?;
        let results = &mut self.results[..self.batch.scores.len()];
        results.fill(u32::MAX);
        self.stats.scored += results.len() as u64;
        // The executor synchronizes even when no logits are requested. Until
        // it returns all table pins, including cancelled readers, stay live.
        self.stats.execution.planning += planning.elapsed();
        let verifying = Instant::now();
        execute(
            &mut self.batch,
            results,
            InFlight {
                distributions: draft.as_deref_mut().map(|d| &mut d.q),
                jobs: &self.active,
                work: &self.work,
                next: &mut self.preview,
                metrics: &mut self.stats.execution,
            },
        )?;
        #[cfg(test)]
        {
            let elapsed = verifying.elapsed();
            let mut phases = 0;
            for (work, job) in self.work.iter().zip(&self.active) {
                phases |= if work.replay {
                    1
                } else if job.sub.request.output().is_empty() {
                    2
                } else {
                    4
                };
            }
            match phases {
                1 => self.stats.probe.replay += elapsed,
                2 => self.stats.probe.prefill += elapsed,
                4 => self.stats.probe.decode += elapsed,
                _ => self.stats.probe.mixed += elapsed,
            }
        }
        if self.work.iter().any(|work| work.scores.len() > 1) {
            self.stats.speculation.verification_time += verifying.elapsed();
        }
        // A mixed batch would charge decode and verification time to prefill.
        if self.work.iter().all(|w| w.n > 1 && w.scores.len() <= 1) {
            self.residency
                .observe(self.batch.ids.len(), verifying.elapsed());
        }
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
            if matches!(outcome, Ok(Finish::Cancelled) | Err(_)) {
                self.stats.speculation.abandoned += job.proposal.len as u64;
            }
            self.pool.release(job.table);
            job.sub.finish(outcome, &mut self.stats);
        }
        if let Some(d) = draft {
            d.reconcile(&self.active, &mut self.stats.speculation);
        }
        self.stats.execution.commit += commit.elapsed();
        if self.tuning.pending.is_some() {
            self.tuning
                .record(start.elapsed(), self.stats.committed - committed);
        }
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

    #[cfg(test)]
    pub fn drive(
        &mut self,
        execute: impl FnOnce(&mut Batch, &mut [u32], InFlight<'_>) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        let start = Instant::now();
        let prepared = self.prepare(&mut offload::Banks {
            stages: &mut [],
            layers: &mut [],
        });
        self.drive_with(start, prepared, None, execute)
    }

    pub fn drive_with(
        &mut self,
        start: Instant,
        prepared: Result<(), GenerationError>,
        draft: Option<&mut Draft<'_>>,
        execute: impl FnOnce(&mut Batch, &mut [u32], InFlight<'_>) -> Result<(), GenerationError>,
    ) -> Result<bool, GenerationError> {
        if !self.healthy {
            return Err(GenerationError::Unhealthy);
        }
        let result = prepared.and_then(|()| self.advance(draft, execute));
        if let Ok(busy) = result {
            let elapsed = start.elapsed();
            let mut q = self.shared.lock();
            self.publish_load(&mut q);
            if busy {
                q.load.observe(elapsed);
            }
            drop(q);
            self.snapshot();
        } else {
            self.stop();
        }
        result
    }

    fn snapshot(&mut self) {
        // A busy owner can retry later. The idle snapshot may be the final one.
        let mut snapshot = if self.active.is_empty() {
            self.shared
                .snapshot
                .lock()
                .unwrap_or_else(|p| p.into_inner())
        } else {
            if self
                .last_snapshot
                .is_some_and(|t| t.elapsed() < Duration::from_millis(100))
            {
                return;
            }
            let Ok(guard) = self.shared.snapshot.try_lock() else {
                return;
            };
            guard
        };
        *snapshot = self.metrics();
        self.last_snapshot = Some(Instant::now());
    }

    fn stop(&mut self) {
        if !self.healthy {
            return;
        }
        self.healthy = false;
        let mut q = self.shared.lock();
        q.closed = true;
        q.tokens = 0;
        for s in q.waiting.drain(..) {
            s.finish(Err(GenerationError::Closed), &mut self.stats);
        }
        for mut job in self.active.drain(..).chain(self.paused.drain(..)) {
            job.discard(&mut self.stats.kv);
            job.sub
                .finish(Err(GenerationError::Unhealthy), &mut self.stats);
        }
        self.publish_load(&mut q);
        drop(q);
        self.snapshot();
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

#[test]
fn automatic_width_learns_committed_cost_and_returns_to_ordinary_decode() {
    let key = (1, 0, SamplingCost::Greedy);
    let mut tuning = Tuning::default();
    for width in [0, 1, 2, 4, 8] {
        for _ in 0..2 {
            assert_eq!(tuning.choose(key, 8, None), width);
            tuning.record(
                Duration::from_millis(if width > 2 { 40 } else { 10 }),
                if width == 2 { 3 } else { 1 },
            );
        }
    }
    assert_eq!(tuning.choose(key, 8, None), 2);
    tuning.record(Duration::from_millis(120), 1);
    assert_eq!(tuning.choose(key, 8, None), 0);
    tuning.record(Duration::from_millis(10), 1);
    assert_eq!(tuning.choose(key, 8, Some(Duration::from_millis(1))), 0);
}
