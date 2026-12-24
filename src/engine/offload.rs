//! A single transfer ticket spans every stage. The paused job keeps its
//! private pages until the last event completes, including on cancellation.
use super::*;
use crate::cuda::{LayerKv, Staging};

pub(in crate::engine) trait Transfer {
    fn submit(
        &mut self,
        pages: &[u32],
        valid: usize,
        restore: bool,
        data: &mut [u8],
    ) -> Result<(), CudaError>;
    fn finish(&mut self, restore: bool, data: &mut [u8]) -> Result<(), CudaError>;
}

pub(in crate::engine) struct Banks<'a> {
    pub(in crate::engine) stages: &'a mut [Staging],
    pub(in crate::engine) layers: &'a mut [&'a mut [LayerKv]],
}

impl Banks<'_> {
    fn each(
        &mut self,
        mut data: &mut [u8],
        mut copy: impl FnMut(&mut Staging, &mut [LayerKv], &mut [u8]) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let total = self
            .stages
            .iter()
            .map(Staging::row_bytes)
            .try_fold(0usize, usize::checked_add)
            .ok_or(CudaError::Layout)?;
        if total == 0 || self.stages.len() != self.layers.len() || !data.len().is_multiple_of(total)
        {
            return Err(CudaError::Layout);
        }
        let rows = data.len() / total;
        let mut result = Ok(());
        for (stage, layers) in self.stages.iter_mut().zip(self.layers.iter_mut()) {
            let (local, rest) = data.split_at_mut(rows * stage.row_bytes());
            if let Err(e) = copy(stage, layers, local) {
                result = Err(e);
                break;
            }
            data = rest;
        }
        if result.is_err() {
            for stage in self.stages.iter() {
                if let Err(failure) = stage.fence() {
                    result = Err(failure);
                }
            }
        }
        result
    }
}
impl Transfer for Banks<'_> {
    fn submit(
        &mut self,
        pages: &[u32],
        valid: usize,
        restore: bool,
        data: &mut [u8],
    ) -> Result<(), CudaError> {
        self.each(data, |stage, layers, part| {
            stage.submit(layers, pages, valid, restore, part)
        })
    }
    fn finish(&mut self, restore: bool, data: &mut [u8]) -> Result<(), CudaError> {
        self.each(data, |stage, _, part| stage.finish(restore, part))
    }
}

#[derive(Default)]
pub(super) struct Residency {
    policy: OffloadPolicy,
    overlap: bool,
    pending: Option<Pending>,
    replay_s_per_token: f64,
    transfer_s_per_token: f64,
    // At most two directions per power-of-two payload bucket.
    transfers: HashMap<(bool, u32), Timings>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decision {
    Save,
    Disabled,
    Deadline,
    Cost,
}

struct Pending {
    id: u64,
    restore: bool,
    submission: Duration,
    pages: Vec<(u32, u64)>,
}

// No global host index. A snapshot cannot outlive its job or model replica.
pub(super) struct History {
    id: u64,
    valid: usize,
    data: Vec<u8>,
}

impl Residency {
    pub(super) fn observe(&mut self, rows: usize, elapsed: Duration) {
        if self.policy == OffloadPolicy::Auto && rows > 0 {
            update(
                &mut self.replay_s_per_token,
                elapsed.as_secs_f64() / rows as f64,
            );
        }
    }

    fn record_transfer(&mut self, restore: bool, valid: usize, bytes: usize, elapsed: Duration) {
        if self.policy == OffloadPolicy::Auto {
            update(
                &mut self.transfer_s_per_token,
                elapsed.as_secs_f64() / valid as f64,
            );
            self.transfers
                .entry((restore, bytes.ilog2()))
                .or_default()
                .record(elapsed);
        }
    }

    fn cost(&self, valid: usize, bytes: usize, restore: bool) -> f64 {
        // Bootstrap at 1 GB/s. Account for submission and a transfer in each direction.
        let estimate = 0.00035
            + if self.transfer_s_per_token == 0. {
                bytes as f64 / 1e9
            } else {
                self.transfer_s_per_token * valid as f64
            };
        self.transfers
            .get(&(restore, bytes.ilog2()))
            .and_then(|samples| samples.percentile(95))
            .map_or(estimate, |d| estimate.max(d.as_secs_f64()))
    }

    fn decision(&self, valid: usize, bytes: usize, deadline: Option<Duration>) -> Decision {
        match self.policy {
            OffloadPolicy::Off => return Decision::Disabled,
            OffloadPolicy::Always => return Decision::Save,
            OffloadPolicy::Auto => {}
        }
        let save = self.cost(valid, bytes, false);
        let restore = self.cost(valid, bytes, true);
        if deadline.is_some_and(|left| left.as_secs_f64() <= save.max(restore)) {
            Decision::Deadline
        } else if save + restore > 0.8 * self.replay_s_per_token * valid as f64 {
            Decision::Cost
        } else {
            Decision::Save
        }
    }
}
fn update(value: &mut f64, sample: f64) {
    *value = if *value == 0. {
        sample
    } else {
        (*value * 7. + sample) / 8.
    };
}

impl Job {
    pub(super) fn discard(&mut self, m: &mut KvMetrics) {
        if let Some(history) = self.saved.take() {
            m.host_used -= history.data.len();
            m.saved_requests -= 1;
        }
    }
}

impl Scheduler {
    pub(in crate::engine) fn configure_cache(
        &mut self,
        options: ExecutionOptions,
        config: &Config,
        pages: u32,
    ) -> Result<(), GenerationError> {
        self.residency.policy = options.offload.policy;
        self.residency.overlap = options.overlap;
        let m = &mut self.stats.kv;
        let footprint = crate::model::KvFootprint::new(
            config,
            options.kv_precision,
            config.layers(),
            pages as usize,
        )?;
        m.payload_bytes = footprint.payload();
        m.scale_bytes = footprint.scales();
        m.page_bytes = footprint.bytes() / pages as usize;
        m.host_capacity = options.offload.bytes()?;
        Ok(())
    }

    fn copy_budget(&self) -> Option<Duration> {
        self.shared.config.gap_target.and_then(|target| {
            self.active
                .iter()
                .filter(|j| j.decode())
                .map(|j| target.saturating_sub(j.last_visible.unwrap_or(j.sub.arrival).elapsed()))
                .min()
                // Leave time for the next decode after the copy.
                .map(|left| left.saturating_sub(self.stats.itl.percentile(95).unwrap_or_default()))
        })
    }

    // The caller has already put the victim in the paused queue, so a fatal
    // error is handled by the same worker shutdown path as a failed model step.
    pub(super) fn save(&mut self, io: &mut dyn Transfer) -> Result<(), GenerationError> {
        let deadline = self.copy_budget();
        let job = self.paused.back_mut().ok_or(CudaError::Layout)?;
        let r = &job.sub.request;
        let valid = r.valid_kv();
        let m = &mut self.stats.kv;
        let bytes = (m.page_bytes / BLOCK)
            .checked_mul(valid)
            .ok_or(CudaError::Layout)?;
        let mut data = Vec::new();
        let save = if self.residency.policy == OffloadPolicy::Off {
            false
        } else if !self.pool.private(&job.table, valid) || bytes == 0 {
            m.ineligible += 1;
            false
        } else if bytes > m.host_capacity - m.host_used {
            m.capacity_misses += 1;
            false
        } else {
            match self.residency.decision(valid, bytes, deadline) {
                Decision::Save => match data.try_reserve_exact(bytes) {
                    Ok(()) => true,
                    Err(_) => {
                        m.capacity_misses += 1;
                        false
                    }
                },
                Decision::Deadline => {
                    m.deadline_skips += 1;
                    false
                }
                Decision::Cost => {
                    m.cost_skips += 1;
                    false
                }
                Decision::Disabled => false,
            }
        };
        if !save {
            self.pool.release(std::mem::take(&mut job.table));
            m.fallbacks += 1;
            return Ok(());
        }
        data.resize(bytes, 0);
        job.saved = Some(History {
            id: r.id(),
            valid,
            data,
        });
        m.host_used += bytes;
        m.saved_requests += 1;
        self.begin_copy(false, io)
    }

    fn begin_copy(&mut self, restore: bool, io: &mut dyn Transfer) -> Result<(), GenerationError> {
        if self.residency.pending.is_some() {
            return Err(CudaError::Layout.into());
        }
        let job = if restore {
            self.paused.front_mut()
        } else {
            self.paused.back_mut()
        }
        .ok_or(CudaError::Layout)?;
        let history = job.saved.as_mut().ok_or(CudaError::Layout)?;
        job.sub.request.restore(history.id, history.valid)?;
        if !self.pool.private(&job.table, history.valid) {
            return Err(CudaError::Layout.into());
        }
        self.preview.owners.clear();
        let pages = job.table.indices().collect::<Vec<_>>();
        let start = Instant::now();
        let m = &mut self.stats.kv;
        if let Err(e) = io.submit(&pages, history.valid, restore, &mut history.data) {
            m.transfer_failures += 1;
            // Only a recoverable, already-fenced transfer may be replayed.
            if !matches!(e, CudaError::Transfer(_)) {
                return Err(e.into());
            }
            self.pool.release(std::mem::take(&mut job.table));
            job.discard(m);
            m.fallbacks += 1;
            return Ok(());
        }
        m.inflight_pages = pages.len();
        self.residency.pending = Some(Pending {
            id: history.id,
            restore,
            submission: start.elapsed(),
            pages: pages.iter().copied().zip(job.table.generations()).collect(),
        });
        if !self.residency.overlap || self.active.is_empty() {
            self.settle(io)?;
        }
        Ok(())
    }

    pub(super) fn settle(&mut self, io: &mut dyn Transfer) -> Result<(), GenerationError> {
        let Some(ticket) = self.residency.pending.take() else {
            return Ok(());
        };
        let job = if ticket.restore {
            self.paused.front_mut()
        } else {
            self.paused.back_mut()
        }
        .ok_or(CudaError::Layout)?;
        let history = job.saved.as_mut().ok_or(CudaError::Layout)?;
        let m = &mut self.stats.kv;
        let wait = Instant::now();
        let result = io.finish(ticket.restore, &mut history.data);
        m.inflight_pages = 0;
        // Charge only time spent submitting and waiting, excluding intervening model work.
        let elapsed = ticket.submission + wait.elapsed();
        m.transfer_time += elapsed;
        if let Err(e) = result {
            m.transfer_failures += 1;
            if !matches!(e, CudaError::Transfer(_)) {
                return Err(e.into());
            }
            self.pool.release(std::mem::take(&mut job.table));
            job.discard(m);
            m.fallbacks += 1;
            return Ok(());
        }
        job.sub.request.restore(ticket.id, history.valid)?;
        if ticket.id != history.id
            || !self.pool.private(&job.table, history.valid)
            || !job
                .table
                .indices()
                .zip(job.table.generations())
                .eq(ticket.pages)
        {
            return Err(CudaError::Layout.into());
        }
        self.residency
            .record_transfer(ticket.restore, history.valid, history.data.len(), elapsed);
        m.transfer.record(elapsed);
        if job.sub.cancelled() || self.shared.lock().abort {
            self.pool.release(std::mem::take(&mut job.table));
            job.discard(m);
        } else if ticket.restore {
            m.restores += 1;
            m.restore_bytes += history.data.len() as u64;
            job.discard(m);
        } else {
            m.offloads += 1;
            m.offload_bytes += history.data.len() as u64;
            self.pool.release(std::mem::take(&mut job.table));
        }
        Ok(())
    }

    fn restore_front(&mut self, io: &mut dyn Transfer) -> Result<(), GenerationError> {
        let Some(job) = self.paused.front() else {
            return Ok(());
        };
        let Some(history) = &job.saved else {
            return Ok(());
        };
        if self.residency.pending.is_some() {
            return Ok(());
        }
        // Once drained the budget is unbounded, so a deferred restore always progresses.
        if self.residency.policy == OffloadPolicy::Auto
            && self.copy_budget().is_some_and(|slack| {
                slack.as_secs_f64() <= self.residency.cost(history.valid, history.data.len(), true)
            })
        {
            return Ok(());
        }
        // Prefetch during drain only when all survivors can still finish.
        let growth: usize = self
            .active
            .iter()
            .map(|j| {
                let r = &j.sub.request;
                (r.prompt().len() + j.sub.config.max_new_tokens - 1)
                    .div_ceil(BLOCK)
                    .saturating_sub(self.pool.charged(&j.table))
            })
            .sum();
        // A restored decoder bypasses protect_decodes on its admission step.
        let target = job.target() + usize::from(job.decode());
        if self.pool.available() < growth + target.div_ceil(BLOCK) {
            return Ok(());
        }
        let valid = history.valid;
        let mut table = self
            .pool
            .admit(job.sub.request.prompt(), None, target)
            .ok_or(CudaError::Layout)?;
        self.pool.grow(&mut table, valid).ok_or(CudaError::Layout)?;
        self.paused.front_mut().ok_or(CudaError::Layout)?.table = table;
        self.begin_copy(true, io)
    }

    pub(in crate::engine) fn prepare(
        &mut self,
        io: &mut dyn Transfer,
    ) -> Result<(), GenerationError> {
        if !self.healthy {
            return Err(GenerationError::Unhealthy);
        }
        self.settle(io)?;
        self.retire_cancelled();
        self.protect_decodes(io)?;
        loop {
            self.restore_front(io)?;
            if self.residency.pending.is_some() {
                self.stats.kv.overlaps += 1;
                break;
            }
            if !self.paused.front().is_some_and(|j| j.sub.cancelled()) {
                break;
            }
            self.retire_cancelled();
        }
        self.admit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::replica;

    #[derive(Default)]
    struct Fake {
        pending: Option<bool>,
        fail: Option<(bool, bool)>,
        started: usize,
    }
    impl Transfer for Fake {
        fn submit(
            &mut self,
            pages: &[u32],
            valid: usize,
            restore: bool,
            data: &mut [u8],
        ) -> Result<(), CudaError> {
            assert!(self.pending.is_none());
            assert_eq!(pages.len(), valid.div_ceil(BLOCK));
            assert_eq!(data.len(), valid * 12288);
            if restore {
                assert!(data.iter().all(|&x| x == 91));
            }
            if self.fail == Some((restore, false)) {
                return Err(CudaError::Transfer("submit"));
            }
            self.pending = Some(restore);
            self.started += 1;
            Ok(())
        }
        fn finish(&mut self, restore: bool, data: &mut [u8]) -> Result<(), CudaError> {
            assert_eq!(self.pending.take(), Some(restore));
            if self.fail == Some((restore, true)) {
                return Err(CudaError::Transfer("event"));
            }
            if !restore {
                data.fill(91);
            }
            Ok(())
        }
    }

    fn setup(overlap: bool, pages: u32) -> (Scheduler, Client) {
        let (mut s, c) = replica(EngineConfig::default(), pages);
        let cfg = Config::parse(include_bytes!("../../tests/fixtures/0.5B.json")).unwrap();
        let options = ExecutionOptions {
            overlap,
            offload: OffloadConfig {
                host_bytes: 1 << 20,
                policy: OffloadPolicy::Always,
            },
            ..Default::default()
        };
        s.configure_cache(options, &cfg, pages).unwrap();
        (s, c)
    }
    fn step(s: &mut Scheduler, io: &mut Fake) -> Result<bool, GenerationError> {
        let start = Instant::now();
        let ready = s.prepare(io);
        s.drive_with(start, ready, None, |_, out, _| {
            out.fill(1);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn failed_second_stage_fences_a_submitted_first_stage() -> Result<(), CudaError> {
        use crate::model::KvPrecision;
        let gpu = Cuda::new(0)?;
        let row = 4 * 64;
        let mut first = [LayerKv::new(&gpu, KvPrecision::Fp16, BLOCK * 64, 64)?];
        let compressed = 2 * (64 + 2);
        let mut second = [LayerKv::new(&gpu, KvPrecision::Int8, BLOCK * 64, 64)?];
        let mut stages = [
            Staging::new(&gpu, 1, row, row)?,
            Staging::new(&gpu, 1, compressed, compressed)?,
        ];
        gpu.stream().synchronize()?;
        let mut input = vec![33; row + compressed];
        let mut started = 0;
        let result = Banks {
            stages: &mut stages,
            layers: &mut [&mut first, &mut second],
        }
        .each(&mut input, |stage, layers, part| {
            started += 1;
            if started == 2 {
                return Err(CudaError::Transfer("second stage"));
            }
            stage.submit(layers, &[0], 1, true, part)
        });
        assert!(matches!(result, Err(CudaError::Transfer("second stage"))));
        assert_eq!(started, 2);
        stages[0].finish(true, &mut input[..row])?;
        let mut restored = vec![0; row + compressed];
        let mut banks = Banks {
            stages: &mut stages,
            layers: &mut [&mut first, &mut second],
        };
        banks.submit(&[0], 1, false, &mut restored)?;
        banks.finish(false, &mut restored)?;
        assert_eq!(&restored[..row], &input[..row]);
        assert!(restored[row..].iter().all(|&x| x == 0));
        Ok(())
    }

    #[test]
    fn pressure_replays_only_if_copy_failed_or_budget_exhausted() {
        for overlap in [true, false] {
            for fail in [
                None,
                Some((false, false)),
                Some((false, true)),
                Some((true, false)),
                Some((true, true)),
            ] {
                let (mut s, c) = setup(overlap, 3);
                let mut io = Fake {
                    fail,
                    ..Default::default()
                };
                let streams: Vec<_> = (0..3)
                    .map(|_| c.submit_ids(vec![0; 16], 18).unwrap())
                    .collect();
                for _ in 0..100 {
                    if !step(&mut s, &mut io).unwrap() {
                        break;
                    }
                    assert!(s.stats.kv.host_used <= s.stats.kv.host_capacity);
                }
                for stream in streams {
                    let g = stream.result.try_recv().unwrap().unwrap();
                    assert_eq!(g.request.output(), [1; 18]);
                    assert_eq!(g.request.valid_kv(), 33);
                    assert_eq!(stream.text.try_iter().collect::<String>(), "b".repeat(18));
                }
                let m = s.metrics();
                assert!(m.preemptions >= 2);
                if fail.is_some() {
                    assert!(m.kv.transfer_failures > 0 && m.replayed_positions > 0);
                } else {
                    assert_eq!(m.kv.offloads, m.kv.restores);
                    assert_eq!(m.kv.offload_bytes, m.kv.restore_bytes);
                    assert_eq!(m.kv.restores, m.preemptions);
                    assert_eq!(m.replayed_positions, 0);
                }
                assert_eq!(m.pages.free, 3);
                assert_eq!(
                    m.kv.saved_requests + m.kv.inflight_pages + m.kv.host_used,
                    0
                );
            }
        }
        let (mut s, c) = setup(false, 2);
        s.stats.kv.host_capacity = 4096;
        let streams = [
            c.submit_ids(vec![0; 16], 3).unwrap(),
            c.submit_ids(vec![0; 16], 3).unwrap(),
        ];
        let mut io = Fake::default();
        while step(&mut s, &mut io).unwrap() {}
        assert_eq!(io.started, 0);
        assert_eq!(s.stats.kv.fallbacks, 1);
        assert_eq!(s.stats.replayed_positions, 16);
        assert!(streams.iter().all(|s| s.result.try_recv().unwrap().is_ok()));
    }

    #[test]
    fn cancellation_during_transfer_waits_for_completion() {
        let (mut s, c) = setup(true, 2);
        let mut io = Fake::default();
        let survivor = c.submit_ids(vec![0; 15], 2).unwrap();
        let victim = c.submit_ids(vec![0; 16], 2).unwrap();
        assert!(step(&mut s, &mut io).unwrap());
        // Make the blocked decoder the cheaper victim.
        let i = s
            .active
            .iter()
            .position(|j| j.sub.request.id() == victim.id)
            .unwrap();
        s.paused.push_back(s.active.swap_remove(i));
        s.draining = true;
        s.save(&mut io).unwrap();
        assert_eq!(io.pending, Some(false));
        victim.cancel();
        assert_eq!(s.pool.stats().live, 2);
        while step(&mut s, &mut io).unwrap() {}
        assert_eq!(
            victim.result.try_recv().unwrap().unwrap().finish,
            Finish::Cancelled
        );
        assert_eq!(
            survivor.result.try_recv().unwrap().unwrap().finish,
            Finish::Length
        );
        assert_eq!(s.pool.stats().free, 2);
        assert_eq!(s.stats.kv.host_used, 0);
        assert_eq!(s.stats.kv.offloads, 0);
    }

    #[test]
    fn scoped_survivors_overlap_private_save_and_restore() {
        for action in ["finish", "cancel", "abort"] {
            let (mut s, c) = setup(true, 4);
            let mut io = Fake::default();
            let a = c.submit_scoped(vec![0; 28], 4, 7).unwrap();
            assert!(step(&mut s, &mut io).unwrap());
            let b = c.submit_scoped(vec![0; 28], 2, 7).unwrap();
            let victim = c.submit_ids(vec![0; 16], 2).unwrap();
            assert!(step(&mut s, &mut io).unwrap());
            // The first two jobs share their first page. Only the third
            // needs to cross a page now, and it costs least to replay.
            assert!(step(&mut s, &mut io).unwrap());
            assert_eq!(io.pending, Some(false));
            assert!(step(&mut s, &mut io).unwrap());
            assert_eq!(io.pending, Some(true));
            assert_eq!(s.stats.kv.overlaps, 2);
            assert_eq!(s.stats.kv.inflight_pages, 1);
            match action {
                "cancel" => victim.cancel(),
                "abort" => c.abort(),
                _ => (),
            }
            while step(&mut s, &mut io).unwrap() {}
            let m = s.metrics();
            assert_eq!(m.reused_positions, 16);
            assert_eq!(m.replayed_positions, 0);
            assert_eq!(m.kv.restores, u64::from(action == "finish"));
            assert_eq!(
                m.kv.host_used + m.kv.inflight_pages + m.kv.saved_requests,
                0
            );
            assert_eq!(m.pages.free + m.pages.idle, 4);
            for stream in [a, b] {
                assert_eq!(
                    stream.result.try_recv().unwrap().unwrap().finish,
                    Finish::Length
                );
            }
            let result = victim.result.try_recv().unwrap().unwrap();
            if action == "finish" {
                assert_eq!(result.finish, Finish::Length);
                assert_eq!(result.request.output(), [1, 1]);
            } else {
                assert_eq!(result.finish, Finish::Cancelled);
                assert_eq!(result.request.output(), [1]);
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn pressure_preserves_accounting_and_output(
            prompts in proptest::collection::vec((1usize..=48, 1usize..=16, proptest::bool::ANY), 2..=8),
            pages in 4u32..=12,
            cancel_at in 1usize..=20,
            budget in 0usize..=4,
            overlap in proptest::bool::ANY,
            fail in proptest::option::of((proptest::bool::ANY,proptest::bool::ANY)),
        ) {
            let (mut s, c) = setup(overlap, pages);
            s.stats.kv.host_capacity = budget * BLOCK * 12288;
            let mut io = Fake { fail, ..Default::default() };
            let streams = prompts.iter().map(|&(len, limit, scoped)| {
                if scoped {
                    c.submit_scoped(vec![0;len],limit,3)
                } else {
                    c.submit_ids(vec![0;len],limit)
                }.unwrap()
            }).collect::<Vec<_>>();
            for round in 1..=256 {
                if round == cancel_at { streams[0].cancel(); }
                let busy = step(&mut s, &mut io).unwrap();
                let m=s.metrics();
                assert_eq!(m.pages.live+m.pages.free+m.pages.idle, pages as usize);
                assert!(m.pages.reserved<=m.pages.free+m.pages.idle);
                assert!(m.kv.host_used<=m.kv.host_capacity);
                assert_eq!(m.kv.inflight_pages>0, io.pending.is_some());
                assert!(m.kv.inflight_pages<=m.pages.live);
                assert_eq!(m.kv.saved_requests,s.paused.iter().filter(|j|j.saved.is_some()).count());
                if !busy { break; }
            }
            for (i,(response,&(_,limit,_))) in streams.iter().zip(&prompts).enumerate() {
                let result=response.result.try_recv().unwrap().unwrap();
                let ids=result.request.output();
                if result.finish==Finish::Cancelled {
                    assert_eq!(i,0);
                    assert!(ids.len()<limit);
                } else {
                    assert_eq!(result.finish,Finish::Length);
                    assert_eq!(ids.len(),limit);
                }
                assert!(ids.iter().all(|&id|id==1));
                assert_eq!(response.text.try_iter().collect::<String>(), "b".repeat(ids.len()));
            }
            let m=s.metrics();
            assert_eq!(m.kv.host_used+m.kv.inflight_pages+m.kv.saved_requests+m.pages.live+m.pages.reserved,0);
        }
    }

    #[test]
    fn stale_completion_quarantines_the_worker() {
        let (mut s, c) = setup(true, 2);
        let mut io = Fake::default();
        let streams = [
            c.submit_ids(vec![0; 16], 4).unwrap(),
            c.submit_ids(vec![0; 16], 4).unwrap(),
        ];
        assert!(step(&mut s, &mut io).unwrap());
        s.paused.push_back(s.active.pop().unwrap());
        s.save(&mut io).unwrap();
        s.residency.pending.as_mut().unwrap().pages[0].1 += 1;
        assert!(step(&mut s, &mut io).is_err());
        assert!(!s.healthy);
        for r in streams {
            assert!(r.result.try_recv().unwrap().is_err());
        }
    }

    #[test]
    fn auto_reserves_time_for_decode_and_bounds_transfer_tail_by_size() {
        let mut r = Residency {
            policy: OffloadPolicy::Auto,
            ..Default::default()
        };
        let ms = Duration::from_millis;
        r.observe(128, ms(40));
        let decide = |r: &Residency, bytes, slack| r.decision(128, bytes, Some(ms(slack)));
        assert_eq!(decide(&r, 1 << 20, 3), Decision::Save);
        r.record_transfer(false, 128, 1 << 20, ms(5));
        for _ in 0..10 {
            r.record_transfer(false, 128, 1 << 20, ms(1));
        }
        assert_eq!(decide(&r, 1 << 20, 3), Decision::Deadline);
        assert_eq!(decide(&r, 1 << 18, 3), Decision::Save);
        r.record_transfer(true, 128, 1 << 20, ms(29));
        assert_eq!(decide(&r, 1 << 20, 40), Decision::Cost);
        r.policy = OffloadPolicy::Always;
        assert_eq!(decide(&r, 1 << 20, 0), Decision::Save);
    }

    #[test]
    fn auto_compares_both_transfers_and_respects_deadlines() {
        let mut r = Residency {
            policy: OffloadPolicy::Auto,
            ..Default::default()
        };
        assert_eq!(r.decision(128, 128 * 12288, None), Decision::Cost);
        r.observe(128, Duration::from_millis(12));
        assert_eq!(r.decision(128, 128 * 12288, None), Decision::Save);
        assert_eq!(
            r.decision(128, 128 * 12288, Some(Duration::from_millis(1))),
            Decision::Deadline
        );
        r.transfer_s_per_token = 0.00005;
        assert_eq!(r.decision(128, 128 * 12288, None), Decision::Cost);
    }
}
