//! A draft lane owns a disjoint range of physical pages. Only committed
//! history may survive a lane reassignment or a verification boundary.
use super::*;
use crate::cuda::{Distributions, Readback, Timeline};
use crate::engine::speculation::LANES;
use crate::model::ForwardError;

#[derive(Default, Clone, Copy)]
struct Lane {
    owner: Option<u64>,
    valid: usize,
}

// A cold draft must fit one automatic catch-up budget across the batch.
// A warm lane pays only for the missing suffix, including the pending ID.
fn claim(
    lanes: &mut [Lane],
    claimed: &mut [bool; LANES],
    budget: &mut usize,
    owner: u64,
    end: usize,
) -> Result<Option<usize>, CudaError> {
    let warm = lanes.iter().position(|l| l.owner == Some(owner));
    let missing = end
        .checked_sub(warm.map_or(0, |i| lanes[i].valid))
        .ok_or(CudaError::Layout)?;
    if missing > *budget {
        return Ok(None);
    }
    let lane = warm
        .or_else(|| lanes.iter().position(|l| l.owner.is_none()))
        .or_else(|| (0..lanes.len()).find(|&i| !claimed[i]))
        .ok_or(CudaError::Layout)?;
    if warm.is_none() {
        lanes[lane] = Lane {
            owner: Some(owner),
            valid: 0,
        };
    }
    claimed[lane] = true;
    *budget -= missing;
    Ok(Some(lane))
}

pub(in crate::engine) struct Draft<'gpu> {
    gpu: &'gpu Cuda,
    model: Qwen2<'gpu>,
    picker: Sampler,
    readback: Readback,
    batch: Batch,
    width: usize,
    per: usize,
    lanes: Vec<Lane>,
    pub(in crate::engine) q: Distributions,
}

impl<'gpu> Draft<'gpu> {
    pub(in crate::engine) fn load(
        gpu: &'gpu Cuda,
        dir: &Path,
        target: (&Config, u64),
        cfg: EngineConfig,
        options: ExecutionOptions,
        spec: &SpeculationConfig,
        eos: &[u32],
    ) -> Result<Option<Self>, GenerationError> {
        let Some(path) = spec.model() else {
            return Ok(None);
        };
        let (target, target_bytes) = target;
        let config = Config::load(path)?;
        let vocab = config.vocab_size();
        if vocab != target.vocab_size() {
            return Err(ModelError::Config(
                "draft tokenizer, vocabulary and EOS IDs must match target",
            )
            .into());
        }
        let legal = Tokenizer::load(path, &config)?.legal_ids(vocab);
        let settings = fs::read(path.join("generation_config.json")).map_err(ModelError::Io)?;
        if config.eos_token_id() != target.eos_token_id()
            || generation::stop_ids(&settings, config.eos_token_id(), &legal)? != eos
            || fs::read(path.join("tokenizer.json")).map_err(ModelError::Io)?
                != fs::read(dir.join("tokenizer.json")).map_err(ModelError::Io)?
        {
            return Err(ModelError::Config(
                "draft tokenizer, vocabulary and EOS IDs must match target",
            )
            .into());
        }
        let width = spec.width();
        let per = cfg.context.div_ceil(BLOCK);
        let n = cfg.max_active.min(LANES);
        let pages = (n * per) as u32;
        let required = target_bytes
            .checked_add(spec.draft_required(cfg, options, &config)?)
            .and_then(|b| b.checked_add(512 << 20))
            .ok_or(CudaError::Layout)?;
        let (free, _) = gpu
            .stream()
            .context()
            .mem_get_info()
            .map_err(CudaError::from)?;
        if required > free as u64 {
            if matches!(spec, SpeculationConfig::Auto { .. }) {
                return Ok(None);
            }
            return Err(ForwardError::Memory { required, free }.into());
        }
        let (model, _) = Qwen2::pooled(
            gpu,
            path,
            config,
            cfg.context,
            (n, n),
            Some(pages),
            options.for_draft(),
        )?;
        let mut picker = Sampler::new(gpu, &legal, n, cfg.context)?;
        picker.compact(options.compact_sampling);
        Ok(Some(Self {
            gpu,
            model,
            picker,
            width,
            per,
            lanes: vec![Lane::default(); n],
            batch: Batch::new(cfg.context),
            readback: Readback::new(gpu, Sampler::words(n))?,
            q: Distributions::new(gpu, vocab, n * width)?,
        }))
    }

    pub(in crate::engine) fn account(&self, stats: &mut Metrics) {
        let n = self.lanes.len();
        let (scratch, pinned) = self.q.bytes();
        stats.execution.account_weights(&self.model);
        stats.speculation.draft_pages = n * self.per;
        stats.kv.draft_bytes = stats.speculation.draft_pages * self.model.kv_page_bytes();
        stats.execution.workspace_bytes +=
            self.model.workspace_bytes + self.picker.workspace_bytes() + scratch;
        stats.execution.pinned_bytes +=
            self.model.pinned_bytes() + self.picker.pinned_bytes() + 4 * Sampler::words(n) + pinned;
    }

    pub(super) fn reconcile(&mut self, jobs: &[Job], stats: &mut SpeculationMetrics) {
        stats.draft_used = 0;
        for lane in &mut self.lanes {
            if let Some(job) = jobs.iter().find(|j| Some(j.sub.request.id()) == lane.owner) {
                lane.valid = lane.valid.min(job.sub.request.valid_kv());
                stats.draft_used += lane.valid.div_ceil(BLOCK);
            } else {
                *lane = Lane::default();
            }
        }
    }

    pub(super) fn propose(
        &mut self,
        jobs: &mut [Job],
        eos: &[u32],
        vocab: usize,
        stats: &mut SpeculationMetrics,
        execution: &mut ExecutionMetrics,
        mut catch_up: usize,
    ) -> Result<(), GenerationError> {
        let mut claimed = [false; LANES];
        for job in jobs.iter_mut().filter(|j| j.proposal.limit > 0) {
            let r = &job.sub.request;
            job.proposal.lane = claim(
                &mut self.lanes,
                &mut claimed,
                &mut catch_up,
                r.id(),
                r.valid_kv() + 1,
            )?;
        }
        loop {
            let batch = &mut self.batch;
            batch.clear();
            let mut owners = [0; LANES];
            for (i, job) in jobs.iter_mut().enumerate() {
                let p = &job.proposal;
                let Some(lane) = p.lane else { continue };
                if p.len == p.limit || job.sub.cancelled() {
                    continue;
                }
                let r = &job.sub.request;
                let start = self.lanes[lane].valid;
                let end = r.valid_kv() + 1 + p.len;
                let n = (end - start).min(256 - batch.ids.len());
                if n == 0 {
                    break;
                }
                let prefix = &p.input[1..1 + p.len];
                let mut input = [0; 256];
                for (dst, id) in input[..n].iter_mut().zip(
                    r.prompt()
                        .iter()
                        .chain(r.output())
                        .chain(prefix)
                        .skip(start),
                ) {
                    *dst = *id;
                }
                let score = start + n == end;
                let base = lane * self.per;
                batch.push(
                    &input[..n],
                    start,
                    (base..base + (start + n).div_ceil(BLOCK)).map(|p| p as u32),
                    score,
                )?;
                self.lanes[lane].valid = start + n;
                if score {
                    owners[batch.scores.len() - 1] = i;
                    batch.sampling.push_prefix(
                        &job.sub.config,
                        r.prompt(),
                        r.output(),
                        prefix,
                        job.sub.draws.speculative(r.output().len(), p.len, 0),
                        vocab,
                    );
                    if job.sub.config.temperature > 0. {
                        batch.sampling.record(lane * self.width + p.len);
                    }
                }
            }
            if batch.ids.is_empty() {
                return Ok(());
            }
            stats.draft_positions += batch.ids.len() as u64;
            self.model.count_projections(batch.ids.len(), execution);
            let logits = self.model.dispatch(batch, &Timeline::default(), None)?;
            let n = batch.scores.len();
            let result = logits
                .map(|v| {
                    self.picker
                        .enqueue(self.gpu, v, &batch.sampling, n, Some(&mut self.q))
                })
                .transpose()?;
            self.readback
                .submit(self.gpu, result.as_ref().map(|(v, _)| v))?;
            let host = self.readback.wait()?;
            if let Some((_, stride)) = result {
                for (row, &i) in owners[..n].iter().enumerate() {
                    let p = &mut jobs[i].proposal;
                    let id = host[row * stride];
                    if (id as usize) < vocab {
                        p.len += 1;
                        p.input[p.len] = id;
                    }
                    if id as usize >= vocab || eos.contains(&id) {
                        p.limit = p.len;
                    }
                }
            }
        }
    }
}

#[test]
fn catch_up_is_shared_and_refused_lanes_keep_their_owners() {
    let mut lanes = [
        Lane {
            owner: Some(1),
            valid: 1023,
        },
        Lane::default(),
    ];
    let mut claimed = [false; LANES];
    let mut budget = 128;
    assert_eq!(
        claim(&mut lanes, &mut claimed, &mut budget, 2, 1024).unwrap(),
        None
    );
    assert_eq!(budget, 128);
    assert_eq!(
        claim(&mut lanes, &mut claimed, &mut budget, 3, 127).unwrap(),
        Some(1)
    );
    assert_eq!(
        claim(&mut lanes, &mut claimed, &mut budget, 1, 1024).unwrap(),
        Some(0)
    );
    assert_eq!(budget, 0);
    assert_eq!(lanes[0].valid, 1023);
}
