use super::*;

/// The active jobs keep their table pins and tickets until the executor returns.
/// A preview only contains copied metadata, never reservations or sampled IDs.
#[derive(Default)]
pub(super) struct Preview {
    pub(super) batch: Batch,
    pub(super) owners: Vec<u64>,
    pub(super) generations: Vec<u64>,
}

pub(in crate::engine) struct InFlight<'a> {
    pub(super) jobs: &'a [Job],
    pub(super) work: &'a [Work],
    pub(super) next: &'a mut Preview,
    pub(in crate::engine) distributions: Option<&'a mut crate::cuda::Distributions>,
    pub(in crate::engine) metrics: &'a mut ExecutionMetrics,
}

impl InFlight<'_> {
    pub fn preview(&mut self) {
        let start = Instant::now();
        let next = &mut self.next;
        next.batch.clear();
        next.generations.clear();
        next.owners.clear();
        // Results are committed back to front. Decoders with fresh visible
        // text will sort in that order on the next pass.
        if self.jobs.len() == self.work.len() {
            for (job, work) in self.jobs.iter().zip(self.work).rev() {
                let r = &job.sub.request;
                let pos = r.valid_kv() + work.n;
                if job.sub.cancelled()
                    || work.scores.len() != 1
                    || r.output().len() + 1 >= job.sub.config.max_new_tokens
                    || pos.is_multiple_of(BLOCK)
                    || next
                        .batch
                        .push(&[0], pos, job.table.indices(), true)
                        .is_err()
                {
                    next.owners.clear();
                    break;
                }
                next.generations.extend(job.table.generations());
                next.owners.push(r.id());
            }
        }
        self.metrics.prepared += u64::from(!next.owners.is_empty());
        self.metrics.preview += start.elapsed();
    }
}

impl Preview {
    pub(super) fn matches(&self, jobs: &[Job]) -> bool {
        jobs.len() == self.owners.len()
            && jobs.iter().enumerate().all(|(i, j)| {
                let r = &j.sub.request;
                let Some((pos, _)) = r.pending_input() else {
                    return false;
                };
                let base = self.batch.rows[2 * i] as usize;
                let end = base + pos.div_ceil(BLOCK);
                r.id() == self.owners[i]
                    && self
                        .generations
                        .get(base..end)
                        .is_some_and(|g| j.table.generations().eq(g.iter().copied()))
                    && !pos.is_multiple_of(BLOCK)
                    && self.batch.rows[2 * i + 1] as usize == pos
                    && j.table
                        .indices()
                        .eq(self.batch.pages[base..end].iter().copied())
            })
    }
}
