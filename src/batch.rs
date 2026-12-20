//! Host side of one packed launch. A sequence contributes a contiguous span
//! of rows. Its token positions, unlike its packed offsets, are absolute.
use crate::{cuda::CudaError, model::cache::BLOCK};
use std::collections::HashSet;

#[derive(Default)]
pub(crate) struct Batch {
    context: Option<usize>,
    pub ids: Vec<u32>,
    pub pages: Vec<u32>,
    pub rows: Vec<u32>,
    pub slots: Vec<u32>,
    pub scores: Vec<u32>,
    pub elapsed: Option<std::time::Duration>,
    pub sampling: crate::cuda::SamplingRows,
    writable: HashSet<u32>,
    read: HashSet<u32>,
    pub sequences: usize,
}

impl Batch {
    pub fn new(context: usize) -> Self {
        Self {
            context: Some(context.min(crate::model::KvLayout::MAX_CONTEXT)),
            ..Self::default()
        }
    }

    // A decode-only split reads both stages' weights twice per token step.
    // Overlap independent sequences when there is prefill work to amortize it.
    pub fn can_pipeline(&self) -> bool {
        self.sequences > 1 && self.ids.len() > self.scores.len()
    }

    // Keep every sequence (including its speculative verification chain)
    // intact. Sampler state and result offsets stay in the original batch.
    pub fn split(&self, parts: &mut [Self; 2]) -> Result<(), CudaError> {
        let rows = self.rows.as_chunks::<2>().0;
        let cut = (1..rows.len())
            .filter(|&i| rows[i - 1][0] != rows[i][0])
            .min_by_key(|&i| i.abs_diff(rows.len() - i))
            .ok_or(CudaError::Layout)?;
        let page = rows[cut][0] as usize;
        let score = self.scores.partition_point(|&x| x < cut as u32);
        let [a, b] = parts;
        for (part, positions, pages, scores) in [
            (a, 0..cut, 0..page, 0..score),
            (
                b,
                cut..rows.len(),
                page..self.pages.len(),
                score..self.scores.len(),
            ),
        ] {
            part.clear();
            part.context = self.context;
            part.ids.extend_from_slice(&self.ids[positions.clone()]);
            part.slots.extend_from_slice(&self.slots[positions.clone()]);
            part.scores.extend(
                self.scores[scores]
                    .iter()
                    .map(|i| i - positions.start as u32),
            );
            part.pages.extend_from_slice(&self.pages[pages.clone()]);
            let mut last = None;
            for &[base, pos] in &rows[positions] {
                part.sequences += usize::from(last != Some(base));
                last = Some(base);
                part.rows.extend([base - pages.start as u32, pos]);
            }
        }
        Ok(())
    }

    pub fn split_attention(&self) -> bool {
        self.ids.len() <= 32 && self.rows.as_chunks::<2>().0.iter().all(|row| row[1] >= 128)
    }
    pub fn clear(&mut self) {
        self.ids.clear();
        self.pages.clear();
        self.rows.clear();
        self.slots.clear();
        self.scores.clear();
        self.sampling.clear();
        self.elapsed = None;
        self.writable.clear();
        self.read.clear();
        self.sequences = 0;
    }

    pub fn verify(
        &mut self,
        ids: &[u32],
        start: usize,
        pages: impl IntoIterator<Item = u32>,
    ) -> Result<(), CudaError> {
        let base = self.ids.len();
        self.push(ids, start, pages, false)?;
        self.scores.extend(base as u32..self.ids.len() as u32);
        Ok(())
    }

    /// Page IDs come from pinned scheduler tables. Reject aliasing even when
    /// another sequence only reads an earlier part of the page being written.
    pub fn push(
        &mut self,
        input: &[u32],
        start: usize,
        pages: impl IntoIterator<Item = u32>,
        score: bool,
    ) -> Result<(), CudaError> {
        let end = start.checked_add(input.len()).ok_or(CudaError::Layout)?;
        if input.is_empty()
            || end
                > self
                    .context
                    .unwrap_or(crate::model::KvLayout::DEFAULT_CONTEXT)
            || self.ids.len() + input.len() > 256
        {
            return Err(CudaError::Layout);
        }
        let base = self.pages.len();
        self.pages.extend(pages);
        if self.pages.len() - base != end.div_ceil(BLOCK) {
            return Err(CudaError::Layout);
        }
        for (block, &page) in self.pages[base..].iter().enumerate() {
            if page >= u32::MAX / (BLOCK as u32) || self.writable.contains(&page) {
                return Err(CudaError::Layout);
            }
            if block < start / BLOCK {
                self.read.insert(page);
            } else if self.read.contains(&page) || !self.writable.insert(page) {
                return Err(CudaError::Layout);
            }
        }
        for pos in start..end {
            let page = self.pages[base + pos / BLOCK] as usize;
            self.rows.extend([base as u32, pos as u32]);
            self.slots.push((page * BLOCK + pos % BLOCK) as u32);
        }
        self.ids.extend_from_slice(input);
        if score {
            self.scores.push((self.ids.len() - 1) as u32);
        }
        self.sequences += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configured_limit_survives_clear_and_split() {
        let mut b = Batch::new(4097);
        b.push(&[1], 4096, 0..257, true).unwrap();
        b.push(&[2], 0, [257], true).unwrap();
        let mut halves = Default::default();
        b.split(&mut halves).unwrap();
        for part in std::iter::once(&mut b).chain(&mut halves) {
            part.clear();
            assert!(part.push(&[1], 4097, 0..257, true).is_err());
        }
    }
    #[test]
    fn microbatches_rebase_only_local_offsets() {
        let mut batch = Batch::default();
        let mut parts = Default::default();
        batch.push(&[1, 2, 3], 16, [2, 4], false).unwrap();
        assert!(batch.split(&mut parts).is_err());
        batch.verify(&[4, 5, 6], 31, [2, 5, 6]).unwrap();
        batch.push(&[7], 0, [7], true).unwrap();
        assert!(batch.can_pipeline());
        batch.split(&mut parts).unwrap();
        let [a, b] = &parts;
        assert_eq!(a.ids, [1, 2, 3]);
        assert!(a.scores.is_empty());
        assert_eq!(b.scores, [0, 1, 2, 3]);
        assert_eq!(b.pages, [2, 5, 6, 7]);
        assert_eq!(b.rows, [0, 31, 0, 32, 0, 33, 3, 0]);
        assert_eq!(b.slots, batch.slots[3..]);
        assert_eq!((a.sequences, b.sequences), (1, 2));
        assert!(!a.can_pipeline());
        assert!(!b.can_pipeline());
        batch.clear();
        for i in 0..8 {
            batch.push(&[1], 5, [i], true).unwrap();
        }
        assert!(!batch.can_pipeline());
    }

    #[test]
    fn packed_offsets_are_independent_of_absolute_positions() {
        let mut b = Batch::default();
        b.push(&[1], 35, [2, 8, 5], true).unwrap();
        b.push(&[2, 3], 16, [2, 7], false).unwrap();
        b.push(&[4], 0, [3], true).unwrap();
        assert_eq!(b.slots, [83, 112, 113, 48]);
        assert_eq!(b.rows, [0, 35, 3, 16, 3, 17, 5, 0]);
        assert_eq!(b.scores, [0, 3]);
        assert!(b.push(&[5], 1, [3], true).is_err());
        b.clear();
        assert!(b.push(&[1], usize::MAX, [], true).is_err());
        assert!(b.push(&[1], 16, [0], true).is_err());
        b.clear();
        assert!(b.push(&[1, 2], 15, [4, 4], false).is_err());
    }
}
