//! Host side of one packed launch. A sequence contributes a contiguous span
//! of rows. Its token positions, unlike its packed offsets, are absolute.
use crate::{cuda::CudaError, model::cache::BLOCK};
use std::collections::HashSet;

#[derive(Default)]
pub(crate) struct Batch {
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
            || end > crate::model::KvLayout::MAX_CONTEXT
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
