use super::{Config, ModelError};
use std::ops::Range;

pub(crate) const BLOCK: usize = 16;

/// FP16 keys and values, token-major within each layer. Padding is never a valid input.
#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub(super) capacity: usize,
    width: usize,
    bytes: usize,
}

impl KvLayout {
    pub const MAX_CONTEXT: usize = 4096;

    pub fn new(config: &Config, capacity: usize) -> Result<Self, ModelError> {
        let p = &config.0;
        if !(1..=Self::MAX_CONTEXT.min(p.max_position_embeddings)).contains(&capacity) {
            return Err(ModelError::Config("context exceeds model or worker limit"));
        }
        let width = p.num_key_value_heads * config.head_dim();
        let padded = capacity.next_multiple_of(BLOCK);
        // Device byte offsets use a pointer-sized base and u32 element indices.
        let bytes = padded
            .checked_mul(config.kv_bytes())
            .filter(|_| {
                padded
                    .checked_mul(p.hidden_size)
                    .is_some_and(|n| n <= u32::MAX as usize)
            })
            .ok_or(ModelError::Config("KV layout overflow"))?;
        Ok(Self {
            capacity,
            width,
            bytes,
        })
    }

    /// Total K and V payload across all layers, including the last partial page.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(feature = "cuda")]
    pub(super) fn elements(&self) -> usize {
        self.capacity.next_multiple_of(BLOCK) * self.width
    }

    /// Element span within one layer's key or value allocation.
    pub fn range(&self, start: usize, count: usize) -> Result<Range<usize>, ModelError> {
        let end = start
            .checked_add(count)
            .filter(|&end| count > 0 && end <= self.capacity)
            .ok_or(ModelError::Config("invalid KV append range"))?;
        Ok(start * self.width..end * self.width)
    }
}
