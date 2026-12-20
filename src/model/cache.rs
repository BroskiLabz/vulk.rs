use super::{Config, ModelError, ModelFamily};
use std::ops::Range;

pub(crate) const BLOCK: usize = 16;

/// Independent of weight storage. INT8 keeps one FP16 scale per token, head and K/V vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvPrecision {
    #[default]
    Fp16,
    Int8,
}

impl std::str::FromStr for KvPrecision {
    type Err = ModelError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "fp16" => Ok(Self::Fp16),
            "int8" => Ok(Self::Int8),
            _ => Err(ModelError::Config("KV precision must be fp16 or int8")),
        }
    }
}

impl std::fmt::Display for KvPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        })
    }
}

/// Storage for physical pages on one device, including the last padded block.
/// Both supported head widths align each page without inter-page padding.
#[derive(Clone, Copy, Debug)]
pub struct KvFootprint {
    payload: usize,
    scales: usize,
}

impl KvFootprint {
    pub fn new(
        config: &Config,
        precision: KvPrecision,
        layers: usize,
        pages: usize,
    ) -> Result<Self, ModelError> {
        if !(1..=config.layers()).contains(&layers) || pages == 0 {
            return Err(ModelError::Config("invalid KV layer or page count"));
        }
        let (width, scale) = match precision {
            KvPrecision::Fp16 => (2 * config.head_dim(), 0),
            KvPrecision::Int8 => (config.head_dim(), 2),
        };
        let vectors = [2, BLOCK, config.num_key_value_heads(), layers, pages]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|n| n.checked_mul(width + scale).is_some())
            .ok_or(ModelError::Config("KV storage overflow"))?;
        Ok(Self {
            payload: vectors * width,
            scales: vectors * scale,
        })
    }

    pub fn payload(self) -> usize {
        self.payload
    }
    pub fn scales(self) -> usize {
        self.scales
    }
    pub fn bytes(self) -> usize {
        self.payload + self.scales
    }
}

/// Keys and values, token-major within each layer. Padding is never a valid input.
#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub(super) capacity: usize,
    width: usize,
    footprint: KvFootprint,
    precision: KvPrecision,
}

impl KvLayout {
    pub const DEFAULT_CONTEXT: usize = 4096;
    pub const MAX_CONTEXT: usize = 32768;
    pub const MAX_GENERATED: usize = 4096;

    pub fn new(config: &Config, capacity: usize) -> Result<Self, ModelError> {
        Self::with_precision(config, capacity, KvPrecision::Fp16)
    }

    pub fn with_precision(
        config: &Config,
        capacity: usize,
        precision: KvPrecision,
    ) -> Result<Self, ModelError> {
        let p = &config.0;
        let tested = match config.family() {
            ModelFamily::Qwen2 => Self::MAX_CONTEXT,
            ModelFamily::SmolLm2 => 8192,
        };
        if !(1..=tested.min(p.max_position_embeddings)).contains(&capacity) {
            return Err(ModelError::Config("context exceeds model or worker limit"));
        }
        let width = p.num_key_value_heads * config.head_dim();
        let padded = capacity.next_multiple_of(BLOCK);
        // Device byte offsets use a pointer-sized base and u32 element indices.
        if padded > u32::MAX as usize / p.hidden_size {
            return Err(ModelError::Config("KV layout overflow"));
        }
        let footprint = KvFootprint::new(config, precision, config.layers(), padded / BLOCK)?;
        Ok(Self {
            capacity,
            width,
            footprint,
            precision,
        })
    }

    pub fn precision(&self) -> KvPrecision {
        self.precision
    }

    /// Total K and V storage across all layers, including the last partial page.
    pub fn bytes(&self) -> usize {
        self.footprint.bytes()
    }

    pub(crate) fn elements(&self) -> usize {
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
