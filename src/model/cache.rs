use super::{Config, ModelError, ModelFamily};
use std::ops::Range;

pub(crate) const BLOCK: usize = 16;

/// Independent of weight storage. INT8 keeps one FP16 scale per token, head and K/V vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvPrecision {
    #[default]
    Fp16,
    Int8,
    /// FP16 in layer zero, INT8 elsewhere, with reciprocal Q/K scaling in FP16 projections.
    Int8Balanced,
}

impl KvPrecision {
    pub(crate) fn for_layer(self, layer: usize) -> Self {
        if self == Self::Int8Balanced && layer == 0 {
            Self::Fp16
        } else {
            self
        }
    }

    /// Balanced profiles fold into floating-point projections before upload.
    pub fn check_weights(self, weights: super::WeightPrecision) -> Result<(), ModelError> {
        if self == Self::Int8Balanced && weights != super::WeightPrecision::Fp16 {
            return Err(ModelError::Config("balanced INT8 KV requires FP16 weights"));
        }
        Ok(())
    }
}

impl std::str::FromStr for KvPrecision {
    type Err = ModelError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "fp16" => Ok(Self::Fp16),
            "int8" => Ok(Self::Int8),
            "int8-balanced" => Ok(Self::Int8Balanced),
            _ => Err(ModelError::Config(
                "KV precision must be fp16, int8 or int8-balanced",
            )),
        }
    }
}

impl std::fmt::Display for KvPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int8Balanced => "int8-balanced",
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
    /// Storage for the first `layers` layers, including layer zero.
    pub fn new(
        config: &Config,
        precision: KvPrecision,
        layers: usize,
        pages: usize,
    ) -> Result<Self, ModelError> {
        Self::for_layers(config, precision, 0..layers, pages)
    }

    /// Storage for a pipeline stage, using absolute layer indices.
    pub fn for_layers(
        config: &Config,
        precision: KvPrecision,
        layers: Range<usize>,
        pages: usize,
    ) -> Result<Self, ModelError> {
        if layers.is_empty() || layers.end > config.layers() || pages == 0 {
            return Err(ModelError::Config("invalid KV layer or page count"));
        }
        let full = match precision {
            KvPrecision::Fp16 => layers.len(),
            KvPrecision::Int8 => 0,
            KvPrecision::Int8Balanced => usize::from(layers.contains(&0)),
        };
        let compressed = layers.len() - full;
        let overflow = || ModelError::Config("KV storage overflow");
        let vectors = [2, BLOCK, config.num_key_value_heads(), pages]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(overflow)?;
        let payload = [
            vectors,
            config.head_dim(),
            layers.len().checked_add(full).ok_or_else(overflow)?,
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(overflow)?;
        let scales = vectors
            .checked_mul(compressed)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        payload.checked_add(scales).ok_or_else(overflow)?;
        Ok(Self { payload, scales })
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
