use super::*;
use crate::cuda::{Attention, DeviceAttention, DeviceBatch};

use crate::model::{KvLayout, cache::BLOCK};
pub(crate) const STEP: usize = 256;

/// Maximum sizes. The device kernels index elements with unsigned 32-bit offsets.
pub(super) struct Layout {
    pub fused: bool,
    pub tiled: bool,
    capacity: usize,
    hidden: usize,
    kv: KvLayout,
    pub layers: usize,
    pub with_head: bool,
    mlp: usize,
    angles: usize,
    vocab: usize,
    pub pages: usize,
    pub sequences: usize,
    pub scores: usize,
}

impl Layout {
    pub fn new(config: &Config, context: Option<usize>) -> Result<Self, ForwardError> {
        let p = &config.0;
        let limit = context.unwrap_or_else(|| STEP.min(p.max_position_embeddings));
        let kv = KvLayout::new(config, limit)?;
        let capacity = STEP.min(limit);
        let layers = if context.is_some() {
            p.num_hidden_layers
        } else {
            1
        };
        let elements = |rows: usize, width: usize| {
            rows.checked_mul(width)
                .filter(|&n| n <= u32::MAX as usize && width <= i32::MAX as usize)
                .ok_or(CudaError::Layout)
        };
        if p.num_attention_heads > 65535 {
            return Err(CudaError::Layout.into());
        }
        Ok(Self {
            fused: false,
            tiled: false,
            capacity,
            hidden: elements(capacity, p.hidden_size)?,
            kv,
            layers,
            with_head: true,
            mlp: elements(capacity, p.intermediate_size)?,
            angles: elements(limit, config.head_dim())?,
            pages: limit.div_ceil(BLOCK),
            sequences: 0,
            scores: 0,
            vocab: elements(1, p.vocab_size)?,
        })
    }

    pub fn size_pool(
        &mut self,
        config: &Config,
        free: u64,
        limit: Option<u32>,
        sequences: usize,
    ) -> Result<(), ForwardError> {
        let page_bytes = ((config.kv_bytes() / config.layers() * self.layers) as u64)
            .checked_mul(BLOCK as u64)
            .ok_or(CudaError::Layout)?;
        self.scores = self.scores.max(sequences);
        if sequences == 0 || self.scores > STEP || self.vocab > u32::MAX as usize / self.scores {
            return Err(CudaError::Layout.into());
        }
        // Packed rows can exceed an individual short context.
        if self.capacity < STEP {
            self.hidden = STEP
                .checked_mul(config.0.hidden_size)
                .filter(|&n| n <= u32::MAX as usize)
                .ok_or(CudaError::Layout)?;
            self.mlp = STEP
                .checked_mul(config.0.intermediate_size)
                .filter(|&n| n <= u32::MAX as usize)
                .ok_or(CudaError::Layout)?;
            self.capacity = STEP;
        }
        self.sequences = sequences;
        self.pages = 0;
        let fixed = self.bytes() + self.sampler_bytes();
        let max = (free.saturating_sub(fixed) / page_bytes) as usize;
        let per_request = self.kv.capacity.div_ceil(BLOCK);
        let pages = limit.map_or(max.min(per_request * sequences), |n| n as usize);
        if pages == 0
            || pages > max
            || pages
                > u32::MAX as usize / (BLOCK * config.0.num_key_value_heads * config.head_dim())
        {
            return Err(CudaError::Layout.into());
        }
        self.pages = pages;
        Ok(())
    }

    fn elements(&self) -> usize {
        self.pages * (self.kv.elements() / self.kv.capacity.div_ceil(BLOCK))
    }

    pub fn sampler_bytes(&self) -> u64 {
        if self.with_head {
            crate::cuda::Sampler::bytes(self.vocab, self.scores)
        } else {
            0
        }
    }

    pub fn logits(&self) -> usize {
        if self.with_head {
            self.vocab * self.scores.max(1)
        } else {
            0
        }
    }

    pub fn bytes(&self) -> u64 {
        // Three FP16 hidden buffers plus FP32 context, K/V, gate/up, RoPE and logits.
        let halfs = (5 - 2 * u64::from(self.tiled)) * self.hidden as u64
            + 2 * self.elements() as u64 * self.layers as u64
            + (2 + u64::from(self.fused)) * self.mlp as u64
            + self.angles as u64
            + self.logits() as u64;
        let packed = if self.sequences == 0 {
            0
        } else {
            4 * (self.sequences * self.kv.capacity.div_ceil(BLOCK)
                + 3 * self.capacity
                + self.scores)
                + 2 * self.capacity
                    * (self.angles / self.kv.capacity
                        + 2 * self.kv.elements() / self.kv.capacity.next_multiple_of(BLOCK))
        };
        // Only the unpacked DeviceAttention owns a second set of row and page tables.
        let metadata = if self.sequences == 0 {
            self.capacity + 2 * self.kv.capacity + self.kv.capacity.div_ceil(BLOCK)
        } else {
            self.capacity
        };
        2 * halfs + 4 * metadata as u64 + packed as u64
    }
}

pub(super) struct LayerKv {
    pub k: Buffer,
    pub v: Buffer,
}

pub(super) struct Workspace {
    pub ids: CudaSlice<u32>,
    pub plan: Option<DeviceAttention>,
    pub packed: Option<DeviceBatch>,
    pub angles: Buffer,
    pub hidden: Buffer,
    pub norm: Buffer,
    pub q: Buffer,
    pub layout: KvLayout,
    pub cache: Vec<LayerKv>,
    pub context: Option<CudaSlice<f32>>,
    pub gate: Buffer,
    pub up: Buffer,
}

// Store cos and sin once per absolute position and split-half pair.
fn angles(dim: usize, positions: usize, theta: f32) -> Result<Vec<f16>, CudaError> {
    let mut table = vec![f16::ZERO; dim * positions];
    for i in 0..dim / 2 {
        let frequency = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
        if !(frequency * (positions - 1) as f32).is_finite() {
            return Err(CudaError::Layout);
        }
        for (position, row) in table.chunks_exact_mut(dim).enumerate() {
            let (s, c) = (position as f32 * frequency).sin_cos();
            row[i] = f16::from_f32(c);
            row[i + dim / 2] = f16::from_f32(s);
        }
    }
    Ok(table)
}

impl Workspace {
    pub fn new(gpu: &Cuda, config: &Config, layout: Layout) -> Result<Self, CudaError> {
        let s = gpu.stream();
        let p = &config.0;
        let rows: Vec<_> = (0..layout.kv.capacity as u32).map(|i| (0, i)).collect();
        let pages: Vec<_> = (0..layout.kv.capacity.div_ceil(BLOCK) as u32).collect();
        let tables = [pages.as_slice()];
        let attention = Attention {
            dim: config.head_dim(),
            heads: p.num_attention_heads,
            kv_heads: p.num_key_value_heads,
            block: BLOCK,
            tables: &tables,
            rows: &rows,
        };
        let (plan, packed) = if layout.sequences == 0 {
            (
                Some(gpu.prepare_attention(
                    attention,
                    layout.kv.capacity * p.hidden_size,
                    layout.elements(),
                )?),
                None,
            )
        } else {
            (
                None,
                Some(DeviceBatch::new(
                    gpu,
                    attention,
                    pages.len() * layout.sequences,
                    layout.capacity,
                    layout.elements(),
                    layout.scores,
                )?),
            )
        };
        let table = angles(config.head_dim(), layout.kv.capacity, p.rope_theta)?;
        Ok(Self {
            ids: s.alloc_zeros(layout.capacity)?,
            plan,
            packed,
            angles: s.clone_htod(&table)?,
            hidden: s.alloc_zeros(layout.hidden)?,
            norm: s.alloc_zeros(layout.hidden)?,
            q: s.alloc_zeros(layout.hidden)?,
            layout: layout.kv,
            cache: (0..layout.layers)
                .map(|_| {
                    Ok(LayerKv {
                        k: s.alloc_zeros(layout.elements())?,
                        v: s.alloc_zeros(layout.elements())?,
                    })
                })
                .collect::<Result<_, CudaError>>()?,
            context: if layout.tiled {
                None
            } else {
                Some(s.alloc_zeros(layout.hidden)?)
            },
            gate: s.alloc_zeros(layout.mlp)?,
            up: s.alloc_zeros(layout.mlp * (1 + usize::from(layout.fused)))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_and_scratch_are_bounded() {
        let mut c = Config::parse(include_bytes!("../../../tests/fixtures/3B.json")).unwrap();
        let layout = Layout::new(&c, None).unwrap();
        assert_eq!(layout.capacity, 256);
        assert_eq!(
            layout.bytes(),
            2 * (256 * (5 * 2048 + 2 * 256 + 2 * 11008 + 128) + 151936) + 4 * (3 * 256 + 16)
        );
        let mut pooled = Layout::new(&c, Some(4096)).unwrap();
        assert!(pooled.size_pool(&c, 0, None, 32).is_err());
        assert!(pooled.size_pool(&c, 1 << 30, Some(u32::MAX), 32).is_err());
        assert!(pooled.size_pool(&c, 1 << 30, None, 0).is_err());
        pooled.size_pool(&c, 1 << 30, None, 32).unwrap();
        assert!(pooled.bytes() <= 1 << 30);
        assert!(
            pooled.bytes() + (576 << 10) + crate::cuda::Sampler::bytes(c.vocab_size(), 32)
                > 1 << 30
        );
        let mut short_pool = Layout::new(&c, Some(17)).unwrap();
        short_pool.size_pool(&c, 1 << 30, None, 32).unwrap();
        assert_eq!((short_pool.capacity, short_pool.pages), (256, 64));
        let cached = Layout::new(&c, Some(4096)).unwrap();
        assert_eq!(cached.capacity, 256);
        assert_eq!(cached.hidden, layout.hidden);
        assert_eq!(cached.kv.bytes(), 144 << 20);
        assert!(cached.bytes() > 144 << 20);
        c.0.max_position_embeddings = 17;
        let short = Layout::new(&c, None).unwrap();
        assert_eq!((short.capacity, short.kv.elements()), (17, 32 * 256));
        c.0.intermediate_size = usize::MAX;
        assert!(Layout::new(&c, None).is_err());
    }

    #[test]
    fn split_half_frequencies_use_absolute_positions() {
        for dim in [64, 128] {
            assert!(angles(dim, 256, f32::from_bits(1)).is_err());
            let t = angles(dim, 18, 1e6).unwrap();
            assert!(t[..dim / 2].iter().all(|v| *v == f16::ONE));
            assert!(t[dim / 2..dim].iter().all(|v| *v == f16::ZERO));
            assert_eq!(t[17 * dim], f16::from_f32(17f32.cos()));
            assert_eq!(t[17 * dim + 3 * dim / 4], f16::from_f32(0.017f32.sin()));
        }
    }
}
