use super::*;
use crate::cuda::{Attention, DeviceAttention};

const BLOCK: usize = 16;
const CAPACITY: usize = 256;

/// Maximum sizes. The device kernels index elements with unsigned 32-bit offsets.
pub(super) struct Layout {
    capacity: usize,
    hidden: usize,
    kv: usize,
    mlp: usize,
    angles: usize,
    vocab: usize,
}

impl Layout {
    pub fn new(config: &Config) -> Result<Self, CudaError> {
        let p = &config.0;
        let capacity = CAPACITY.min(p.max_position_embeddings);
        let elements = |rows: usize, width: usize| {
            rows.checked_mul(width)
                .filter(|&n| n <= u32::MAX as usize && width <= i32::MAX as usize)
                .ok_or(CudaError::Layout)
        };
        if p.num_attention_heads > 65535 {
            return Err(CudaError::Layout);
        }
        Ok(Self {
            capacity,
            hidden: elements(capacity, p.hidden_size)?,
            kv: elements(
                capacity.next_multiple_of(BLOCK),
                config.head_dim() * p.num_key_value_heads,
            )?,
            mlp: elements(capacity, p.intermediate_size)?,
            angles: elements(capacity, config.head_dim())?,
            vocab: elements(1, p.vocab_size)?,
        })
    }

    pub fn bytes(&self) -> u64 {
        // Three FP16 hidden buffers plus FP32 context, K/V, gate/up, RoPE and logits.
        let halfs = 5 * self.hidden as u64
            + 2 * self.kv as u64
            + 2 * self.mlp as u64
            + self.angles as u64
            + self.vocab as u64;
        let metadata = 3 * self.capacity + self.capacity.div_ceil(BLOCK);
        2 * halfs + 4 * metadata as u64
    }
}

pub(super) struct Workspace {
    pub ids: CudaSlice<u32>,
    pub plan: DeviceAttention,
    pub angles: Buffer,
    pub hidden: Buffer,
    pub norm: Buffer,
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub context: CudaSlice<f32>,
    pub gate: Buffer,
    pub up: Buffer,
    pub logits: Buffer,
}

// Cold prefill always starts at zero. Store cos and sin once for each split-half pair.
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
        let rows: Vec<_> = (0..layout.capacity as u32).map(|i| (0, i)).collect();
        let pages: Vec<_> = (0..layout.capacity.div_ceil(BLOCK) as u32).collect();
        let plan = gpu.prepare_attention(
            Attention {
                dim: config.head_dim(),
                heads: p.num_attention_heads,
                kv_heads: p.num_key_value_heads,
                block: BLOCK,
                tables: &[&pages],
                rows: &rows,
            },
            layout.hidden,
            layout.kv,
        )?;
        let table = angles(config.head_dim(), layout.capacity, p.rope_theta)?;
        Ok(Self {
            ids: s.alloc_zeros(layout.capacity)?,
            plan,
            angles: s.clone_htod(&table)?,
            hidden: s.alloc_zeros(layout.hidden)?,
            norm: s.alloc_zeros(layout.hidden)?,
            q: s.alloc_zeros(layout.hidden)?,
            k: s.alloc_zeros(layout.kv)?,
            v: s.alloc_zeros(layout.kv)?,
            context: s.alloc_zeros(layout.hidden)?,
            gate: s.alloc_zeros(layout.mlp)?,
            up: s.alloc_zeros(layout.mlp)?,
            logits: s.alloc_zeros(layout.vocab)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_and_scratch_are_bounded() {
        let mut c = Config::parse(include_bytes!("../../../tests/fixtures/3B.json")).unwrap();
        let layout = Layout::new(&c).unwrap();
        assert_eq!(layout.capacity, 256);
        assert_eq!(
            layout.bytes(),
            2 * (256 * (5 * 2048 + 2 * 256 + 2 * 11008 + 128) + 151936) + 4 * (3 * 256 + 16)
        );
        c.0.max_position_embeddings = 17;
        let short = Layout::new(&c).unwrap();
        assert_eq!((short.capacity, short.kv), (17, 32 * 256));
        c.0.intermediate_size = usize::MAX;
        assert!(Layout::new(&c).is_err());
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
