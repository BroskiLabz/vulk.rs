//! Portable, single-owner decode. Activations round at the same FP16 boundaries
//! as the direct CUDA path. Dot products and attention accumulate in FP32.
use crate::model::{
    Checkpoint, Config, KvLayout, KvPrecision, ModelError, WeightPrecision,
    angles::angles,
    quantization::{PackedWeight, symmetric_code, symmetric_scale},
};
use half::{f16, slice::HalfFloatSliceExt};
use std::path::Path;

pub use crate::generation::CpuGenerator;

#[inline]
fn rounded(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

enum Matrix {
    Fp16(Vec<f16>),
    Packed(PackedWeight),
}

impl Matrix {
    fn load(
        values: Vec<f16>,
        width: usize,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        match precision {
            WeightPrecision::Fp16 => Ok(Self::Fp16(values)),
            _ => PackedWeight::pack(&values, width, precision).map(Self::Packed),
        }
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Fp16(values) => linear(x, values, out),
            Self::Packed(matrix) => {
                for (i, y) in out.iter_mut().enumerate() {
                    *y = rounded(matrix.dot(i, x));
                }
            }
        }
    }
}

fn linear(x: &[f32], weights: &[f16], out: &mut [f32]) {
    // Convert contiguous slices to use half's vectorized conversion when available.
    let mut tile = [0.; 256];
    debug_assert_eq!(weights.len(), x.len() * out.len());
    for (row, y) in weights.chunks_exact(x.len()).zip(out) {
        let mut sum = [0.; 8];
        let mut tail = 0.;
        for (a, b) in row.chunks(tile.len()).zip(x.chunks(tile.len())) {
            a.convert_to_f32_slice(&mut tile[..a.len()]);
            let (chunks, rest) = b.as_chunks::<8>();
            for (w, v) in tile.as_chunks::<8>().0.iter().zip(chunks) {
                for i in 0..8 {
                    sum[i] += w[i] * v[i];
                }
            }
            for (w, v) in tile[chunks.len() * 8..].iter().zip(rest) {
                tail += w * v;
            }
        }
        *y = rounded(sum.iter().sum::<f32>() + tail);
    }
}

fn normalize(x: &[f32], weight: &[f16], eps: f32, out: &mut [f32]) {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip();
    for ((y, &v), w) in out.iter_mut().zip(x).zip(weight) {
        *y = rounded(rounded(v * scale) * w.to_f32());
    }
}

fn rotate(x: &mut [f32], table: &[f16]) {
    let n = table.len() / 2;
    for head in x.chunks_exact_mut(2 * n) {
        for i in 0..n {
            let (a, b) = (head[i], head[i + n]);
            let (cos, sin) = (table[i].to_f32(), table[i + n].to_f32());
            head[i] = rounded(rounded(a * cos) - rounded(b * sin));
            head[i + n] = rounded(rounded(a * sin) + rounded(b * cos));
        }
    }
}

pub(crate) fn quantize_head(values: &[f16], codes: &mut [i8]) -> Result<f16, ModelError> {
    if !matches!(values.len(), 64 | 128) || codes.len() != values.len() {
        return Err(ModelError::Config("invalid KV head extent"));
    }
    let scale = symmetric_scale(values, 127.).ok_or(ModelError::Config("nonfinite KV head"))?;
    for (code, value) in codes.iter_mut().zip(values) {
        *code = symmetric_code(value.to_f32(), scale.to_f32(), 127.);
    }
    Ok(scale)
}

enum History {
    Fp16(Vec<f16>),
    Int8 { codes: Vec<i8>, scales: Vec<f16> },
}

impl History {
    fn new(elements: usize, dim: usize, precision: KvPrecision) -> Result<Self, ModelError> {
        Ok(match precision {
            KvPrecision::Fp16 => Self::Fp16(buffer(elements)?),
            KvPrecision::Int8 | KvPrecision::Int8Balanced => Self::Int8 {
                codes: buffer(elements)?,
                scales: buffer(elements / dim)?,
            },
        })
    }

    fn write(&mut self, pos: usize, dim: usize, values: &[f32]) -> Result<(), ModelError> {
        let row = pos * values.len()..(pos + 1) * values.len();
        match self {
            Self::Fp16(data) => data[row].convert_from_f32_slice(values),
            Self::Int8 { codes, scales } => {
                let mut head = [f16::ZERO; 128];
                let scale = row.start / dim;
                for (i, (src, dst)) in values
                    .chunks_exact(dim)
                    .zip(codes[row].chunks_exact_mut(dim))
                    .enumerate()
                {
                    head[..dim].convert_from_f32_slice(src);
                    scales[scale + i] = quantize_head(&head[..dim], dst)?;
                }
            }
        }
        Ok(())
    }

    // Only one KV head is reconstructed at a time, rounded to FP16 before accumulation.
    fn read<'a>(&'a self, index: usize, head: &'a mut [f16]) -> &'a [f16] {
        let span = index..index + head.len();
        match self {
            Self::Fp16(data) => &data[span],
            Self::Int8 { codes, scales } => {
                let scale = scales[index / head.len()].to_f32();
                for (v, &code) in head.iter_mut().zip(&codes[span]) {
                    *v = f16::from_f32(code as f32 * scale);
                }
                head
            }
        }
    }
}

struct Cache {
    keys: History,
    values: History,
    width: usize,
}

impl Cache {
    // The score slice spans precisely the committed history plus this input. Later slots
    // may hold a previous request and must not participate in normalization.
    fn attend(&self, dim: usize, q: &[f32], scores: &mut [f32], out: &mut [f32]) {
        let sharing = q.len() / self.width;
        let scale = (dim as f32).sqrt().recip();
        let mut scratch = [f16::ZERO; 128];
        for (head, (query, result)) in q
            .chunks_exact(dim)
            .zip(out.chunks_exact_mut(dim))
            .enumerate()
        {
            let offset = (head / sharing) * dim;
            let mut peak = f32::NEG_INFINITY;
            for (t, s) in scores.iter_mut().enumerate() {
                let i = t * self.width + offset;
                *s = query
                    .iter()
                    .zip(self.keys.read(i, &mut scratch[..dim]))
                    .map(|(x, k)| x * k.to_f32())
                    .sum::<f32>()
                    * scale;
                peak = peak.max(*s);
            }
            result.fill(0.);
            let mut sum = 0.;
            for (t, &s) in scores.iter().enumerate() {
                let p = (s - peak).exp();
                sum += p;
                let i = t * self.width + offset;
                for (y, v) in result
                    .iter_mut()
                    .zip(self.values.read(i, &mut scratch[..dim]))
                {
                    *y += p * v.to_f32();
                }
            }
            for v in result {
                *v = rounded(*v / sum);
            }
        }
    }
}

struct Layer {
    input: Vec<f16>,
    qkv: [Matrix; 3],
    bias: Option<[Vec<f16>; 3]>,
    output: Matrix,
    post: Vec<f16>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    cache: Cache,
}

fn buffer<T: Default + Clone>(n: usize) -> Result<Vec<T>, ModelError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    v.resize(n, T::default());
    Ok(v)
}

impl Layer {
    fn load(
        file: &mut Checkpoint,
        layer: usize,
        config: &Config,
        layout: KvLayout,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        let mut load = |name: &str| file.load(&format!("model.layers.{layer}.{name}"));
        let h = config.hidden_size();
        let width = config.num_key_value_heads() * config.head_dim();
        let bias = if config.attention_bias() {
            Some([
                load("self_attn.q_proj.bias")?,
                load("self_attn.k_proj.bias")?,
                load("self_attn.v_proj.bias")?,
            ])
        } else {
            None
        };
        let input = load("input_layernorm.weight")?;
        let post = load("post_attention_layernorm.weight")?;
        let prefix = format!("model.layers.{layer}.");
        let mut proj = |name: &str, width| {
            if precision.is_prepacked() {
                file.packed_matrix(&prefix, &[name], width)
                    .map(Matrix::Packed)
            } else {
                Matrix::load(file.load(&format!("{prefix}{name}"))?, width, precision)
            }
        };
        Ok(Self {
            input,
            qkv: [
                proj("self_attn.q_proj.weight", h)?,
                proj("self_attn.k_proj.weight", h)?,
                proj("self_attn.v_proj.weight", h)?,
            ],
            bias,
            output: proj("self_attn.o_proj.weight", h)?,
            post,
            gate: proj("mlp.gate_proj.weight", h)?,
            up: proj("mlp.up_proj.weight", h)?,
            down: proj("mlp.down_proj.weight", config.intermediate_size())?,
            cache: Cache {
                keys: History::new(
                    layout.elements(),
                    config.head_dim(),
                    layout.precision().for_layer(layer),
                )?,
                values: History::new(
                    layout.elements(),
                    config.head_dim(),
                    layout.precision().for_layer(layer),
                )?,
                width,
            },
        })
    }

    fn step(
        &mut self,
        w: &mut Workspace,
        pos: usize,
        table: &[f16],
        eps: f32,
    ) -> Result<(), ModelError> {
        normalize(&w.hidden, &self.input, eps, &mut w.norm);
        for (i, matrix) in self.qkv.iter().enumerate() {
            let values = if i == 0 { &mut w.q } else { &mut w.kv };
            matrix.apply(&w.norm, values);
            if let Some(bias) = &self.bias {
                for (v, b) in values.iter_mut().zip(&bias[i]) {
                    *v = rounded(*v + b.to_f32());
                }
            }
            if i != 2 {
                rotate(values, table)
            }
            match i {
                1 => self.cache.keys.write(pos, table.len(), values)?,
                2 => self.cache.values.write(pos, table.len(), values)?,
                _ => {}
            }
        }
        self.cache
            .attend(table.len(), &w.q, &mut w.scores[..=pos], &mut w.norm);
        self.output.apply(&w.norm, &mut w.q);
        w.residual();
        normalize(&w.hidden, &self.post, eps, &mut w.norm);
        self.gate.apply(&w.norm, &mut w.gate);
        self.up.apply(&w.norm, &mut w.up);
        for (g, u) in w.gate.iter_mut().zip(&w.up) {
            *g = rounded(rounded(*g / (1. + (-*g).exp())) * u);
        }
        self.down.apply(&w.gate, &mut w.q);
        w.residual();
        Ok(())
    }
}

struct Workspace {
    hidden: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
}

impl Workspace {
    fn residual(&mut self) {
        for (x, y) in self.hidden.iter_mut().zip(&self.q) {
            *x = rounded(*x + y);
        }
    }
}

pub struct CpuModel {
    config: Config,
    embedding: Vec<f16>,
    layers: Vec<Layer>,
    norm: Vec<f16>,
    table: Vec<f16>,
    workspace: Workspace,
}

impl CpuModel {
    pub fn load(
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        Self::load_with_kv(dir, capacity, precision, KvPrecision::Fp16)
    }

    /// Select cache storage independently of the projection weights.
    pub fn load_with_kv(
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
        kv_precision: KvPrecision,
    ) -> Result<Self, ModelError> {
        Self::open(dir, Config::load(dir)?, capacity, precision, kv_precision)
    }

    pub(crate) fn open(
        dir: &Path,
        config: Config,
        capacity: usize,
        precision: WeightPrecision,
        kv_precision: KvPrecision,
    ) -> Result<Self, ModelError> {
        let layout = KvLayout::with_precision(&config, capacity, kv_precision)?;
        let mut file = Checkpoint::open_for(dir, &config, precision, kv_precision)?;
        let h = config.hidden_size();
        let m = config.intermediate_size();
        let table = angles(config.head_dim(), capacity, config.rope_theta())?;
        let embedding = file.load("model.embed_tokens.weight")?;
        let norm = file.load("model.norm.weight")?;
        let layers = (0..config.layers())
            .map(|i| Layer::load(&mut file, i, &config, layout, precision))
            .collect::<Result<_, _>>()?;
        let workspace = Workspace {
            hidden: buffer(h)?,
            norm: buffer(h)?,
            q: buffer(h)?,
            kv: buffer(config.num_key_value_heads() * config.head_dim())?,
            gate: buffer(m)?,
            up: buffer(m)?,
            scores: buffer(capacity)?,
            logits: buffer(config.vocab_size())?,
        };
        Ok(Self {
            config,
            embedding,
            layers,
            norm,
            table,
            workspace,
        })
    }

    /// Prefill a fresh token sequence and return its final vocabulary logits.
    pub fn forward(&mut self, ids: &[u32]) -> Result<&[f32], ModelError> {
        if ids.is_empty()
            || ids.len() > self.workspace.scores.len()
            || ids
                .iter()
                .any(|&id| id as usize >= self.config.vocab_size())
        {
            return Err(ModelError::Config("invalid input sequence"));
        }
        for (pos, &id) in ids.iter().enumerate() {
            self.step(id, pos, pos + 1 == ids.len())?;
        }
        Ok(&self.workspace.logits)
    }

    // The request owner validates the token and position before advancing KV.
    pub(crate) fn step(&mut self, id: u32, pos: usize, score: bool) -> Result<&[f32], ModelError> {
        let w = &mut self.workspace;
        let h = self.config.hidden_size();
        let d = self.config.head_dim();
        let eps = self.config.rms_norm_eps();
        let start = id as usize * h;
        self.embedding[start..start + h].convert_to_f32_slice(&mut w.hidden);
        let table = &self.table[pos * d..(pos + 1) * d];
        for layer in &mut self.layers {
            layer.step(w, pos, table, eps)?;
        }
        if !w.hidden.iter().all(|x| x.is_finite()) {
            return Err(ModelError::Config("nonfinite CPU activation"));
        }
        if !score {
            return Ok(&[]);
        }
        normalize(&w.hidden, &self.norm, eps, &mut w.norm);
        linear(&w.norm, &self.embedding, &mut w.logits);
        if !w.logits.iter().all(|x| x.is_finite()) {
            return Err(ModelError::Config("nonfinite CPU logits"));
        }
        Ok(&w.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn kv_scale_boundaries_and_ties() {
        let mut codes = [0; 64];
        let mut values = [f16::ZERO; 64];
        assert_eq!(quantize_head(&values, &mut codes).unwrap(), f16::ONE);
        assert_eq!(codes, [0; 64]);
        values.fill(f16::from_bits(1));
        assert_eq!(
            quantize_head(&values, &mut codes).unwrap(),
            f16::from_bits(1)
        );
        assert_eq!(codes, [1; 64]);
        values[..7].copy_from_slice(&[127., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5].map(f16::from_f32));
        assert_eq!(quantize_head(&values, &mut codes).unwrap(), f16::ONE);
        assert_eq!(&codes[..7], &[127, 0, 2, 2, 0, -2, -2]);
        values[..2].copy_from_slice(&[f16::MAX, f16::MIN]);
        let scale = quantize_head(&values, &mut codes).unwrap();
        assert_eq!(&codes[..2], &[127, -127]);
        assert!(rounded(127. * scale.to_f32()).is_finite());
        assert!(quantize_head(&values, &mut codes[1..]).is_err());
        assert!(quantize_head(&values[1..], &mut codes[1..]).is_err());
        for invalid in [f16::NAN, f16::INFINITY, f16::NEG_INFINITY] {
            values[63] = invalid;
            let before = codes;
            assert!(quantize_head(&values, &mut codes).is_err());
            assert_eq!(before, codes);
        }
    }

    proptest! {
        #[test]
        fn codes_derive_from_stored_scale(bits in proptest::collection::vec(0u16..0x7c00, 128)) {
            let values: Vec<_> = bits.iter().enumerate().map(|(i, &b)| f16::from_bits(b | ((i as u16 & 1) << 15))).collect();
            let mut codes = [0; 128];
            let scale = quantize_head(&values, &mut codes).unwrap().to_f32();
            prop_assert!(scale > 0. && scale.is_finite());
            for (value, code) in values.iter().zip(codes) {
                prop_assert_eq!(code, (value.to_f32() / scale).round_ties_even().clamp(-127., 127.) as i8);
                prop_assert!(rounded(code as f32 * scale).is_finite());
            }
        }
    }

    #[test]
    fn attention_at_context_limit_masks_future_writes() {
        const N: usize = KvLayout::MAX_CONTEXT;
        const D: usize = 64;
        let mut cache = Cache {
            keys: History::new(N * D, D, KvPrecision::Int8).unwrap(),
            values: History::new(N * D, D, KvPrecision::Int8).unwrap(),
            width: D,
        };
        for pos in 0..N - 1 {
            cache.keys.write(pos, D, &[0.; D]).unwrap();
            cache.values.write(pos, D, &[0.; D]).unwrap();
        }
        // The last key dominates the softmax once its position is committed.
        cache.keys.write(N - 1, D, &[127.; D]).unwrap();
        cache.values.write(N - 1, D, &[-127.; D]).unwrap();
        let mut scores = vec![0.; N];
        let mut out = [0.; D];
        cache.attend(D, &[1.; D], &mut scores[..N - 1], &mut out);
        assert_eq!(out, [0.; D]);
        cache.attend(D, &[1.; D], &mut scores, &mut out);
        assert_eq!(out, [-127.; D]);
    }

    #[test]
    fn compressed_attention_matches_reconstructed_prefix_after_restore() {
        for dim in [64, 128] {
            let width = 2 * dim;
            let valid = 17;
            let cache = |format| Cache {
                keys: History::new(32 * width, dim, format).unwrap(),
                values: History::new(32 * width, dim, format).unwrap(),
                width,
            };
            let mut packed = cache(KvPrecision::Int8);
            let mut reference = cache(KvPrecision::Fp16);
            let mut restored = cache(KvPrecision::Int8);
            for (source, target, decoded, gain) in [
                (
                    &mut packed.keys,
                    &mut restored.keys,
                    &mut reference.keys,
                    0.125,
                ),
                (
                    &mut packed.values,
                    &mut restored.values,
                    &mut reference.values,
                    0.5,
                ),
            ] {
                for pos in 0..=valid {
                    let row: Vec<_> = (0..width)
                        .map(|i| ((i + 5 * pos) as f32).sin() * gain * (1 + i / dim) as f32)
                        .collect();
                    source.write(pos, dim, &row).unwrap();
                    let half: Vec<_> = row.iter().copied().map(f16::from_f32).collect();
                    let expected = PackedWeight::pack(&half, dim, WeightPrecision::Int8).unwrap();
                    let values: Vec<_> =
                        expected.dequantize().into_iter().map(f16::to_f32).collect();
                    decoded.write(pos, dim, &values).unwrap();
                }
                // Serialize just the committed prefix. The next input is speculative.
                let History::Int8 { codes, scales } = source else {
                    unreachable!()
                };
                let mut bytes: Vec<_> = codes[..valid * width].iter().map(|&v| v as u8).collect();
                bytes.extend(scales[..valid * 2].iter().flat_map(|s| s.to_le_bytes()));
                let History::Int8 { codes, scales } = target else {
                    unreachable!()
                };
                let (body, tail) = bytes.split_at(valid * width);
                for (dst, &v) in codes.iter_mut().zip(body) {
                    *dst = v as i8;
                }
                for (dst, &v) in scales.iter_mut().zip(tail.as_chunks::<2>().0) {
                    *dst = f16::from_le_bytes(v);
                }
                assert_eq!(scales[valid * 2], f16::ZERO);
            }
            let query: Vec<_> = (0..4 * dim).map(|i| rounded((i as f32).cos())).collect();
            let attention = |c: &Cache| {
                let mut out = vec![0.; query.len()];
                c.attend(dim, &query, &mut vec![0.; valid], &mut out);
                out
            };
            let expected = attention(&reference);
            assert_eq!(attention(&packed), expected);
            assert_eq!(attention(&restored), expected);
        }
    }
}
