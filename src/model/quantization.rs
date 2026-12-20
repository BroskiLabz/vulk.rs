//! Group-wise, weight-only quantization. Groups never span two output rows.
use super::ModelError;
use half::{f16, slice::HalfFloatSliceExt};
use std::{fmt, str::FromStr};

pub const GROUP: usize = 128;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    #[default]
    Fp16,
    Int8,
    Int4,
    Configured(QuantizationConfig),
    /// Pinned Qwen 3B AWQ profile. Matrix widths are assigned independently.
    Mixed,
}

/// Configurations are constructed through WeightPrecision so every consumer
/// (including the kernel launch and placement planner) sees the same layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizationConfig {
    bits: u32,
    group: usize,
    artifact: bool,
}

impl WeightPrecision {
    // A mixed plan cannot be used for a single matrix until it is resolved.
    pub(crate) fn bits(self) -> u32 {
        match self {
            Self::Mixed => 0,
            Self::Fp16 => 16,
            Self::Int8 => 8,
            Self::Int4 => 4,
            Self::Configured(c) => c.bits,
        }
    }
    pub fn group_size(self) -> usize {
        match self {
            Self::Configured(c) => c.group,
            Self::Mixed => 32,
            _ => GROUP,
        }
    }
    pub fn with_group(self, group: usize) -> Result<Self, ModelError> {
        if self == Self::Fp16 || !matches!(group, 32 | 64 | GROUP) {
            return Err(ModelError::Config(
                "group size must be 32, 64 or 128 with int8 or int4 weights",
            ));
        }
        if self.group_size() != GROUP && self.group_size() != group {
            return Err(ModelError::Config("conflicting quantization group sizes"));
        }
        if self == Self::Mixed {
            return Ok(self);
        }
        if group == GROUP && !self.is_prepacked() {
            return Ok(if self.bits() == 4 {
                Self::Int4
            } else {
                Self::Int8
            });
        }
        Ok(Self::Configured(QuantizationConfig {
            bits: self.bits(),
            group,
            artifact: self.is_prepacked(),
        }))
    }

    pub fn is_prepacked(self) -> bool {
        self == Self::Mixed || matches!(self, Self::Configured(c) if c.artifact)
    }

    pub(super) fn projection(self, layer: usize, key: &str) -> Result<Self, ModelError> {
        if self != Self::Mixed {
            return Ok(self);
        }
        // One immutable profile is shared by the loader, placement planner and
        // Python exporter. It is independent of the order of tensors on disk.
        type Profile = std::collections::BTreeMap<String, Vec<usize>>;
        static PROFILE: std::sync::OnceLock<Profile> = std::sync::OnceLock::new();
        let map = PROFILE.get_or_init(|| {
            serde_json::from_str(include_str!("../../tools/reference/mixed-3b.json"))
                .expect("built-in quantization profile")
        });
        let promoted = map.get(key).ok_or(EXTENT)?;
        Ok(Self::Configured(QuantizationConfig {
            bits: if promoted.contains(&layer) { 8 } else { 4 },
            group: self.group_size(),
            artifact: true,
        }))
    }
}
impl fmt::Display for WeightPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::Mixed {
            return f.write_str("mixed-int4-int8");
        }
        if *self == Self::Fp16 {
            return f.write_str("fp16");
        }
        if self.is_prepacked() {
            f.write_str("packed-")?;
        }
        write!(f, "int{}", self.bits())?;
        if self.group_size() != GROUP {
            write!(f, "-g{}", self.group_size())?;
        }
        Ok(())
    }
}
impl FromStr for WeightPrecision {
    type Err = ModelError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (mode, group) = s.split_once("-g").unwrap_or((s, ""));
        let p = match mode {
            "mixed-int4-int8" if mode == s => Self::Mixed,
            "fp16" => Self::Fp16,
            "int8" => Self::Int8,
            "int4" => Self::Int4,
            "packed-int4" | "packed-int8" => Self::Configured(QuantizationConfig {
                bits: if mode == "packed-int4" { 4 } else { 8 },
                group: GROUP,
                artifact: true,
            }),
            _ => {
                return Err(ModelError::Config(
                    "expected fp16, int8, int4, packed-int8, packed-int4 or mixed-int4-int8 weights",
                ));
            }
        };
        match group {
            "" if s == mode => Ok(p),
            "32" => p.with_group(32),
            "64" => p.with_group(64),
            _ => Err(ModelError::Config("invalid quantization group")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightLayout {
    pub data_bytes: usize,
    pub scales: usize,
}

const EXTENT: ModelError = ModelError::Config("invalid or oversized projection");
impl WeightLayout {
    pub fn new(rows: usize, width: usize, precision: WeightPrecision) -> Result<Self, ModelError> {
        if precision == WeightPrecision::Mixed
            || rows == 0
            || width == 0
            || rows
                .checked_mul(width)
                .is_none_or(|n| n > isize::MAX as usize / 2)
        {
            return Err(EXTENT);
        }
        let data_bytes = rows
            * match precision.bits() {
                16 => 2 * width,
                8 => width,
                _ => width.div_ceil(2),
            };
        let scales = if precision == WeightPrecision::Fp16 {
            0
        } else {
            rows * width.div_ceil(precision.group_size())
        };
        Ok(Self { data_bytes, scales })
    }
    pub fn bytes(self) -> usize {
        self.data_bytes + 2 * self.scales
    }
}

/// Weights and KV both quantize against the actual stored binary16 scale.
pub(crate) fn symmetric_scale(values: &[f16], limit: f32) -> Option<f16> {
    // Absolute binary16 encodings sort in magnitude order, with
    // infinities and NaNs above every finite value.
    let peak = values.iter().fold(0, |a, v| a.max(v.to_bits() & 0x7fff));
    let max = f16::from_bits(peak).to_f32();
    if !max.is_finite() {
        return None;
    }
    let mut scale = if max == 0. {
        f16::ONE
    } else {
        f16::from_f32(max / limit).max(f16::from_bits(1))
    };
    // Rounding the scale upward can overflow when reconstructing f16::MAX.
    if !f16::from_f32(scale.to_f32() * limit).is_finite() {
        scale = f16::from_bits(scale.to_bits() - 1);
    }
    Some(scale)
}

pub(crate) fn symmetric_code(value: f32, scale: f32, limit: f32) -> i8 {
    (value / scale).round_ties_even().clamp(-limit, limit) as i8
}

/// Row-major codes with the even input in the low nibble. An odd row
/// ends with a zero high nibble. Each scale is the stored binary16 value.
pub struct PackedWeight {
    rows: usize,
    width: usize,
    precision: WeightPrecision,
    bytes: Vec<u8>,
    scales: Vec<f16>,
}
impl PackedWeight {
    pub(super) fn from_parts(
        precision: WeightPrecision,
        rows: usize,
        width: usize,
        bytes: Vec<u8>,
        scales: Vec<f16>,
    ) -> Result<Self, ModelError> {
        let layout = WeightLayout::new(rows, width, precision)?;
        let int4 = precision.bits() == 4;
        let limit = if int4 { 7.0 } else { 127.0 };
        if !precision.is_prepacked()
            || bytes.len() != layout.data_bytes
            || scales.len() != layout.scales
            || scales
                .iter()
                .any(|&s| s <= f16::ZERO || !f16::from_f32(s.to_f32() * limit).is_finite())
        {
            return Err(ModelError::Config("invalid packed projection or scales"));
        }
        // v1 uses symmetric codes. Reject the unused negative endpoint and
        // non-canonical padding before either backend sees a packed row.
        let invalid = if int4 {
            bytes.iter().any(|&x| x & 15 == 8 || x >> 4 == 8)
                || (width % 2 == 1
                    && bytes
                        .chunks_exact(width.div_ceil(2))
                        .any(|r| r[width / 2] >> 4 != 0))
        } else {
            bytes.contains(&128)
        };
        if invalid {
            return Err(ModelError::Config("invalid symmetric weight codes"));
        }
        Ok(Self {
            rows,
            width,
            precision,
            bytes,
            scales,
        })
    }

    pub fn pack(
        values: &[f16],
        width: usize,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        if precision.is_prepacked()
            || precision == WeightPrecision::Fp16
            || width == 0
            || !values.len().is_multiple_of(width)
        {
            return Err(EXTENT);
        }
        let rows = values.len() / width;
        let layout = WeightLayout::new(rows, width, precision)?;
        let int4 = precision.bits() == 4;
        let limit = if int4 { 7.0 } else { 127.0 };
        let mut bytes = Vec::new();
        let mut scales = Vec::new();
        bytes
            .try_reserve_exact(layout.data_bytes)
            .map_err(|_| EXTENT)?;
        scales
            .try_reserve_exact(layout.scales)
            .map_err(|_| EXTENT)?;
        let mut tile = [0f32; GROUP];
        for row in values.chunks_exact(width) {
            for group in row.chunks(precision.group_size()) {
                let scale =
                    symmetric_scale(group, limit).ok_or(ModelError::Config("nonfinite weight"))?;
                scales.push(scale);
                let s = scale.to_f32();
                let code = |v| symmetric_code(v, s, limit) as u8;
                let floats = &mut tile[..group.len()];
                group.convert_to_f32_slice(floats);
                if int4 {
                    for pair in floats.chunks(2) {
                        let hi = pair.get(1).map_or(0, |&v| code(v) << 4);
                        bytes.push(hi | (code(pair[0]) & 15));
                    }
                } else {
                    bytes.extend(floats.iter().copied().map(code))
                }
            }
        }
        Ok(Self {
            rows,
            width,
            precision,
            bytes,
            scales,
        })
    }
    pub fn precision(&self) -> WeightPrecision {
        self.precision
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn scales(&self) -> &[f16] {
        &self.scales
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn width(&self) -> usize {
        self.width
    }
    fn row(&self, row: usize) -> impl Iterator<Item = f16> + '_ {
        let stride = self.bytes.len() / self.rows;
        let group_stride = self.scales.len() / self.rows;
        let codes = &self.bytes[row * stride..][..stride];
        let scales = &self.scales[row * group_stride..][..group_stride];
        (0..self.width).map(move |i| {
            let q = if self.precision.bits() == 4 {
                let packed = codes[i / 2];
                ((packed << ((1 - i % 2) * 4)) as i8) >> 4
            } else {
                codes[i] as i8
            };
            f16::from_f32(q as f32 * scales[i / self.precision.group_size()].to_f32())
        })
    }
    pub fn dequantize(&self) -> Vec<f16> {
        (0..self.rows).flat_map(|r| self.row(r)).collect()
    }
    pub(crate) fn dot(&self, row: usize, x: &[f32]) -> f32 {
        debug_assert_eq!(x.len(), self.width);
        self.row(row).zip(x).map(|(w, &a)| w.to_f32() * a).sum()
    }
}

/// GPU-resident tensor payload, including scales. Scratch is reused by every
/// projection on a stage and lives in the workspace, outside resident bytes.
#[derive(Debug, Clone, Copy)]
pub struct WeightFootprint {
    pub resident: u64,
    pub scale_bytes: u64,
    pub scratch: usize,
}

impl WeightFootprint {
    pub fn new(
        c: &super::Config,
        layers: std::ops::Range<usize>,
        precision: WeightPrecision,
        fused: bool,
    ) -> Result<Self, ModelError> {
        if layers.is_empty() || layers.end > c.layers() {
            return Err(EXTENT);
        }
        if precision == WeightPrecision::Mixed {
            if (
                c.layers(),
                c.hidden_size(),
                c.intermediate_size(),
                c.num_key_value_heads() * c.head_dim(),
            ) != (36, 2048, 11008, 256)
            {
                return Err(ModelError::Config("mixed-int4-int8 requires Qwen2.5 3B"));
            }
            // Split gate and up for the mixed layout. Its largest scratch
            // matrix is down_proj, even when QKV is fused.
            let mut footprint = Self::new(
                c,
                layers.clone(),
                WeightPrecision::Int4.with_group(32)?,
                false,
            )?;
            let h = c.hidden_size();
            let kv = c.num_key_value_heads() * c.head_dim();
            let m = c.intermediate_size();
            for layer in layers {
                for (key, rows, width) in [
                    ("self_attn.q_proj", h, h),
                    ("self_attn.k_proj", kv, h),
                    ("self_attn.v_proj", kv, h),
                    ("self_attn.o_proj", h, h),
                    ("mlp.gate_proj", m, h),
                    ("mlp.up_proj", m, h),
                    ("mlp.down_proj", h, m),
                ] {
                    if precision.projection(layer, key)?.bits() == 8 {
                        // All widths are even. Upgrading a code costs four
                        // bits and leaves the number of scales unchanged.
                        footprint.resident += (rows * width / 2) as u64;
                    }
                }
            }
            return Ok(footprint);
        }
        let h = c.hidden_size();
        let kv = c.num_key_value_heads() * c.head_dim();
        let m = c.intermediate_size();
        let qkv = h + 2 * kv;
        let mut per_layer = 2 * (2 * h as u128 + u128::from(c.attention_bias()) * qkv as u128);
        let mut scales = 0u128;
        let mut scratch = 0;
        // A concatenated projection is a sequence of complete output rows.
        let dims: &[(usize, usize)] = if fused {
            &[
                (qkv, h),
                (h, h),
                (m.checked_mul(2).ok_or(EXTENT)?, h),
                (h, m),
            ]
        } else {
            &[(h, h), (kv, h), (kv, h), (h, h), (m, h), (m, h), (h, m)]
        };
        for &(rows, width) in dims {
            let matrix = WeightLayout::new(rows, width, precision)?;
            if precision != WeightPrecision::Fp16 {
                let n = rows * width;
                if n > u32::MAX as usize {
                    return Err(EXTENT);
                }
                scratch = scratch.max(n);
            }
            per_layer += matrix.bytes() as u128;
            scales += 2 * matrix.scales as u128;
        }
        let tied = if layers.start == 0 {
            2 * h as u128 * (c.vocab_size() as u128 + 1)
        } else {
            0
        };
        let count = layers.len() as u128;
        let resident = per_layer
            .checked_mul(count)
            .and_then(|n| n.checked_add(tied))
            .ok_or(EXTENT)?;
        Ok(Self {
            resident: resident.try_into().map_err(|_| EXTENT)?,
            scale_bytes: (scales * count).try_into().map_err(|_| EXTENT)?,
            scratch,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn mixed_matches_calibration_and_placement() {
        let p = WeightPrecision::Mixed;
        let config = |b| super::super::Config::parse(b).unwrap();
        let c = config(include_bytes!("../../tests/fixtures/3B.json"));
        let other = config(include_bytes!("../../tests/fixtures/0.5B.json"));
        assert_eq!(p.to_string().parse::<WeightPrecision>().unwrap(), p);
        assert!(WeightLayout::new(2, 4, p).is_err());
        assert!(p.with_group(64).is_err());
        assert!(WeightFootprint::new(&other, 0..1, p, false).is_err());
        let full = WeightFootprint::new(&c, 0..c.layers(), p, true).unwrap();
        assert_eq!(full.resident, 3_074_777_088);
        for split in 1..c.layers() {
            let first = WeightFootprint::new(&c, 0..split, p, true).unwrap();
            let last = WeightFootprint::new(&c, split..c.layers(), p, false).unwrap();
            assert_eq!(full.resident, first.resident + last.resident);
            assert_eq!(full.scale_bytes, first.scale_bytes + last.scale_bytes);
        }
    }

    #[test]
    fn staged_weight_totals_match_full_model() {
        for (json, expected) in [
            (
                include_bytes!("../../tests/fixtures/0.5B.json").as_slice(),
                [988065536, 635830016, 456916736],
            ),
            (
                include_bytes!("../../tests/fixtures/3B.json").as_slice(),
                [6171877376, 3440697344, 2053431296],
            ),
        ] {
            let c = super::super::Config::parse(json).unwrap();
            for (precision, bytes) in [
                WeightPrecision::Fp16,
                WeightPrecision::Int8,
                WeightPrecision::Int4,
            ]
            .into_iter()
            .zip(expected)
            {
                let model = WeightFootprint::new(&c, 0..c.layers(), precision, true).unwrap();
                assert_eq!(model.resident, bytes);
                assert_eq!(model.scratch == 0, precision == WeightPrecision::Fp16);
                for split in 1..c.layers() {
                    let a = WeightFootprint::new(&c, 0..split, precision, true).unwrap();
                    let b = WeightFootprint::new(&c, split..c.layers(), precision, false).unwrap();
                    assert_eq!(model.resident, a.resident + b.resident);
                    assert_eq!(model.scale_bytes, a.scale_bytes + b.scale_bytes);
                }
            }
        }
    }
    #[test]
    fn rejects_oversized_projection_estimates() {
        let mut c: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../tests/fixtures/0.5B.json")).unwrap();
        let heads = usize::MAX / 256;
        c["num_hidden_layers"] = 1.into();
        c["hidden_size"] = (heads * 64).into();
        c["num_attention_heads"] = heads.into();
        c["num_key_value_heads"] = heads.into();
        if let Ok(config) = super::super::Config::parse(&serde_json::to_vec(&c).unwrap()) {
            assert!(WeightFootprint::new(&config, 0..1, WeightPrecision::Int4, false).is_err());
        }
    }
    #[test]
    fn configurable_groups_preserve_rows_and_scale_accounting() {
        use WeightPrecision::*;
        assert!(Fp16.with_group(128).is_err());
        for precision in [Int8, Int4] {
            for group in [0, 1, 31, 48, 256, usize::MAX] {
                assert!(precision.with_group(group).is_err());
            }
            for group in [32, 64, 128] {
                let p = precision.with_group(group).unwrap();
                assert_eq!(p.to_string().parse::<WeightPrecision>().unwrap(), p);
                assert_eq!(p.group_size(), group);
                assert_eq!(p.bits(), precision.bits());
                assert_eq!(p == precision, group == GROUP);
                let width = 129;
                let mut values = vec![f16::ZERO; 2 * width];
                let limit = if p.bits() == 4 { 7. } else { 127. };
                for (i, row) in values.chunks_mut(width).enumerate() {
                    for (j, part) in row.chunks_mut(group).enumerate() {
                        part.fill(f16::from_f32(limit * (i * 8 + j + 1) as f32));
                    }
                }
                let q = PackedWeight::pack(&values, width, p).unwrap();
                assert_eq!(q.dequantize(), values);
                assert_eq!(q.scales().len(), 2 * width.div_ceil(group));
                assert_eq!(
                    q.bytes().len() + 2 * q.scales().len(),
                    WeightLayout::new(2, width, p).unwrap().bytes()
                );
            }
        }
    }
    #[test]
    fn precision_and_extents() {
        for p in [
            WeightPrecision::Fp16,
            WeightPrecision::Int8,
            WeightPrecision::Int4,
        ] {
            assert_eq!(p.to_string().parse::<WeightPrecision>().unwrap(), p);
            for (r, k) in [(0, 1), (1, 0), (usize::MAX, 19), (usize::MAX, 1)] {
                assert!(WeightLayout::new(r, k, p).is_err());
            }
        }
        assert!("auto".parse::<WeightPrecision>().is_err());
        let layout = WeightLayout::new(3, 129, WeightPrecision::Int4).unwrap();
        assert_eq!((layout.data_bytes, layout.scales), (195, 6));
        assert_eq!(layout.bytes(), 207);
    }
    #[test]
    fn nibble_order_and_padding() {
        let values = (-7..=7)
            .chain(-7..=7)
            .map(|x| f16::from_f32(x as f32))
            .collect::<Vec<_>>();
        let q = PackedWeight::pack(&values, 15, WeightPrecision::Int4).unwrap();
        assert_eq!(
            q.bytes(),
            [0xa9, 0xcb, 0xed, 0x0f, 0x21, 0x43, 0x65, 7].repeat(2)
        );
        assert_eq!(q.dequantize(), values);
        assert_eq!(q.dot(1, &[1.; 15]), 0.);
    }
    #[test]
    fn rejects_malformed_matrices() {
        for (values, width, p) in [
            (&[f16::NAN][..], 1, WeightPrecision::Int8),
            (&[f16::MAX, -f16::NAN, f16::MIN], 3, WeightPrecision::Int4),
            (&[f16::INFINITY], 1, WeightPrecision::Int4),
            (&[f16::ZERO], 0, WeightPrecision::Int4),
            (&[], 1, WeightPrecision::Int8),
            (&[f16::ONE], 2, WeightPrecision::Int8),
            (&[f16::ONE], 1, WeightPrecision::Fp16),
        ] {
            assert!(PackedWeight::pack(values, width, p).is_err());
        }
    }
    #[test]
    fn extreme_groups() {
        for p in [WeightPrecision::Int8, WeightPrecision::Int4] {
            let values = [f16::ZERO, f16::from_bits(1), f16::MAX, f16::MIN];
            let q = PackedWeight::pack(&values, 1, p).unwrap();
            assert_eq!(q.scales()[0], f16::ONE);
            let output = q.dequantize();
            assert_eq!(&output[..2], &values[..2]);
            assert!(
                output[2].is_finite() && output[2].to_f32() > 65400. && output[3] == -output[2]
            );
        }
    }
    proptest! {
        #[test]
        fn partial_groups_and_dot(xs in proptest::collection::vec(-1000i16..1001,1..530)) {
            let x=xs.iter().map(|&v|f16::from_f32(v as f32/100.)).collect::<Vec<_>>();
            for p in [WeightPrecision::Int8,WeightPrecision::Int4].into_iter().flat_map(|p| [32,64,128].map(|g| p.with_group(g).unwrap())) {
                let q=PackedWeight::pack(&x,x.len(),p).unwrap();
                let deq=q.dequantize();
                let layout=WeightLayout::new(1,x.len(),p).unwrap();
                prop_assert_eq!(q.bytes().len()+2*q.scales().len(),layout.bytes());
                for (i,(a,b)) in x.iter().zip(&deq).enumerate(){
                    prop_assert!((a.to_f32()-b.to_f32()).abs()<=0.51*q.scales()[i/p.group_size()].to_f32()+0.01);
                }
                prop_assert_eq!(q.dot(0,&vec![1.;x.len()]),deq.iter().map(|v|v.to_f32()).sum::<f32>());
            }
        }
    }
}
