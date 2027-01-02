//! A packed sidecar contains only projection payloads and, for AWQ, folded
//! normalization weights. The BF16 checkpoint remains the source of all other tensors.
use super::*;
use crate::model::{
    KvPrecision, WeightPrecision, hex,
    quantization::{PackedWeight, WeightLayout},
};
use sha2::{Digest, Sha256};

// Ordered BF16 shards, revision, config.json. Shape alone cannot identify RoPE or heads.
const PINNED: [(&str, &str, &str); 3] = [
    (
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    ),
    (
        "04a84318cdec5543e99a10e0db40df3f7843226f88a8c0e840da95bbfa52487c",
        "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
    ),
    (
        "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    ),
];
const QWEN_CALIBRATION: &str = "5dd0ae470d78043b67bd3ff7aa03b53861c0a2dc755a7b17e0faed9da0a21011";

fn validate_identity(
    meta: &std::collections::HashMap<String, String>,
    precision: WeightPrecision,
    source: &str,
    config: &Config,
) -> Result<bool, Error> {
    let field = |key: &str| meta.get(key).map(String::as_str).unwrap_or("");
    let calibration = field("calibration_sha256");
    let recipe = field("recipe");
    let layout_matches = if precision == WeightPrecision::Mixed {
        field("bits") == "4+8"
            && source == PINNED[1].0
            && recipe == "awq"
            && calibration == QWEN_CALIBRATION
    } else {
        field("bits") == precision.bits().to_string()
    };
    if meta.len() != 7
        || field("format") != "vulk-v1"
        || !PINNED.contains(&(source, field("revision"), &hex(config.directory_hash()?)))
        || field("source_sha256") != source
        || !layout_matches
        || field("group") != precision.group_size().to_string()
        || calibration.len() != 64
        || !calibration
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        || !matches!(
            recipe,
            "rtn" | "clip" | "weighted" | "awq" | "gptq" | "sequential" | "matched"
        )
    {
        return Err(Error::Config(
            "incompatible packed metadata, checkpoint, bit width or group size",
        ));
    }
    Ok(recipe == "awq")
}

pub(super) struct Artifact {
    file: File,
    base: u64,
    meta: Metadata,
    precision: WeightPrecision,
    awq: bool,
}

impl Artifact {
    pub(super) fn folded_norm(&self, name: &str) -> bool {
        self.awq && name.ends_with("layernorm.weight")
    }

    fn projection(&self, key: &str) -> Result<WeightPrecision, Error> {
        if self.precision != WeightPrecision::Mixed {
            return Ok(self.precision);
        }
        let (index, projection) = key
            .strip_prefix("model.layers.")
            .and_then(|s| s.split_once('.'))
            .ok_or(Error::Config("invalid mixed projection name"))?;
        self.precision.projection(
            index
                .parse()
                .map_err(|_| Error::Config("invalid mixed layer"))?,
            projection,
        )
    }

    fn validate(&self, tensors: &BTreeMap<String, Location>) -> Result<(), Error> {
        let mut count = 0;
        let mut require = |name: &str, dtype, shape: &[usize]| {
            if self
                .meta
                .info(name)
                .is_none_or(|t| t.dtype != dtype || t.shape != shape)
            {
                return Err(Error::Weights(format!(
                    "missing or malformed packed tensor {name}"
                )));
            }
            count += 1;
            Ok(())
        };
        for (name, loc) in tensors {
            if self.folded_norm(name) {
                require(name, Dtype::F16, &[loc.elements])?;
            } else if name.ends_with("_proj.weight") {
                let key = name.trim_end_matches(".weight");
                let rows = loc.elements / loc.width;
                let layout = WeightLayout::new(rows, loc.width, self.projection(key)?)?;
                require(
                    &format!("{key}.codes"),
                    Dtype::U8,
                    &[rows, layout.data_bytes / rows],
                )?;
                require(
                    &format!("{key}.scales"),
                    Dtype::F16,
                    &[rows, layout.scales / rows],
                )?;
            }
        }
        if count != self.meta.tensors().len() {
            return Err(Error::Config("unexpected packed tensor"));
        }
        Ok(())
    }

    fn read(&mut self, name: &str, buf: &mut Vec<u8>) -> Result<(), Error> {
        let (start, end) = self
            .meta
            .info(name)
            .ok_or_else(|| Error::Weights(format!("missing packed {name}")))?
            .data_offsets;
        self.file.seek(SeekFrom::Start(self.base + start as u64))?;
        let pos = buf.len();
        buf.try_reserve_exact(end - start)
            .map_err(|e| Error::Weights(e.to_string()))?;
        buf.resize(pos + (end - start), 0);
        self.file.read_exact(&mut buf[pos..])?;
        Ok(())
    }

    pub(super) fn halves(&mut self, name: &str) -> Result<Vec<f16>, Error> {
        let mut buf = Vec::new();
        self.read(name, &mut buf)?;
        buf.as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| {
                let x = f16::from_le_bytes(pair);
                if !x.is_finite() {
                    return Err(Error::Weights(format!("nonfinite {name}")));
                }
                Ok(x)
            })
            .collect()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    format: String,
    revision: String,
    source_sha256: String,
    calibration_sha256: String,
    // One exponent per rotary pair, KV head and layer.
    exponents: Vec<i8>,
}

pub(super) struct Balance {
    exponents: Vec<i8>,
    pairs: usize,
    heads: usize,
    repeats: usize,
    hidden: usize,
}

impl Profile {
    fn validate(self, config: &Config, source: &str) -> Result<Balance, Error> {
        let pairs = config.head_dim() / 2;
        let heads = config.num_key_value_heads();
        let calibration = if source == PINNED[2].0 {
            "1a7cc1d9705b39027a7deb62906d50a90010b9d31d77ef925531323556047618"
        } else {
            QWEN_CALIBRATION
        };
        if self.format != "vulk-kv-v1"
            || self.source_sha256 != source
            || !PINNED.contains(&(source, &self.revision, &hex(config.directory_hash()?)))
            || self.calibration_sha256 != calibration
            || self.exponents.len() != config.layers() * heads * pairs
            || self.exponents.iter().any(|e| !(-6..=6).contains(e))
        {
            return Err(Error::Config("invalid or incompatible balanced KV profile"));
        }
        Ok(Balance {
            exponents: self.exponents,
            pairs,
            heads,
            repeats: config.num_attention_heads() / heads,
            hidden: config.hidden_size(),
        })
    }
}

impl Balance {
    // Duplicating each scale across the split halves commutes with RoPE.
    // Every grouped query gets its KV head's multiplier, the key its inverse.
    pub(super) fn fold(&self, name: &str, tensor: &mut [f16]) -> Result<(), Error> {
        let Some((prefix, field)) = name.split_once(".self_attn.") else {
            return Ok(());
        };
        let (query, width) = match field {
            "q_proj.weight" => (true, self.hidden),
            "q_proj.bias" => (true, 1),
            "k_proj.weight" => (false, self.hidden),
            "k_proj.bias" => (false, 1),
            _ => return Ok(()),
        };
        let layer = prefix
            .strip_prefix("model.layers.")
            .and_then(|x| x.parse::<usize>().ok())
            .ok_or(Error::Config("invalid attention layer"))?;
        let scales = self
            .exponents
            .chunks_exact(self.pairs * self.heads)
            .nth(layer)
            .ok_or(Error::Config("missing KV profile layer"))?;
        let repeats = if query { self.repeats } else { 1 };
        if tensor.len() != 2 * self.pairs * self.heads * repeats * width {
            return Err(Error::Config("invalid balanced projection extent"));
        }
        for (row, values) in tensor.chunks_exact_mut(width).enumerate() {
            let head = row / (2 * self.pairs * repeats);
            let power = i32::from(scales[head * self.pairs + row % self.pairs]);
            let factor = 2f32.powi(if query { power } else { -power });
            for value in values {
                *value = f16::from_f32(value.to_f32() * factor);
                if !value.is_finite() {
                    return Err(Error::Config("balanced projection overflow"));
                }
            }
        }
        Ok(())
    }
}

impl Checkpoint {
    fn source_hash(&mut self) -> Result<String, Error> {
        // Check the already validated, ordered shard handles, never filenames
        // provided by a sidecar. Pipeline stages can load independent subsets.
        let mut hasher = Sha256::new();
        let mut chunk = vec![0; 1024 * 1024];
        for shard in &mut self.shards {
            let mut shard = shard
                .lock()
                .map_err(|_| Error::Config("checkpoint read lock poisoned"))?;
            shard.rewind()?;
            loop {
                let n = shard.read(&mut chunk)?;
                if n == 0 {
                    break;
                }
                hasher.update(&chunk[..n]);
            }
        }
        Ok(hex(&hasher.finalize()))
    }

    pub(crate) fn open_for(
        dir: &Path,
        config: &Config,
        precision: WeightPrecision,
        kv: KvPrecision,
    ) -> Result<Self, Error> {
        config.check_storage(precision, kv)?;
        kv.check_weights(precision)?;
        let mut original = Self::open(dir, config)?;
        if kv == KvPrecision::Int8Balanced {
            let path = dir.join("vulk-kv.json");
            if !fs::symlink_metadata(&path)?.is_file() {
                return Err(Error::Config("expected regular KV profile"));
            }
            let mut buf = Vec::new();
            File::open(path)?.take(65537).read_to_end(&mut buf)?;
            if buf.len() > 65536 {
                return Err(Error::Config("oversized KV profile"));
            }
            let profile: Profile = serde_json::from_slice(&buf)?;
            original.balance = Some(profile.validate(config, &original.source_hash()?)?);
        }
        if !precision.is_prepacked() {
            return Ok(original);
        }
        let path = if precision == WeightPrecision::Mixed {
            dir.join("vulk-mixed.safetensors")
        } else {
            dir.join(format!("vulk-int{}.safetensors", precision.bits()))
        };
        if !fs::symlink_metadata(&path)?.is_file() {
            return Err(Error::Config("expected regular packed weight file"));
        }
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let (base, meta) = header(&mut file, len)?;
        let source = original.source_hash()?;
        let metadata = meta
            .metadata()
            .as_ref()
            .ok_or(Error::Config("missing packed metadata"))?;
        let awq = validate_identity(metadata, precision, &source, config)?;
        let artifact = Artifact {
            file,
            base,
            meta,
            precision,
            awq,
        };
        artifact.validate(&original.tensors)?;
        original.artifact = Some(artifact);
        Ok(original)
    }

    pub(crate) fn packed_matrix(
        &mut self,
        prefix: &str,
        names: &[&str],
        width: usize,
    ) -> Result<PackedWeight, Error> {
        let artifact = self
            .artifact
            .as_mut()
            .ok_or(Error::Config("missing packed weights"))?;
        let mut precision = None;
        let mut rows: usize = 0;
        let mut bytes = Vec::new();
        let mut scales = Vec::new();
        for name in names {
            let full = format!("{prefix}{name}");
            let loc = self
                .tensors
                .get(&full)
                .filter(|t| t.width == width && width != 0)
                .ok_or(Error::Config("wrong packed width"))?;
            rows = rows
                .checked_add(loc.elements / width)
                .ok_or(Error::Config("too many packed rows"))?;
            let key = full.trim_end_matches(".weight");
            let current = artifact.projection(key)?;
            if precision.replace(current).is_some_and(|p| p != current) {
                return Err(Error::Config(
                    "cannot concatenate different weight precisions",
                ));
            }
            artifact.read(&format!("{key}.codes"), &mut bytes)?;
            scales.extend(artifact.halves(&format!("{key}.scales"))?);
        }
        PackedWeight::from_parts(
            precision.ok_or(Error::Config("missing packed projection"))?,
            rows,
            width,
            bytes,
            scales,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn validates_file_and_preserves_fused_row_order() -> Result<(), Box<dyn std::error::Error>> {
        use safetensors::tensor::{TensorView, serialize};
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vulk-pack-{}", std::process::id()));
        let mut file = File::options()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&dir)?;
        let one = f16::ONE.to_le_bytes();
        let norm = "input_layernorm.weight";
        let codes = [[0x11, 1], [0x22, 2], [0x33, 3]];
        let mut data = vec![(norm.to_owned(), TensorView::new(Dtype::F16, vec![1], &one)?)];
        let mut tensors = BTreeMap::new();
        let loc = |width| Location {
            dtype: Dtype::BF16,
            shard: 0,
            offset: 0,
            width,
            elements: width,
        };
        tensors.insert(norm.to_owned(), loc(1));
        for (i, key) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            tensors.insert(format!("{key}.weight"), loc(3));
            data.push((
                format!("{key}.codes"),
                TensorView::new(Dtype::U8, vec![1, 2], &codes[i])?,
            ));
            data.push((
                format!("{key}.scales"),
                TensorView::new(Dtype::F16, vec![1, 1], &one)?,
            ));
        }
        let bytes = serialize(data, None)?;
        file.write_all(&bytes)?;
        file.rewind()?;
        let (base, meta) = header(&mut file, bytes.len() as u64)?;
        let mut artifact = Artifact {
            file,
            base,
            meta,
            precision: "packed-int4-g32".parse()?,
            awq: false,
        };
        assert!(artifact.validate(&tensors).is_err());
        artifact.awq = true;
        tensors.insert("k_proj.weight".into(), loc(5));
        assert!(artifact.validate(&tensors).is_err());
        tensors.insert("k_proj.weight".into(), loc(3));
        artifact.validate(&tensors)?;
        let mut checkpoint = Checkpoint {
            tensors,
            artifact: Some(artifact),
            balance: None,
            shards: Vec::new(),
            bytes: 0,
        };
        assert_eq!(checkpoint.load(norm)?, [f16::ONE]);
        let qkv = ["q_proj.weight", "k_proj.weight", "v_proj.weight"];
        assert!(checkpoint.packed_matrix("", &qkv, 2).is_err());
        let packed = checkpoint.packed_matrix("", &qkv, 3)?;
        assert_eq!(packed.bytes(), codes.as_flattened());
        assert_eq!(packed.rows(), 3);
        drop(checkpoint);
        fs::remove_file(dir)?;
        Ok(())
    }

    #[test]
    fn balance_folds_both_rotary_halves_and_all_grouped_queries() {
        let cfg = Config::parse(include_bytes!("../../../tests/fixtures/0.5B.json")).unwrap();
        let (source, revision, _) = PINNED[0];
        let valid = || Profile {
            format: "vulk-kv-v1".into(),
            revision: revision.into(),
            source_sha256: source.into(),
            calibration_sha256: QWEN_CALIBRATION.into(),
            exponents: vec![0; 24 * 64],
        };
        for field in 0..6 {
            let mut p = valid();
            match field {
                0 => p.format.clear(),
                1 => p.revision.clear(),
                2 => p.source_sha256.clear(),
                3 => p.calibration_sha256.clear(),
                4 => p.exponents[0] = 7,
                _ => p.exponents.clear(),
            }
            assert!(p.validate(&cfg, source).is_err());
        }
        let mut profile = valid();
        profile.exponents[64] = 2;
        profile.exponents[96] = -1;
        let b = profile.validate(&cfg, source).unwrap();
        for kind in ["q", "k", "v"] {
            let query = kind == "q";
            let heads = if query { 14 } else { 2 };
            for field in ["weight", "bias"] {
                let width = if field == "weight" { 896 } else { 1 };
                let name = format!("model.layers.1.self_attn.{kind}_proj.{field}");
                let mut tensor = vec![f16::ONE; heads * 64 * width];
                b.fold(&name, &mut tensor).unwrap();
                for (head, chunk) in tensor.chunks_exact(64 * width).enumerate() {
                    let first = head < heads / 2;
                    let factor = match kind {
                        "q" => {
                            if first {
                                4.
                            } else {
                                0.5
                            }
                        }
                        "k" => {
                            if first {
                                0.25
                            } else {
                                2.
                            }
                        }
                        _ => 1.,
                    };
                    for (i, &value) in chunk.iter().enumerate() {
                        assert_eq!(
                            value.to_f32(),
                            if i / width % 32 == 0 { factor } else { 1. }
                        );
                    }
                }
            }
        }
        let name = "model.layers.1.self_attn.q_proj.bias";
        assert!(b.fold(name, &mut [f16::ONE; 1]).is_err());
        assert!(b.fold(name, &mut [f16::MAX; 896]).is_err());
    }

    #[test]
    fn sidecar_identity() {
        let p = "packed-int4-g32".parse().unwrap();
        let (source, revision, _) = PINNED[1];
        let json = include_str!("../../../tests/fixtures/3B.json");
        let config = Config::parse(json.as_bytes()).unwrap();
        let check = |meta: &HashMap<String, String>| validate_identity(meta, p, source, &config);
        let mut metadata: HashMap<String, String> = [
            ("format", "vulk-v1"),
            ("source_sha256", source),
            ("revision", revision),
            ("bits", "4"),
            ("group", "32"),
            ("recipe", "awq"),
            ("calibration_sha256", source),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        assert!(check(&metadata).unwrap());
        for k in metadata.clone().keys() {
            let v = metadata.remove(k).unwrap();
            assert!(check(&metadata).is_err());
            metadata.insert(k.clone(), "unknown".to_string());
            assert!(check(&metadata).is_err());
            metadata.insert(k.clone(), v);
        }
        assert!(validate_identity(&metadata, p, PINNED[0].0, &config).is_err());
        assert!(validate_identity(&metadata, p, "unrecognized", &config).is_err());
        metadata.insert("recipe".into(), "gptq".into());
        assert!(!check(&metadata).unwrap());
        metadata.insert("recipe".into(), "awq".into());
        metadata.insert("bits".into(), "4+8".into());
        metadata.insert("calibration_sha256".into(), "0".repeat(64));
        assert!(validate_identity(&metadata, WeightPrecision::Mixed, source, &config).is_err());
        metadata.insert("calibration_sha256".into(), QWEN_CALIBRATION.into());
        assert!(validate_identity(&metadata, WeightPrecision::Mixed, source, &config).unwrap());
        let other = json
            .replace("heads\": 16", "heads\": 32")
            .replace("heads\": 2", "heads\": 4");
        let changed = Config::parse(other.as_bytes()).unwrap();
        assert_eq!(changed.num_attention_heads(), 32);
        assert!(validate_identity(&metadata, WeightPrecision::Mixed, source, &changed).is_err());
    }

    #[test]
    fn validate_signed_codes_and_scales() {
        for (p, valid, invalid) in [
            (
                "packed-int4",
                vec![0x97, 0x0f],
                vec![vec![0x08, 0], vec![0x81, 0], vec![0, 16]],
            ),
            ("packed-int8", vec![127, 0, 129], vec![vec![127, 0, 128]]),
        ] {
            let p = p.parse().unwrap();
            let decode = |codes, scale| PackedWeight::from_parts(p, 1, 3, codes, vec![scale]);
            assert_eq!(
                decode(valid.clone(), f16::ONE).unwrap().dequantize().len(),
                3
            );
            for bad in invalid {
                assert!(decode(bad, f16::ONE).is_err());
            }
            for scale in [f16::ZERO, f16::NEG_ONE, f16::NAN, f16::INFINITY, f16::MAX] {
                assert!(decode(valid.clone(), scale).is_err());
            }
            assert!(decode(vec![], f16::ONE).is_err());
        }
    }
}
