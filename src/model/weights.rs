mod artifact;
use super::{Config, ModelError as Error};
use half::{bf16, f16};
use safetensors::tensor::{Dtype, Metadata, TensorInfo};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::{Arc, Mutex},
};

#[derive(Deserialize)]
struct Index {
    #[serde(deserialize_with = "unique")]
    weight_map: BTreeMap<String, String>,
    metadata: IndexMetadata,
}
#[derive(Deserialize)]
struct IndexMetadata {
    total_size: u64,
}

// JSON maps normally keep the last occurrence, hiding duplicate tensor names.
fn unique<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<BTreeMap<String, T>, D::Error> {
    struct Entries<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Entries<T> {
        type Value = BTreeMap<String, T>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("unique tensor names")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut result = BTreeMap::new();
            while let Some((name, value)) = map.next_entry()? {
                if result.insert(name, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate tensor name"));
                }
            }
            Ok(result)
        }
    }
    d.deserialize_map(Entries(std::marker::PhantomData))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Entry {
    Tensor(TensorInfo),
    Metadata(#[serde(deserialize_with = "unique")] BTreeMap<String, String>),
}

fn header(file: &mut impl Read, length: u64) -> Result<(u64, Metadata), Error> {
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let n = u64::from_le_bytes(size);
    if n > 100_000_000 || n + 8 > length {
        return Err(Error::Weights("invalid header size".into()));
    }
    let mut bytes = vec![0; n as usize];
    file.read_exact(&mut bytes)?;
    let mut parser = serde_json::Deserializer::from_slice(&bytes);
    let tensors: BTreeMap<String, Entry> = unique(&mut parser)?;
    parser.end()?;
    let mut meta = None;
    let mut entries = Vec::new();
    for (name, entry) in tensors {
        match entry {
            Entry::Metadata(m) if name == "__metadata__" => meta = Some(m.into_iter().collect()),
            Entry::Tensor(t) if name != "__metadata__" => entries.push((name, t)),
            _ => return Err(Error::Weights(format!("invalid tensor header for {name}"))),
        }
    }
    entries.sort_unstable_by_key(|(_, info)| info.data_offsets);
    let metadata = Metadata::new(meta, entries)?;
    if metadata.data_len() as u64 != length - 8 - n || metadata.data_len() == 0 {
        return Err(Error::Weights("payload size mismatch".into()));
    }
    Ok((8 + n, metadata))
}

struct Location {
    dtype: Dtype,
    shard: usize,
    offset: u64,
    elements: usize,
    width: usize,
}

/// Holds the same file handles used for validation. Load one tensor at a time.
pub struct Checkpoint {
    shards: Vec<Arc<Mutex<File>>>,
    tensors: BTreeMap<String, Location>,
    bytes: u64,
    artifact: Option<artifact::Artifact>,
    balance: Option<artifact::Balance>,
}

impl Checkpoint {
    pub fn open(dir: &Path, config: &Config) -> Result<Self, Error> {
        if let Some(source) = config.gguf(dir)? {
            let mut tensors = BTreeMap::new();
            let mut bytes = 0_u64;
            for (name, tensor) in &source.tensors {
                let loc = Location {
                    dtype: match tensor.kind {
                        super::gguf::Kind::F16 => Dtype::F16,
                        super::gguf::Kind::F32 => Dtype::F32,
                    },
                    shard: 0,
                    offset: tensor.offset,
                    elements: tensor.elements,
                    width: *tensor.shape.last().unwrap(),
                };
                // Account for device FP16, including vectors stored as F32.
                bytes += 2 * loc.elements as u64;
                tensors.insert(name.clone(), loc);
            }
            return Ok(Self {
                shards: vec![Arc::clone(&source.file)],
                tensors,
                bytes,
                artifact: None,
                balance: None,
            });
        }
        let index_path = dir.join("model.safetensors.index.json");
        let index = if index_path.try_exists()? {
            Some(serde_json::from_reader::<_, Index>(File::open(
                index_path,
            )?)?)
        } else {
            None
        };
        let files = match &index {
            Some(idx) => idx
                .weight_map
                .values()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
            None => BTreeSet::from(["model.safetensors"]),
        };
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        let mut total = 0_u64;
        for filename in files {
            let path = dir.join(filename);
            if Path::new(filename).file_name().and_then(|f| f.to_str()) != Some(filename)
                || !filename.ends_with(".safetensors")
                || !fs::symlink_metadata(&path)?.is_file()
            {
                return Err(Error::Weights(format!("invalid shard {filename}")));
            }
            let mut file = File::open(&path)?;
            let size = file.metadata()?.len();
            let (base, meta) = header(&mut file, size)?;
            total = total
                .checked_add(size - base)
                .ok_or_else(|| Error::Weights("size overflow".into()))?;
            for (name, info) in meta.tensors() {
                if index.as_ref().is_some_and(|idx| {
                    idx.weight_map.get(&name).map(String::as_str) != Some(filename)
                }) {
                    return Err(Error::Weights(format!("wrong shard for {name}")));
                }
                let (lo, hi) = info.data_offsets;
                let loc = Location {
                    dtype: info.dtype,
                    shard: shards.len(),
                    offset: base + lo as u64,
                    elements: (hi - lo) / 2,
                    width: info.shape.last().copied().unwrap_or(0),
                };
                if info.dtype != Dtype::BF16
                    || !valid_shape(config, &name, &info.shape)
                    || tensors.insert(name.clone(), loc).is_some()
                {
                    return Err(Error::Weights(format!(
                        "invalid or duplicate {name}: {:?} {:?}",
                        info.dtype, info.shape
                    )));
                }
            }
            shards.push(Arc::new(Mutex::new(file)));
        }
        // Seven matrices, two RMS norms and optional QKV biases. The head is tied.
        if config
            .0
            .num_hidden_layers
            .checked_mul(if config.attention_bias() { 12 } else { 9 })
            .and_then(|n| n.checked_add(2))
            != Some(tensors.len())
            || index.is_some_and(|idx| {
                idx.weight_map.len() != tensors.len() || idx.metadata.total_size != total
            })
        {
            return Err(Error::Weights(
                "missing tensors or inconsistent index".into(),
            ));
        }
        Ok(Self {
            shards,
            tensors,
            bytes: total,
            artifact: None,
            balance: None,
        })
    }

    /// Dense FP16 bytes on device. Tied weights count once.
    pub fn weight_bytes(&self) -> u64 {
        self.bytes
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn load(&mut self, name: &str) -> Result<Vec<f16>, Error> {
        if let Some(pack) = &mut self.artifact
            && pack.folded_norm(name)
        {
            return pack.halves(name);
        }
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Weights(format!("missing {name}")))?;
        // GGUF config clones share one validated handle. Seek and read atomically.
        let mut file = self.shards[loc.shard]
            .lock()
            .map_err(|_| Error::Config("checkpoint read lock poisoned"))?;
        file.seek(SeekFrom::Start(loc.offset))?;
        let mut values = match loc.dtype {
            Dtype::BF16 => read_values::<2, false>(&mut *file, name, loc.elements, |bytes| {
                f16::from_f32(bf16::from_le_bytes(bytes).to_f32())
            })?,
            Dtype::F16 => {
                read_values::<2, true>(&mut *file, name, loc.elements, f16::from_le_bytes)?
            }
            Dtype::F32 => read_values::<4, false>(&mut *file, name, loc.elements, |bytes| {
                f16::from_f32(f32::from_le_bytes(bytes))
            })?,
            _ => return Err(Error::Weights(format!("unsupported dtype for {name}"))),
        };
        drop(file);
        if let Some(profile) = &self.balance {
            profile.fold(name, &mut values)?;
        }
        Ok(values)
    }
}

fn read_values<const N: usize, const DIRECT: bool>(
    mut file: impl Read,
    name: &str,
    count: usize,
    decode: impl Fn([u8; N]) -> f16,
) -> Result<Vec<f16>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Error::Weights(e.to_string()))?;
    let mut chunk = [0; 32768];
    while values.len() < count {
        let n = (chunk.len() / N).min(count - values.len()) * N;
        file.read_exact(&mut chunk[..n]).map_err(|e| {
            Error::Weights(format!("reading {name} at element {}: {e}", values.len()))
        })?;
        let words = chunk[..n].as_chunks::<N>().0;
        // BF16 and F32 need conversion. Check the converted value in the same pass.
        if !DIRECT {
            for &bytes in words {
                let value = decode(bytes);
                if !value.is_finite() {
                    return Err(Error::Weights(format!(
                        "nonfinite FP16 at {name}[{}]",
                        values.len()
                    )));
                }
                values.push(value);
            }
            continue;
        }
        let start = values.len();
        values.extend(words.iter().copied().map(&decode));
        // Reduce the magnitude bits in one pass. Find the offending index only
        // on error. Both infinity and NaNs have an all-ones FP16 exponent.
        let block = &values[start..];
        if block.iter().map(|x| x.to_bits() & 0x7fff).max() >= Some(0x7c00) {
            let i = block.iter().position(|x| !x.is_finite()).unwrap();
            return Err(Error::Weights(format!(
                "nonfinite FP16 at {name}[{}]",
                start + i
            )));
        }
    }
    Ok(values)
}

fn valid_shape(config: &Config, name: &str, shape: &[usize]) -> bool {
    valid_tensor_shape(&config.0, config.attention_bias(), name, shape)
}

pub(super) fn valid_tensor_shape(
    p: &super::Parameters,
    attention_bias: bool,
    name: &str,
    shape: &[usize],
) -> bool {
    let h = p.hidden_size;
    let kv = h / p.num_attention_heads * p.num_key_value_heads;
    let m = p.intermediate_size;
    match name {
        "model.embed_tokens.weight" => return shape == [p.vocab_size, h],
        "model.norm.weight" => return shape == [h],
        _ => {}
    }
    let Some((layer, key)) = name
        .strip_prefix("model.layers.")
        .and_then(|s| s.split_once('.'))
    else {
        return false;
    };
    if !layer
        .parse::<usize>()
        .is_ok_and(|i| i < p.num_hidden_layers && layer == i.to_string())
    {
        return false;
    }
    match key {
        "input_layernorm.weight" | "post_attention_layernorm.weight" => shape == [h],
        "self_attn.q_proj.bias" => attention_bias && shape == [h],
        "self_attn.k_proj.bias" | "self_attn.v_proj.bias" => attention_bias && shape == [kv],
        "self_attn.q_proj.weight" | "self_attn.o_proj.weight" => shape == [h, h],
        "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => shape == [kv, h],
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => shape == [m, h],
        "mlp.down_proj.weight" => shape == [h, m],
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_blocks_preserve_finite_bits_and_report_first_invalid_index() {
        let bits: Vec<_> = (0..=u16::MAX)
            .filter(|&x| f16::from_bits(x).is_finite())
            .collect();
        let mut bytes: Vec<_> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
        let read = |b: &[u8]| read_values::<2, true>(b, "gguf", bits.len(), f16::from_le_bytes);
        let got = read(&bytes).unwrap();
        assert!(got.iter().map(|x| x.to_bits()).eq(bits.iter().copied()));
        for (i, word) in [(16385, 0xfc00_u16), (16384, 0x7c01), (16383, 0xfe00)] {
            bytes[2 * i..2 * i + 2].copy_from_slice(&word.to_le_bytes());
            let expected = format!("nonfinite FP16 at gguf[{i}]");
            assert!(matches!(read(&bytes), Err(Error::Weights(e)) if e == expected));
        }
    }

    #[test]
    fn reject_bad_headers() {
        let tensor = r#"{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}"#;
        let good = format!(r#"{{"a":{tensor}}}"#);
        let check = |s: &str, bytes: u64| {
            let data = [(s.len() as u64).to_le_bytes().as_slice(), s.as_bytes()].concat();
            header(&mut data.as_slice(), data.len() as u64 + bytes)
        };
        assert!(check(&good, 2).is_ok());
        assert!(check(&good, 1).is_err());
        assert!(check(&good.replace("[1]", "[2]"), 2).is_err());
        assert!(check(&good.replace("0,2", "1,3"), 3).is_err());
        assert!(check(&format!(r#"{{"a":{tensor},"a":{tensor}}}"#), 2).is_err());
        assert!(header(&mut u64::MAX.to_le_bytes().as_slice(), 8).is_err());
    }
}
