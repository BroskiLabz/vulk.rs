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
    shard: usize,
    offset: u64,
    elements: usize,
    width: usize,
}

/// Holds the same file handles used for validation. Load one tensor at a time.
pub struct Checkpoint {
    shards: Vec<File>,
    tensors: BTreeMap<String, Location>,
    bytes: u64,
    artifact: Option<artifact::Artifact>,
    balance: Option<artifact::Balance>,
}

impl Checkpoint {
    pub fn open(dir: &Path, config: &Config) -> Result<Self, Error> {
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
            shards.push(file);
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

    /// BF16 on disk and FP16 on device have the same size. Tied weights count once.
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
        let file = &mut self.shards[loc.shard];
        file.seek(SeekFrom::Start(loc.offset))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(loc.elements)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let mut chunk = [0; 32768];
        while values.len() < loc.elements {
            let n = chunk.len().min((loc.elements - values.len()) * 2);
            file.read_exact(&mut chunk[..n])?;
            for &bytes in chunk[..n].as_chunks::<2>().0 {
                let x = bf16::from_le_bytes(bytes).to_f32();
                let y = f16::from_f32(x);
                if !y.is_finite() {
                    return Err(Error::Weights(format!(
                        "nonfinite FP16 at {name}[{}]",
                        values.len()
                    )));
                }
                values.push(y)
            }
        }
        if let Some(profile) = &self.balance {
            profile.fold(name, &mut values)?;
        }
        Ok(values)
    }
}

fn valid_shape(config: &Config, name: &str, shape: &[usize]) -> bool {
    let p = &config.0;
    let h = p.hidden_size;
    let kv = config.head_dim() * p.num_key_value_heads;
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
        "self_attn.q_proj.bias" => config.attention_bias() && shape == [h],
        "self_attn.k_proj.bias" | "self_attn.v_proj.bias" => {
            config.attention_bias() && shape == [kv]
        }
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
