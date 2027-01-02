//! Single-file Qwen2.5 Instruct. Model policy lives here, outside the container reader.
use super::{Config, ModelError as Error, Origin, Parameters};
pub(super) use reader::Kind;
use reader::{Metadata, Tensor, Value};
use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::BufReader,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[cfg(test)]
mod parity;
mod reader;
#[cfg(test)]
mod tests;
mod tokenizer;

pub(super) struct Source {
    pub path: PathBuf,
    pub file: Arc<Mutex<File>>,
    pub tensors: BTreeMap<String, Tensor>,
    pub tokenizer: Arc<tokenizers::Tokenizer>,
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gguf")
            .field("path", &self.path)
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

fn expect(m: &Metadata, key: &str, expected: Value) -> Result<(), Error> {
    if m.get(key) != Some(&expected) {
        return Err(Error::Weights(format!(
            "missing or incompatible GGUF {key}"
        )));
    }
    Ok(())
}

fn parameters(m: &Metadata) -> Result<Parameters, Error> {
    if m.contains_key("general.type") {
        expect(m, "general.type", Value::Text("model".into()))?;
    }
    expect(m, "general.architecture", Value::Text("qwen2".into()))?;
    expect(m, "general.file_type", Value::U32(1))?;
    let (hidden_size, intermediate_size, num_hidden_layers, num_attention_heads) =
        match m.get("qwen2.embedding_length") {
            Some(Value::U32(896)) => (896, 4864, 24, 14),
            Some(Value::U32(2048)) => (2048, 11008, 36, 16),
            _ => return Err(Error::Config("GGUF requires Qwen2.5 Instruct 0.5B or 3B")),
        };
    for (key, value) in [
        ("qwen2.feed_forward_length", intermediate_size),
        ("qwen2.block_count", num_hidden_layers),
        ("qwen2.attention.head_count", num_attention_heads),
        ("qwen2.attention.head_count_kv", 2),
    ] {
        expect(m, key, Value::U32(value as u32))?;
    }
    let head = hidden_size / num_attention_heads;
    for (key, value) in [
        ("qwen2.rope.dimension_count", head),
        ("qwen2.attention.key_length", head),
        ("qwen2.attention.value_length", head),
        ("qwen2.vocab_size", tokenizer::ROWS),
    ] {
        if m.contains_key(key) {
            expect(m, key, Value::U32(value as u32))?;
        }
    }
    let context = match m.get("qwen2.context_length") {
        Some(Value::U32(n @ 1..=32768)) => *n as usize,
        _ => return Err(Error::Config("invalid GGUF qwen2.context_length")),
    };
    let epsilon = 1e-6;
    let theta = 1e6;
    expect(
        m,
        "qwen2.attention.layer_norm_rms_epsilon",
        Value::Float(epsilon),
    )?;
    expect(m, "qwen2.rope.freq_base", Value::Float(theta))?;
    for key in m.keys().filter(|k| k.starts_with("qwen2.")) {
        if !matches!(
            key.as_str(),
            "qwen2.embedding_length"
                | "qwen2.feed_forward_length"
                | "qwen2.block_count"
                | "qwen2.attention.head_count"
                | "qwen2.attention.head_count_kv"
                | "qwen2.attention.layer_norm_rms_epsilon"
                | "qwen2.attention.key_length"
                | "qwen2.attention.value_length"
                | "qwen2.context_length"
                | "qwen2.rope.freq_base"
                | "qwen2.rope.dimension_count"
                | "qwen2.vocab_size"
        ) {
            return Err(Error::Weights(format!("unsupported GGUF field {key}")));
        }
    }
    Ok(Parameters {
        architectures: vec!["Qwen2ForCausalLM".into()],
        model_type: "qwen2".into(),
        hidden_act: "silu".into(),
        torch_dtype: "float16".into(),
        tie_word_embeddings: true,
        use_sliding_window: Some(false),
        attention_bias: Some(true),
        mlp_bias: false,
        rope_interleaved: false,
        rope_scaling: None,
        quantization_config: None,
        head_dim: Some(head),
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads: 2,
        vocab_size: tokenizer::ROWS,
        max_position_embeddings: context,
        rms_norm_eps: epsilon,
        rope_theta: theta,
        eos_token_id: tokenizer::EOS,
        bos_token_id: tokenizer::BOS,
    })
}

fn canonical(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        _ => {}
    }
    let (layer, key) = name.strip_prefix("blk.")?.split_once('.')?;
    let key = match key {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{key}"))
}

fn index(
    raw: BTreeMap<String, Tensor>,
    params: &Parameters,
) -> Result<BTreeMap<String, Tensor>, Error> {
    let mut tensors = BTreeMap::new();
    for (name, tensor) in raw {
        let key = canonical(&name)
            .ok_or_else(|| Error::Weights(format!("unsupported GGUF tensor {name}")))?;
        if !super::weights::valid_tensor_shape(params, true, &key, &tensor.shape) {
            return Err(Error::Weights(format!(
                "wrong GGUF shape {:?} or layer for {name}",
                tensor.shape
            )));
        }
        if tensors.insert(key, tensor).is_some() {
            return Err(Error::Weights(format!("duplicate GGUF tensor {name}")));
        }
    }
    if tensors.len() != 2 + params.num_hidden_layers * 12 {
        return Err(Error::Config("incomplete GGUF Qwen2 tensor inventory"));
    }
    Ok(tensors)
}

pub(super) fn open(path: &Path) -> Result<Config, Error> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(Error::Config("expected regular GGUF file"));
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(Error::Config("expected regular GGUF file"));
    }
    let header = reader::read(BufReader::new(&file), metadata.len())?;
    let params = parameters(&header.metadata)?;
    let tensors = index(header.tensors, &params)?;
    let source = Source {
        path: path.to_owned(),
        file: Arc::new(Mutex::new(file)),
        tensors,
        tokenizer: Arc::new(tokenizer::build(header.metadata)?),
    };
    Config::validate(params, Origin::Gguf(Arc::new(source)))
}
