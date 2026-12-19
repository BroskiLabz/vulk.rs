//! The initial backend supports dense Qwen2.5 checkpoints with tied embeddings.
use serde::Deserialize;
use std::{fs, path::Path};
use thiserror::Error;
use tokenizers::{DecodeOptions, EncodeOptions};

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("model I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid model metadata: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported Qwen configuration: {0}")]
    Config(&'static str),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] tokenizers::Error),
    #[error("invalid checkpoint: {0}")]
    Weights(String),
    #[error(transparent)]
    Tensor(#[from] safetensors::SafeTensorError),
}

#[derive(Deserialize, Debug, Clone)]
struct Parameters {
    architectures: Vec<String>,
    model_type: String,
    hidden_act: String,
    torch_dtype: String,
    tie_word_embeddings: bool,
    use_sliding_window: bool,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    eos_token_id: u32,
    bos_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct Config(Parameters);

impl Config {
    pub fn load(dir: &Path) -> Result<Self, ModelError> {
        Self::parse(&fs::read(dir.join("config.json"))?)
    }

    pub fn parse(json: &[u8]) -> Result<Self, ModelError> {
        let p: Parameters = serde_json::from_slice(json)?;
        if p.architectures != ["Qwen2ForCausalLM"]
            || p.model_type != "qwen2"
            || p.hidden_act != "silu"
            || p.torch_dtype != "bfloat16"
            || !p.tie_word_embeddings
            || p.use_sliding_window
        {
            return Err(ModelError::Config(
                "architecture, activation, dtype or cache layout",
            ));
        }
        if p.num_key_value_heads == 0
            || p.num_attention_heads == 0
            || !p.num_attention_heads.is_multiple_of(p.num_key_value_heads)
            || !p.hidden_size.is_multiple_of(p.num_attention_heads)
            || !matches!(p.hidden_size / p.num_attention_heads, 64 | 128)
        {
            return Err(ModelError::Config(
                "inconsistent head counts or unsupported head dimension",
            ));
        }
        if p.num_hidden_layers == 0
            || p.intermediate_size == 0
            || p.max_position_embeddings == 0
            || p.bos_token_id as usize >= p.vocab_size
            || p.eos_token_id as usize >= p.vocab_size
            || !p.rms_norm_eps.is_finite()
            || p.rms_norm_eps <= 0.0
            || !p.rope_theta.is_finite()
            || p.rope_theta <= 0.0
            || p.num_hidden_layers
                .checked_mul(p.hidden_size)
                .and_then(|v| v.checked_mul(4))
                .is_none()
        {
            return Err(ModelError::Config(
                "dimensions, special token IDs, epsilon or RoPE",
            ));
        }
        Ok(Self(p))
    }

    pub fn vocab_size(&self) -> usize {
        self.0.vocab_size
    }
    pub fn hidden_size(&self) -> usize {
        self.0.hidden_size
    }
    pub fn layers(&self) -> usize {
        self.0.num_hidden_layers
    }
    pub fn eos_token_id(&self) -> u32 {
        self.0.eos_token_id
    }

    pub fn head_dim(&self) -> usize {
        self.0.hidden_size / self.0.num_attention_heads
    }
    pub fn queries_per_kv(&self) -> usize {
        self.0.num_attention_heads / self.0.num_key_value_heads
    }
    /// FP16 keys and values, across all layers, per input position.
    pub fn kv_bytes(&self) -> usize {
        4 * self.0.num_hidden_layers * self.0.num_key_value_heads * self.head_dim()
    }
}

pub struct Tokenizer(tokenizers::Tokenizer);

impl Tokenizer {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn test_bpe() -> Self {
        Self(tokenizers::from_str(r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]},"decoder":{"type":"ByteLevel"}}"#).unwrap())
    }

    pub fn load(dir: &Path, config: &Config) -> Result<Self, ModelError> {
        let tokenizer = tokenizers::from_file(dir.join("tokenizer.json"))?;
        if tokenizer.token_to_id("<|endoftext|>") != Some(config.0.bos_token_id)
            || tokenizer.token_to_id("<|im_end|>") != Some(config.0.eos_token_id)
            || tokenizer
                .get_vocab(true)
                .any(|(_, id)| id as usize >= config.0.vocab_size)
        {
            return Err(ModelError::Config("tokenizer vocabulary mismatch"));
        }
        Ok(Self(tokenizer))
    }

    /// Input has already been rendered with the checkpoint's chat template.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let options = EncodeOptions::no_specials()
            .without_truncation()
            .without_padding();
        let encoded = self.0.encode(text, &options).wait()?;
        Ok(encoded[0].ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, ModelError> {
        Ok(self.0.decode(ids, &DecodeOptions::keep_specials())?)
    }
}

mod chat;
pub use chat::{Message, render_chat};
pub(crate) mod cache;
pub use cache::KvLayout;
mod weights;
pub use weights::Checkpoint;

#[cfg(feature = "cuda")]
mod qwen2;
#[cfg(feature = "cuda")]
pub(crate) use qwen2::Stage;
#[cfg(feature = "cuda")]
pub use qwen2::{ForwardError, Qwen2};
