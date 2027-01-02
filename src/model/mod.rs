//! Dense Qwen2.5 and SmolLM2 decoders with tied embeddings.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::Arc};
use thiserror::Error;
use tokenizers::{DecodeOptions, EncodeOptions};

fn hex(digest: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(text, "{byte:02x}").expect("formatting into String");
    }
    text
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("model I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid model metadata: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported model configuration: {0}")]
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
    use_sliding_window: Option<bool>,
    attention_bias: Option<bool>,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    rope_interleaved: bool,
    rope_scaling: Option<serde::de::IgnoredAny>,
    quantization_config: Option<serde::de::IgnoredAny>,
    head_dim: Option<usize>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Qwen2,
    SmolLm2,
}

#[derive(Debug, Clone)]
pub struct Config(Parameters, ModelFamily, Origin);

#[derive(Debug, Clone)]
enum Origin {
    Directory([u8; 32]),
    Gguf(Arc<gguf::Source>),
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self, ModelError> {
        if !fs::metadata(dir)?.is_dir() {
            return gguf::open(dir);
        }
        Self::parse(&fs::read(dir.join("config.json"))?)
    }

    pub fn parse(json: &[u8]) -> Result<Self, ModelError> {
        let p: Parameters = serde_json::from_slice(json)?;
        if p.torch_dtype != "bfloat16" {
            return Err(ModelError::Config("directory checkpoints require bfloat16"));
        }
        Self::validate(p, Origin::Directory(Sha256::digest(json).into()))
    }

    fn validate(p: Parameters, origin: Origin) -> Result<Self, ModelError> {
        // The Llama architecture label alone does not determine the chat template
        // or even the projection layout. Accept the tested SmolLM2-135M profile.
        let family = match p.model_type.as_str() {
            "qwen2"
                if p.architectures == ["Qwen2ForCausalLM"]
                    && p.use_sliding_window == Some(false)
                    && p.attention_bias != Some(false) =>
            {
                ModelFamily::Qwen2
            }
            "llama"
                if p.architectures == ["LlamaForCausalLM"]
                    && p.use_sliding_window != Some(true)
                    && p.attention_bias == Some(false)
                    && (p.hidden_size, p.intermediate_size, p.num_hidden_layers)
                        == (576, 1536, 30)
                    && (p.num_attention_heads, p.num_key_value_heads) == (9, 3)
                    && (p.vocab_size, p.bos_token_id, p.eos_token_id) == (49152, 1, 2) =>
            {
                ModelFamily::SmolLm2
            }
            _ => return Err(ModelError::Config("architecture or attention layout")),
        };
        if p.hidden_act != "silu"
            || !p.tie_word_embeddings
            || p.mlp_bias
            || p.rope_interleaved
            || p.rope_scaling.is_some()
            || p.quantization_config.is_some()
        {
            return Err(ModelError::Config(
                "activation, weight format or rotary layout",
            ));
        }
        if p.num_key_value_heads == 0
            || p.num_attention_heads == 0
            || !p.num_attention_heads.is_multiple_of(p.num_key_value_heads)
            || !p.hidden_size.is_multiple_of(p.num_attention_heads)
            || p.head_dim
                .is_some_and(|d| d != p.hidden_size / p.num_attention_heads)
            || !matches!(p.hidden_size / p.num_attention_heads, 64 | 128)
        {
            return Err(ModelError::Config(
                "inconsistent head counts or unsupported head dimension",
            ));
        }
        if p.num_hidden_layers == 0
            || p.intermediate_size == 0
            || p.max_position_embeddings == 0
            || p.vocab_size > i32::MAX as usize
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
        Ok(Self(p, family, origin))
    }

    pub(crate) fn is_gguf(&self) -> bool {
        matches!(self.2, Origin::Gguf(_))
    }

    pub(crate) fn gguf_stops(&self) -> Option<[u32; 2]> {
        // These Instruct profiles also stop on endoftext, stored as the BOS ID.
        self.is_gguf()
            .then_some([self.0.eos_token_id, self.0.bos_token_id])
    }

    fn directory_hash(&self) -> Result<&[u8; 32], ModelError> {
        match &self.2 {
            Origin::Directory(hash) => Ok(hash),
            Origin::Gguf(_) => Err(ModelError::Config("GGUF does not support sidecars")),
        }
    }

    fn gguf(&self, path: &Path) -> Result<Option<&gguf::Source>, ModelError> {
        match &self.2 {
            Origin::Directory(_) => Ok(None),
            Origin::Gguf(source) if source.path == path => Ok(Some(source)),
            Origin::Gguf(_) => Err(ModelError::Config("GGUF source path changed")),
        }
    }

    pub(crate) fn check_storage(
        &self,
        precision: WeightPrecision,
        kv: KvPrecision,
    ) -> Result<(), ModelError> {
        if self.is_gguf() && precision != WeightPrecision::Fp16 {
            return Err(ModelError::Config("GGUF requires --weight-precision fp16"));
        }
        if self.is_gguf() && kv != KvPrecision::Fp16 {
            return Err(ModelError::Config("GGUF requires --kv-precision fp16"));
        }
        Ok(())
    }

    pub fn family(&self) -> ModelFamily {
        self.1
    }
    pub fn attention_bias(&self) -> bool {
        self.family() == ModelFamily::Qwen2
    }
    pub fn intermediate_size(&self) -> usize {
        self.0.intermediate_size
    }
    pub fn num_attention_heads(&self) -> usize {
        self.0.num_attention_heads
    }
    pub fn num_key_value_heads(&self) -> usize {
        self.0.num_key_value_heads
    }
    pub fn rms_norm_eps(&self) -> f32 {
        self.0.rms_norm_eps
    }
    pub fn rope_theta(&self) -> f32 {
        self.0.rope_theta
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

pub struct Tokenizer(Arc<tokenizers::Tokenizer>, ModelFamily);

impl Tokenizer {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn test_bpe() -> Self {
        Self(tokenizers::from_str(r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]},"decoder":{"type":"ByteLevel"}}"#).unwrap().into(), ModelFamily::Qwen2)
    }

    pub fn load(dir: &Path, config: &Config) -> Result<Self, ModelError> {
        let tokenizer = match config.gguf(dir)? {
            Some(source) => Arc::clone(&source.tokenizer),
            None => Arc::new(tokenizers::from_file(dir.join("tokenizer.json"))?),
        };
        let bos = match config.family() {
            ModelFamily::Qwen2 => "<|endoftext|>",
            ModelFamily::SmolLm2 => "<|im_start|>",
        };
        if tokenizer.token_to_id(bos) != Some(config.0.bos_token_id)
            || tokenizer.token_to_id("<|im_end|>") != Some(config.0.eos_token_id)
            || tokenizer
                .get_vocab(true)
                .any(|(_, id)| id as usize >= config.0.vocab_size)
        {
            return Err(ModelError::Config("tokenizer vocabulary mismatch"));
        }
        Ok(Self(tokenizer, config.family()))
    }

    pub fn family(&self) -> ModelFamily {
        self.1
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

pub(crate) mod angles;
mod chat;
mod gguf;
pub use chat::{Message, render_chat};
pub(crate) mod cache;
pub use cache::{KvFootprint, KvLayout, KvPrecision};
mod weights;
pub use weights::Checkpoint;
pub mod quantization;
pub use quantization::WeightPrecision;

#[cfg(feature = "cuda")]
mod qwen2;
#[cfg(feature = "cuda")]
pub(crate) use qwen2::Stage;
#[cfg(feature = "cuda")]
pub use qwen2::{ForwardError, Qwen2};
