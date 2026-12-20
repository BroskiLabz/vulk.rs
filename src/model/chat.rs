//! The plain-text subset of the pinned Qwen2.5 and SmolLM2 Instruct templates.
use super::{ModelError, ModelFamily, Tokenizer};
use serde::Deserialize;
use tokenizers::{DecodeOptions, DecodeStream};

#[derive(Debug, Deserialize)]
#[serde(
    tag = "role",
    content = "content",
    rename_all = "lowercase",
    deny_unknown_fields
)]
pub enum Message {
    System(String),
    User(String),
    Assistant(String),
}

/// Render with the original Qwen2.5 template. Loaded models use [Tokenizer::render_chat].
pub fn render_chat(messages: &[Message]) -> Result<String, ModelError> {
    ModelFamily::Qwen2.render_chat(messages)
}

impl ModelFamily {
    pub fn render_chat(self, messages: &[Message]) -> Result<String, ModelError> {
        let (system, turns) = match messages {
            [Message::System(system), rest @ ..] => (system.as_str(), rest),
            _ => (
                match self {
                    Self::Qwen2 => {
                        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
                    }
                    Self::SmolLm2 => {
                        "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
                    }
                },
                messages,
            ),
        };
        if turns.len().is_multiple_of(2) {
            return Err(ModelError::Config("chat must end in a user turn"));
        }
        let mut text = format!("<|im_start|>system\n{system}<|im_end|>\n");
        for (i, message) in turns.iter().enumerate() {
            let (role, content) = match (i % 2, message) {
                (0, Message::User(content)) => ("user", content),
                (1, Message::Assistant(content)) => ("assistant", content),
                _ => {
                    return Err(ModelError::Config(
                        "expected alternating user and assistant messages",
                    ));
                }
            };
            text.push_str("<|im_start|>");
            text.push_str(role);
            text.push('\n');
            text.push_str(content);
            text.push_str("<|im_end|>\n");
        }
        text.push_str("<|im_start|>assistant\n");
        Ok(text)
    }
}

impl Tokenizer {
    pub fn render_chat(&self, messages: &[Message]) -> Result<String, ModelError> {
        self.family().render_chat(messages)
    }

    /// Decode the assistant continuation only. Keep partial UTF-8 until a complete
    /// character is available. The request owner reconciles any tail on finish.
    pub fn stream(&self) -> DecodeStream {
        self.0
            .decode_stream(Vec::new(), DecodeOptions::keep_specials())
    }

    pub(crate) fn legal_ids(&self, size: usize) -> Vec<u8> {
        let mut mask = vec![0; size];
        for (_, id) in self.0.get_vocab(true) {
            mask[id as usize] = 1;
        }
        mask
    }
}

#[cfg(feature = "server")]
impl Tokenizer {
    /// Byte-level BPE pieces may end inside a UTF-8 scalar. Preserve the
    /// original bytes even if the individual piece renders as a replacement.
    pub(crate) fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let token = self.0.id_to_token(id)?;
        let mut bytes = Vec::with_capacity(token.len());
        for ch in token.chars() {
            bytes.push(match ch as u32 {
                256..=288 => (ch as u32 - 256) as u8,
                289..=322 => (ch as u32 - 289 + 127) as u8,
                323 => 173,
                n => u8::try_from(n).ok()?,
            });
        }
        Some(bytes)
    }
}
