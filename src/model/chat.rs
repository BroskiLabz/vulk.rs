//! The plain-text subset of the two pinned Qwen2.5 Instruct templates.
use super::{ModelError, Tokenizer};
use serde::Deserialize;
use tokenizers::{DecodeOptions, DecodeStream};

#[derive(Debug, Deserialize)]
#[serde(tag = "role", content = "content", rename_all = "lowercase")]
pub enum Message {
    System(String),
    User(String),
    Assistant(String),
}

/// Render an optional system message, alternating turns, and the assistant prefix.
pub fn render_chat(messages: &[Message]) -> Result<String, ModelError> {
    let (system, turns) = match messages {
        [Message::System(system), rest @ ..] => (system.as_str(), rest),
        _ => (
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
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

impl Tokenizer {
    /// Decode the assistant continuation only. Keep partial UTF-8 until a complete
    /// character is available. The request owner reconciles any tail on finish.
    pub fn stream(&self) -> DecodeStream {
        self.0
            .decode_stream(Vec::new(), DecodeOptions::keep_specials())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn legal_ids(&self, size: usize) -> Vec<u8> {
        let mut mask = vec![0; size];
        for (_, id) in self.0.get_vocab(true) {
            mask[id as usize] = 1;
        }
        mask
    }
}
