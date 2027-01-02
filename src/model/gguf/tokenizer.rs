//! Rebuild the pinned Qwen2.5 byte-level BPE in memory. No model-supplied code.
use super::{Error, Metadata, Value, expect};
use crate::model::hex;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

pub(super) const ROWS: usize = 151936;
pub(super) const BOS: u32 = 151643;
pub(super) const EOS: u32 = 151645;
const BASE: usize = BOS as usize;
const ADDED: [&str; 22] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
];

// SHA-256 of the UTF-8 chat_template (including final newline) in both pinned
// tokenizer_config.json files. Only the built-in plain-text renderer is used.
const TEMPLATE: &str = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f";
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn profile(m: &Metadata) -> Result<(), Error> {
    for (key, value) in [
        ("model", Value::Text("gpt2".into())),
        ("pre", Value::Text("qwen2".into())),
        ("bos_token_id", Value::U32(BOS)),
        ("eos_token_id", Value::U32(EOS)),
        ("padding_token_id", Value::U32(BOS)),
        ("add_bos_token", Value::Bool(false)),
        ("add_eos_token", Value::Bool(false)),
        ("normalizer.nfc", Value::Bool(true)),
        ("clean_spaces", Value::Bool(false)),
    ] {
        expect(m, &format!("tokenizer.ggml.{key}"), value)?;
    }
    for key in [
        "add_space_prefix",
        "remove_extra_whitespaces",
        "add_sep_token",
    ] {
        let key = format!("tokenizer.ggml.{key}");
        if m.contains_key(&key) {
            expect(m, &key, Value::Bool(false))?;
        }
    }
    for key in m.keys().filter(|key| key.starts_with("tokenizer.")) {
        if !matches!(
            key.as_str(),
            "tokenizer.chat_template"
                | "tokenizer.ggml.model"
                | "tokenizer.ggml.pre"
                | "tokenizer.ggml.bos_token_id"
                | "tokenizer.ggml.eos_token_id"
                | "tokenizer.ggml.padding_token_id"
                | "tokenizer.ggml.add_bos_token"
                | "tokenizer.ggml.add_eos_token"
                | "tokenizer.ggml.normalizer.nfc"
                | "tokenizer.ggml.clean_spaces"
                | "tokenizer.ggml.add_space_prefix"
                | "tokenizer.ggml.remove_extra_whitespaces"
                | "tokenizer.ggml.add_sep_token"
                | "tokenizer.ggml.tokens"
                | "tokenizer.ggml.token_type"
                | "tokenizer.ggml.merges"
        ) {
            return Err(Error::Weights(format!("unsupported GGUF field {key}")));
        }
    }
    let Some(Value::Text(template)) = m.get("tokenizer.chat_template") else {
        return Err(Error::Config("missing GGUF chat template"));
    };
    if hex(&Sha256::digest(template.as_bytes())) != TEMPLATE {
        return Err(Error::Config("unsupported GGUF chat template"));
    }
    Ok(())
}

// ByteLevel remaps the 68 bytes outside the printable ranges to U+0100..U+0143.
fn byte_symbol(ch: char) -> bool {
    matches!(ch, '!'..='~' | '\u{a1}'..='\u{ac}' | '\u{ae}'..='\u{143}')
}

fn tables(tokens: &[String], types: &[i32], merges: &[String]) -> Result<Vec<u8>, Error> {
    if tokens.len() != ROWS || types.len() != ROWS || merges.len() != BASE - 256 {
        return Err(Error::Config("GGUF Qwen2 vocabulary or merge count"));
    }
    let mut vocab = HashMap::with_capacity(BASE);
    for (i, token) in tokens[..BASE].iter().enumerate() {
        if types[i] != 1
            || token.is_empty()
            || !token.chars().all(byte_symbol)
            || vocab.insert(token.as_str(), i).is_some()
        {
            return Err(Error::Weights(format!("invalid GGUF BPE token {i}")));
        }
    }
    // A missing byte symbol can silently drop part of a UTF-8 input.
    for symbol in ('!'..='\u{143}').filter(|&ch| byte_symbol(ch)) {
        if !vocab.contains_key(symbol.to_string().as_str()) {
            return Err(Error::Config("incomplete GGUF byte alphabet"));
        }
    }
    let mut seen = HashSet::with_capacity(merges.len());
    for (i, merge) in merges.iter().enumerate() {
        let Some((left, right)) = merge.split_once(' ') else {
            return Err(Error::Weights(format!("invalid GGUF BPE merge {i}")));
        };
        if !vocab.contains_key(left)
            || !vocab.contains_key(right)
            || !vocab.contains_key(format!("{left}{right}").as_str())
            || !seen.insert(merge)
        {
            return Err(Error::Weights(format!("inconsistent GGUF BPE merge {i}")));
        }
    }
    // The converter can mark FIM delimiters CONTROL even though HF treats them
    // as ordinary added tokens. Reapply the pinned flags only after matching IDs.
    let mut added = Vec::new();
    for (i, token) in ADDED.iter().enumerate() {
        let id = BASE + i;
        if tokens[id] != *token
            || !matches!(types[id], 3 | 4)
            || (i < 14 && types[id] != 3)
            || vocab.contains_key(token)
        {
            return Err(Error::Weights(format!("invalid GGUF added token {id}")));
        }
        added.push(json!({
            "id": id, "content": token, "special": i < 14,
            "normalized": false, "single_word": false, "lstrip": false, "rstrip": false
        }));
    }
    for id in BASE + ADDED.len()..ROWS {
        if types[id] != 5 || tokens[id] != format!("[PAD{id}]") {
            return Err(Error::Weights(format!("invalid GGUF padding token {id}")));
        }
    }
    // UNUSED rows remain in the embedding but must never enter get_vocab(true).
    encode_json(&vocab, merges, &added)
}

fn encode_json(
    vocab: &HashMap<&str, usize>,
    merges: &[String],
    added: &[serde_json::Value],
) -> Result<Vec<u8>, Error> {
    // Borrow the large tables. A Value tree would duplicate every token and merge.
    #[derive(serde::Serialize)]
    struct Bpe<'a> {
        #[serde(flatten)]
        settings: serde_json::Value,
        vocab: &'a HashMap<&'a str, usize>,
        merges: &'a [String],
    }

    #[derive(serde::Serialize)]
    struct Document<'a> {
        #[serde(flatten)]
        pipeline: serde_json::Value,
        model: Bpe<'a>,
    }

    let byte = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
    });
    let pipeline = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": false},
                byte
            ]
        },
        "post_processor": byte,
        "decoder": byte
    });
    let model = Bpe {
        settings: json!({
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false
        }),
        vocab,
        merges,
    };
    Ok(serde_json::to_vec(&Document { pipeline, model })?)
}

pub(super) fn build(mut m: Metadata) -> Result<tokenizers::Tokenizer, Error> {
    profile(&m)?;
    let (Some(Value::Strings(tokens)), Some(Value::Ints(types)), Some(Value::Strings(merges))) = (
        m.remove("tokenizer.ggml.tokens"),
        m.remove("tokenizer.ggml.token_type"),
        m.remove("tokenizer.ggml.merges"),
    ) else {
        return Err(Error::Config("missing GGUF tokenizer tables"));
    };
    let bytes = tables(&tokens, &types, &merges)?;
    drop((types, merges, m));
    let tokenizer = tokenizers::from_bytes(bytes)?;
    if tokens[..BASE + ADDED.len()]
        .iter()
        .enumerate()
        .any(|(i, token)| tokenizer.token_to_id(token) != Some(i as u32))
        || tokenizer.get_vocab(true).count() != BASE + ADDED.len()
    {
        return Err(Error::Config("GGUF tokenizer ID mismatch"));
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ModelFamily, Tokenizer};

    #[test]
    fn sha256_preserves_leading_zeroes() {
        assert_eq!(hex(&[0, 1, 10, 255]), "00010aff");
        assert_eq!(
            hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn byte_alphabet_rejects_unmapped_characters() {
        assert_eq!(('\0'..='\u{143}').filter(|&c| byte_symbol(c)).count(), 256);
        for ch in ['\0', ' ', '\n', '\u{ad}', '\u{144}', '界'] {
            assert!(!byte_symbol(ch));
        }
    }

    #[test]
    fn byte_bpe_normalizes_and_preserves_boundaries() -> Result<(), Error> {
        // ByteLevel maps space to Ġ and the UTF-8 bytes of é to Ã and ©.
        let vocab = HashMap::from([
            ("a", 0),
            ("b", 1),
            ("ab", 2),
            ("Ġ", 3),
            ("Ã", 4),
            ("©", 5),
            ("1", 6),
            ("2", 7),
            ("12", 8),
        ]);
        let merges = ["a b".to_owned(), "1 2".to_owned()];
        let added = [json!({
            "id": 9, "content": "<|im_end|>", "special": true,
            "normalized": false, "single_word": false, "lstrip": false, "rstrip": false
        })];
        let bytes = encode_json(&vocab, &merges, &added)?;
        let tokenizer = Tokenizer(tokenizers::from_bytes(bytes)?.into(), ModelFamily::Qwen2);
        let ids = tokenizer.encode("ab  e\u{301}12<|im_end|>")?;
        // Qwen splits digits individually even though a merge exists here.
        assert_eq!(ids, [2, 3, 3, 4, 5, 6, 7, 9]);
        assert_eq!(tokenizer.decode(&ids)?, "ab  é12<|im_end|>");
        assert_eq!(tokenizer.legal_ids(11)[10], 0);
        Ok(())
    }

    #[test]
    fn reject_incomplete_or_inconsistent_tables() {
        assert!(tables(&[], &[], &[]).is_err());
        let tokens = vec!["a".to_owned(); ROWS];
        let types = vec![1; ROWS];
        let merges = vec!["a b".to_owned(); BASE - 256];
        assert!(matches!(
            tables(&tokens, &types, &merges),
            Err(Error::Weights(reason)) if reason.ends_with("token 1")
        ));
    }

    #[test]
    fn reject_conflicting_tokenizer_metadata_and_templates() {
        let mut m = Metadata::new();
        for (name, value) in [
            ("model", Value::Text("gpt2".into())),
            ("pre", Value::Text("qwen2".into())),
            ("bos_token_id", Value::U32(BOS)),
            ("eos_token_id", Value::U32(EOS)),
            ("padding_token_id", Value::U32(BOS)),
            ("add_bos_token", Value::Bool(false)),
            ("add_eos_token", Value::Bool(false)),
            ("normalizer.nfc", Value::Bool(true)),
            ("clean_spaces", Value::Bool(false)),
        ] {
            m.insert(format!("tokenizer.ggml.{name}"), value);
        }
        m.insert(
            "tokenizer.chat_template".into(),
            Value::Text("{{ untrusted }}".into()),
        );
        assert!(matches!(
            profile(&m),
            Err(Error::Config("unsupported GGUF chat template"))
        ));
        for (field, bad) in [
            ("pre", Value::Text("default".into())),
            ("padding_token_id", Value::U32(0)),
            ("eos_token_id", Value::U32(BOS)),
            ("normalizer.nfc", Value::Bool(false)),
            ("add_bos_token", Value::Bool(true)),
            ("eot_token_id", Value::U32(0)),
        ] {
            let key = format!("tokenizer.ggml.{field}");
            let previous = m.insert(key.clone(), bad);
            assert!(matches!(profile(&m), Err(Error::Weights(s)) if s.contains(key.as_str())));
            m.remove(&key);
            if let Some(value) = previous {
                m.insert(key, value);
            }
        }
    }
}
