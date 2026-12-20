use serde_json::{Value, json};
use std::path::PathBuf;
use vulk::model::{Checkpoint, Config, Message, ModelFamily, Tokenizer, render_chat};

const SMOL: &[u8] = include_bytes!("fixtures/SmolLM2.json");
const QWEN: &[u8] = include_bytes!("fixtures/0.5B.json");

#[test]
fn families_select_attention_bias_and_chat_template() {
    let smol = Config::parse(SMOL).unwrap();
    let qwen = Config::parse(QWEN).unwrap();
    assert_eq!(smol.family(), ModelFamily::SmolLm2);
    assert!(!smol.attention_bias());
    assert_eq!(
        (smol.head_dim(), smol.queries_per_kv(), smol.kv_bytes()),
        (64, 3, 23040)
    );
    assert_eq!(qwen.family(), ModelFamily::Qwen2);
    assert!(qwen.attention_bias());
    let user = [Message::User("Say hello.".into())];
    assert_eq!(
        qwen.family().render_chat(&user).unwrap(),
        render_chat(&user).unwrap()
    );
    assert_eq!(
        smol.family().render_chat(&user).unwrap(),
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n"
    );
    let explicit = [
        Message::System("Answer briefly.".into()),
        Message::User("Why?".into()),
    ];
    assert_eq!(
        smol.family().render_chat(&explicit).unwrap(),
        render_chat(&explicit).unwrap()
    );
}

#[test]
fn incompatible_decoder_variants_are_rejected() {
    for (config, field, value) in [
        (QWEN, "attention_bias", json!(false)),
        (QWEN, "quantization_config", json!({"quant_method": "gptq"})),
        (SMOL, "attention_bias", json!(true)),
        (SMOL, "mlp_bias", json!(true)),
        (SMOL, "head_dim", json!(128)),
        (SMOL, "rope_interleaved", json!(true)),
        (SMOL, "rope_scaling", json!({"type": "linear", "factor": 2})),
        (SMOL, "model_type", json!("qwen2")),
        (QWEN, "vocab_size", json!(usize::MAX)),
        (SMOL, "architectures", json!(["Qwen2ForCausalLM"])),
        (SMOL, "bos_token_id", json!(0)),
        (SMOL, "num_hidden_layers", json!(31)),
        (SMOL, "tie_word_embeddings", json!(false)),
    ] {
        let mut model: Value = serde_json::from_slice(config).unwrap();
        model[field] = value;
        assert!(
            Config::parse(&serde_json::to_vec(&model).unwrap()).is_err(),
            "{field}"
        );
    }
}

#[test]
#[ignore = "requires the pinned SmolLM2 tokenizer snapshot"]
fn phase8_smol_tokenizer_parity() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("SmolLM2");
    let tokenizer = Tokenizer::load(&dir, &Config::load(&dir)?)?;
    assert!(Tokenizer::load(&dir, &Config::parse(QWEN)?).is_err());
    // Pinned tokenizer.json via Python tokenizers and the checkpoint's Jinja template.
    for (messages, expected) in [
        (
            vec![Message::User("Say hello.".into())],
            vec![
                1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018,
                411, 407, 19712, 8182, 2, 198, 1, 4093, 198, 36218, 33662, 30, 2, 198, 1, 520,
                9531, 198,
            ],
        ),
        (
            vec![
                Message::System("Hi 👋".into()),
                Message::User("2 + 2?".into()),
                Message::Assistant("4.".into()),
                Message::User("Thanks!".into()),
            ],
            vec![
                1, 9690, 198, 26843, 15107, 235, 229, 2, 198, 1, 4093, 198, 34, 1232, 216, 34, 47,
                2, 198, 1, 520, 9531, 198, 36, 30, 2, 198, 1, 4093, 198, 16937, 17, 2, 198, 1, 520,
                9531, 198,
            ],
        ),
    ] {
        let text = tokenizer.render_chat(&messages)?;
        assert_eq!(tokenizer.encode(&text)?, expected);
        assert_eq!(tokenizer.decode(&expected)?, text);
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned SmolLM2 checkpoint"]
fn phase8_smol_bias_free_checkpoint() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("SmolLM2");
    let config = Config::load(&dir)?;
    let mut weights = Checkpoint::open(&dir, &config)?;
    assert_eq!(weights.names().count(), 272);
    assert_eq!(weights.weight_bytes(), 2 * 134_515_008);
    assert!(
        weights
            .load("model.layers.0.self_attn.q_proj.bias")
            .is_err()
    );
    assert_eq!(
        weights
            .load("model.layers.29.self_attn.k_proj.weight")?
            .len(),
        192 * 576
    );
    Ok(())
}
