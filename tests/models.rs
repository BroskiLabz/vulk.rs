use serde::Deserialize;
use std::{fs, path::PathBuf};
use vulk::model::{Config, Tokenizer};

#[test]
fn config_dimensions() {
    for (input, dim, group, kv) in [
        (include_str!("fixtures/0.5B.json"), 64, 7, 12288),
        (include_str!("fixtures/3B.json"), 128, 8, 36864),
    ] {
        let config = Config::parse(input.as_bytes()).unwrap();
        assert_eq!(
            (
                config.head_dim(),
                config.queries_per_kv(),
                config.kv_bytes()
            ),
            (dim, group, kv)
        );
    }
}

#[test]
fn reject_unsupported_configurations() {
    let base: serde_json::Value = serde_json::from_str(include_str!("fixtures/3B.json")).unwrap();
    for (name, value) in [
        ("num_key_value_heads", "0"),
        ("num_attention_heads", "0"),
        ("hidden_size", "2049"),
        ("num_key_value_heads", "3"),
        ("num_hidden_layers", "0"),
        ("torch_dtype", "\"float32\""),
        ("model_type", "\"llama\""),
        ("tie_word_embeddings", "false"),
        ("rms_norm_eps", "0"),
        ("rope_theta", "-1"),
        ("use_sliding_window", "true"),
        ("eos_token_id", "151936"),
    ] {
        let mut data = base.clone();
        data[name] = serde_json::from_str(value).unwrap();
        assert!(
            Config::parse(&serde_json::to_vec(&data).unwrap()).is_err(),
            "{name}"
        );
    }
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
    bias_bits: Vec<u16>,
}
#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    decoded: String,
}

fn models() -> impl Iterator<Item = (PathBuf, Reference)> {
    let root = PathBuf::from(
        std::env::var_os("VULK_MODELS").expect("set VULK_MODELS to the snapshot parent"),
    );
    ["0.5B", "3B"].into_iter().map(move |name| {
        let fixture = fs::read(format!("tests/fixtures/reference/{name}.json")).unwrap();
        (root.join(name), serde_json::from_slice(&fixture).unwrap())
    })
}

#[test]
#[ignore = "requires pinned tokenizer snapshots"]
fn tokenizer_parity() {
    for (dir, reference) in models() {
        let config = Config::load(&dir).unwrap();
        let tokenizer = Tokenizer::load(&dir, &config).unwrap();
        for case in reference.cases {
            assert_eq!(tokenizer.encode(&case.text).unwrap(), case.ids);
            assert_eq!(tokenizer.decode(&case.ids).unwrap(), case.decoded);
        }
    }
}

#[test]
#[ignore = "requires both pinned checkpoints"]
fn checkpoint_parity() {
    for (dir, reference) in models() {
        let config = Config::load(&dir).unwrap();
        let mut weights = vulk::model::Checkpoint::open(&dir, &config).unwrap();
        let names = weights.names().map(String::from).collect::<Vec<_>>();
        let mut count = 0;
        for name in &names {
            let values = weights.load(name).unwrap();
            count += values.len();
            if name == "model.layers.0.self_attn.q_proj.bias" {
                assert_eq!(
                    values[..32].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    reference.bias_bits
                );
            }
        }
        assert!(weights.load("lm_head.weight").is_err());
        println!(
            "{} tensors, {count} FP16 values validated in {}",
            names.len(),
            dir.display()
        );
    }
}
