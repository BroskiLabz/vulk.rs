//! Small valid and corrupted Qwen snapshots exercise the real reader without downloads.
use half::{bf16, f16};
use safetensors::tensor::{Dtype, TensorView, serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs};
use vulk::model::{Checkpoint, Config, ModelError};

fn snapshot() -> (Config, BTreeMap<String, Vec<usize>>) {
    let mut p: Value = serde_json::from_str(include_str!("fixtures/0.5B.json")).unwrap();
    for (key, value) in [
        ("hidden_size", 64),
        ("num_hidden_layers", 1),
        ("vocab_size", 4),
        ("num_attention_heads", 1),
        ("num_key_value_heads", 1),
        ("bos_token_id", 1),
        ("eos_token_id", 2),
        ("intermediate_size", 16),
    ] {
        p[key] = json!(value);
    }
    let config = Config::parse(&serde_json::to_vec(&p).unwrap()).unwrap();
    let mut tensors = BTreeMap::from([
        ("model.embed_tokens.weight".to_owned(), vec![4, 64]),
        ("model.norm.weight".to_owned(), vec![64]),
    ]);
    for proj in ["q", "k", "v", "o"] {
        let name = format!("model.layers.0.self_attn.{proj}_proj");
        tensors.insert(format!("{name}.weight"), vec![64, 64]);
        if proj != "o" {
            tensors.insert(format!("{name}.bias"), vec![64]);
        }
    }
    for (name, shape) in [
        ("input_layernorm", vec![64]),
        ("post_attention_layernorm", vec![64]),
        ("mlp.gate_proj", vec![16, 64]),
        ("mlp.up_proj", vec![16, 64]),
        ("mlp.down_proj", vec![64, 16]),
    ] {
        tensors.insert(format!("model.layers.0.{name}.weight"), shape);
    }
    (config, tensors)
}

fn encode(shapes: &BTreeMap<String, Vec<usize>>, value: bf16) -> Vec<u8> {
    let bytes = value.to_le_bytes().repeat(64 * 64);
    let data = shapes.iter().map(|(name, shape)| {
        let n = shape.iter().product::<usize>();
        (
            name,
            TensorView::new(Dtype::BF16, shape.clone(), &bytes[..2 * n]).unwrap(),
        )
    });
    serialize(data, None).unwrap()
}

#[test]
fn check_payload_corruption_conversion_and_index() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("vulk-weights-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let file = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    let (config, mut shapes) = snapshot();
    let open = || Checkpoint::open(&dir, &config);
    let key = "model.embed_tokens.weight";
    fs::write(&file, encode(&shapes, bf16::ONE))?;
    let mut weights = open()?;
    assert_eq!(weights.names().count(), 14);
    assert_eq!(weights.load(key)?, vec![f16::ONE; 4 * 64]);
    assert!(weights.load("missing").is_err());
    drop(weights);
    for value in [bf16::MAX, bf16::NAN, bf16::INFINITY] {
        fs::write(&file, encode(&shapes, value))?;
        assert!(matches!(open()?.load(key), Err(ModelError::Weights(_))));
    }
    let total = shapes
        .values()
        .map(|s| s.iter().product::<usize>() * 2)
        .sum::<usize>();
    let map = shapes
        .keys()
        .map(|k| (k, "model.safetensors"))
        .collect::<BTreeMap<_, _>>();
    let mut meta = json!({"weight_map":map,"metadata":{"total_size":total}});
    fs::write(&file, encode(&shapes, bf16::ZERO))?;
    fs::write(&index, meta.to_string())?;
    assert_eq!(open()?.load(key)?, vec![f16::ZERO; 4 * 64]);
    meta["metadata"]["total_size"] = json!(total + 1);
    fs::write(&index, meta.to_string())?;
    assert!(open().is_err());
    meta["weight_map"][key] = json!("../weights.safetensors");
    fs::write(&index, meta.to_string())?;
    assert!(matches!(open(),Err(ModelError::Weights(reason)) if reason.contains("invalid shard")));
    fs::remove_file(&index)?;
    shapes.insert(key.to_string(), vec![64, 4]);
    fs::write(&file, encode(&shapes, bf16::ONE))?;
    assert!(open().is_err());
    shapes.remove(key);
    fs::write(&file, encode(&shapes, bf16::ONE))?;
    assert!(open().is_err());
    fs::remove_file(file)?;
    fs::remove_dir(dir)?;
    Ok(())
}
