use half::bf16;
use safetensors::tensor::{Dtype, TensorView, serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub fn snapshot() -> (Value, BTreeMap<String, Vec<usize>>) {
    let mut p: Value = serde_json::from_str(include_str!("../fixtures/0.5B.json")).unwrap();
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
    (p, tensors)
}

pub fn encode(shapes: &BTreeMap<String, Vec<usize>>, value: bf16) -> Vec<u8> {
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
