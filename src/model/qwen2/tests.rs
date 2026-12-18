use super::*;
use safetensors::SafeTensors;
#[path = "../../../tests/common/mod.rs"]
mod common;
use std::{error::Error, fs, path::PathBuf};

#[test]
#[ignore = "requires T4 and generated Qwen intermediate references"]
fn layer_parity() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let reference = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let fixture: serde_json::Value =
            serde_json::from_slice(&fs::read(reference.join(format!("{size}.json")))?)?;
        let ids: Vec<u32> = serde_json::from_value(fixture["cases"][0]["ids"].clone())?;
        let bytes = fs::read(reference.join(format!("forward-{size}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let mut model = Qwen2::load(&gpu, &dir)?;
        let mut seen = std::collections::BTreeSet::new();
        println!("{size} intermediate activations");
        model.execute(&ids, |name, view| {
            let actual = stream.clone_dtoh(&view).unwrap();
            stream.synchronize().unwrap();
            let (abs, rel) = match name {
                "embedding" => (0., 0.),
                "norm" | "q" | "k" | "v" | "q_rope" | "k_rope" => (0.04, 0.0005),
                "context" => (0.05, 0.02),
                "layer" => (0.06, 0.012),
                "middle" => (3., 0.002),
                "final" => (0.35, 0.006),
                _ => (0.2, 0.02),
            };
            let rows = if name == "final" { 1 } else { ids.len() };
            common::compare(&data, name, &actual, rows, abs, rel);
            assert!(seen.insert(name.to_owned()));
        })?;
        assert_eq!(seen.len(), 16);

        // Changing token 16 must leave the entire first page unchanged after the full stack.
        let h = model.config.0.hidden_size;
        let read = |model: &Qwen2<'_>| stream.clone_dtoh(&model.workspace.hidden.slice(..17 * h));
        let before = read(&model)?;
        let mut altered = ids.clone();
        altered[16] = (altered[16] + 1) % model.config.0.vocab_size as u32;
        model.forward(&altered)?;
        let after = read(&model)?;
        stream.synchronize()?;
        assert_eq!(&before[..16 * h], &after[..16 * h]);
        assert_ne!(&before[16 * h..], &after[16 * h..]);
    }
    Ok(())
}
