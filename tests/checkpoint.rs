//! Small valid and corrupted Qwen snapshots exercise the real reader without downloads.
use half::{bf16, f16};
use serde_json::json;
use std::{collections::BTreeMap, fs};
use vulk::model::{Checkpoint, Config, ModelError};

#[path = "common/snapshot.rs"]
mod fixture;
use fixture::{encode, snapshot};

#[test]
fn check_payload_corruption_conversion_and_index() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("vulk-weights-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let file = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    let (p, mut shapes) = snapshot();
    let config = Config::parse(&serde_json::to_vec(&p)?)?;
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
    assert_eq!(open()?.weight_bytes(), total as u64);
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

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA, no pretrained weights needed"]
fn synthetic_prefill_and_failed_load() -> Result<(), Box<dyn std::error::Error>> {
    use vulk::{cuda::Cuda, model::Qwen2};
    let gpu = Cuda::new(0)?;
    let dir = std::env::temp_dir().join(format!("vulk-smoke-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let file = dir.join("model.safetensors");
    let (mut p, shapes) = snapshot();
    p["max_position_embeddings"] = json!(17);
    fs::write(dir.join("config.json"), serde_json::to_vec(&p)?)?;

    // Zero attention and MLP. Only the residual and tied scoring head survive.
    let mut data = encode(&shapes, bf16::ZERO);
    let (header, meta) = safetensors::SafeTensors::read_metadata(&data)?;
    let offset = |name: &str| 8 + header + meta.tensors()[name].data_offsets.0;
    let row = offset("model.embed_tokens.weight") + 128;
    data[row..row + 128].copy_from_slice(&bf16::ONE.to_le_bytes().repeat(64));
    data[row + 128..row + 256].copy_from_slice(&bf16::NEG_ONE.to_le_bytes().repeat(64));
    let norm = offset("model.norm.weight");
    data[norm..norm + 2].copy_from_slice(&bf16::NAN.to_le_bytes());
    fs::write(&file, &data)?;
    // The final weight fails after all layer tensors have been transferred.
    let Err(error) = Qwen2::load(&gpu, &dir) else {
        panic!("accepted NaN")
    };
    assert!(error.to_string().contains("model.norm.weight"));
    data[norm..norm + 128].copy_from_slice(&bf16::ONE.to_le_bytes().repeat(64));
    fs::write(&file, data)?;
    for _ in 0..2 {
        let mut model = Qwen2::load(&gpu, &dir)?;
        assert!(model.forward(&[0; 18]).is_err());
        assert!(model.forward(&[4]).is_err());
        for (len, id, score) in [(1, 1, 64.), (17, 2, -64.), (16, 0, 0.)] {
            let out = gpu.stream().clone_dtoh(model.forward(&vec![id; len])?)?;
            gpu.stream().synchronize()?;
            assert_eq!(out, [0., score, -score, 0.].map(f16::from_f32));
        }
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}
