//! Compare both packed storage and every vocabulary score with independent PyTorch.
#[path = "common/precision.rs"]
mod precision;
use half::f16;
use safetensors::{Dtype, SafeTensors};
use std::{error::Error, fs, path::PathBuf};
use vulk::model::{WeightPrecision, quantization::PackedWeight};

#[test]
#[ignore = "requires the generated group-wise quantization fixture"]
fn phase8_quality_packing() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let bytes = fs::read(root.join("quality-packing.safetensors"))?;
    let data = SafeTensors::deserialize(&bytes)?;
    let halves = |key: &str| {
        let t = data.tensor(key).unwrap();
        assert_eq!(t.dtype(), Dtype::F16);
        t.data()
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(f16::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let weights = halves("input");
    assert_eq!(data.tensor("input")?.shape(), [5, 129]);
    for precision in [WeightPrecision::Int8, WeightPrecision::Int4] {
        let packed = PackedWeight::pack(&weights, 129, precision)?;
        let expected = data.tensor(&format!("{precision}_bytes"))?;
        assert_eq!(expected.dtype(), Dtype::U8);
        assert_eq!(packed.bytes(), expected.data());
        assert_eq!(packed.scales(), halves(&format!("{precision}_scales")));
        assert_eq!(packed.dequantize(), halves(&format!("{precision}_weights")));
    }
    Ok(())
}

#[allow(dead_code)]
mod common;

fn cpu_parity(size: &str) -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
    for precision in precision::modes(
        size,
        [
            WeightPrecision::Fp16,
            WeightPrecision::Int8,
            WeightPrecision::Int4,
        ],
        WeightPrecision::Mixed,
    ) {
        println!("{size} {precision} CPU logits");
        let path = if precision == WeightPrecision::Mixed {
            PathBuf::from(std::env::var("VULK_MIXED_REFERENCE")?)
                .join("quality-3B-mixed.safetensors")
        } else {
            root.join(format!("quality-{size}-{precision}.safetensors"))
        };
        let bytes = fs::read(path)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let mut model =
            vulk::cpu::CpuModel::load(&dir, 16, precision::selected(size, precision)?.parse()?)?;
        let logits = model.forward(&[1, 10, 42])?;
        let actual = logits
            .iter()
            .copied()
            .map(f16::from_f32)
            .collect::<Vec<_>>();
        common::compare(&data, "short", &actual, 1, 0.35, 0.03);
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 and generated reference logits"]
fn phase8_quality_cpu_smol() -> Result<(), Box<dyn Error>> {
    cpu_parity("SmolLM2")
}

#[test]
#[ignore = "requires both Qwen checkpoints and generated reference logits"]
fn phase8_quality_cpu_qwen() -> Result<(), Box<dyn Error>> {
    cpu_parity("0.5B")?;
    cpu_parity("3B")
}
