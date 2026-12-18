#![cfg(feature = "cuda")]
use half::f16;
use std::{error::Error, fs, path::PathBuf};
use vulk::{
    cuda::{Attention, Cuda},
    model::{Checkpoint, Config},
};

#[test]
#[ignore = "requires CUDA 12.8 and a T4"]
fn t4_stack() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let context = gpu.stream().context();
    assert_eq!(context.compute_capability()?, (7, 5));
    println!(
        "{} {:?} memory {:?}",
        context.name()?,
        gpu.versions()?,
        context.mem_get_info()?
    );
    let versions = gpu.versions()?;
    assert_eq!(versions.nvrtc, (12, 8));
    assert_eq!(versions.cublas / 100, 1208);
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var_os("VULK_MODELS").unwrap()).join(size);
        let mut checkpoint = Checkpoint::open(&dir, &Config::load(&dir)?)?;
        let data = checkpoint.load("model.layers.0.self_attn.k_proj.weight")?;
        let copy = gpu.stream().clone_htod(&data)?;
        assert_eq!(gpu.stream().clone_dtoh(&copy)?, data);
    }
    gpu.check_readers()?;
    for (m, n, k) in [(3, 5, 7), (1, 256, 2048), (16, 256, 2048), (4, 128, 896)] {
        let a: Vec<_> = (0..m * k)
            .map(|i| f16::from_f32((i % 17) as f32 / 16. - 0.5))
            .collect();
        let w: Vec<_> = (0..n * k)
            .map(|i| f16::from_f32((i % 19) as f32 / 16. - 0.5))
            .collect();
        let x = gpu.stream().clone_htod(&a)?;
        let weights = gpu.stream().clone_htod(&w)?;
        assert!(gpu.linear(&x, &weights, k + 1).is_err());
        let y = gpu.linear(&x, &weights, k)?;
        let result = gpu.stream().clone_dtoh(&y)?;
        assert_eq!(result.len(), m * n);
        for (i, value) in result.into_iter().enumerate() {
            let offset = i / n * k;
            let row = i % n * k;
            let expected = (0..k)
                .map(|j| a[offset + j].to_f32() * w[row + j].to_f32())
                .sum::<f32>();
            assert_eq!(
                value,
                f16::from_f32(expected),
                "projection {m}x{n}x{k} at {i}"
            );
        }
        println!("GEMM {m}x{n}x{k} exact");
    }
    Ok(())
}

#[test]
#[ignore = "requires T4 and PyTorch attention fixtures"]
fn paged_gqa() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    for (dim, heads) in [(64, 14), (128, 16)] {
        let dir = PathBuf::from(std::env::var_os("VULK_REFERENCE").unwrap());
        let data = fs::read(dir.join(format!("attention-{dim}.safetensors")))?;
        let tensors = safetensors::SafeTensors::deserialize(&data)?;
        let read = |name: &str| {
            tensors
                .tensor(name)
                .unwrap()
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| f16::from_le_bytes(v))
                .collect::<Vec<_>>()
        };
        let query = read("query");
        let mut keys = read("keys");
        let values = read("values");
        let tables: &[&[u32]] = &[&[2, 8, 5, 17], &[0, 6, 4, 9]];
        let rows = [
            (0, 0),
            (0, 1),
            (1, 63),
            (0, 15),
            (0, 16),
            (0, 17),
            (1, 31),
            (1, 32),
            (1, 33),
            (1, 34),
        ];
        let layout = Attention {
            dim,
            heads,
            kv_heads: 2,
            block: 16,
            tables,
            rows: &rows,
        };
        let actual = gpu.attention(layout, &query, &keys, &values)?;
        let expected = tensors.tensor("expected")?;
        assert_eq!(actual.len() * 4, expected.data().len());
        let mut max_error = 0.0_f32;
        for (i, (a, e)) in actual
            .iter()
            .zip(expected.data().as_chunks::<4>().0)
            .enumerate()
        {
            let diff = (*a - f32::from_le_bytes(*e)).abs();
            assert!(diff < 2e-5, "dim {dim} output {i} error {diff}");
            max_error = max_error.max(diff);
        }
        println!("GQA dim {dim} max absolute error {max_error}");
        // Mutate a neighbor and position 17, which position 16 must not see.
        keys[..16 * 2 * dim].fill(f16::ONE);
        keys[(8 * 16 + 1) * 2 * dim..(8 * 16 + 2) * 2 * dim].fill(f16::ZERO);
        let changed = gpu.attention(layout, &query, &keys, &values)?;
        for i in [0, 1, 3, 4] {
            let range = i * heads * dim..(i + 1) * heads * dim;
            assert_eq!(actual[range.clone()], changed[range]);
        }
        assert_ne!(actual, changed);
        assert!(
            gpu.attention(
                Attention {
                    tables: &[&[18]],
                    ..layout
                },
                &query,
                &keys,
                &values
            )
            .is_err()
        );
        assert!(gpu.attention(layout, &query[1..], &keys, &values).is_err());
    }
    Ok(())
}
