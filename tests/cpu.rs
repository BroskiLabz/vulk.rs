//! Portable decoder tests. Only ignored cases require real model snapshots.
#[path = "common/snapshot.rs"]
mod fixture;
#[path = "common/smol.rs"]
mod smol;
use half::bf16;
use std::{
    error::Error,
    fs, io,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};
use vulk::{
    cpu::{CpuGenerator, CpuModel},
    generation::{Finish, GenerationError},
    model::{
        KvPrecision, Message,
        WeightPrecision::{Fp16, Int4, Int8},
    },
    sampling::GenerationConfig,
};

#[test]
fn cpu_single_owner_generation() -> Result<(), Box<dyn Error>> {
    let path = std::env::temp_dir().join(format!("vulk-cpu-{}", std::process::id()));
    fs::create_dir(&path)?;
    let (config, shapes) = fixture::snapshot();
    fs::write(path.join("config.json"), serde_json::to_vec(&config)?)?;
    fs::write(
        path.join("generation_config.json"),
        br#"{"eos_token_id":2}"#,
    )?;
    fs::write(path.join("tokenizer.json"),br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|endoftext|>":1,"<|im_end|>":2,"b":3},"merges":[]},"decoder":{"type":"ByteLevel"}}"#)?;
    // Zero attention/MLP. The tied head scores the sign of each embedding row.
    let mut data = fixture::encode(&shapes, bf16::ZERO);
    let (header, meta) = safetensors::SafeTensors::read_metadata(&data)?;
    let offset = |name: &str| 8 + header + meta.tensors()[name].data_offsets.0;
    for (pos, value) in [
        (offset("model.embed_tokens.weight"), bf16::ONE),
        (offset("model.embed_tokens.weight") + 3 * 128, bf16::NEG_ONE),
        (offset("model.norm.weight"), bf16::ONE),
    ] {
        data[pos..pos + 128].copy_from_slice(&value.to_le_bytes().repeat(64));
    }
    fs::write(path.join("model.safetensors"), data)?;
    let cancel = AtomicBool::new(false);
    for precision in [Fp16, Int8, Int4] {
        let mut model = CpuModel::load(&path, 17, precision)?;
        assert!(model.forward(&[]).is_err());
        assert!(model.forward(&[4]).is_err());
        assert!(model.forward(&[0; 18]).is_err());
        assert_eq!(model.forward(&[0; 17])?, [64., 0., 0., -64.]);
        assert_eq!(model.forward(&[3])?, [-64., 0., 0., 64.]);
        let mut compressed = CpuModel::load_with_kv(&path, 32768, precision, KvPrecision::Int8)?;
        assert_eq!(compressed.forward(&[0; 17])?, model.forward(&[0; 17])?);
        assert_eq!(compressed.forward(&[3])?, model.forward(&[3])?);
        assert!(CpuModel::load_with_kv(&path, 32769, precision, KvPrecision::Int8).is_err());
        let mut g = CpuGenerator::load(&path, 17, precision)?;
        assert!(g.generate_ids(vec![0; 17], 1, &cancel, |_| Ok(())).is_err());
        assert!(g.generate_ids(vec![4], 1, &cancel, |_| Ok(())).is_err());
        let mut text = String::new();
        let got = g.generate_ids(vec![0; 14], 3, &cancel, |s| {
            text.push_str(s);
            Ok(())
        })?;
        assert_eq!(got.finish, Finish::Length);
        assert_eq!(got.request.output(), [0; 3]);
        assert_eq!(got.request.valid_kv(), 16);
        assert_eq!(text, "aaa");
        let mut compressed = CpuGenerator::load_with_kv(&path, 17, precision, KvPrecision::Int8)?;
        let replay = compressed.generate_ids(vec![0; 14], 3, &cancel, |_| Ok(()))?;
        assert_eq!(replay.request.output(), got.request.output());
        assert_eq!(replay.request.valid_kv(), got.request.valid_kv());
        let mut c = GenerationConfig {
            max_new_tokens: 4,
            temperature: 1.,
            seed: Some(7),
            logprobs: true,
            top_logprobs: 2,
            stop: vec!["bb".into()],
            ..Default::default()
        };
        let got = g.generate_ids_with(vec![3], c.clone(), &cancel, |_| panic!("stop escaped"))?;
        assert_eq!(got.finish, Finish::Stop);
        assert_eq!(got.request.output(), [3, 3]);
        assert_eq!(got.logprobs.len(), 2);
        assert_eq!(got.logprobs[0].top.len(), 2);
        c.banned_tokens = vec![0, 1, 3];
        let got = g.generate_ids_with(vec![0], c, &cancel, |_| panic!("EOS escaped"))?;
        assert_eq!(got.finish, Finish::Eos);
        assert_eq!(got.request.output(), [2]);
        let got = g.generate_ids(vec![0], 4, &cancel, |_| {
            cancel.store(true, Ordering::Release);
            Ok(())
        })?;
        assert_eq!(got.finish, Finish::Cancelled);
        assert_eq!(got.request.output(), [0]);
        let got = g.generate_ids(vec![0], 4, &cancel, |_| panic!("cancelled"))?;
        assert!(got.request.output().is_empty());
        cancel.store(false, Ordering::Release);
        assert!(matches!(
            g.generate_ids(vec![3], 2, &cancel, |_| Err(
                io::ErrorKind::BrokenPipe.into()
            )),
            Err(GenerationError::Output(_))
        ));
    }
    fs::remove_dir_all(&path)?;
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase8_smol_greedy_generation() -> Result<(), Box<dyn Error>> {
    let (dir, case) = smol::case();
    let mut worker = CpuGenerator::load(&dir, 64, Fp16)?;
    let result = worker.generate(
        &[Message::User(case.prompt)],
        12,
        &AtomicBool::new(false),
        |_| Ok(()),
    )?;
    assert_eq!(result.request.output(), case.ids);
    assert_eq!(result.finish, Finish::Eos);
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase8_smol_generation_reuse() -> Result<(), Box<dyn Error>> {
    let (dir, _) = smol::case();
    let cancel = AtomicBool::new(false);
    let other_ids = vec![3, 1, 25, 100, 783];
    let fresh =
        CpuGenerator::load(&dir, 64, Fp16)?
            .generate_ids(other_ids.clone(), 4, &cancel, |_| Ok(()))?;
    let mut worker = CpuGenerator::load(&dir, 64, Fp16)?;
    let mut run = |ids| worker.generate_ids(ids, 4, &cancel, |_| Ok(()));
    let first = run(vec![1, 10, 42])?;
    let other = run(other_ids)?;
    assert_ne!(first.request.output(), other.request.output());
    assert_eq!(fresh.request.output(), other.request.output());
    assert_eq!(fresh.finish, other.finish);
    let replay = run(vec![1, 10, 42])?;
    assert_eq!(first.request.output(), replay.request.output());
    assert_eq!(first.request.valid_kv(), replay.request.valid_kv());
    assert_eq!(first.finish, replay.finish);
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase8_smol_streaming_consistency() -> Result<(), Box<dyn Error>> {
    let (dir, case) = smol::case();
    let mut worker = CpuGenerator::load(&dir, 64, Fp16)?;
    let mut text = String::new();
    let mut chunks = 0;
    let result = worker.generate(
        &[Message::User(case.prompt)],
        12,
        &AtomicBool::new(false),
        |part| {
            chunks += 1;
            text.push_str(part);
            Ok(())
        },
    )?;
    assert_eq!(result.request.output(), case.ids);
    assert!(chunks > 1, "expected incremental output");
    assert_eq!(text, case.text);
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase8_portable_smol() -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join("SmolLM2");
    let mut model = CpuModel::load(&dir, 16, Fp16)?;
    let logits = model.forward(&[1, 10, 42])?;
    assert_eq!(logits.len(), 49152);
    assert!(logits.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase9_portable_smol_kv() -> Result<(), Box<dyn Error>> {
    check_kv_reset("SmolLM2", KvPrecision::Int8, 8192)
}

#[test]
#[ignore = "requires the pinned Qwen 0.5B snapshot and balanced KV profile"]
fn phase9_balanced_cpu() -> Result<(), Box<dyn Error>> {
    check_kv_reset("0.5B", KvPrecision::Int8Balanced, 16)
}

fn check_kv_reset(size: &str, kv: KvPrecision, context: usize) -> Result<(), Box<dyn Error>> {
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
    let ids = [1, 10, 42, 102, 783];
    let reference = CpuModel::load(&dir, 16, Fp16)?.forward(&ids)?.to_vec();
    let mut compressed = CpuModel::load_with_kv(&dir, context, Fp16, kv)?;
    let logits = compressed.forward(&ids)?.to_vec();
    assert_eq!(logits.len(), reference.len());
    let error: f64 = logits
        .iter()
        .zip(&reference)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum();
    let energy: f64 = reference.iter().map(|&x| f64::from(x).powi(2)).sum();
    let relative = (error / energy).sqrt();
    println!("{size} {kv} KV relative logit L2 {relative:.7}");
    assert!(relative > 0. && relative < 0.05, "relative L2 {relative}");
    // A stale row can give the right answer for A on both sides of A-B-A.
    let other = [3, 1];
    let reused = compressed.forward(&other)?.to_vec();
    assert!(compressed.forward(&ids)? == logits, "replay logits changed");
    drop(compressed);
    let mut fresh = CpuModel::load_with_kv(&dir, context, Fp16, kv)?;
    assert!(
        fresh.forward(&other)? == reused,
        "stale KV in second request"
    );
    Ok(())
}
