//! Offline differential tests for the two F16 conversions pinned in tools/bench.
use super::*;
use crate::{
    generation::{self, Finish},
    model::{Checkpoint, Message, Tokenizer, hex},
    request::Request,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, io::Read};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(feature = "cuda")]
mod workload;

const PINS: [(&str, &str); 2] = [
    (
        "0.5B",
        "8f60a482cd849947171b4233e9713de650e65b4819cf1da2e4a03e364d4cd7e5",
    ),
    (
        "3B",
        "3a6dd20ffb262948cfe7347836fee0055fd1f8363a93c5d9165252d82e9c20be",
    ),
];

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
    greedy: Vec<u32>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    decoded: String,
}

fn inputs(size: &str, expected: &str) -> Result<(PathBuf, PathBuf, Reference)> {
    println!("GGUF_INPUT {size}");
    let dir = PathBuf::from(env::var("VULK_MODELS")?).join(size);
    let root = PathBuf::from(env::var("VULK_GGUF")?).join(size);
    let path = root.join(format!("{size}.gguf"));
    assert_eq!(fs::read_dir(&root)?.count(), 1, "expected an isolated GGUF");
    let mut digest = Sha256::new();
    let mut file = File::open(&path)?;
    let mut chunk = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        digest.update(&chunk[..n]);
    }
    assert_eq!(hex(&digest.finalize()), expected);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/reference")
        .join(format!("{size}.json"));
    let reference: Reference = serde_json::from_slice(&fs::read(fixture)?)?;
    assert_eq!(reference.cases.len(), 5);
    assert_eq!(reference.cases[0].ids.len(), 42);
    assert_eq!(reference.greedy, [21, 151645]);
    Ok((dir, path, reference))
}

fn compare_fp16(size: &str, name: &str, expected: &[half::f16], actual: &[half::f16]) {
    assert_eq!(expected.len(), actual.len(), "{size} {name}");
    if let Some(i) = expected
        .iter()
        .zip(actual)
        .position(|(x, y)| x.to_bits() != y.to_bits())
    {
        let (a, b) = (expected[i], actual[i]);
        panic!("{size} {name}[{i}] expected {a} got {b}");
    }
}

fn tokenizer_cases(left: &Tokenizer, right: &Tokenizer) -> Result<()> {
    let pieces = [
        "\r\n",
        "  ",
        "\t",
        "\0",
        "a",
        "e\u{301}",
        "12.34",
        "🙂",
        "東京",
        "हिंदी",
        "\u{200d}",
        "العربية",
        "don't",
        "<|im_start|>",
        "<tool_call>",
        "[PAD151935]",
    ];
    for a in pieces {
        for b in pieces {
            let text = format!("{a}{b}{a}");
            let ids = left.encode(&text)?;
            assert_eq!(right.encode(&text)?, ids);
            assert!(left.decode(&ids)? == right.decode(&ids)?);
            let (mut x, mut y) = (left.stream(), right.stream());
            for id in ids {
                assert!(
                    x.step(&[id]).map_err(Error::Tokenizer)?
                        == y.step(&[id]).map_err(Error::Tokenizer)?
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires VULK_MODELS and VULK_GGUF with both pinned models"]
fn gguf_offline_parity() -> Result<()> {
    for (size, hash) in PINS {
        let (dir, path, reference) = inputs(size, hash)?;
        let a = Config::load(&dir)?;
        let b = Config::load(&path)?;
        assert!(!a.is_gguf() && b.is_gguf());
        assert_eq!(a.0.max_position_embeddings, b.0.max_position_embeddings);
        assert_eq!(a.rms_norm_eps(), b.rms_norm_eps());
        assert_eq!(a.rope_theta(), b.rope_theta());
        assert_eq!(a.head_dim(), b.head_dim());
        assert_eq!(a.num_attention_heads(), b.num_attention_heads());
        assert_eq!(a.num_key_value_heads(), b.num_key_value_heads());
        let left = Tokenizer::load(&dir, &a)?;
        let right = Tokenizer::load(&path, &b)?;
        tokenizer_cases(&left, &right)?;
        let mask = right.legal_ids(b.vocab_size());
        assert!(mask == left.legal_ids(a.vocab_size()), "{size} legal IDs");
        assert!(mask[..151665].iter().all(|&id| id == 1));
        assert!(mask[151665..].iter().all(|&id| id == 0));
        for id in 0..b.vocab_size() as u32 {
            assert!(left.0.id_to_token(id) == right.0.id_to_token(id), "ID {id}");
        }
        let stops = generation::model_stops(&path, &b, &mask)?;
        assert_eq!(stops, generation::model_stops(&dir, &a, &mask)?);
        assert_eq!(stops, [151645, 151643]);
        for &id in &stops {
            let request = Request::new(1, vec![21], 0)?;
            let (finish, text) = generation::stage(
                &right,
                &stops,
                2,
                &request,
                &mut right.stream(),
                Some(id),
                (&[], 0),
            )?;
            assert_eq!(finish, Some(Finish::Eos));
            assert!(text.is_empty());
        }
        let chat = [Message::User("नमस्ते 世界 🌍 e\u{301}".into())];
        let rendered = left.render_chat(&chat)?;
        assert_eq!(right.render_chat(&chat)?, rendered);
        for case in reference.cases {
            assert_eq!(right.encode(&case.text)?, case.ids);
            assert_eq!(right.decode(&case.ids)?, case.decoded);
        }
        for text in [
            rendered.as_str(),
            "",
            " \r\n\t  \n",
            "a  b\n\t",
            "👩‍💻 e\u{301} é",
            "<|im_start|><|im_end|><|endoftext|>",
            "<tool_call><|fim_prefix|></tool_call>[PAD151935]",
        ] {
            let ids = left.encode(text)?;
            assert_eq!(right.encode(text)?, ids);
            assert_eq!(right.decode(&ids)?, left.decode(&ids)?);
            let (mut x, mut y) = (left.stream(), right.stream());
            for id in ids {
                assert_eq!(
                    x.step(&[id]).map_err(Error::Tokenizer)?,
                    y.step(&[id]).map_err(Error::Tokenizer)?
                );
            }
        }
        let mut baseline = Checkpoint::open(&dir, &a)?;
        let mut candidate = Checkpoint::open(&path, &b)?;
        assert_eq!(candidate.weight_bytes(), baseline.weight_bytes());
        assert!(candidate.names().eq(baseline.names()));
        let names: Vec<_> = baseline.names().map(str::to_owned).collect();
        assert_eq!(names.len(), 2 + 12 * b.layers());
        for name in &names {
            let expected = baseline.load(name)?;
            let actual = candidate.load(name)?;
            compare_fp16(size, name, &expected, &actual);
        }
        println!("GGUF_OK gguf_offline_parity {size} tensors={}", names.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires VULK_MODELS and VULK_GGUF with both pinned models"]
fn gguf_cpu_parity() -> Result<()> {
    use crate::{cpu::CpuModel, model::WeightPrecision};

    for (size, hash) in PINS {
        let (dir, path, reference) = inputs(size, hash)?;
        let run = |path: &Path| -> Result<_> {
            let mut model = CpuModel::load(path, 16, WeightPrecision::Fp16)?;
            let row = model.forward(&reference.cases[0].ids[..2])?;
            assert_eq!(row.len(), tokenizer::ROWS);
            assert!(row.iter().all(|x| x.is_finite()));
            Ok(row.to_vec())
        };
        // Each call drops its model before the other checkpoint is loaded.
        let expected = run(&dir)?;
        let actual = run(&path)?;
        if let Some(i) = expected
            .iter()
            .zip(&actual)
            .position(|(x, y)| x.to_bits() != y.to_bits())
        {
            panic!("{size} CPU logits differ at {i}");
        }
        println!("GGUF_OK gguf_cpu_parity {size} logits={}", actual.len());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_completion(ids: &[u32], finish: Finish, limit: usize) {
    assert!((1..=limit).contains(&ids.len()));
    let stop = |id: &u32| matches!(*id, tokenizer::EOS | tokenizer::BOS);
    assert!(!ids[..ids.len() - 1].iter().any(stop));
    if stop(ids.last().unwrap()) {
        assert_eq!(finish, Finish::Eos);
    } else {
        assert_eq!(finish, Finish::Length);
        assert_eq!(ids.len(), limit);
    }
}

#[cfg(feature = "server")]
#[test]
#[ignore = "requires a T4, VULK_MODELS and VULK_GGUF"]
fn gguf_serving_parity() -> Result<()> {
    use crate::{
        distributed::{Placement, PlacementPlan},
        engine::{Deployment, EngineConfig, ExecutionOptions, Routing, SpeculationConfig},
    };
    use std::time::Duration;

    let cfg = EngineConfig {
        max_active: 1,
        pages: Some(256),
        ..EngineConfig::default()
    };
    for (size, hash) in PINS {
        let (dir, path, reference) = inputs(size, hash)?;
        let run = |path: &Path| -> Result<_> {
            let plan = PlacementPlan::new(
                path,
                cfg,
                ExecutionOptions::optimized(),
                SpeculationConfig::Off,
                Placement::default(),
            )?;
            let deployment = Deployment::launch(plan, Routing::RoundRobin)?;
            let client = deployment.client();
            assert!(client.submit_ids(vec![151935], 1).is_err());
            let mut answers = Vec::new();
            let ids = &reference.cases[0].ids;
            let chat = [Message::User("What is 2 + 2?".to_owned())];
            for i in 0..4 {
                let response = match i {
                    0 => client.submit_ids(ids.clone(), 8)?,
                    1 => client.submit(&chat, 8)?,
                    2 => client.submit_ids(ids.iter().copied().cycle().take(4093).collect(), 3)?,
                    _ => client.submit_ids_with(
                        ids.iter().copied().cycle().take(4093).collect(),
                        workload::fixed(3),
                        None,
                    )?,
                };
                let got = response.result.recv_timeout(Duration::from_secs(120))??;
                let text: String = response.text.try_iter().collect();
                check_completion(got.request.output(), got.finish, if i >= 2 { 3 } else { 8 });
                if i == 3 {
                    assert_eq!(got.finish, Finish::Length);
                }
                answers.push((got.request.output().to_vec(), got.finish, text));
            }
            deployment.join()?;
            assert_eq!(answers[0].0, reference.greedy);
            assert_eq!(answers[0].1, Finish::Eos);
            Ok(answers)
        };
        let expected = run(&dir)?;
        let actual = run(&path)?;
        assert!(expected == actual, "{size} serving mismatch");
        for (i, (ids, finish, _)) in actual.iter().enumerate() {
            println!("GGUF_IDS serving {size} {i} {finish:?} {ids:?}");
        }
        println!("GGUF_OK gguf_serving_parity {size}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a T4, VULK_MODELS and VULK_GGUF"]
fn gguf_cuda_parity() -> Result<()> {
    use crate::{cuda::Cuda, generation::Generator, model::Qwen2};
    use std::sync::atomic::AtomicBool;

    let gpu = Cuda::new(0)?;
    let cancel = AtomicBool::new(false);
    for (size, hash) in PINS {
        let (dir, path, reference) = inputs(size, hash)?;
        let short = &reference.cases[0].ids;
        let long: Vec<_> = short.iter().copied().cycle().take(4093).collect();
        let run = |path: &Path| -> Result<_> {
            let mut model = Qwen2::open(&gpu, path, Config::load(path)?, Some(4096))?;
            let mut rows = Vec::new();
            for prompt in [short, &long] {
                let step = model.step_capacity();
                for (i, chunk) in prompt.chunks(step).enumerate() {
                    let start = i * step;
                    let last = start + chunk.len() == prompt.len();
                    let scores = model.append(chunk, start, last)?;
                    assert_eq!(scores.is_some(), last);
                    if let Some(logits) = scores {
                        let row = gpu.stream().clone_dtoh(logits)?;
                        gpu.stream().synchronize()?;
                        assert_eq!(row.len(), tokenizer::ROWS);
                        assert!(row.iter().all(|v| v.is_finite()));
                        rows.push(row);
                    }
                }
            }
            // The pinned long prompt produces EOS immediately. Also compare
            // two subsequent teacher-forced decode rows in that same window.
            for (start, token) in [(4093, 21), (4094, 22)] {
                let logits = model.append(&[token], start, true)?.unwrap();
                let row = gpu.stream().clone_dtoh(logits)?;
                gpu.stream().synchronize()?;
                assert_eq!(row.len(), tokenizer::ROWS);
                assert!(row.iter().all(|v| v.is_finite()));
                rows.push(row);
            }
            assert_eq!(rows.len(), 4);
            drop(model);
            let mut generator = Generator::load(&gpu, path, 4096)?;
            let mut generations = Vec::new();
            for (prompt, limit) in [(short, 8), (&long, 3)] {
                let mut text = String::new();
                let got = generator.generate_ids(prompt.to_vec(), limit, &cancel, |chunk| {
                    text.push_str(chunk);
                    Ok(())
                })?;
                check_completion(got.request.output(), got.finish, limit);
                generations.push((got.request.output().to_vec(), got.finish, text));
            }
            assert_eq!(generations[0].0, reference.greedy);
            assert_eq!(generations[0].1, Finish::Eos);
            Ok((rows, generations))
        };
        let (baseline, expected) = run(&dir)?;
        let (candidate, actual) = run(&path)?;
        for (i, (left, right)) in baseline.iter().zip(&candidate).enumerate() {
            compare_fp16(size, &format!("logits[{i}]"), left, right);
        }
        assert!(expected == actual, "{size} generation mismatch");
        for (i, (ids, finish, _)) in actual.iter().enumerate() {
            println!("GGUF_IDS cuda {size} {i} {finish:?} {ids:?}");
        }
        println!("GGUF_OK gguf_cuda_parity {size}");
    }
    Ok(())
}
