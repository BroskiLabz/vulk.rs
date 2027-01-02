use super::*;
use crate::model::{Checkpoint, KvPrecision, WeightPrecision};

fn string(buf: &mut Vec<u8>, value: &str) {
    buf.extend((value.len() as u64).to_le_bytes());
    buf.extend(value.as_bytes());
}

fn prefix(keys: u64) -> Vec<u8> {
    let mut buf = b"GGUF".to_vec();
    buf.extend(3u32.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    buf.extend(keys.to_le_bytes());
    buf
}

fn index() -> Vec<u8> {
    let mut buf = prefix(0);
    string(&mut buf, "x");
    buf.extend(1u32.to_le_bytes());
    buf.extend(3u64.to_le_bytes());
    buf.extend(0u32.to_le_bytes());
    buf.extend(0u64.to_le_bytes());
    string(&mut buf, "y");
    buf.extend(2u32.to_le_bytes());
    buf.extend(3u64.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    buf.extend(1u32.to_le_bytes());
    buf.extend(32u64.to_le_bytes());
    assert_eq!(buf.len(), 98);
    buf.resize(192, 0);
    buf
}

fn read(buf: &[u8]) -> Result<reader::Header, Error> {
    reader::read(buf, buf.len() as u64)
}

#[test]
fn gguf_offsets_report_both_tensors_and_truncation() {
    let mut data = index();
    assert!(matches!(
        read(&data[..171]),
        Err(Error::Weights(s)) if s.contains("y at 128+32") && s.contains("size 171")
    ));
    data[90..98].fill(0);
    assert!(matches!(
        read(&data),
        Err(Error::Weights(s)) if s.contains("x and y overlap at byte 128")
    ));
}

#[test]
fn gguf_rejects_impossible_counts_before_parsing_names() {
    let mut data = index();
    for at in [8, 16] {
        data[at..at + 8].copy_from_slice(&512u64.to_le_bytes());
        assert!(matches!(
            read(&data),
            Err(Error::Config("GGUF counts exceed remaining header bytes"))
        ));
        data = index();
    }
}

#[test]
fn gguf_metadata_errors_name_the_table() {
    let mut buf = prefix(1);
    string(&mut buf, "tokenizer.ggml.tokens");
    buf.extend(9u32.to_le_bytes());
    buf.extend(8u32.to_le_bytes());
    buf.extend(160_001u64.to_le_bytes());
    buf.extend_from_slice(&index()[24..]);
    assert!(matches!(
        read(&buf),
        Err(Error::Weights(s)) if s.contains("tokenizer.ggml.tokens")
    ));
}

proptest::proptest! {
    #[test]
    fn gguf_span_properties(
        count in 0u64..40,
        relative in 0u64..128,
        length in 98usize..=192,
    ) {
        // Independent byte arithmetic on the two-descriptor fixture.
        let mut data = index();
        data[37..45].copy_from_slice(&count.to_le_bytes());
        data[90..98].copy_from_slice(&relative.to_le_bytes());
        let valid = count > 0 && relative.is_multiple_of(32)
            && count * 4 <= relative && 128 + relative + 12 <= length as u64;
        proptest::prop_assert_eq!(read(&data[..length]).is_ok(), valid);
    }

    #[test]
    fn gguf_corrupted_descriptors_never_escape_bounds(
        at in 0usize..98,
        value in proptest::prelude::any::<u8>(),
    ) {
        let mut data = index();
        data[at] = value;
        if let Ok(header) = read(&data) {
            for t in header.tensors.values() {
                let width = if matches!(t.kind, Kind::F32) { 4 } else { 2 };
                proptest::prop_assert!(t.offset >= 98 && t.offset.is_multiple_of(32));
                proptest::prop_assert!(t.offset + width * t.elements as u64 <= 192);
            }
        }
    }
}

#[test]
fn gguf_relative_offsets_and_bounds() {
    let buf = index();
    let index = read(&buf).unwrap();
    let x = &index.tensors["x"];
    let y = &index.tensors["y"];
    assert_eq!((x.offset, x.elements), (128, 3));
    assert_eq!((y.offset, y.elements), (160, 6));
    assert_eq!(y.shape, [2, 3]);
    assert!(matches!((x.kind, y.kind), (Kind::F32, Kind::F16)));
    assert!(read(&buf[..172]).is_ok());
    for n in 0..172 {
        assert!(read(&buf[..n]).is_err(), "accepted {n} bytes");
    }
    for offset in [0, 1, 64, u64::MAX - 31] {
        let mut bad = buf.clone();
        bad[90..98].copy_from_slice(&offset.to_le_bytes());
        assert!(read(&bad).is_err(), "offset {offset}");
    }
    for (at, byte) in [(0, 0), (4, 2), (65, b'x'), (66, 0), (70, 0), (86, 8)] {
        let mut bad = buf.clone();
        bad[at] = byte;
        assert!(read(&bad).is_err(), "accepted mutation at {at}");
    }
    for byte in [0, b'\n', 0x1b, 0xff] {
        let mut bad = buf.clone();
        bad[32] = byte;
        assert!(read(&bad).is_err());
    }
    for at in [8, 16, 24, 70] {
        let mut bad = buf.clone();
        bad[at..at + 8].fill(255);
        assert!(read(&bad).is_err());
    }
}

#[test]
fn gguf_untrusted_metadata() {
    for (key, tag, value) in [
        ("general.alignment", 4u32, 0u32),
        ("general.alignment", 4, 7),
        ("metadata\nkey", 4, 1),
        ("metadata\0key", 4, 1),
        ("split.count", 4, 2),
        ("tag", 9, 9),
        ("tag", 9, 8),
        ("tag", 7, 2),
        ("tag", 42, 0),
    ] {
        let mut buf = prefix(1);
        string(&mut buf, key);
        buf.extend(tag.to_le_bytes());
        if tag == 7 {
            buf.push(value as u8);
        } else {
            buf.extend(value.to_le_bytes());
        }
        if tag == 9 {
            buf.extend(u64::MAX.to_le_bytes());
        }
        buf.extend_from_slice(&index()[24..]);
        buf.resize(512, 0);
        assert!(read(&buf).is_err());
    }
    let mut buf = prefix(2);
    for _ in 0..2 {
        string(&mut buf, "general.alignment");
        buf.extend(4u32.to_le_bytes());
        buf.extend(32u32.to_le_bytes());
    }
    buf.extend_from_slice(&index()[24..]);
    buf.resize(512, 0);
    assert!(read(&buf).is_err());
}

#[test]
fn gguf_metadata_preserves_table_order_and_alignment() {
    let mut buf = prefix(3);
    string(&mut buf, "general.alignment");
    buf.extend(4u32.to_le_bytes());
    buf.extend(16u32.to_le_bytes());
    string(&mut buf, "tokenizer.ggml.tokens");
    buf.extend(9u32.to_le_bytes());
    buf.extend(8u32.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    string(&mut buf, "z");
    string(&mut buf, "a");
    string(&mut buf, "tokenizer.ggml.token_type");
    buf.extend(9u32.to_le_bytes());
    buf.extend(5u32.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    buf.extend(1i32.to_le_bytes());
    buf.extend(5i32.to_le_bytes());
    buf.extend_from_slice(&index()[24..98]);
    let base = buf.len().next_multiple_of(16);
    buf.resize(base + 44, 0);
    let header = read(&buf).unwrap();
    assert_eq!(header.tensors["x"].offset, base as u64);
    assert_eq!(
        header.metadata["tokenizer.ggml.tokens"],
        Value::Strings(vec!["z".into(), "a".into()])
    );
    assert_eq!(
        header.metadata["tokenizer.ggml.token_type"],
        Value::Ints(vec![1, 5])
    );
}

fn profile(h: u32, layers: u32, heads: u32, ffn: u32) -> Metadata {
    let mut m = Metadata::from([
        ("general.architecture".into(), Value::Text("qwen2".into())),
        ("general.file_type".into(), Value::U32(1)),
        ("qwen2.embedding_length".into(), Value::U32(h)),
        ("qwen2.feed_forward_length".into(), Value::U32(ffn)),
        ("qwen2.block_count".into(), Value::U32(layers)),
        ("qwen2.attention.head_count".into(), Value::U32(heads)),
        ("qwen2.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen2.context_length".into(), Value::U32(32768)),
        ("qwen2.rope.freq_base".into(), Value::Float(1e6)),
    ]);
    m.insert(
        "qwen2.attention.layer_norm_rms_epsilon".into(),
        Value::Float(1e-6),
    );
    m
}

#[test]
fn qwen2_profile_rejects_unsupported_layouts() {
    for mut m in [profile(896, 24, 14, 4864), profile(2048, 36, 16, 11008)] {
        let p = parameters(&m).unwrap();
        assert_eq!(p.head_dim, Some(p.hidden_size / p.num_attention_heads));
        for (key, bad) in [
            ("general.type", Value::Text("adapter".into())),
            ("qwen2.attention.head_count_kv", Value::U32(1)),
            ("qwen2.rope.dimension_count", Value::U32(0)),
            ("qwen2.context_length", Value::U32(32769)),
            ("qwen2.rope.freq_base", Value::Float(f32::NAN)),
            ("qwen2.attention.sliding_window", Value::U32(256)),
            ("qwen2.rope.scaling.type", Value::Text("linear".into())),
        ] {
            let previous = m.insert(key.into(), bad);
            assert!(parameters(&m).is_err(), "accepted {key}");
            m.remove(key);
            if let Some(value) = previous {
                m.insert(key.into(), value);
            }
        }
    }
    assert!(canonical("output.weight").is_none());
    assert_eq!(
        canonical("blk.23.attn_k.weight").unwrap(),
        "model.layers.23.self_attn.k_proj.weight"
    );
}

#[test]
fn complete_qwen2_inventories_require_exact_rows_and_biases() {
    for metadata in [profile(896, 24, 14, 4864), profile(2048, 36, 16, 11008)] {
        let p = parameters(&metadata).unwrap();
        let h = p.hidden_size;
        let kv = p.head_dim.unwrap() * 2;
        let f = p.intermediate_size;
        let tensor = |shape: Vec<usize>| Tensor {
            elements: shape.iter().product(),
            kind: if shape.len() == 1 {
                Kind::F32
            } else {
                Kind::F16
            },
            shape,
            offset: 0,
        };
        let inventory = || {
            let mut map = BTreeMap::from([
                ("token_embd.weight".into(), tensor(vec![p.vocab_size, h])),
                ("output_norm.weight".into(), tensor(vec![h])),
            ]);
            for layer in 0..p.num_hidden_layers {
                for (name, dims) in [
                    ("attn_norm.weight", vec![h]),
                    ("ffn_norm.weight", vec![h]),
                    ("attn_q.weight", vec![h, h]),
                    ("attn_q.bias", vec![h]),
                    ("attn_k.weight", vec![kv, h]),
                    ("attn_k.bias", vec![kv]),
                    ("attn_v.weight", vec![kv, h]),
                    ("attn_v.bias", vec![kv]),
                    ("attn_output.weight", vec![h, h]),
                    ("ffn_gate.weight", vec![f, h]),
                    ("ffn_up.weight", vec![f, h]),
                    ("ffn_down.weight", vec![h, f]),
                ] {
                    map.insert(format!("blk.{layer}.{name}"), tensor(dims));
                }
            }
            map
        };
        let good = super::index(inventory(), &p).unwrap();
        assert_eq!(good.len(), 12 * p.num_hidden_layers + 2);
        assert_eq!(
            good["model.layers.0.self_attn.k_proj.weight"].shape,
            [kv, h]
        );
        let mut bad = inventory();
        bad.remove("blk.0.attn_v.bias");
        assert!(super::index(bad, &p).is_err());
        for (key, shape) in [
            ("blk.0.attn_k.weight", vec![h, kv]),
            ("blk.0.ffn_down.weight", vec![f, h]),
            ("blk.0.attn_q.bias", vec![kv]),
            ("output.weight", vec![p.vocab_size, h]),
        ] {
            let mut bad = inventory();
            bad.insert(key.into(), tensor(shape));
            assert!(super::index(bad, &p).is_err(), "accepted {key}");
        }
        for invalid in ["blk.00.attn_k.bias", "blk.36.attn_k.bias"] {
            let mut bad = inventory();
            let bias = bad.remove("blk.0.attn_k.bias").unwrap();
            bad.insert(invalid.to_owned(), bias);
            assert!(super::index(bad, &p).is_err());
        }
    }
}

// Exercise the actual indexed loader without admitting small synthetic models
// through the public architecture or tokenizer checks.
#[test]
fn gguf_non_square_rows_and_finite_conversion() -> Result<(), Box<dyn std::error::Error>> {
    use half::f16;
    let path = std::env::temp_dir().join(format!("vulk-gguf-{}.bin", std::process::id()));
    let mut data = index();
    for (i, value) in [-0.0f32, 1.5, -2.0].into_iter().enumerate() {
        data[128 + i * 4..132 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    for i in 0..6 {
        data[160 + i * 2..162 + i * 2].copy_from_slice(&f16::from_f32(i as f32).to_le_bytes());
    }
    fs::write(&path, &data)?;
    let mut tensors = read(&data)?.tensors;
    let norm = tensors.remove("x").unwrap();
    let embedding = tensors.remove("y").unwrap();
    let mut config = Config::parse(include_bytes!("../../../tests/fixtures/0.5B.json"))?;
    config.0.hidden_size = 3;
    config.0.vocab_size = 2;
    let tokenizer = tokenizers::from_str(
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"decoder":{"type":"ByteLevel"}}"#,
    )
    .map_err(Error::Tokenizer)?;
    config.2 = Origin::Gguf(Arc::new(Source {
        path: path.clone(),
        file: Arc::new(Mutex::new(File::open(&path)?)),
        tokenizer: Arc::new(tokenizer),
        tensors: BTreeMap::from([
            ("model.norm.weight".into(), norm),
            ("model.embed_tokens.weight".into(), embedding),
        ]),
    }));
    let mut checkpoint = Checkpoint::open(&path, &config)?;
    let other = path.with_extension("other");
    assert!(Checkpoint::open(&other, &config).is_err());
    assert!(crate::model::Tokenizer::load(&other, &config).is_err());
    assert_eq!(checkpoint.weight_bytes(), 18);
    let embed = checkpoint.load("model.embed_tokens.weight")?;
    assert_eq!(embed[3].to_f32(), 3.);
    let norm = checkpoint.load("model.norm.weight")?;
    assert_eq!(norm[0].to_bits(), 0x8000);
    assert_eq!(norm[1..], [f16::from_f32(1.5), f16::from_f32(-2.)]);
    for value in [f32::NAN, f32::INFINITY, 65536.] {
        data[128..132].copy_from_slice(&value.to_le_bytes());
        fs::write(&path, &data)?;
        assert!(checkpoint.load("model.norm.weight").is_err());
    }
    data[160..162].copy_from_slice(&f16::NAN.to_le_bytes());
    fs::write(&path, &data)?;
    assert!(checkpoint.load("model.embed_tokens.weight").is_err());
    fs::write(&path, &data[..171])?;
    assert!(matches!(
        checkpoint.load("model.embed_tokens.weight"),
        Err(Error::Weights(s)) if s.contains("reading model.embed_tokens.weight")
    ));
    assert!(
        config
            .check_storage(WeightPrecision::Int8, KvPrecision::Fp16)
            .is_err()
    );
    assert!(
        config
            .check_storage(WeightPrecision::Fp16, KvPrecision::Int8)
            .is_err()
    );
    #[cfg(feature = "cuda")]
    {
        use crate::engine::{ExecutionOptions, SpeculationConfig};
        let options = ExecutionOptions::optimized();
        let off = SpeculationConfig::Off;
        assert!(off.check_target(&config, options, true).is_ok());
        assert!(off.check_target(&config, options, false).is_err());
        let history = SpeculationConfig::History { width: 1 };
        assert!(history.check_target(&config, options, true).is_err());
    }
    drop(checkpoint);
    drop(config);
    fs::remove_file(path)?;
    Ok(())
}
