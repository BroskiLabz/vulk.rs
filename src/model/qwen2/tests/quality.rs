//! Teacher-forced evaluation on the same packed decoder used by speculative verification.
use super::*;
use crate::{
    batch::Batch,
    model::{KvPrecision, cache::BLOCK},
};

#[test]
fn scoring_checks_labels_and_low_margin_disagreements() {
    let scores = |x: &[f32]| x.iter().copied().map(f16::from_f32).collect::<Vec<_>>();
    let a = scores(&[1000., 999.5, -1000.]);
    let mut stats = Stats::default();
    stats.add(&a, &a, 0).unwrap();
    assert!((stats.loss[0] - (1.0 + (-0.5_f64).exp()).ln()).abs() < 1e-10);
    assert_eq!(stats.summary().unwrap()["top1"], 1.);
    stats.add(&a, &scores(&[999.5, 1000., -1000.]), 0).unwrap();
    assert_eq!(stats.summary().unwrap()["top1"], 0.5);
    assert!(
        (stats.summary().unwrap()["relative_increase"]
            .as_f64()
            .unwrap()
            - 0.25_f64.exp_m1())
        .abs()
            < 1e-10
    );
    assert!(stats.add(&a, &a, 3).is_err());
    assert!(stats.add(&a, &scores(&[0., f32::NAN, 1.]), 0).is_err());
    assert!(Stats::default().summary().is_err());
}

#[test]
#[ignore = "requires CUDA"]
fn phase91_score_reduction() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let a: Vec<_> = (0..3 * 517)
        .map(|i| f16::from_f32((i % 37) as f32 - 14.))
        .collect();
    let mut b = a.clone();
    b[517 + 36] = f16::ZERO; // Tie now goes to a later ID.
    b[1034] = f16::from_f32(1000.);
    let x = stream.clone_htod(&a)?;
    let y = stream.clone_htod(&b)?;
    let labels = [0, 13, 516];
    let scores = gpu.quality_rows(x.as_view(), y.as_view(), &labels, 517)?;
    for (i, row) in scores.iter().enumerate() {
        let mut cpu = Stats::default();
        let span = i * 517..(i + 1) * 517;
        cpu.add(&a[span.clone()], &b[span], labels[i] as usize)?;
        let expected = [
            cpu.loss[0],
            cpu.loss[1],
            cpu.same as f64,
            cpu.cosine,
            cpu.kl,
        ];
        for (&got, want) in row.iter().zip(expected) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
    }
    assert!(
        gpu.quality_rows(x.as_view(), y.as_view(), &[517, 0, 0], 517)
            .is_err()
    );
    assert!(
        gpu.quality_rows(x.as_view(), y.as_view(), &[1], 517)
            .is_err()
    );
    b[89] = f16::NAN;
    let bad = stream.clone_htod(&b)?;
    assert!(
        gpu.quality_rows(x.as_view(), bad.as_view(), &labels, 517)
            .is_err()
    );
    Ok(())
}

#[derive(Default)]
struct Stats {
    rows: usize,
    loss: [f64; 2],
    same: usize,
    cosine: f64,
    kl: f64,
}

impl Stats {
    fn add(&mut self, a: &[f16], b: &[f16], label: usize) -> Result<(), &'static str> {
        if label >= a.len() || a.len() != b.len() {
            return Err("invalid vocabulary row");
        }
        let (i, j) = (common::top(a), common::top(b));
        let (ma, mb) = (a[i].to_f64(), b[j].to_f64());
        let (mut aa, mut ab, mut bb, mut z, mut w, mut kl) = (0., 0., 0., 0., 0., 0.);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x.to_f64(), y.to_f64());
            aa += x * x;
            ab += x * y;
            bb += y * y;
            let (px, py) = (x - ma, y - mb);
            let e = px.exp();
            z += e;
            w += py.exp();
            kl += e * (px - py);
        }
        let cos = ab / (aa * bb).sqrt();
        if !cos.is_finite() || !z.is_finite() || !w.is_finite() {
            return Err("invalid score");
        }
        self.rows += 1;
        self.same += usize::from(i == j);
        self.loss[0] += ma - a[label].to_f64() + z.ln();
        self.loss[1] += mb - b[label].to_f64() + w.ln();
        self.kl += kl / z + w.ln() - z.ln();
        self.cosine += cos;
        Ok(())
    }
    fn summary(&self) -> Result<serde_json::Value, &'static str> {
        let n = self.rows as f64;
        let [a, b] = self.loss.map(|s| s / n);
        let increase = (b - a).exp_m1();
        if !increase.is_finite() || !a.exp().is_finite() || !b.exp().is_finite() {
            return Err("invalid perplexity");
        }
        Ok(
            serde_json::json!({"tokens":self.rows,"top1":self.same as f64/n,"relative_increase":increase,
           "fp16_perplexity":a.exp(),"perplexity":b.exp(),"cosine":self.cosine/n,"kl":self.kl/n}),
        )
    }
}

#[test]
#[ignore = "requires T4, frozen token splits and two resident model copies"]
fn phase9_runtime_quality() -> Result<(), Box<dyn Error>> {
    runtime_quality(
        std::env::var("VULK_WEIGHT_PRECISION")?.parse()?,
        std::env::var("VULK_KV_PRECISION")?.parse()?,
        QualityCheck::Precision,
    )
}

#[test]
#[ignore = "T4 comparison with the Phase 9.1 attention path on frozen token splits"]
fn phase9_long_attention_quality() -> Result<(), Box<dyn Error>> {
    for chunk in [128, 256] {
        runtime_quality(
            WeightPrecision::Fp16,
            KvPrecision::Fp16,
            QualityCheck::Prefill(chunk),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "T4 comparison with Phase 9.1 decode on the frozen long documents"]
fn phase9_long_decode_quality() -> Result<(), Box<dyn Error>> {
    runtime_quality(
        WeightPrecision::Fp16,
        KvPrecision::Fp16,
        QualityCheck::Decode,
    )
}

#[test]
#[ignore = "T4, runtime_quality.py --extended and two resident FP16 models"]
fn phase9_extended_decode_windows() -> Result<(), Box<dyn Error>> {
    for start in [3968, 8192, 16384] {
        runtime_quality(
            WeightPrecision::Fp16,
            KvPrecision::Fp16,
            QualityCheck::Window(start),
        )?;
    }
    Ok(())
}

enum QualityCheck {
    Precision,
    Prefill(usize),
    Decode,
    Window(usize),
}

impl QualityCheck {
    fn limit(&self, tokens: usize) -> usize {
        self.windows()
            .last()
            .map_or(tokens - 1, |last| (last + 128).min(tokens - 1))
    }

    fn windows(&self) -> &[usize] {
        match self {
            Self::Decode => &[512, 2048],
            Self::Window(start) => std::slice::from_ref(start),
            _ => &[],
        }
    }
}

pub(super) fn mapped_page(page: usize, pages: usize) -> u32 {
    ((page * 17 + 7) % pages) as u32
}

#[test]
fn decode_windows_have_labels_and_no_page_aliases() {
    for (start, labels) in [(3968, 127), (8192, 128), (16384, 128)] {
        let positions: usize = start + 128;
        let tokens = positions + usize::from(start >= 8192);
        assert_eq!(QualityCheck::Window(start).limit(tokens) - start, labels);
        let pages = positions.div_ceil(BLOCK);
        assert_eq!(
            (0..pages)
                .map(|p| mapped_page(p, pages))
                .collect::<std::collections::HashSet<_>>()
                .len(),
            pages
        );
    }
}

fn runtime_quality(
    weight: WeightPrecision,
    kv: KvPrecision,
    check: QualityCheck,
) -> Result<(), Box<dyn Error>> {
    let size = std::env::var("VULK_LONG_MODEL")?;
    let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(&size);
    let root = PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let mut docs: std::collections::BTreeMap<String, Vec<Vec<u32>>> =
        serde_json::from_slice(&fs::read(root.join(format!("score-{size}.json")))?)?;
    assert_eq!(
        docs.keys().map(String::as_str).collect::<Vec<_>>(),
        ["dev", "heldout", "long", "original"]
    );
    let mut capacity = 4096;
    if let QualityCheck::Window(start @ (8192 | 16384)) = check {
        let windows: [Vec<u32>; 2] =
            serde_json::from_slice(&fs::read(root.join(format!("windows-{size}.json")))?)?;
        let [short, long] = windows;
        let tokens = if start == 8192 { short } else { long };
        capacity = start + 128;
        assert_eq!(tokens.len(), capacity + 1);
        docs.insert("long".into(), vec![tokens]);
    }
    let page_count = capacity.div_ceil(BLOCK);
    let gpu = Cuda::new(0)?;
    let cfg = Config::load(&dir)?;
    let vocab = cfg.vocab_size();
    let step = match check {
        QualityCheck::Prefill(chunk) => chunk,
        _ => 128,
    };
    let pool_pages = u32::try_from(page_count)?;
    let load = |precision, kv_precision| {
        Qwen2::pooled(
            &gpu,
            &dir,
            cfg.clone(),
            capacity,
            (1, step),
            Some(pool_pages),
            ExecutionOptions {
                precision,
                kv_precision,
                ..ExecutionOptions::optimized()
            },
        )
    };
    let (mut fp, _) = load(WeightPrecision::Fp16, KvPrecision::Fp16)?;
    let (mut candidate, _) = load(weight, kv)?;
    let attention = !matches!(check, QualityCheck::Precision);
    let windows = check.windows();
    let decode = !windows.is_empty();
    if attention {
        assert!(candidate.long_attention());
        fp.workspace.packed.as_mut().unwrap().plan.fast = false;
        println!("attention chunk {step}");
    }
    let mut misses = vec![];
    let mut batch = Batch::new(capacity);
    if let QualityCheck::Window(3968) = check {
        // Reuse the document KV and overwrite only the question suffix.
        type Question = (String, String, Vec<u32>, usize);
        let (prefix, questions): (Vec<u32>, Vec<Question>) =
            serde_json::from_slice(&fs::read(root.join(format!("retrieval-{size}.json")))?)?;
        assert_eq!(questions.len(), 60);
        let pages = |end: usize| (0..end.div_ceil(BLOCK)).map(|p| mapped_page(p, page_count));
        for (i, chunk) in prefix.chunks(step).enumerate() {
            let start = i * step;
            batch.clear();
            batch.push(chunk, start, pages(start + chunk.len()), false)?;
            assert!(fp.packed(&batch)?.is_none());
            assert!(candidate.packed(&batch)?.is_none());
        }
        for (region, items) in ["beginning", "middle", "end"]
            .iter()
            .zip(questions.chunks(20))
        {
            let mut correct = 0;
            for (location, tag, suffix, answer) in items {
                assert_eq!(location, region);
                assert_eq!(prefix.len() + suffix.len(), capacity);
                batch.clear();
                batch.push(suffix, prefix.len(), pages(capacity), true)?;
                let a = gpu.stream().clone_dtoh(&fp.packed(&batch)?.unwrap())?;
                let b = gpu
                    .stream()
                    .clone_dtoh(&candidate.packed(&batch)?.unwrap())?;
                gpu.stream().synchronize()?;
                assert_eq!(a.len(), vocab);
                assert_eq!(a, b, "retrieval drift at {tag}");
                let best = a.iter().copied().reduce(f16::max).unwrap();
                correct += usize::from(a.iter().position(|&x| x == best) == Some(*answer));
            }
            println!("retrieval {size} {region} {correct}/20");
        }
    }
    for (split, documents) in docs {
        if decode && split != "long" {
            continue;
        }
        let mut totals = Stats::default();
        for ids in documents {
            assert!((2..=capacity + 1).contains(&ids.len()));
            let limit = check.limit(ids.len());
            let mut observed = Vec::new();
            assert!((1..=capacity).contains(&limit));
            let mut start = 0;
            while start < limit {
                let single = windows.iter().any(|&pos| (pos..pos + 128).contains(&start));
                let end = (start + if single { 1 } else { step }).min(limit);
                batch.clear();
                let pages = (0..end.div_ceil(BLOCK)).map(|p| mapped_page(p, page_count));
                let chunk = &ids[start..end];
                if decode && !single {
                    batch.push(chunk, start, pages, false)?;
                    assert!(fp.packed(&batch)?.is_none());
                    let before = gpu.direct_tiles();
                    let flash_before = gpu.direct_flash();
                    let (mlp_before, mlp_fallback_before) = gpu.direct_mlp();
                    assert!(candidate.packed(&batch)?.is_none());
                    if matches!(check, QualityCheck::Window(3968)) {
                        // Only successful direct launches from this cold prefix count.
                        let after = gpu.direct_tiles();
                        let after_flash = gpu.direct_flash();
                        let (mlp_after, mlp_fallback_after) = gpu.direct_mlp();
                        let flash_launches = [
                            after_flash[0] - flash_before[0],
                            after_flash[1] - flash_before[1],
                        ];
                        let launches = [after[0] - before[0], after[1] - before[1]];
                        let mlp_launches =
                            [mlp_after[0] - mlp_before[0], mlp_after[1] - mlp_before[1]];
                        let mlp_fallback_delta = [
                            mlp_fallback_after[0] - mlp_fallback_before[0],
                            mlp_fallback_after[1] - mlp_fallback_before[1],
                        ];
                        let layers = candidate.layers();
                        let flash_mode = if size == "3B" && start >= 256 {
                            gpu.flash_mode()
                        } else {
                            None
                        };
                        let wide = size == "3B" && start >= 2048 && gpu.prefill_enabled();
                        let chunk2 = start == 128 && chunk.len() == 128 && gpu.chunk2_enabled();
                        let (expected, expected_flash) = match flash_mode {
                            Some(crate::cuda::Flash::Group4) => ([0, 0], [0, layers]),
                            Some(crate::cuda::Flash::Single) => ([0, 0], [layers, 0]),
                            None if chunk2 => ([layers, 0], [0, 0]),
                            None if start < 256 => ([0, 0], [0, 0]),
                            None if wide => ([0, layers], [0, 0]),
                            None => ([layers, 0], [0, 0]),
                        };
                        assert_eq!(launches, expected, "{size} chunk {start}");
                        assert_eq!(flash_launches, expected_flash, "{size} chunk {start}");
                        if start == 128 {
                            assert_eq!(
                                mlp_launches,
                                [0, 0],
                                "chunk 2 must not change MLP projection dispatch"
                            );
                            assert_eq!(
                                mlp_fallback_delta,
                                [0, 0],
                                "chunk 2 must not trigger MLP fallback"
                            );
                        }
                        if matches!(start, 128 | 1920 | 2048 | 3840) {
                            observed.push(start);
                        }
                        if matches!(start, 128 | 256 | 1920 | 2048 | 3840) {
                            println!(
                                "direct_tiles model={size} prompt=3968 start={start} regular={} wide={} flash={} flash4={} mlp_accepted={mlp_launches:?} mlp_fallback={mlp_fallback_delta:?}",
                                launches[0], launches[1], flash_launches[0], flash_launches[1]
                            );
                        }
                    }
                    start = end;
                    continue;
                }
                batch.verify(chunk, start, pages)?;
                // Hold GEMM shapes fixed to isolate attention from chunk-size drift.
                let a = fp.packed(&batch)?.ok_or("missing FP16 logits")?;
                let b = candidate
                    .packed(&batch)?
                    .ok_or("missing candidate logits")?;
                for (i, labels) in ids[start + 1..=end].chunks(128).enumerate() {
                    let offset = i * 128 * vocab;
                    let rows = offset..offset + labels.len() * vocab;
                    for [loss, actual, same, cos, kl] in
                        gpu.quality_rows(a.slice(rows.clone()), b.slice(rows), labels, vocab)?
                    {
                        totals.rows += 1;
                        totals.loss[0] += loss;
                        totals.loss[1] += actual;
                        totals.same += same as usize;
                        totals.cosine += cos;
                        totals.kl += kl;
                    }
                }
                start = end;
            }
            if matches!(check, QualityCheck::Window(3968)) {
                assert_eq!(observed, [128, 1920, 2048, 3840]);
            }
        }
        assert_eq!(
            totals.rows,
            match split.as_str() {
                "heldout" => 51150,
                "long" if decode => match check {
                    QualityCheck::Window(3968) => 4 * 127,
                    QualityCheck::Window(_) => 128,
                    _ => 4 * 2 * 128,
                },
                "long" => 16380,
                "dev" => 10220,
                "original" =>
                    if size == "SmolLM2" {
                        874
                    } else {
                        680
                    },
                _ => return Err("unexpected split".into()),
            }
        );
        if attention
            && (totals.same * 1000 < totals.rows * 999
                || totals.summary()?["relative_increase"]
                    .as_f64()
                    .unwrap()
                    .abs()
                    > 0.001)
        {
            misses.push(split.clone());
        }
        if let QualityCheck::Window(start) = check {
            println!("window {start}");
        }
        println!(
            "runtime {}",
            serde_json::json!({"model":size,"weights":weight.to_string(),"kv":kv.to_string(),"split":split,"metrics":totals.summary()?})
        );
    }
    if matches!(size.as_str(), "3B" | "0.5B") && step == 128 && attention {
        // The short decode check prefills only up to position 2047.
        gpu.check_long_routes(size == "3B", !matches!(check, QualityCheck::Decode), decode);
    }
    assert!(misses.is_empty(), "attention quality misses {misses:?}");
    Ok(())
}

/// Compare equal prefixes before sampling. Keep page addressing and fusion independent.
#[test]
#[ignore = "T4 and runtime_quality.py --trace"]
fn phase9_trace_divergence() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let fixture = PathBuf::from(std::env::var("VULK_REFERENCE")?)
            .join(format!("trace-{size}.safetensors"));
        let bytes = fs::read(fixture)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let input = data.tensor("ids")?;
        assert_eq!(input.shape(), [255]);
        assert_eq!(input.dtype(), safetensors::Dtype::I64);
        let ids = input
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&x| u32::try_from(i64::from_le_bytes(x)))
            .collect::<Result<Vec<_>, _>>()?;
        for fused in [false, true] {
            let options = ExecutionOptions {
                kv_precision: KvPrecision::Int8,
                ..if fused {
                    ExecutionOptions::optimized()
                } else {
                    ExecutionOptions::default()
                }
            };
            let cfg = Config::load(&dir)?;
            let width = cfg.head_dim();
            let heads = cfg.num_key_value_heads();
            let (mut model, _) = Qwen2::pooled(&gpu, &dir, cfg, 256, (1, 1), Some(16), options)?;
            let mut contiguous = Vec::new();
            for shuffle in [false, true] {
                let mut start = 0;
                let mut b = Batch::new(256);
                for (idx, end) in [15, 16, 17, 127, 128, 129, 255usize]
                    .into_iter()
                    .enumerate()
                {
                    b.clear();
                    b.push(
                        &ids[start..end],
                        start,
                        (0..end.div_ceil(BLOCK) as u32)
                            .map(|p| if shuffle { (p * 5 + 7) % 16 } else { p }),
                        true,
                    )?;
                    let inspect = shuffle && !matches!(end, 127 | 128);
                    let w = &mut model.workspace;
                    w.packed
                        .as_mut()
                        .unwrap()
                        .upload(&gpu, &b, &w.angles, &mut w.ids)?;
                    let t = end - start;
                    model.run_rows(&b.ids, 0, 1, &Timeline::default(), |i, name, row| {
                        if !inspect
                            || matches!(
                                name,
                                "embedding" | "residual" | "product" | "middle" | "final"
                            )
                        {
                            return;
                        }

                        let last = row.slice(row.len() - row.len() / t..);
                        let actual = stream.clone_dtoh(&last).unwrap();
                        stream.synchronize().unwrap();
                        let key = format!("{end}_{i}_{name}");
                        let (_, peak, rel) = common::measure(&data, &key, &actual, 1);
                        println!("trace,{size},{fused},{end},{i},{name},{peak},{rel}");
                    })?;
                    let logits = stream.clone_dtoh(&model.head.as_ref().unwrap().logits)?;
                    stream.synchronize()?;
                    if !shuffle {
                        contiguous.push(logits);
                    } else {
                        assert_eq!(
                            logits, contiguous[idx],
                            "physical page permutation changed a score"
                        );
                        if inspect {
                            let (_, peak, rel) =
                                common::measure(&data, &format!("{end}_logits"), &logits, 1);
                            println!(
                                "trace,{size},{fused},{end},{},logits,{peak},{rel}",
                                model.layers.len()
                            );
                            let slot = *b.slots.last().unwrap() as usize;
                            for (i, layer) in model.workspace.cache.iter().enumerate() {
                                let crate::cuda::LayerKv::Int8 { k, v, ks, vs } = layer else {
                                    unreachable!()
                                };
                                for (kind, codes, scales) in [("k", k, ks), ("v", v, vs)] {
                                    let span = slot * heads..(slot + 1) * heads;
                                    let c = stream.clone_dtoh(
                                        &codes.slice(span.start * width..span.end * width),
                                    )?;
                                    let s = stream.clone_dtoh(&scales.slice(span))?;
                                    stream.synchronize()?;
                                    let rc = data.tensor(&format!("{end}_{i}_{kind}_codes"))?;
                                    let rs = data.tensor(&format!("{end}_{i}_{kind}_scale"))?;
                                    assert_eq!(rc.shape(), [1, c.len()]);
                                    assert_eq!(rs.shape(), [1, s.len()]);
                                    let dc = c
                                        .iter()
                                        .zip(rc.data())
                                        .filter(|(a, b)| **a as u8 != **b)
                                        .count();
                                    let ds = s
                                        .iter()
                                        .zip(rs.data().as_chunks::<2>().0)
                                        .filter(|(a, b)| a.to_le_bytes() != **b)
                                        .count();
                                    println!("cache,{size},{fused},{end},{i},{kind},{dc},{ds}");
                                }
                            }
                        }
                    }
                    start = end;
                }
            }
        }
    }
    Ok(())
}
