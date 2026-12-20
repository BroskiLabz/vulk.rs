#![cfg(feature = "cuda")]
use serde::Deserialize;
use std::{
    error::Error,
    fs, io,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
use vulk::{
    cuda::Cuda,
    generation::{Finish, GenerationError, Generator},
    model::{Config, KvLayout, Message, Tokenizer},
    request::Status,
};

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    eos: Vec<u32>,
    long_greedy: [u32; 2],
}
#[derive(Deserialize)]
struct Case {
    messages: Vec<Message>,
    greedy: Vec<u32>,
    ids: Vec<u32>,
    margins: Vec<f32>,
}

#[test]
#[ignore = "requires both pinned checkpoints, T4 and decode references"]
fn autoregressive_generation() -> Result<(), Box<dyn Error>> {
    let gpu = Cuda::new(0)?;
    let cancel = AtomicBool::new(false);
    let free = || gpu.stream().context().mem_get_info().map(|v| v.0);
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let path = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let fixture: Fixture =
            serde_json::from_slice(&fs::read(path.join(format!("decode-{size}.json")))?)?;
        let before = free()?;
        let clock = Instant::now();
        let mut worker = Generator::load(&gpu, &dir, KvLayout::DEFAULT_CONTEXT)?;
        println!(
            "{size} loaded {:?} {} MiB",
            clock.elapsed(),
            before.saturating_sub(free()?) >> 20
        );
        for (ids, limit) in [
            (vec![], 1),
            (vec![0; 4096], 1),
            (vec![0; 4097], 1),
            (vec![0], 0),
            (vec![0], usize::MAX),
            (vec![151935], 1),
            (vec![u32::MAX], 1),
        ] {
            assert!(
                worker
                    .generate_ids(ids, limit, &cancel, |_| panic!())
                    .is_err()
            );
        }
        let old: serde_json::Value =
            serde_json::from_slice(&fs::read(path.join(format!("{size}.json")))?)?;
        let arithmetic: Vec<u32> = serde_json::from_value(old["cases"][0]["ids"].clone())?;
        let mut text = String::new();
        let got = worker.generate_ids(arithmetic.clone(), 8, &cancel, |s| {
            text.push_str(s);
            Ok(())
        })?;
        assert_eq!(text, "6");
        assert_eq!(got.request.output(), [21, 151645]);
        assert_eq!(got.request.valid_kv(), 43);
        assert_eq!(got.request.pending_input(), None);
        assert_eq!(got.finish, Finish::Eos);
        let warm = free()?;
        for case in &fixture.cases {
            let mut text = String::new();
            let start = Instant::now();
            let mut first = None;
            let result = worker.generate(&case.messages, 12, &cancel, |s| {
                assert!(!s.is_empty());
                first.get_or_insert(start.elapsed());
                text.push_str(s);
                Ok(())
            })?;
            let r = result.request;
            println!(
                "{size} {:?} first={first:?} total={:?} minimum reference margin {:?}",
                r.output(),
                start.elapsed(),
                case.margins.iter().copied().reduce(f32::min)
            );
            assert_eq!(r.output(), case.greedy);
            let eos = fixture.eos.contains(r.output().last().unwrap());
            assert_eq!(
                result.finish,
                if eos { Finish::Eos } else { Finish::Length }
            );
            assert_eq!(r.status(), Status::Finished);
            assert_eq!(r.valid_kv(), case.ids.len() + r.output().len() - 1);
            assert_eq!(r.visible_bytes(), text.len());
            assert_eq!(
                text,
                tok.decode(&case.greedy[..case.greedy.len() - usize::from(eos)])?
            );
        }
        let ids = &fixture.cases[0].ids;
        let result = worker.generate_ids(ids.clone(), 12, &cancel, |_| {
            cancel.store(true, Ordering::Release);
            Ok(())
        })?;
        assert_eq!(result.finish, Finish::Cancelled);
        assert_eq!(result.request.status(), Status::Cancelled);
        assert_eq!(result.request.output(), &fixture.cases[0].greedy[..1]);
        let cancelled = worker.generate_ids(ids.clone(), 1, &cancel, |_| panic!())?;
        assert_eq!(cancelled.request.valid_kv(), 0);
        cancel.store(false, Ordering::Release);
        assert!(matches!(
            worker.generate_ids(ids.clone(), 12, &cancel, |_| Err(
                io::ErrorKind::BrokenPipe.into()
            )),
            Err(GenerationError::Output(_))
        ));
        for n in [257, 513, 1024, 2048, 4095] {
            let input = ids.iter().copied().cycle().take(n).collect();
            let start = Instant::now();
            let result = worker.generate_ids(input, 1, &cancel, |_| Ok(()))?;
            assert_eq!(result.request.valid_kv(), n);
            assert_eq!(result.request.output().len(), 1);
            println!("{size} {n} positions {:?}", start.elapsed());
        }
        let input = arithmetic.iter().copied().cycle().take(4094).collect();
        let last = worker.generate_ids(input, 2, &cancel, |_| Ok(()))?;
        assert_eq!(last.request.output(), fixture.long_greedy);
        assert_eq!(last.request.valid_kv(), 4095);
        println!("{size} 4094+2 {:?}", last.request.output());
        for _ in 0..3 {
            let next = worker.generate_ids(arithmetic.clone(), 8, &cancel, |_| Ok(()))?;
            assert_eq!(next.request.output(), got.request.output());
        }
        assert!(free()? + (8 << 20) >= warm);
        drop(worker);
        gpu.stream().synchronize()?;
        assert!(free()? + (64 << 20) >= before);
    }
    Ok(())
}
