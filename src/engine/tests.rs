use super::*;

pub(super) fn replica(config: EngineConfig, pages: u32) -> (Scheduler, Client) {
    config.check().unwrap();
    let tokenizer = Tokenizer::test_bpe();
    let scheduler = Scheduler::new(config, tokenizer, vec![1, 1, 1], vec![2], pages);
    let client = Client(scheduler.shared.clone());
    (scheduler, client)
}

fn tick(s: &mut Scheduler) -> bool {
    s.step(|b, out| {
        assert_eq!(out.len(), b.scores.len());
        out.fill(1);
        Ok(())
    })
    .unwrap()
}

#[test]
fn staggered_mixed_batch_and_independent_cancellation() {
    let (mut s, c) = replica(
        EngineConfig {
            max_positions: 8,
            max_active: 4,
            prefill_chunk: 6,
            ..Default::default()
        },
        12,
    );
    let a = c.submit_ids(vec![0; 6], 4).unwrap();
    let b = c.submit_ids(vec![1; 7], 3).unwrap();
    assert!(tick(&mut s));
    assert_eq!(a.text.try_recv().unwrap(), "b");
    assert!(b.text.try_recv().is_err());
    let d = c.submit_ids(vec![0; 8], 1).unwrap();
    s.step(|batch, out| {
        assert_eq!(batch.ids.len(), 8);
        assert_eq!(batch.scores, [0, 5]);
        a.cancel();
        out.fill(1);
        Ok(())
    })
    .unwrap();
    let done = a.result.try_recv().unwrap().unwrap();
    assert_eq!(done.finish, Finish::Cancelled);
    assert_eq!(done.request.output(), [1]);
    while tick(&mut s) {}
    assert_eq!(
        b.result.try_recv().unwrap().unwrap().request.output(),
        [1; 3]
    );
    assert_eq!(d.result.try_recv().unwrap().unwrap().request.output(), [1]);
    assert_eq!(s.metrics().committed, 5);
    assert_eq!(s.metrics().pages.free, 12);
    assert!(s.metrics().mixed_steps > 0);
}

#[test]
fn replay_preserves_pending_ids_and_output() {
    let (mut s, c) = replica(EngineConfig::default(), 3);
    let streams: Vec<_> = (0..3)
        .map(|_| c.submit_ids(vec![0; 16], 18).unwrap())
        .collect();
    for _ in 0..100 {
        if !tick(&mut s) {
            break;
        }
    }
    for stream in streams {
        let r = stream.result.try_recv().unwrap().unwrap().request;
        assert_eq!(r.valid_kv(), 33);
        assert_eq!(r.output(), [1; 18]);
        assert_eq!(stream.text.try_iter().collect::<String>(), "b".repeat(18));
    }
    let m = s.metrics();
    assert_eq!(m.committed, 54);
    assert!(m.preemptions >= 2 && m.replayed_positions >= 32);
    assert_eq!(m.pages.free, 3);
}

#[test]
fn failed_step_closes_replica_and_resolves_every_stream() {
    let (mut s, c) = replica(
        EngineConfig {
            max_active: 1,
            ..Default::default()
        },
        3,
    );
    let a = c.submit_ids(vec![1], 2).unwrap();
    let b = c.submit_ids(vec![0], 2).unwrap();
    assert!(s.step(|_, _| Err(CudaError::Layout.into())).is_err());
    for stream in [a, b] {
        assert!(stream.result.try_recv().unwrap().is_err());
        assert!(stream.text.try_recv().is_err());
    }
    assert!(matches!(
        c.submit_ids(vec![1], 1),
        Err(GenerationError::Closed)
    ));
    assert!(matches!(
        s.step(|_, _| panic!()),
        Err(GenerationError::Unhealthy)
    ));
}

#[test]
fn limits_shutdown_and_waiting_cancellation() {
    for field in [
        "context",
        "positions",
        "active",
        "waiting",
        "tokens",
        "chunk",
        "capacity",
        "pages",
        "gap",
    ] {
        let mut cfg = EngineConfig::default();
        match field {
            "context" => cfg.context = 4097,
            "positions" => cfg.max_positions = 257,
            "active" => cfg.max_active = 257,
            "waiting" => cfg.max_waiting = 0,
            "tokens" => cfg.max_waiting_tokens = 0,
            "chunk" => cfg.prefill_chunk = 0,
            "capacity" => cfg.output_capacity = 0,
            "pages" => cfg.pages = Some(0),
            _ => cfg.gap_target = Some(Duration::ZERO),
        }
        assert!(cfg.check().is_err());
    }
    let (mut s, c) = replica(
        EngineConfig {
            max_waiting_tokens: 5,
            max_waiting: 2,
            ..Default::default()
        },
        2,
    );
    assert!(matches!(
        c.submit_ids(vec![0; 31], 2),
        Err(GenerationError::Budget { capacity: 32, .. })
    ));
    assert!(c.submit_ids(vec![99], 1).is_err());
    let a = c.submit_ids(vec![0; 4], 1).unwrap();
    assert!(matches!(
        c.submit_ids(vec![0; 2], 1),
        Err(GenerationError::Overloaded)
    ));
    let b = c.submit_ids(vec![0], 1).unwrap();
    assert!(matches!(
        c.submit_ids(vec![0], 1),
        Err(GenerationError::Overloaded)
    ));
    assert_eq!(s.metrics().waiting_tokens, 5);
    a.cancel();
    drop(b);
    assert!(!tick(&mut s));
    assert_eq!(
        a.result.try_recv().unwrap().unwrap().finish,
        Finish::Cancelled
    );
    assert_eq!(s.metrics().waiting_tokens, 0);
    assert_eq!(s.metrics().rejected, 2);
    let d = c.submit_ids(vec![0; 5], 1).unwrap();
    c.shutdown();
    assert!(matches!(
        c.submit_ids(vec![1], 1),
        Err(GenerationError::Closed)
    ));
    assert!(tick(&mut s));
    assert_eq!(d.result.try_recv().unwrap().unwrap().request.output(), [1]);
}

#[test]
fn row_failure_and_stalled_consumer_are_isolated() {
    let (mut s, c) = replica(
        EngineConfig {
            output_capacity: 1,
            ..Default::default()
        },
        6,
    );
    let bad = c.submit_ids(vec![0], 4).unwrap();
    let stalled = c.submit_ids(vec![1], 4).unwrap();
    let good = c.submit_ids(vec![1], 4).unwrap();
    s.step(|_, out| {
        out.copy_from_slice(&[3, 1, 1]);
        Ok(())
    })
    .unwrap();
    assert!(matches!(
        bad.result.try_recv(),
        Ok(Err(GenerationError::Cuda(CudaError::InvalidLogits)))
    ));
    assert_eq!(good.text.try_recv().unwrap(), "b");
    tick(&mut s);
    assert!(matches!(
        stalled.result.try_recv(),
        Ok(Err(GenerationError::Backpressure))
    ));
    assert_eq!(good.text.try_recv().unwrap(), "b");
    s.step(|_, out| {
        out[0] = 2;
        Ok(())
    })
    .unwrap();
    let done = good.result.try_recv().unwrap().unwrap();
    assert_eq!(done.finish, Finish::Eos);
    assert_eq!(done.request.output(), [1, 1, 2]);
    assert_eq!(s.metrics().pages.free, 6);
    assert_eq!(s.metrics().failed, 2);
}

#[test]
fn tight_deadlines_defer_optional_work() {
    let (mut s, c) = replica(
        EngineConfig {
            gap_target: Some(Duration::from_nanos(1)),
            ..Default::default()
        },
        20,
    );
    let first = c.submit_ids(vec![0], 3).unwrap();
    tick(&mut s);
    let late = c.submit_ids(vec![0; 200], 1).unwrap();
    s.step(|b, out| {
        assert_eq!(b.ids, [1]);
        out.fill(1);
        Ok(())
    })
    .unwrap();
    while tick(&mut s) {}
    assert!(first.result.try_recv().unwrap().is_ok());
    assert!(late.result.try_recv().unwrap().is_ok());
    let m = s.metrics();
    assert_eq!(m.gap_misses, 2);
    assert!(m.ttft.percentile(95).is_some());
    assert!(m.itl.percentile(0).is_none());
    assert!(m.visible_gap.percentile(101).is_none());
}

#[test]
fn concurrent_producers_and_repeated_pressure_preserve_progress() {
    let (mut s, c) = replica(
        EngineConfig {
            max_active: 8,
            max_waiting: 128,
            max_positions: 16,
            prefill_chunk: 7,
            ..Default::default()
        },
        5,
    );
    let mut responses = Vec::new();
    for round in 0..10 {
        std::thread::scope(|scope| {
            let mut producers = Vec::new();
            for i in 0..8 {
                let c = c.clone();
                producers.push(scope.spawn(move || {
                    let n = 1 + (17 * i + 13 * round) % 47;
                    let limit = 1 + (7 * i + round) % 25;
                    let response = c.submit_scoped(vec![0; n], limit, (i % 2) as u64).unwrap();
                    (response, n, limit)
                }));
            }
            responses.extend(producers.into_iter().map(|p| p.join().unwrap()));
        });
        responses[round * 8 + 3].0.cancel();
        tick(&mut s);
    }
    for _ in 0..4000 {
        if !tick(&mut s) {
            break;
        }
    }
    let mut ids = std::collections::HashSet::new();
    for (stream, n, limit) in responses {
        let generation = stream.result.try_recv().unwrap().unwrap();
        let r = generation.request;
        assert!(ids.insert(r.id()));
        if generation.finish == Finish::Cancelled {
            continue;
        }
        assert_eq!(r.valid_kv(), n + limit - 1);
        assert_eq!(r.output(), vec![1; limit]);
        assert_eq!(
            stream.text.try_iter().collect::<String>(),
            "b".repeat(limit)
        );
    }
    let m = s.metrics();
    assert_eq!((m.completed, m.cancelled, m.failed), (70, 10, 0));
    assert_eq!(
        m.pages.live + m.pages.reserved + m.waiting_tokens + m.paused,
        0
    );
    assert!(m.pages.evictions > 0);
    assert!(m.preemptions > 0);
    assert_eq!(m.oldest, Duration::ZERO);
}

#[test]
fn blocked_head_allows_one_smaller_admission() {
    let (mut s, c) = replica(EngineConfig::default(), 4);
    let live = c.submit_ids(vec![0; 33], 4).unwrap();
    tick(&mut s);
    let big = c.submit_ids(vec![1; 47], 2).unwrap();
    let small = c.submit_ids(vec![0], 1).unwrap();
    let next = c.submit_ids(vec![0], 1).unwrap();
    tick(&mut s);
    assert!(small.result.try_recv().unwrap().is_ok());
    tick(&mut s);
    assert!(next.result.try_recv().is_err());
    assert_eq!(s.metrics().waiting, 2);
    while tick(&mut s) {}
    for r in [live, big, next] {
        assert!(r.result.try_recv().unwrap().is_ok());
    }
}

#[test]
fn timing_window_and_short_warmup() {
    let mut t = Timings::default();
    for i in 0..1100 {
        t.record(Duration::from_micros(i));
    }
    assert_eq!(t.percentile(100), Some(Duration::from_micros(1099)));
    assert_eq!(t.percentile(1), Some(Duration::from_micros(86)));
    let (mut s, c) = replica(
        EngineConfig {
            gap_target: Some(Duration::from_secs(10)),
            ..Default::default()
        },
        4,
    );
    let a = c.submit_ids(vec![0], 3).unwrap();
    tick(&mut s);
    let b = c.submit_ids(vec![0; 33], 1).unwrap();
    s.step(|batch, out| {
        assert_eq!(batch.ids.len(), 17);
        out.fill(1);
        Ok(())
    })
    .unwrap();
    while tick(&mut s) {}
    for stream in [a, b] {
        assert!(stream.result.try_recv().unwrap().is_ok());
    }
}

#[test]
fn request_randomness_survives_retries_and_abort() {
    let cfg = GenerationConfig {
        temperature: 1.,
        seed: Some(42),
        ..Default::default()
    };
    let mut a = Draws::new(&cfg).unwrap();
    let mut b = Draws::new(&cfg).unwrap();
    let first = a.at(0);
    let second = a.at(1);
    assert_ne!(first, second);
    a.at(133);
    assert_eq!(a.at(0), first);
    assert_eq!(b.at(1), second);
    let mut rng = Draws::new(&GenerationConfig {
        seed: None,
        ..cfg.clone()
    })
    .unwrap();
    let mut hits = 0;
    for k in 0..10000 {
        if rng.at(k) < 0.5 {
            hits += 1;
        }
    }
    assert!((4600..5400).contains(&hits));
    let (mut scheduler, client) = replica(
        EngineConfig {
            max_active: 2,
            ..Default::default()
        },
        2,
    );
    let options = GenerationConfig {
        max_new_tokens: 14,
        ..cfg
    };
    let a = client
        .submit_ids_with(vec![1; 16], options.clone(), Some(1))
        .unwrap();
    let b = client.submit_ids_with(vec![1; 16], options, None).unwrap();
    tick(&mut scheduler);
    tick(&mut scheduler);
    assert_eq!(scheduler.metrics().paused, 1);
    let c = client.submit_ids(vec![0], 1).unwrap();
    client.abort();
    assert!(!tick(&mut scheduler));
    for stream in [a, b, c] {
        assert_eq!(
            stream.result.try_recv().unwrap().unwrap().finish,
            Finish::Cancelled
        );
    }
    let m = client.metrics();
    assert_eq!(m.cancelled, 3);
    assert_eq!(m.pages.live + m.pages.reserved, 0);
    assert_eq!(m.committed, m.sampled);
}

#[test]
fn stop_and_failed_publication_do_not_leak() {
    let (mut s, c) = replica(
        EngineConfig {
            output_capacity: 1,
            ..Default::default()
        },
        6,
    );
    let a = c
        .submit_ids_with(
            vec![0],
            GenerationConfig {
                stop: vec!["bbb".to_string()],
                max_new_tokens: 4,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let b = c.submit_ids(vec![0], 3).unwrap();
    while tick(&mut s) {}
    assert_eq!(a.result.try_recv().unwrap().unwrap().finish, Finish::Stop);
    assert!(a.text.try_recv().is_err());
    assert_eq!(b.text.try_recv().unwrap(), "b");
    assert!(matches!(
        b.result.try_recv(),
        Ok(Err(GenerationError::Backpressure))
    ));
    let m = s.metrics();
    assert_eq!(m.committed, 4);
    assert_eq!(m.stalled, 1);
}

#[test]
fn preview_only_materializes_unchanged_decodes() {
    let (mut s, c) = replica(EngineConfig::default(), 12);
    let a = c.submit_ids(vec![0; 13], 6).unwrap();
    let next = |s: &mut Scheduler| {
        s.drive(|batch, out, mut flight| {
            assert_eq!(batch.ids.len(), batch.rows.len() / 2);
            out.fill(1);
            flight.preview();
            Ok(())
        })
        .unwrap()
    };
    assert!(next(&mut s));
    assert!(next(&mut s));
    assert_eq!(s.metrics().execution.reused, 1);
    let b = c.submit_ids(vec![0; 3], 1).unwrap();
    assert!(next(&mut s));
    assert_eq!(s.metrics().execution.rebuilt, 1);
    assert_eq!(b.result.try_recv().unwrap().unwrap().request.output(), [1]);
    while next(&mut s) {}
    assert_eq!(
        a.result.try_recv().unwrap().unwrap().request.output(),
        [1; 6]
    );
    assert_eq!(s.metrics().pages.free, 12);
}

#[test]
fn cancelled_preview_cannot_publish_or_reassign_a_slot() {
    let (mut s, c) = replica(EngineConfig::default(), 2);
    let a = c.submit_ids(vec![0; 2], 2).unwrap();
    s.drive(|_, out, mut flight| {
        flight.preview();
        a.cancel();
        out.fill(1);
        Ok(())
    })
    .unwrap();
    assert_eq!(
        a.result.try_recv().unwrap().unwrap().finish,
        Finish::Cancelled
    );
    let b = c.submit_ids(vec![1], 1).unwrap();
    while tick(&mut s) {}
    assert_eq!(b.result.try_recv().unwrap().unwrap().request.output(), [1]);
    assert_eq!(s.metrics().execution.reused, 0);
    assert_eq!(s.metrics().committed, 1);
}

proptest::proptest! {
    #[test]
    fn speculative_metadata_matches_serial_execution(
        prompts in proptest::collection::vec((1usize..=32, 1usize..=16), 1..=5),
        cancel_at in 1usize..=10,
        pages in 3u32..=12,
    ) {
        let run=|overlap:bool| {
            let (mut scheduler,c)=replica(EngineConfig{max_active:5,max_positions:24,prefill_chunk:16,..Default::default()},pages);
            let responses:Vec<_>=prompts.iter().map(|&(n,limit)| c.submit_ids(vec![0;n],limit).unwrap()).collect();
            for step in 1..=300 {
                let busy=scheduler.drive(|b,out,mut next| {
                    if overlap {next.preview();}
                    if step==cancel_at { responses[0].cancel(); }
                    for (&row,id) in b.scores.iter().zip(out) {
                        *id=1-b.ids[row as usize];
                    }
                    Ok(())
                }).unwrap();
                if !busy {break;}
            }
            assert_eq!(scheduler.metrics().pages.free,pages as usize);
            responses.iter().map(|response|{
                let g=response.result.try_recv().unwrap().unwrap();
                (g.finish,g.request.output().to_vec(),g.request.valid_kv())
            }).collect::<Vec<_>>()
        };
        proptest::prop_assert_eq!(run(true),run(false));
    }
}

#[test]
#[ignore = "requires 0.5B on T4"]
fn graph_lease_is_exclusive_and_reusable() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Cuda::new(0)?;
    let dir = std::path::PathBuf::from(std::env::var("VULK_MODELS")?).join("0.5B");
    let cfg = EngineConfig {
        context: 160,
        pages: Some(12),
        max_active: 2,
        ..Default::default()
    };
    let mut owner = Engine::load(&gpu, &dir, cfg)?;
    let mut other = Engine::load(&gpu, &dir, cfg)?;
    assert_eq!(owner.metrics().execution.captures, 4);
    assert_eq!(other.metrics().execution.captures, 0);
    let a = owner.submit_ids(vec![198; 128], 4)?;
    let b = other.submit_ids(vec![198; 128], 4)?;
    while owner.step()? | other.step()? {}
    assert_eq!(
        a.result.try_recv()??.request.output(),
        b.result.try_recv()??.request.output()
    );
    assert!(owner.metrics().execution.graph_replays > 0);
    assert_eq!(other.metrics().execution.graph_replays, 0);
    assert_eq!(
        other.metrics().execution.graph_fallbacks,
        other.metrics().steps
    );
    drop(owner);
    assert!(gpu.acquire(true)?.1.is_some());
    Ok(())
}
