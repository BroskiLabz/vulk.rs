use super::*;

pub(super) fn replica(config: EngineConfig, pages: u32) -> (Scheduler, Client) {
    config.check().unwrap();
    let tokenizer = Tokenizer::test_bpe();
    let scheduler = Scheduler::new(config, tokenizer, vec![1, 1, 1], vec![2], pages);
    let client = Client::single(scheduler.shared.clone());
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
fn trial_samples_exclude_warmup_after_ring_wrap() {
    let mut times = Timings::default();
    for _ in 0..1023 {
        times.record(Duration::from_millis(10));
    }
    let before = times.clone();
    assert!(times.new_samples(&before).is_empty());
    for nanos in 1..=3 {
        times.record(Duration::from_nanos(nanos));
    }
    assert_eq!(times.since_ns(&before, 3), [1, 2, 3]);
    assert_eq!(times.percentile(95), Some(Duration::from_millis(10)));
}

#[test]
#[should_panic]
fn trial_samples_reject_stale_values() {
    let mut times = Timings::default();
    times.record(Duration::from_millis(10));
    let before = times.clone();
    times.record(Duration::from_nanos(5));
    times.since_ns(&before, 2);
}

#[test]
fn trial_samples_preserve_pressure_and_reuse_accounting() {
    let config = EngineConfig {
        context: 1088,
        max_active: 2,
        ..Default::default()
    };
    for pages in [64, 68] {
        let (mut s, c) = replica(config, pages);
        if pages == 64 {
            assert!(matches!(
                c.submit_ids(vec![0; 1024], 1),
                Err(GenerationError::Budget { capacity: 1024, .. })
            ));
        }
        for _ in 0..2 {
            let b = s.metrics();
            let requests = [0, 1].map(|id| c.submit_ids(vec![id; 512], 12).unwrap());
            while tick(&mut s) {}
            for stream in requests {
                let got = stream.result.try_recv().unwrap().unwrap();
                assert_eq!(got.finish, Finish::Length);
                assert_eq!(got.request.output(), [1; 12]);
            }
            let m = s.metrics();
            let pressure = u64::from(pages == 64);
            assert_eq!(m.preemptions - b.preemptions, pressure);
            assert_eq!(m.replayed_positions - b.replayed_positions, pressure * 512);
            assert_eq!(m.prefilled - b.prefilled, 1024);
            assert_eq!(m.itl.new_samples(&b.itl).len(), 22);
            let first_tokens = m.probe.first_token.new_samples(&b.probe.first_token);
            assert_eq!(first_tokens.len(), 2);
            assert_eq!(m.pages.live + m.pages.reserved, 0);
        }
        for n in [256, 257] {
            let key = n as u64 * 2;
            for (scope, skipped) in [
                (Some(key), 0),
                (Some(key), (n - 1) / 16 * 16),
                (Some(key + 1), 0),
                (None, 0),
            ] {
                let b = s.metrics();
                let cfg = GenerationConfig {
                    max_new_tokens: 4,
                    ..Default::default()
                };
                let request = c.submit_ids_with(vec![0; n], cfg, scope).unwrap();
                while tick(&mut s) {}
                let got = request.result.try_recv().unwrap().unwrap();
                assert_eq!(got.finish, Finish::Length);
                let m = s.metrics();
                assert_eq!(m.reused_positions - b.reused_positions, skipped as u64);
                assert_eq!(m.prefilled - b.prefilled, (n - skipped) as u64);
            }
        }
    }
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
        "output",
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
            "context" => cfg.context = 32769,
            "output" => cfg.output_capacity = 4097,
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

#[test]
fn rejection_releases_a_crossed_page_and_does_not_repeat_the_correction() {
    let (mut s, c) = replica(EngineConfig::default(), 2);
    s.configure(SpeculationConfig::History { width: 4 });
    let a = c.submit_ids(vec![0; 15], 9).unwrap();
    s.step(|_, out| {
        out.fill(0);
        Ok(())
    })
    .unwrap();
    s.step(|b, out| {
        assert_eq!(b.ids, [0; 5]);
        assert_eq!(b.scores, [0, 1, 2, 3, 4]);
        out.copy_from_slice(&[1, u32::MAX, 2, 0, 0]);
        Ok(())
    })
    .unwrap();
    let m = s.metrics();
    assert_eq!((m.pages.live, m.pages.free, m.pages.reserved), (1, 1, 0));
    assert_eq!(m.speculation.rolled_back, 4);
    s.step(|b, out| {
        assert_eq!(b.ids, [1]);
        assert_eq!(b.rows[1], 16);
        out.fill(2);
        Ok(())
    })
    .unwrap();
    let done = a.result.try_recv().unwrap().unwrap();
    assert_eq!(done.request.output(), [0, 1, 2]);
    assert_eq!(done.request.valid_kv(), 17);
    assert_eq!(s.metrics().pages.free, 2);
}

#[test]
fn stops_inside_a_verified_span_suppress_the_bonus_and_unused_scores() {
    let (mut s, c) = replica(EngineConfig::default(), 3);
    s.configure(SpeculationConfig::History { width: 4 });
    let a = c
        .submit_ids_with(
            vec![1; 16],
            GenerationConfig {
                max_new_tokens: 8,
                stop: vec!["bbb".into()],
                logprobs: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(tick(&mut s));
    assert!(tick(&mut s));
    let g = a.result.try_recv().unwrap().unwrap();
    assert_eq!(g.finish, Finish::Stop);
    assert_eq!(g.request.output(), [1, 1, 1]);
    assert_eq!(g.logprobs.len(), 3);
    assert_eq!(a.text.try_iter().count(), 0);
    assert_eq!(s.metrics().speculation.accepted, 2);
    assert_eq!(s.metrics().speculation.terminal_accepts, 1);
    assert_eq!(s.metrics().speculation.bonuses, 0);
    assert_eq!(s.metrics().pages.free, 3);
}

#[test]
fn a_matched_run_commits_one_bonus_for_each_supported_width() {
    for width in [1, 2, 4, 8] {
        let (mut s, c) = replica(EngineConfig::default(), 3);
        s.configure(SpeculationConfig::History { width });
        let a = c.submit_ids(vec![1; 16], 2 + width).unwrap();
        assert!(tick(&mut s));
        assert!(tick(&mut s));
        let g = a.result.try_recv().unwrap().unwrap();
        assert_eq!(g.request.output(), vec![1; width + 2]);
        assert_eq!(g.request.valid_kv(), 17 + width);
        assert_eq!(a.text.try_iter().collect::<String>(), "b".repeat(width + 2));
        assert_eq!(s.metrics().speculation.bonuses, 1);
        assert_eq!(s.metrics().speculation.accepted, width as u64);
        assert_eq!(s.metrics().speculation.rolled_back, 0);
    }
}

#[test]
fn rejected_or_cancelled_spans_never_publish_their_suffix() {
    for cancel in [false, true] {
        let (mut s, c) = replica(
            EngineConfig {
                max_active: 2,
                max_positions: 10,
                ..Default::default()
            },
            5,
        );
        s.configure(SpeculationConfig::History { width: 8 });
        let a = c.submit_ids(vec![1; 9], 12).unwrap();
        assert!(tick(&mut s));
        let b = c.submit_ids(vec![0; 2], 1).unwrap();
        s.step(|batch, out| {
            assert_eq!(batch.ids.len(), 10);
            assert_eq!(batch.scores.len(), 9);
            if cancel {
                a.cancel();
            }
            out[0] = 2;
            // Invalid IDs after the first mismatch must never be consumed.
            Ok(())
        })
        .unwrap();
        let g = a.result.try_recv().unwrap().unwrap();
        if cancel {
            assert_eq!(s.metrics().speculation.abandoned, 8);
            assert_eq!(g.request.output(), [1]);
        } else {
            assert_eq!(g.request.output(), [1, 2]);
            assert_eq!(g.finish, Finish::Eos);
            assert_eq!(s.metrics().speculation.corrections, 1);
        }
        assert_eq!(a.text.try_iter().collect::<String>(), "b");
        while tick(&mut s) {}
        assert_eq!(b.result.try_recv().unwrap().unwrap().request.output(), [1]);
        assert_eq!(s.metrics().invalid_rows, 0);
        assert_eq!(s.metrics().pages.free, 5);
    }
}

#[test]
fn automatic_width_obeys_backlog_and_deadlines() {
    for active in [1, 8] {
        let (mut s, c) = replica(
            EngineConfig {
                gap_target: (active == 1).then_some(Duration::from_nanos(1)),
                ..Default::default()
            },
            32,
        );
        s.configure(SpeculationConfig::Auto {
            width: 8,
            model: None,
        });
        let jobs: Vec<_> = (0..active)
            .map(|_| c.submit_ids(vec![1; 16], 20).unwrap())
            .collect();
        while tick(&mut s) {}
        assert_eq!(s.metrics().speculation.proposed, 0);
        assert_eq!(s.metrics().committed, jobs.len() as u64 * 20);
    }
}

proptest::proptest! {
    #[test]
    fn history_matches_ordinary_across_page_pressure(
        prompts in proptest::collection::vec((1usize..=31,1usize..=16),1..=5),
        pages in 3u32..=12,
        index in 0usize..4,
        period in 1u32..=6,
    ) {
        let run=|spec| {
            let (mut s,c)=replica(EngineConfig{max_active:5,max_positions:16,prefill_chunk:7,..Default::default()},pages);
            s.configure(spec);
            let jobs:Vec<_>=prompts.iter().map(|&(n,k)|c.submit_ids(vec![1;n],k).unwrap()).collect();
            for _ in 0..512 {
                if !s.drive(|batch,out,mut flight|{
                    flight.preview();
                    assert!(batch.ids.len()<=16);
                    for (&i,id) in batch.scores.iter().zip(out) {
                        let pos=batch.rows[2*i as usize+1];
                        *id=u32::from(!pos.is_multiple_of(period));
                    }
                    Ok(())
                }).unwrap() {break;}
            }
            let m=s.metrics();
            assert_eq!(m.pages.free,pages as usize);
            assert_eq!(m.speculation.proposed,m.speculation.accepted+m.speculation.rolled_back);
            assert_eq!(m.committed+m.speculation.rolled_back,m.scored);
            jobs.iter().map(|job|{
                let g=job.result.try_recv().unwrap().unwrap();
                (g.finish,g.request.output().to_vec(),g.request.valid_kv(),job.text.try_iter().collect::<String>())
            }).collect::<Vec<_>>()
        };
        proptest::prop_assert_eq!(run(SpeculationConfig::Off),run(SpeculationConfig::History{width:1<<index}));
    }
}

#[test]
fn automatic_width_keeps_sensitive_batches_on_the_ordinary_shape() {
    for config in [
        GenerationConfig {
            banned_tokens: vec![0],
            ..Default::default()
        },
        GenerationConfig {
            temperature: 0.8,
            seed: Some(7),
            ..Default::default()
        },
        GenerationConfig {
            logprobs: true,
            ..Default::default()
        },
        GenerationConfig {
            frequency_penalty: 0.2,
            ..Default::default()
        },
    ] {
        let (mut s, c) = replica(EngineConfig::default(), 6);
        s.configure(SpeculationConfig::Auto {
            width: 4,
            model: None,
        });
        let a = c.submit_ids(vec![1; 16], 16).unwrap();
        let b = c
            .submit_ids_with(
                vec![1; 16],
                GenerationConfig {
                    max_new_tokens: 16,
                    ..config
                },
                None,
            )
            .unwrap();
        while tick(&mut s) {}
        assert_eq!(s.metrics().speculation.proposed, 0);
        for job in [a, b] {
            assert_eq!(
                job.result.try_recv().unwrap().unwrap().request.output(),
                [1; 16]
            );
        }
    }
}

#[test]
fn automatic_width_does_not_start_trials_while_a_busy_batch_drains() {
    let (mut s, c) = replica(EngineConfig::default(), 20);
    s.configure(SpeculationConfig::Auto {
        width: 4,
        model: None,
    });
    let jobs: Vec<_> = (0..8)
        .map(|i| {
            c.submit_ids(vec![1; 16], if i == 0 { 10 } else { 2 })
                .unwrap()
        })
        .collect();
    while tick(&mut s) {}
    let m = s.metrics();
    assert_eq!(m.speculation.proposed, 0);
    assert_eq!(m.speculation.fallbacks, 16);
    for job in jobs {
        assert!(job.result.try_recv().unwrap().is_ok());
    }
    let next = c.submit_ids(vec![1; 16], 16).unwrap();
    while tick(&mut s) {}
    assert!(s.metrics().speculation.proposed > 0);
    assert_eq!(
        next.result.try_recv().unwrap().unwrap().request.output(),
        [1; 16]
    );
}

#[test]
fn idle_metrics_are_published_even_when_the_last_result_races_a_reader() {
    let (mut s, c) = replica(EngineConfig::default(), 2);
    let job = c.submit_ids(vec![1; 8], 2).unwrap();
    assert!(tick(&mut s));
    let (locked, ready) = mpsc::channel();
    std::thread::scope(|scope| {
        let reader = &c;
        scope.spawn(move || {
            let snapshot = reader.0.snapshot.lock().unwrap();
            locked.send(()).unwrap();
            let result = job
                .result
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(result.request.output(), [1, 1]);
            assert_eq!(snapshot.active, 1);
            std::thread::sleep(Duration::from_millis(10));
        });
        ready.recv().unwrap();
        assert!(tick(&mut s));
    });
    let m = c.metrics();
    assert_eq!((m.completed, m.active, m.pages.live), (1, 0, 0));
}

#[test]
fn offload_configuration_is_bounded_and_independent_of_draft_storage() {
    for (policy, host, good) in [
        ("off", 0, true),
        ("off", 4, false),
        ("always", 0, false),
        ("always", 4, true),
        ("auto", 1, true),
        ("auto", usize::MAX, false),
    ] {
        let options = ExecutionOptions {
            kv_precision: crate::model::KvPrecision::Int8,
            offload: OffloadConfig {
                policy: policy.parse().unwrap(),
                host_bytes: host,
            },
            ..ExecutionOptions::optimized()
        };
        assert_eq!(options.check(&SpeculationConfig::Off).is_ok(), good);
        assert_eq!(
            options.for_draft().kv_precision,
            crate::model::KvPrecision::Fp16
        );
        assert_eq!(options.for_draft().offload, OffloadConfig::default());
    }
    assert!("on".parse::<OffloadPolicy>().is_err());
}
