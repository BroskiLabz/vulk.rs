use super::*;
use crate::engine::tests::replica;
use proptest::prelude::*;
use std::{collections::HashSet, sync::Barrier};

fn tick(owner: &mut Scheduler) -> bool {
    owner
        .step(|_, out| {
            out.fill(1);
            Ok(())
        })
        .unwrap()
}

#[test]
fn burst_charges_before_return_and_ids_never_alias() {
    let cfg = EngineConfig {
        max_waiting: 4,
        max_waiting_tokens: 8,
        ..Default::default()
    };
    let (mut a, x) = replica(cfg, 16);
    let (mut b, y) = replica(cfg, 16);
    let router = Router::group(vec![x, y], Routing::Adaptive).unwrap();
    let gate = Arc::new(Barrier::new(16));
    let workers: Vec<_> = (0..16)
        .map(|_| {
            let gate = gate.clone();
            let client = router.clone();
            std::thread::spawn(move || {
                gate.wait();
                client.submit_ids(vec![0; 2], 1)
            })
        })
        .collect();
    let replies: Vec<_> = workers
        .into_iter()
        .filter_map(|w| match w.join().unwrap() {
            Ok(r) => Some(r),
            Err(GenerationError::Overloaded) => None,
            _ => panic!("unexpected result"),
        })
        .collect();
    assert_eq!(
        replies.iter().map(|r| r.id).collect::<HashSet<_>>().len(),
        8
    );
    let m = router.routing_metrics();
    assert_eq!(m.assignments, [4, 4]);
    assert_eq!(m.rejected, 8);
    assert_eq!(router.metrics().waiting_tokens, 16);
    replies[0].cancel();
    router.shutdown();
    assert!(matches!(
        router.submit_ids(vec![0], 1),
        Err(GenerationError::Closed)
    ));
    while tick(&mut a) | tick(&mut b) {}
    for (i, reply) in replies.into_iter().enumerate() {
        let got = reply.result.try_recv().unwrap().unwrap();
        assert_eq!(got.request.id(), reply.id);
        assert_eq!(got.finish == Finish::Cancelled, i == 0);
        assert!(reply.result.try_recv().is_err());
    }
    let m = router.metrics();
    assert_eq!((m.completed, m.cancelled, m.waiting_tokens), (7, 1, 0));
}

#[test]
fn compatible_capacity_and_health_override_policy() {
    let (mut a, x) = replica(EngineConfig::default(), 1);
    let (mut b, y) = replica(EngineConfig::default(), 3);
    let router = Router::group(vec![x, y], Routing::RoundRobin).unwrap();
    let got = router.submit_ids(vec![0; 16], 1).unwrap();
    assert_eq!(got.replica, 1);
    assert!(matches!(
        router.submit_ids(vec![0; 48], 1),
        Err(GenerationError::Budget { capacity: 48, .. })
    ));
    assert!(b.step(|_, _| Err(GenerationError::Unhealthy)).is_err());
    assert!(matches!(
        got.result.try_recv().unwrap(),
        Err(GenerationError::Unhealthy)
    ));
    assert!(!router.is_closed());
    assert!(matches!(
        router.submit_ids(vec![0; 16], 1),
        Err(GenerationError::Closed)
    ));
    let retry = router.submit_ids(vec![0], 1).unwrap();
    assert_eq!(retry.replica, 0);
    assert!(tick(&mut a));
    assert!(retry.result.try_recv().unwrap().is_ok());
    assert_eq!(router.metrics().failed, 1);
}

#[test]
fn hints_are_scope_isolated_and_exclude_last_prompt_token() {
    let (mut a, x) = replica(EngineConfig::default(), 16);
    let (_b, y) = replica(EngineConfig::default(), 16);
    let warm = x.submit_scoped(vec![0; 32], 1, 99).unwrap();
    while tick(&mut a) {}
    assert!(warm.result.try_recv().unwrap().is_ok());
    x.0.lock().load.step = Duration::from_millis(1);
    let router = Router::group(vec![y, x], Routing::Adaptive).unwrap();
    let r = router.submit_scoped(vec![0; 32], 1, 99).unwrap();
    assert_eq!(r.replica, 1);
    assert_eq!(router.routing_metrics().prefix_tokens, 16);
    while tick(&mut a) {}
    assert_eq!(a.stats.reused_positions, 16);
    let _other = router.submit_scoped(vec![0; 32], 1, 98).unwrap();
    let _private = router.submit_ids(vec![0; 32], 1).unwrap();
    assert_eq!(router.routing_metrics().prefix_tokens, 16);
}

proptest! {
    #[test]
    fn routing_conserves_accepted_work(lengths in prop::collection::vec(1usize..13, 1..30)) {
        let cfg = EngineConfig { max_waiting: 6, max_waiting_tokens: 23, ..Default::default() };
        let (mut a, x) = replica(cfg, 8);
        let (mut b, y) = replica(cfg, 8);
        let router = Router::group(vec![x,y], Routing::LeastLoaded).unwrap();
        let mut charged = [0,0];
        let mut counts = [0,0];
        let mut replies = Vec::new();
        for len in lengths {
            match router.submit_ids(vec![0;len], 2) {
                Ok(r) => {
                    charged[r.replica] += len;
                    counts[r.replica] += 1;
                    replies.push(r);
                }
                Err(GenerationError::Overloaded) => {
                    prop_assert!((0..2).all(|i| charged[i]+len > 23 || counts[i] == 6));
                }
                _ => panic!("unexpected admission result")
            }
        }
        prop_assert_eq!(router.routing_metrics().assignments, counts);
        for (i,m) in router.replica_metrics().iter().enumerate() {
            prop_assert_eq!(m.waiting_tokens, charged[i]);
            prop_assert!(m.waiting <= 6 && m.waiting_tokens <= 23);
        }
        router.abort();
        prop_assert!(!tick(&mut a) && !tick(&mut b));
        prop_assert_eq!(router.metrics().cancelled, replies.len() as u64);
        prop_assert_eq!(router.metrics().waiting_tokens, 0);
    }
}

#[test]
fn advisory_hit_can_be_evicted_before_scheduler_admission() {
    let (mut a, x) = replica(EngineConfig::default(), 2);
    let warm = x.submit_scoped(vec![0; 17], 1, 11).unwrap();
    while tick(&mut a) {}
    assert!(warm.result.try_recv().unwrap().is_ok());
    let evict = x.submit_ids(vec![1; 31], 1).unwrap();
    let router = Router::group(vec![x], Routing::Adaptive).unwrap();
    let next = router.submit_scoped(vec![0; 17], 1, 11).unwrap();
    assert_eq!(router.routing_metrics().prefix_tokens, 16);
    while tick(&mut a) {}
    for reply in [evict, next] {
        assert_eq!(
            reply.result.try_recv().unwrap().unwrap().request.output(),
            [1]
        );
    }
    let m = router.metrics();
    assert_eq!(m.pages.evictions, 1);
    assert_eq!(m.reused_positions, 0);
    assert_eq!(m.prefilled, 65);
}

#[test]
fn adaptive_uses_work_in_flight_even_before_the_first_snapshot() {
    let cfg = EngineConfig {
        prefill_chunk: 8,
        ..Default::default()
    };
    let (mut a, x) = replica(cfg, 16);
    let (_b, y) = replica(cfg, 16);
    let warm = x.submit_scoped(vec![0; 33], 1, 7).unwrap();
    while tick(&mut a) {}
    assert!(warm.result.try_recv().unwrap().is_ok());
    let _busy = x.submit_ids(vec![1; 96], 2).unwrap();
    x.0.lock().load.step = Duration::from_millis(1);
    let router = Router::group(vec![x, y], Routing::Adaptive).unwrap();
    let mut reply = None;
    a.step(|_, out| {
        let metrics = &router.replica_metrics()[0];
        assert_eq!((metrics.waiting, metrics.active), (0, 1));
        reply = Some(router.submit_scoped(vec![0; 33], 1, 7)?);
        out.fill(1);
        Ok(())
    })
    .unwrap();
    // The 32-token cache hit cannot make up for 96 tokens already in flight.
    assert_eq!(reply.unwrap().replica, 1);
    assert_eq!(router.routing_metrics().prefix_tokens, 0);
}

#[test]
fn aggregate_timings_preserve_samples_and_execution_totals() {
    let (_a, x) = replica(EngineConfig::default(), 2);
    let (_b, y) = replica(EngineConfig::default(), 3);
    for (i, client) in [&x, &y].iter().enumerate() {
        let mut snapshot = client.0.snapshot.lock().unwrap();
        snapshot.kv.deadline_skips = 2;
        snapshot
            .kv
            .transfer
            .record(Duration::from_millis(1 + i as u64));
        snapshot.execution.pipeline_batches = 2;
        snapshot.execution.transfer_bytes = 64;
        snapshot.execution.device_ms.insert("stage", 0.25);
        snapshot.speculation.widths[1] = 1;
        snapshot.peak_batch = 4 + i;
        for _ in 0..if i == 0 { 100 } else { 1 } {
            snapshot
                .ttft
                .record(Duration::from_millis(if i == 0 { 5 } else { 100 }));
        }
    }
    let router = Router::group(vec![x, y], Routing::RoundRobin).unwrap();
    let m = router.metrics();
    assert_eq!(m.peak_batch, 5);
    assert_eq!(m.pages.free, 5);
    assert_eq!(m.speculation.widths[1], 2);
    assert_eq!(m.kv.deadline_skips, 4);
    assert_eq!(m.kv.transfer.percentile(95), Some(Duration::from_millis(2)));
    assert_eq!(m.execution.pipeline_batches, 4);
    assert_eq!(m.execution.transfer_bytes, 128);
    assert_eq!(m.execution.device_ms["stage"], 0.5);
    assert_eq!(m.ttft.percentile(95), Some(Duration::from_millis(5)));
    assert_eq!(m.ttft.percentile(100), Some(Duration::from_millis(100)));
}

#[test]
fn adaptive_does_not_charge_a_new_burst_for_the_last_batch_shape() {
    let (_a, x) = replica(EngineConfig::default(), 128);
    let (_b, y) = replica(EngineConfig::default(), 128);
    x.0.lock().load.step = Duration::from_millis(4);
    y.0.lock().load.step = Duration::from_millis(8);
    let router = Router::group(vec![x.clone(), y.clone()], Routing::Adaptive).unwrap();
    let requests: Vec<_> = (0..16)
        .map(|_| router.submit_ids(vec![1; 42], 2).unwrap())
        .collect();
    assert_eq!(router.routing_metrics().assignments, [8, 8]);
    for c in [x, y] {
        c.0.lock().load.context = 42;
    }
    assert_eq!(router.submit_ids(vec![1; 42], 2).unwrap().replica, 0);
    assert_eq!(router.submit_ids(vec![1; 42], 2).unwrap().replica, 0);
    drop(requests);
}
