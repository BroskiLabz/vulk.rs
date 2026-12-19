use super::*;
use crate::distributed::PlacementPlan;
use std::thread::{Builder, JoinHandle};
use tokio::sync::watch;

type Worker = JoinHandle<Result<(), GenerationError>>;

/// Owns and joins the CUDA owner threads. Shutdown drains accepted requests.
/// Dropping a deployment without joining instead asks owners to abort.
pub struct Deployment {
    router: Router,
    workers: Vec<Worker>,
    stopped: watch::Receiver<()>,
}

fn join(worker: Worker) -> Result<(), GenerationError> {
    worker
        .join()
        .map_err(|_| GenerationError::Deployment("replica worker panicked".into()))?
}

impl Deployment {
    pub fn launch(plan: PlacementPlan, routing: Routing) -> Result<Self, GenerationError> {
        Self::start(plan.replicas, routing, |replica, ready| {
            replica.run(|client| ready.send(client).map_err(|_| GenerationError::Closed))
        })
    }

    // Each owner must finish loading before publishing a client. On failure
    // unwind all initialized siblings, including those asleep in Engine::run.
    fn start<T: Send + 'static>(
        replicas: Vec<T>,
        routing: Routing,
        run: impl Fn(T, SyncSender<Client>) -> Result<(), GenerationError> + Send + Copy + 'static,
    ) -> Result<Self, GenerationError> {
        let (active, stopped) = watch::channel(());
        let mut workers = Vec::with_capacity(replicas.len());
        let mut clients = Vec::with_capacity(replicas.len());
        for (i, plan) in replicas.into_iter().enumerate() {
            let (ready, loaded) = mpsc::sync_channel(0);
            let live = active.clone();
            let worker = Builder::new()
                .name(format!("vulk-replica-{i}"))
                .spawn(move || {
                    let _live = live;
                    run(plan, ready)
                });
            let error = match worker {
                Ok(worker) => match loaded.recv() {
                    Ok(client) => {
                        clients.push(client);
                        workers.push(worker);
                        continue;
                    }
                    Err(_) => join(worker).err().unwrap_or_else(|| {
                        GenerationError::Deployment(format!("replica {i} exited before readiness"))
                    }),
                },
                Err(e) => GenerationError::Deployment(format!("starting replica {i}: {e}")),
            };
            for client in clients {
                client.abort();
            }
            for worker in workers {
                let _ = join(worker);
            }
            return Err(error);
        }
        Ok(Self {
            router: Router::group(clients, routing)?,
            workers,
            stopped,
        })
    }

    pub fn client(&self) -> Router {
        self.router.clone()
    }

    /// Resolves after the last owner exits, including unwinding on panic.
    pub fn stopped(&self) -> impl Future<Output = ()> + Send + 'static + use<> {
        let mut stopped = self.stopped.clone();
        async move {
            let _ = stopped.changed().await;
        }
    }

    pub fn shutdown(&self) {
        self.router.shutdown();
    }

    pub fn abort(&self) {
        self.router.abort();
    }

    pub fn join(mut self) -> Result<(), GenerationError> {
        self.shutdown();
        let mut result = Ok(());
        for worker in self.workers.drain(..) {
            result = result.and(join(worker));
        }
        result
    }
}

impl Drop for Deployment {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        self.abort();
        for worker in self.workers.drain(..) {
            let _ = join(worker);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::replica;

    fn worker(fail: bool, ready: SyncSender<Client>) -> Result<(), GenerationError> {
        if fail {
            return Err(GenerationError::Unhealthy);
        }
        let (mut s, c) = replica(EngineConfig::default(), 8);
        ready.send(c).map_err(|_| GenerationError::Closed)?;
        loop {
            if !s.step(|_, out| {
                out.fill(1);
                Ok(())
            })? {
                let q = s
                    .shared
                    .ready
                    .wait_while(s.shared.lock(), |q| !q.closed && q.waiting.is_empty())
                    .unwrap();
                if q.closed && q.waiting.is_empty() {
                    return Ok(());
                }
            }
        }
    }

    #[test]
    fn startup_failure_wakes_and_joins_initialized_workers() {
        assert!(matches!(
            Deployment::start(vec![false, true], Routing::Adaptive, worker),
            Err(GenerationError::Unhealthy)
        ));
        assert!(Deployment::start(vec![], Routing::Adaptive, worker).is_err());
    }

    #[test]
    fn graceful_join_delivers_queued_answers() {
        let d = Deployment::start(vec![false, false], Routing::RoundRobin, worker).unwrap();
        let router = d.client();
        let a = router.submit_ids(vec![0], 4).unwrap();
        let b = router.submit_ids(vec![1], 4).unwrap();
        d.join().unwrap();
        assert!(router.is_closed());
        assert_ne!(a.replica, b.replica);
        for r in [a, b] {
            assert_eq!(
                r.result.try_recv().unwrap().unwrap().request.output(),
                &[1; 4]
            );
        }
    }

    #[cfg(feature = "server")]
    #[tokio::test]
    async fn stopped_waits_for_the_last_surviving_replica() {
        let d = Deployment::start(vec![true, false], Routing::RoundRobin, |fail, ready| {
            if !fail {
                return worker(false, ready);
            }
            let (mut scheduler, client) = replica(EngineConfig::default(), 8);
            ready.send(client).map_err(|_| GenerationError::Closed)?;
            scheduler.step(|_, _| Err(GenerationError::Unhealthy))?;
            Err(GenerationError::Unhealthy)
        })
        .unwrap();
        let router = d.client();
        tokio::time::timeout(Duration::from_secs(5), async {
            while router.replica_health()[0] {
                tokio::task::yield_now().await
            }
        })
        .await
        .unwrap();
        assert_eq!(router.replica_health(), [false, true]);
        let mut stopped = std::pin::pin!(d.stopped());
        tokio::select! {
            biased;
            _ = &mut stopped => panic!("deployment stopped with a live sibling"),
            _ = tokio::task::yield_now() => (),
        }
        let r = router.submit_ids(vec![0], 1).unwrap();
        assert_eq!(r.replica, 1);
        d.shutdown();
        tokio::time::timeout(Duration::from_secs(5), stopped)
            .await
            .unwrap();
        assert!(r.result.try_recv().unwrap().is_ok());
        assert!(matches!(d.join(), Err(GenerationError::Unhealthy)));
    }
}
