use super::*;
use std::fmt::Write;

#[derive(Default)]
pub(super) struct Counters {
    pub requests: AtomicU64,
    pub rejected: AtomicU64,
    pub connections: AtomicU64,
    pub streaming: AtomicU64,
    pub disconnected: AtomicU64,
    pub visible: AtomicU64,
    pub encode_us: AtomicU64,
    pub first_us: AtomicU64,
    pub elapsed_us: AtomicU64,
}

pub(super) async fn report(State(a): State<Shared>) -> String {
    let m = a.client.metrics();
    let p = m.pages;
    let c = &a.counters;
    let mut output = String::with_capacity(1500);
    macro_rules! emit {
        ($($name:ident = $value:expr),+ $(,)?) => {
            $(let _ = writeln!(output, concat!("vulk_", stringify!($name), " {}"), $value);)+
        };
    }
    emit!(
        http_requests_total = c.requests.load(Relaxed),
        http_rejected_total = c.rejected.load(Relaxed),
        connections = c.connections.load(Relaxed),
        streams = c.streaming.load(Relaxed),
        disconnects_total = c.disconnected.load(Relaxed),
        http_with_text_total = c.visible.load(Relaxed),
        http_first_text_seconds_total = c.first_us.load(Relaxed) as f64 / 1e6,
        http_duration_seconds_total = c.elapsed_us.load(Relaxed) as f64 / 1e6,
        tokenization_seconds_total = c.encode_us.load(Relaxed) as f64 / 1e6,
        admitted_total = m.admitted,
        rejected_total = m.rejected,
        completed_total = m.completed,
        cancelled_total = m.cancelled,
        failed_total = m.failed,
        no_text_total = m.no_text,
        waiting = m.waiting,
        waiting_tokens = m.waiting_tokens,
        active = m.active,
        paused = m.paused,
        oldest_seconds = m.oldest.as_secs_f64(),
        pages_total = p.live + p.free + p.idle,
        pages_live = p.live,
        pages_free = p.free,
        pages_idle = p.idle,
        pages_reserved = p.reserved,
        evictions_total = p.evictions,
        reused_tokens_total = m.reused_positions,
        replayed_tokens_total = m.replayed_positions,
        preemptions_total = m.preemptions,
        output_tokens_total = m.committed,
        prompt_tokens_total = m.prefilled,
        greedy_total = m.committed - m.sampled,
        sampled_total = m.sampled,
        top_k_total = m.top_k,
        top_p_total = m.top_p,
        invalid_rows_total = m.invalid_rows,
        logprob_rows_total = m.logprob_rows,
        backpressure_total = m.stalled,
        gap_misses_total = m.gap_misses,
        steps_total = m.steps,
    );
    for (name, times) in [
        ("ttft", &m.ttft),
        ("itl", &m.itl),
        ("visible_gap", &m.visible_gap),
        ("queue", &m.queue_delay),
        ("sample_readback", &m.sampling),
    ] {
        if let Some(d) = times.percentile(95) {
            let _ = writeln!(output, "vulk_{name}_seconds_p95 {}", d.as_secs_f64());
        }
    }
    output
}
