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
    let owners = a.client.replica_metrics();
    let health = a.client.replica_health();
    let routing = a.client.routing_metrics();
    let m = a.client.aggregate(&owners);
    let p = m.pages;
    let e = &m.execution;
    let d = &m.speculation;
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
        replicas = owners.len(),
        replicas_ready = health.iter().filter(|ok| **ok).count(),
        routing_rejected_total = routing.rejected,
        routing_estimated_prefix_tokens_total = routing.prefix_tokens,
        routing_predicted_ttft_seconds_total = routing.predicted_ttft.as_secs_f64(),
        routing_decision_seconds_total = routing.decision_time.as_secs_f64(),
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
        draft_proposed_total = d.proposed,
        draft_accepted_total = d.accepted,
        draft_corrections_total = d.corrections,
        draft_bonuses_total = d.bonuses,
        draft_terminal_accepts_total = d.terminal_accepts,
        draft_abandoned_total = d.abandoned,
        draft_rolled_back_total = d.rolled_back,
        draft_fallbacks_total = d.fallbacks,
        draft_history_total = d.history,
        draft_model_total = d.model,
        draft_positions_total = d.draft_positions,
        draft_pages = d.draft_pages,
        draft_pages_live = d.draft_used,
        draft_disabled = u8::from(d.draft_disabled),
        draft_seconds_total = d.draft_time.as_secs_f64(),
        verification_seconds_total = d.verification_time.as_secs_f64(),
        pipeline_batches_total = e.pipeline_batches,
        pipeline_overlaps_total = e.pipeline_overlaps,
        pipeline_transfer_bytes_total = e.transfer_bytes,
        pipeline_link_wait_seconds_total = e.transfer_time.as_secs_f64(),
        pipeline_errors_total = e.pipeline_errors,
        pipeline_stage_replays_total = e.stage_replays,
        pipeline_stage_direct_total = e.stage_direct,
        direct_steps_total = e.direct,
        graph_replays_total = e.graph_replays,
        graph_fallbacks_total = e.graph_fallbacks,
        graphs = e.captures,
        graph_capture_failures_total = e.capture_failures,
        graph_capture_seconds = e.capture_time.as_secs_f64(),
        graph_memory_delta_bytes = e.graph_bytes,
        pinned_host_bytes = e.pinned_bytes,
        kv_payload_bytes = m.kv.payload_bytes,
        kv_scale_bytes = m.kv.scale_bytes,
        kv_page_bytes = m.kv.page_bytes,
        kv_draft_bytes = m.kv.draft_bytes,
        kv_gpu_capacity_pages = p.free + p.live + p.idle,
        kv_host_capacity_bytes = m.kv.host_capacity,
        kv_host_used_bytes = m.kv.host_used,
        kv_transfer_pinned_bytes = m.kv.pinned_bytes,
        kv_inflight_pages = m.kv.inflight_pages,
        kv_offloads_total = m.kv.offloads,
        kv_restores_total = m.kv.restores,
        kv_offload_bytes_total = m.kv.offload_bytes,
        kv_restore_bytes_total = m.kv.restore_bytes,
        kv_transfer_seconds_total = m.kv.transfer_time.as_secs_f64(),
        kv_offload_failures_total = m.kv.transfer_failures,
        kv_ineligible_total = m.kv.ineligible,
        kv_capacity_misses_total = m.kv.capacity_misses,
        kv_deadline_skips_total = m.kv.deadline_skips,
        kv_cost_skips_total = m.kv.cost_skips,
        kv_recompute_fallbacks_total = m.kv.fallbacks,
        kv_overlaps_total = m.kv.overlaps,
        kv_offloaded_requests = m.kv.saved_requests,
        workspace_bytes = e.workspace_bytes,
        model_weight_bytes = e.weight_bytes,
        quantization_scale_bytes = e.scale_bytes,
        quantization_workspace_bytes = e.quantization_workspace_bytes,
        weight_conversion_seconds_total = e.weight_conversion.as_secs_f64(),
        quantized_projections_total = e.quantized_projections,
        projection_fallbacks_total = e.projection_fallbacks,
        dequantization_seconds_total = e
            .device_ms
            .get("dequantization")
            .copied()
            .unwrap_or_default()
            / 1000.,
        previews_total = e.prepared,
        previews_reused_total = e.reused,
        previews_rebuilt_total = e.rebuilt,
        overlapping_steps_total = e.overlapped,
        planning_seconds_total = e.planning.as_secs_f64(),
        preview_seconds_total = e.preview.as_secs_f64(),
        gpu_wait_seconds_total = e.wait.as_secs_f64(),
        commit_seconds_total = e.commit.as_secs_f64(),
    );
    // Bound label cardinality by the deployment. Do not expose prompts,
    // request IDs, cache scopes or model paths as labels.
    for (i, owner) in owners.iter().enumerate() {
        for (name, value) in [
            ("ready", u64::from(health[i])),
            ("assigned_total", routing.assignments[i]),
            ("waiting", owner.waiting as u64),
            ("waiting_tokens", owner.waiting_tokens as u64),
            ("active", owner.active as u64),
            ("paused", owner.paused as u64),
            ("completed_total", owner.completed),
            ("failed_total", owner.failed),
            ("cancelled_total", owner.cancelled),
            ("output_tokens_total", owner.committed),
            ("reused_tokens_total", owner.reused_positions),
            ("pages_live", owner.pages.live as u64),
            ("pages_reserved", owner.pages.reserved as u64),
        ] {
            let _ = writeln!(output, r#"vulk_replica_{name}{{replica="{i}"}} {value}"#);
        }
        let _ = writeln!(
            output,
            r#"vulk_replica_oldest_seconds{{replica="{i}"}} {}"#,
            owner.oldest.as_secs_f64()
        );
        if let Some(t) = owner.ttft.percentile(95) {
            let _ = writeln!(
                output,
                r#"vulk_replica_ttft_seconds_p95{{replica="{i}"}} {}"#,
                t.as_secs_f64()
            );
        }
    }
    let draft = if d.draft_pages > 0 {
        e.draft_precision.to_string()
    } else {
        "off".to_string()
    };
    let _ = writeln!(
        output,
        r#"vulk_model_info{{architecture="{:?}",backend="cuda",precision="{}",draft="{}"}} 1"#,
        a.client.family(),
        e.precision,
        draft
    );
    for (width, count) in d.widths.iter().enumerate() {
        let _ = writeln!(output, "vulk_draft_width_{width}_total {count}");
    }
    for (name, ms) in &e.device_ms {
        let _ = writeln!(output, "vulk_device_{name}_seconds_total {}", ms / 1000.);
    }
    for (name, times) in [
        ("ttft", &m.ttft),
        ("itl", &m.itl),
        ("visible_gap", &m.visible_gap),
        ("kv_transfer", &m.kv.transfer),
        ("queue", &m.queue_delay),
        ("sample_readback", &m.sampling),
    ] {
        for p in [50, 95, 99] {
            if let Some(d) = times.percentile(p) {
                let _ = writeln!(output, "vulk_{name}_seconds_p{p} {}", d.as_secs_f64());
            }
        }
    }
    output
}
