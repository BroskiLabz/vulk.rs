use super::*;

impl Client {
    /// Queue gauges reflect new assignments even between owner snapshots.
    pub fn replica_metrics(&self) -> Vec<Metrics> {
        self.owners()
            .iter()
            .map(|owner| {
                let mut metrics = owner
                    .snapshot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let q = owner.lock();
                metrics.waiting = q.waiting.len();
                metrics.waiting_tokens = q.tokens;
                metrics.rejected = q.rejected;
                metrics.active = q.load.active;
                metrics.paused = q.load.paused;
                metrics.pages = q.load.pages;
                metrics.oldest = q
                    .load
                    .oldest
                    .into_iter()
                    .chain(q.waiting.iter().map(|s| s.arrival))
                    .min()
                    .map_or(Duration::ZERO, |t| t.elapsed());
                metrics
            })
            .collect()
    }

    pub fn replica_health(&self) -> Vec<bool> {
        self.owners()
            .iter()
            .map(|owner| !owner.lock().closed)
            .collect()
    }

    /// Totals across all owners, including failed ones. Peak batch is the
    /// largest individual batch. Pool the last 1024 observations *per owner*
    /// for percentiles, preserving the shape of each latency distribution.
    pub fn metrics(&self) -> Metrics {
        self.aggregate(&self.replica_metrics())
    }

    pub(crate) fn aggregate(&self, replicas: &[Metrics]) -> Metrics {
        let mut m = Metrics::default();
        for r in replicas {
            m.execution.precision = r.execution.precision;
            m.execution.draft_precision = r.execution.draft_precision;
            macro_rules! add {
                ($($($field:ident).+),+ $(,)?) => { $(m.$($field).+ += r.$($field).+;)+ };
            }
            m.kv.page_bytes = r.kv.page_bytes;
            add!(
                kv.payload_bytes,
                kv.scale_bytes,
                kv.draft_bytes,
                kv.host_capacity,
                kv.host_used,
                kv.pinned_bytes,
                kv.inflight_pages,
                kv.saved_requests,
                kv.offloads,
                kv.restores,
                kv.offload_bytes,
                kv.restore_bytes,
                kv.transfer_time,
                kv.ineligible,
                kv.capacity_misses,
                kv.deadline_skips,
                kv.cost_skips,
                kv.transfer_failures,
                kv.fallbacks,
                kv.overlaps,
                steps,
                positions,
                committed,
                sampled,
                top_k,
                top_p,
                invalid_rows,
                scored,
                prefilled,
                stalled,
                logprob_rows,
                mixed_steps,
                admitted,
                rejected,
                completed,
                cancelled,
                failed,
                no_text,
                reused_positions,
                preemptions,
                replayed_positions,
                gap_misses,
                active,
                paused,
                waiting,
                waiting_tokens,
                pages.free,
                pages.live,
                pages.idle,
                pages.reserved,
                pages.evictions,
                execution.pipeline_batches,
                execution.pipeline_overlaps,
                execution.transfer_bytes,
                execution.transfer_time,
                execution.pipeline_errors,
                execution.stage_replays,
                execution.stage_direct,
                execution.direct,
                execution.graph_replays,
                execution.graph_fallbacks,
                execution.captures,
                execution.capture_failures,
                execution.capture_time,
                execution.graph_bytes,
                execution.pinned_bytes,
                execution.workspace_bytes,
                execution.weight_bytes,
                execution.scale_bytes,
                execution.quantization_workspace_bytes,
                execution.weight_conversion,
                execution.quantized_projections,
                execution.projection_fallbacks,
                execution.prepared,
                execution.reused,
                execution.rebuilt,
                execution.overlapped,
                execution.planning,
                execution.preview,
                execution.wait,
                execution.commit,
                speculation.proposed,
                speculation.accepted,
                speculation.corrections,
                speculation.bonuses,
                speculation.terminal_accepts,
                speculation.abandoned,
                speculation.rolled_back,
                speculation.fallbacks,
                speculation.history,
                speculation.model,
                speculation.draft_time,
                speculation.verification_time,
                speculation.draft_pages,
                speculation.draft_used,
                speculation.draft_positions
            );
            m.peak_batch = m.peak_batch.max(r.peak_batch);
            m.oldest = m.oldest.max(r.oldest);
            m.speculation.draft_disabled |= r.speculation.draft_disabled;
            for (count, n) in m.speculation.widths.iter_mut().zip(r.speculation.widths) {
                *count += n;
            }
            for (name, ms) in &r.execution.device_ms {
                *m.execution.device_ms.entry(name).or_default() += ms;
            }
            for (out, input) in [
                (&mut m.kv.transfer, &r.kv.transfer),
                (&mut m.sampling, &r.sampling),
                (&mut m.ttft, &r.ttft),
                (&mut m.itl, &r.itl),
                (&mut m.visible_gap, &r.visible_gap),
                (&mut m.queue_delay, &r.queue_delay),
            ] {
                out.0.extend(&input.0);
            }
        }
        // A failed dispatch never reached any owner queue.
        if let Some(routes) = &self.1 {
            m.rejected += routes.state().metrics.rejected;
        }
        m
    }
}
