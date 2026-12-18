//! Worker-local choices. A direct run remains available for differential tests.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profiling {
    #[default]
    Off,
    Summary,
    Detailed,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutionOptions {
    pub fused: bool,
    pub attention: bool,
    pub compact_sampling: bool,
    pub graphs: bool,
    pub overlap: bool,
    pub profile: Profiling,
}

impl ExecutionOptions {
    pub fn optimized() -> Self {
        Self {
            fused: true,
            attention: true,
            compact_sampling: true,
            graphs: true,
            overlap: true,
            profile: Profiling::Off,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ExecutionMetrics {
    pub direct: u64,
    pub graph_replays: u64,
    pub graph_fallbacks: u64,
    pub captures: usize,
    pub capture_failures: usize,
    pub capture_time: Duration,
    pub graph_bytes: usize,
    pub pinned_bytes: usize,
    pub workspace_bytes: u64,
    pub prepared: u64,
    pub reused: u64,
    pub rebuilt: u64,
    pub overlapped: u64,
    pub planning: Duration,
    pub preview: Duration,
    pub wait: Duration,
    pub commit: Duration,
    /// Accumulated CUDA event intervals. Empty with profiling disabled.
    pub device_ms: std::collections::BTreeMap<&'static str, f64>,
}
