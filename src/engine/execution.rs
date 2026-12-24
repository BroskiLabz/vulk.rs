//! Worker-local choices. A direct run remains available for differential tests.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profiling {
    #[default]
    Off,
    Summary,
    Detailed,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum OffloadPolicy {
    #[default]
    Off,
    Always,
    Auto,
}

impl std::str::FromStr for OffloadPolicy {
    type Err = ModelError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "always" => Ok(Self::Always),
            "auto" => Ok(Self::Auto),
            _ => Err(ModelError::Config("KV offload must be off, always or auto")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffloadConfig {
    pub policy: OffloadPolicy,
    /// Deployment-wide budget for saved histories. Pinned staging is reported separately.
    pub host_bytes: usize,
}

impl OffloadConfig {
    pub fn bytes(self) -> Result<usize, ModelError> {
        if self.host_bytes > isize::MAX as usize
            || (self.host_bytes == 0) != (self.policy == OffloadPolicy::Off)
        {
            return Err(ModelError::Config(
                "KV offload needs a positive bounded host budget, zero when off",
            ));
        }
        Ok(self.host_bytes)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutionOptions {
    pub offload: OffloadConfig,
    pub kv_precision: crate::model::KvPrecision,
    pub precision: crate::model::WeightPrecision,
    pub draft_precision: crate::model::WeightPrecision,
    pub fused: bool,
    pub attention: bool,
    pub compact_sampling: bool,
    pub graphs: bool,
    pub overlap: bool,
    pub profile: Profiling,
}

impl ExecutionOptions {
    pub fn check(self, spec: &SpeculationConfig) -> Result<(), ModelError> {
        spec.check()?;
        self.kv_precision.check_weights(self.precision)?;
        self.offload.bytes()?;
        if self.draft_precision != crate::model::WeightPrecision::Fp16 && spec.model().is_none() {
            return Err(ModelError::Config("quantized draft requires a draft model"));
        }
        Ok(())
    }
    pub(crate) fn for_draft(self) -> Self {
        Self {
            offload: OffloadConfig::default(),
            precision: self.draft_precision,
            kv_precision: crate::model::KvPrecision::Fp16,
            ..self
        }
    }
    pub fn optimized() -> Self {
        Self {
            offload: Default::default(),
            kv_precision: Default::default(),
            precision: Default::default(),
            draft_precision: Default::default(),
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
    pub pipeline_batches: u64,
    pub pipeline_overlaps: u64,
    pub transfer_bytes: u64,
    /// Host time in link calls, including waits for preceding GPU work.
    pub transfer_time: Duration,
    pub pipeline_errors: u64,
    pub stage_replays: u64,
    pub stage_direct: u64,
    pub direct: u64,
    pub graph_replays: u64,
    pub graph_fallbacks: u64,
    pub captures: usize,
    pub capture_failures: usize,
    pub capture_time: Duration,
    pub graph_bytes: usize,
    pub pinned_bytes: usize,
    pub workspace_bytes: u64,
    pub precision: crate::model::WeightPrecision,
    pub draft_precision: crate::model::WeightPrecision,
    /// Resident weights including scales, across target stages and any loaded draft.
    pub weight_bytes: u64,
    pub scale_bytes: u64,
    pub quantization_workspace_bytes: u64,
    pub weight_conversion: Duration,
    pub quantized_projections: u64,
    pub projection_fallbacks: u64,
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

impl ExecutionMetrics {
    pub(crate) fn account_weights(&mut self, model: &Qwen2<'_>) {
        self.weight_bytes += model.footprint.resident;
        self.scale_bytes += model.footprint.scale_bytes;
        self.quantization_workspace_bytes += 2 * model.footprint.scratch as u64;
        self.weight_conversion += model.conversion;
    }
}
