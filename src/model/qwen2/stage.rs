//! A contiguous partition of a packed Qwen2 model. Only boundary activations
//! move between devices. Each worker retains the KV pages of its own layers.
use super::*;
use crate::batch::Batch;
use cudarc::driver::{CudaGraph, CudaViewMut};

#[derive(Clone, Debug)]
pub(crate) struct Stage {
    pub layers: Range<usize>,
    pub context: usize,
    pub capacities: (usize, usize),
    pub pages: u32,
    pub options: ExecutionOptions,
}

impl Stage {
    fn layout(&self, config: &Config) -> Result<Layout, ForwardError> {
        let prefix = self.layers.start == 0 && self.layers.end < config.layers();
        let suffix = self.layers.start > 0 && self.layers.end == config.layers();
        if self.layers.is_empty() || !(prefix || suffix) {
            return Err(CudaError::Layout.into());
        }
        let mut layout = Qwen2::pooled_layout(config, self.context, self.options)?;
        layout.layers = self.layers.len();
        layout.with_head = prefix;
        layout.scores = self.capacities.1;
        layout.size_pool(config, u64::MAX, Some(self.pages), self.capacities.0)?;
        Ok(layout)
    }

    // Checkpoint::open enforces these shapes. Concatenating the projections
    // changes the number of allocations, never their total element count.
    pub(super) fn weight_bytes(&self, config: &Config) -> Result<u64, CudaError> {
        let h = config.hidden_size() as u128;
        let kv = (config.0.num_key_value_heads * config.head_dim()) as u128;
        let m = config.0.intermediate_size as u128;
        let matrices = h * (2 * h + 2 * kv + 3 * m);
        let biases_and_norms = h + 2 * kv + 2 * h;
        let tied = if self.layers.start == 0 {
            h * (config.vocab_size() as u128 + 1)
        } else {
            0
        };
        let elements = (matrices + biases_and_norms) * self.layers.len() as u128 + tied;
        (2 * elements).try_into().map_err(|_| CudaError::Layout)
    }
}

impl<'gpu> Qwen2<'gpu> {
    pub(crate) fn stage_required(config: &Config, stage: &Stage) -> Result<u64, ForwardError> {
        let layout = stage.layout(config)?;
        stage
            .weight_bytes(config)?
            .checked_add(layout.bytes() + layout.sampler_bytes())
            .ok_or(CudaError::Layout.into())
    }

    pub(crate) fn stage(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        stage: &Stage,
    ) -> Result<Self, ForwardError> {
        let layout = stage.layout(&config)?;
        Self::load_inner(
            gpu,
            dir,
            config,
            layout,
            Some((stage.capacities, Some(stage.pages))),
            Some(stage),
        )
    }

    pub(super) fn is_prefix(&self) -> bool {
        self.head.is_some() && self.layers.len() < self.config.layers()
    }

    /// The second stage modifies its input in place. Warm-up and replay need
    /// identical inputs even though no preceding stage runs during capture.
    pub(crate) fn graph_probe(
        &mut self,
        batch: &Batch,
        graph: Option<&CudaGraph>,
    ) -> Result<CudaView<'_, f16>, ForwardError> {
        if self.head.is_none() {
            let stream = self.gpu.stream();
            stream
                .memset_zeros(&mut self.stage_input(batch.ids.len())?)
                .map_err(CudaError::from)?;
        }
        self.dispatch(batch, &Timeline::default(), graph)?
            .ok_or(CudaError::Layout.into())
    }

    pub(crate) fn forward_stage(
        &mut self,
        batch: &Batch,
        timeline: &Timeline,
        graph: Option<&CudaGraph>,
    ) -> Result<CudaView<'_, f16>, ForwardError> {
        if !self.is_prefix() {
            return Err(CudaError::Layout.into());
        }
        self.dispatch(batch, timeline, graph)?
            .ok_or(CudaError::Layout.into())
    }

    pub(crate) fn stage_input(
        &mut self,
        rows: usize,
    ) -> Result<CudaViewMut<'_, f16>, ForwardError> {
        if self.head.is_some() || rows == 0 || rows > self.step_capacity() {
            return Err(CudaError::Layout.into());
        }
        Ok(self
            .workspace
            .hidden
            .slice_mut(..rows * self.config.hidden_size()))
    }

    /// Reborrow the prefix output after receiving an earlier microbatch.
    pub(crate) fn stage_output(&self, rows: usize) -> Result<CudaView<'_, f16>, ForwardError> {
        if !self.is_prefix() || rows == 0 || rows > self.step_capacity() {
            return Err(CudaError::Layout.into());
        }
        Ok(self
            .workspace
            .hidden
            .slice(..rows * self.config.hidden_size()))
    }

    pub(crate) fn finish_stage(
        &mut self,
        batch: &Batch,
        timeline: &Timeline,
        graph: Option<&CudaGraph>,
    ) -> Result<Option<CudaView<'_, f16>>, ForwardError> {
        if self.head.is_some() {
            return Err(CudaError::Layout.into());
        }
        self.dispatch(batch, timeline, graph)
    }

    /// After the last prefix launch, Q is dead. Reserve it for all selected
    /// rows in scheduler order, leaving the outgoing hidden rows untouched.
    pub(crate) fn return_rows(
        &mut self,
        scores: usize,
    ) -> Result<CudaViewMut<'_, f16>, ForwardError> {
        let n = self.score_elements(scores)?;
        Ok(self.workspace.q.slice_mut(..n))
    }

    fn score_elements(&self, scores: usize) -> Result<usize, ForwardError> {
        let head = self.head.as_ref().ok_or(CudaError::Layout)?;
        if !self.is_prefix() || scores == 0 || scores > head.logits.len() / self.config.vocab_size()
        {
            return Err(CudaError::Layout.into());
        }
        Ok(scores * self.config.hidden_size())
    }

    pub(crate) fn project(&mut self, scores: usize) -> Result<CudaView<'_, f16>, ForwardError> {
        let n = self.score_elements(scores)?;
        let head = self.head.as_mut().ok_or(CudaError::Layout)?;
        head.project(
            self.gpu,
            &self.config,
            self.workspace.q.slice(..n),
            &mut self.workspace.norm,
            |_, _| {},
        )?;
        Ok(head.logits.slice(..scores * self.config.vocab_size()))
    }
}
