//! Shared Qwen2.5 and SmolLM2 cold and cached execution. No request state is committed here.
use super::{
    Checkpoint, Config, ModelError, WeightPrecision,
    quantization::{PackedWeight, WeightFootprint},
};
use crate::cuda::{Cuda, CudaError, LinearWeight, Timeline};
use crate::engine::ExecutionOptions;
use cudarc::driver::{CudaSlice, CudaView};
use half::f16;
use std::{ops::Range, path::Path};
use thiserror::Error;

mod stage;
mod workspace;
pub(crate) use stage::Stage;
use workspace::{Layout, Workspace};
type Buffer = CudaSlice<f16>;

#[derive(Debug, Error)]
pub enum ForwardError {
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error("uploading {name}: {source}")]
    Weight { name: String, source: CudaError },
    #[error("need {required} bytes including CUDA headroom, only {free} free")]
    Memory { required: u64, free: usize },
    #[error("expected 1..={capacity} input tokens, received {length}")]
    Length { length: usize, capacity: usize },
    #[error("layer {layer}, {operation}: {source}")]
    Layer {
        layer: usize,
        operation: &'static str,
        source: CudaError,
    },
}

enum AttentionProjections {
    Split {
        qkv: Box<[LinearWeight; 3]>,
        bias: Option<Box<[Buffer; 3]>>,
    },
    Fused {
        qkv: LinearWeight,
        bias: Option<Buffer>,
    },
}
enum GateUp {
    Split([LinearWeight; 2]),
    Fused(LinearWeight),
}
struct Layer {
    input: Buffer,
    attention: AttentionProjections,
    output: LinearWeight,
    post: Buffer,
    gate_up: GateUp,
    down: LinearWeight,
}

/// Limit host staging to one projection (or one concatenated group).
struct Loader<'a> {
    gpu: &'a Cuda,
    checkpoint: Checkpoint,
    precision: WeightPrecision,
    conversion: std::time::Duration,
}

impl Loader<'_> {
    fn read(&mut self, prefix: &str, names: &[&str]) -> Result<Vec<f16>, ForwardError> {
        let mut host = Vec::new();
        for &key in names {
            let name = format!("{prefix}{key}");
            let tensor = self
                .checkpoint
                .load(&name)
                .map_err(|e| ModelError::Weights(format!("{name}: {e}")))?;
            if host.is_empty() {
                host = tensor;
            } else {
                host.try_reserve_exact(tensor.len())
                    .map_err(|e| ModelError::Weights(e.to_string()))?;
                host.extend_from_slice(&tensor);
            }
        }
        Ok(host)
    }
    fn upload(&mut self, prefix: &str, names: &[&str]) -> Result<Buffer, ForwardError> {
        let host = self.read(prefix, names)?;
        self.gpu
            .stream()
            .clone_htod(&host)
            .map_err(|e| ForwardError::Weight {
                name: format!("{prefix}{names:?}"),
                source: e.into(),
            })
    }
    fn matrix(
        &mut self,
        prefix: &str,
        names: &[&str],
        width: usize,
    ) -> Result<LinearWeight, ForwardError> {
        if self.precision == WeightPrecision::Fp16 {
            return Ok(LinearWeight::Fp16(self.upload(prefix, names)?));
        }
        let q = if self.precision.is_prepacked() {
            self.checkpoint.packed_matrix(prefix, names, width)?
        } else {
            let host = self.read(prefix, names)?;
            let start = std::time::Instant::now();
            let q = PackedWeight::pack(&host, width, self.precision)?;
            self.conversion += start.elapsed();
            q
        };
        LinearWeight::packed(
            self.gpu,
            q.precision(),
            q.rows(),
            width,
            q.bytes(),
            q.scales(),
        )
        .map_err(|source| ForwardError::Weight {
            name: format!("{prefix}{names:?}"),
            source,
        })
    }
}

impl Layer {
    fn load(
        loader: &mut Loader<'_>,
        config: &Config,
        prefix: &str,
        layout: &Layout,
    ) -> Result<Self, ForwardError> {
        let h = config.hidden_size();
        let [q, k, v] = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ];
        let [qb, kb, vb] = [
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
        ];
        let [gate, up] = ["mlp.gate_proj.weight", "mlp.up_proj.weight"];
        let attention = if layout.fused {
            AttentionProjections::Fused {
                qkv: loader.matrix(prefix, &[q, k, v], h)?,
                bias: config
                    .attention_bias()
                    .then(|| loader.upload(prefix, &[qb, kb, vb]))
                    .transpose()?,
            }
        } else {
            AttentionProjections::Split {
                qkv: Box::new([
                    loader.matrix(prefix, &[q], h)?,
                    loader.matrix(prefix, &[k], h)?,
                    loader.matrix(prefix, &[v], h)?,
                ]),
                bias: if config.attention_bias() {
                    Some(Box::new([
                        loader.upload(prefix, &[qb])?,
                        loader.upload(prefix, &[kb])?,
                        loader.upload(prefix, &[vb])?,
                    ]))
                } else {
                    None
                },
            }
        };
        let gate_up = if layout.fused_gate_up() {
            GateUp::Fused(loader.matrix(prefix, &[gate, up], h)?)
        } else {
            GateUp::Split([
                loader.matrix(prefix, &[gate], h)?,
                loader.matrix(prefix, &[up], h)?,
            ])
        };
        Ok(Self {
            input: loader.upload(prefix, &["input_layernorm.weight"])?,
            attention,
            output: loader.matrix(prefix, &["self_attn.o_proj.weight"], h)?,
            post: loader.upload(prefix, &["post_attention_layernorm.weight"])?,
            gate_up,
            down: loader.matrix(
                prefix,
                &["mlp.down_proj.weight"],
                config.intermediate_size(),
            )?,
        })
    }
}

/// The embedding is also the output matrix. A partition owns all of this or none.
struct TiedHead {
    embedding: Buffer,
    norm: Buffer,
    logits: Buffer,
}

impl TiedHead {
    fn project(
        &mut self,
        gpu: &Cuda,
        config: &Config,
        selected: CudaView<'_, f16>,
        scratch: &mut Buffer,
        mut observe: impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        let h = config.hidden_size();
        let n = selected.len();
        let scores = n / h;
        if scores == 0
            || !n.is_multiple_of(h)
            || n > scratch.len()
            || scores > self.logits.len() / config.vocab_size()
        {
            return Err(CudaError::Layout.into());
        }
        gpu.rms_norm(
            selected,
            &self.norm,
            config.0.rms_norm_eps,
            scratch.slice_mut(..n),
        )?;
        observe("final", scratch.slice(..n));
        gpu.linear_into(
            scratch.slice(..n),
            &self.embedding,
            h,
            self.logits.slice_mut(..scores * config.vocab_size()),
        )?;
        Ok(())
    }
}

/// A worker's immutable weights and reusable scratch on one CUDA stream.
pub struct Qwen2<'gpu> {
    gpu: &'gpu Cuda,
    config: Config,
    head: Option<TiedHead>,
    first_layer: usize,
    layers: Vec<Layer>,
    workspace: Workspace,
    pub(crate) workspace_bytes: u64,
    pub(crate) footprint: WeightFootprint,
    pub(crate) conversion: std::time::Duration,
}

impl<'gpu> Qwen2<'gpu> {
    /// Validate the whole snapshot, then convert and transfer one tensor at a time.
    pub fn load(gpu: &'gpu Cuda, dir: &Path) -> Result<Self, ForwardError> {
        Self::open(gpu, dir, Config::load(dir)?, None)
    }

    pub fn load_with_precision(
        gpu: &'gpu Cuda,
        dir: &Path,
        precision: WeightPrecision,
    ) -> Result<Self, ForwardError> {
        Self::open_with_precision(gpu, dir, Config::load(dir)?, None, precision)
    }

    pub(crate) fn open(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: Option<usize>,
    ) -> Result<Self, ForwardError> {
        Self::open_with_precision(gpu, dir, config, context, WeightPrecision::Fp16)
    }
    pub(crate) fn open_with_precision(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: Option<usize>,
        precision: WeightPrecision,
    ) -> Result<Self, ForwardError> {
        let mut layout = Layout::new(&config, context)?;
        layout.set_precision(&config, precision)?;
        Self::load_inner(gpu, dir, config, layout, None, None)
    }
    pub(crate) fn pooled(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: usize,
        capacities: (usize, usize),
        pages: Option<u32>,
        options: ExecutionOptions,
    ) -> Result<(Self, u32), ForwardError> {
        let layout = Self::pooled_layout(&config, context, options)?;
        let model = Self::load_inner(gpu, dir, config, layout, Some((capacities, pages)), None)?;
        let count = model.workspace.cache[0].len()
            / (crate::model::cache::BLOCK
                * model.config.0.num_key_value_heads
                * model.config.head_dim());
        Ok((model, count as u32))
    }

    fn pooled_layout(
        config: &Config,
        context: usize,
        options: ExecutionOptions,
    ) -> Result<Layout, ForwardError> {
        let mut layout = Layout::with_kv(config, Some(context), options.kv_precision)?;
        layout.tiled = options.attention && crate::model::cache::BLOCK == 16;
        layout.fused = options.fused
            && config.0.intermediate_size
                >= config.0.hidden_size + 2 * config.0.num_key_value_heads * config.head_dim()
            && config.0.intermediate_size <= u32::MAX as usize / (2 * workspace::STEP)
            && config.0.num_attention_heads + 2 * config.0.num_key_value_heads <= 65535;
        layout.set_precision(config, options.precision)?;
        Ok(layout)
    }

    pub(crate) fn required(
        dir: &Path,
        config: &Config,
        context: usize,
        capacities: (usize, usize),
        pages: u32,
        options: ExecutionOptions,
    ) -> Result<u64, ForwardError> {
        let mut layout = Self::pooled_layout(config, context, options)?;
        let workspace = layout.pool_minimum(config, capacities, Some(pages))?;
        Checkpoint::open(dir, config)?;
        WeightFootprint::new(config, 0..config.layers(), layout.precision, layout.fused)?
            .resident
            .checked_add(workspace)
            .ok_or(CudaError::Layout.into())
    }

    fn load_inner(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        mut layout: Layout,
        pool: Option<((usize, usize), Option<u32>)>,
        stage: Option<&Stage>,
    ) -> Result<Self, ForwardError> {
        let checkpoint =
            Checkpoint::open_for(dir, &config, layout.precision, layout.kv.precision())?;
        let stream = gpu.stream();
        // Leave room for library workspaces, allocator rounding and lazy module loads.
        let headroom = if pool.is_some() {
            512u64 << 20
        } else {
            256u64 << 20
        };
        let indices = stage.map_or(0..config.layers(), |s| s.layers.clone());
        let footprint =
            WeightFootprint::new(&config, indices.clone(), layout.precision, layout.fused)?;
        let workspace = match pool {
            Some((capacities, pages)) => layout.pool_minimum(&config, capacities, pages)?,
            None => layout.bytes(),
        };
        let required = footprint
            .resident
            .checked_add(workspace + headroom)
            .ok_or(CudaError::Layout)?;
        let (free, _) = stream.context().mem_get_info().map_err(CudaError::from)?;
        if required > free as u64 {
            return Err(ForwardError::Memory { required, free });
        }
        let mut loader = Loader {
            gpu,
            checkpoint,
            precision: layout.precision,
            conversion: Default::default(),
        };
        let tied = if layout.with_head {
            Some((
                loader.upload("", &["model.embed_tokens.weight"])?,
                loader.upload("", &["model.norm.weight"])?,
            ))
        } else {
            None
        };
        let first_layer = indices.start;
        let layers = indices
            .map(|i| Layer::load(&mut loader, &config, &format!("model.layers.{i}."), &layout))
            .collect::<Result<_, _>>()?;
        if let Some(((sequences, _), pages)) = pool {
            stream.synchronize().map_err(CudaError::from)?;
            let (free, _) = stream.context().mem_get_info().map_err(CudaError::from)?;
            layout.size_pool(
                &config,
                (free as u64).saturating_sub(headroom),
                pages,
                sequences,
            )?;
        }
        let head = match tied {
            Some((embedding, norm)) => Some(TiedHead {
                embedding,
                norm,
                logits: stream
                    .alloc_zeros(layout.logits())
                    .map_err(CudaError::from)?,
            }),
            None => None,
        };
        let workspace_bytes = layout.bytes();
        let workspace = Workspace::new(gpu, &config, layout)?;
        stream.synchronize().map_err(CudaError::from)?;
        Ok(Self {
            gpu,
            config,
            head,
            first_layer,
            layers,
            workspace,
            workspace_bytes,
            footprint,
            conversion: loader.conversion,
        })
    }

    /// Account for replayed launches too. Input width differs only for down_proj.
    pub(crate) fn count_projections(
        &self,
        rows: usize,
        stats: &mut crate::engine::ExecutionMetrics,
    ) {
        if self.footprint.scale_bytes == 0 {
            return;
        }
        let first = &self.layers[0];
        let fused = matches!(first.attention, AttentionProjections::Fused { .. });
        let qkv = if fused { 1 } else { 3 };
        let gate_up = if matches!(first.gate_up, GateUp::Fused(_)) {
            1
        } else {
            2
        };
        let n = qkv + gate_up + 2;
        let layers = self.layers.len() as u64;
        let fallback = |width| u64::from(!crate::cuda::fused_supported(fused, rows, width));
        stats.quantized_projections += n * layers;
        stats.projection_fallbacks += ((n - 1) * fallback(self.config.hidden_size())
            + fallback(self.config.intermediate_size()))
            * layers;
    }

    pub(crate) fn long_attention(&self) -> bool {
        self.workspace
            .packed
            .as_ref()
            .is_some_and(|batch| batch.plan.fast)
    }

    pub(crate) fn pinned_bytes(&self) -> usize {
        self.workspace
            .packed
            .as_ref()
            .map_or(0, |b| b.pinned_bytes())
    }
    pub(crate) fn kv_page_bytes(&self) -> usize {
        self.workspace.page_bytes
    }

    pub(crate) fn kv(&mut self) -> &mut [crate::cuda::LayerKv] {
        &mut self.workspace.cache
    }

    pub(crate) fn layers(&self) -> usize {
        self.layers.len()
    }
    pub(crate) fn step_capacity(&self) -> usize {
        self.workspace.ids.len()
    }

    /// Enqueue one cold prefill (1..=256 valid token IDs, subject to model context).
    /// Borrow the final vocabulary row until the next call. Consume on the same stream
    /// or synchronize before reading elsewhere. Execution errors can surface at sync.
    pub fn forward(&mut self, ids: &[u32]) -> Result<&CudaSlice<f16>, ForwardError> {
        self.execute(ids, 0, true, |_, _| {})?;
        Ok(&self.head.as_ref().ok_or(CudaError::Layout)?.logits)
    }

    /// Only the request owner may supply a committed prefix. An unfinished chunk has no scores.
    pub(crate) fn append(
        &mut self,
        ids: &[u32],
        start: usize,
        score: bool,
    ) -> Result<Option<&Buffer>, ForwardError> {
        if self.workspace.packed.is_some() {
            let mut batch = crate::batch::Batch::new(self.workspace.layout.capacity);
            let end = start.checked_add(ids.len()).ok_or(CudaError::Layout)?;
            batch.push(
                ids,
                start,
                0..end.div_ceil(crate::model::cache::BLOCK) as u32,
                score,
            )?;
            self.dispatch(&batch, &Timeline::default(), None)?;
        } else {
            self.execute(ids, start, score, |_, _| {})?;
        }
        Ok(score.then_some(&self.head.as_ref().ok_or(CudaError::Layout)?.logits))
    }

    #[cfg(test)]
    pub(crate) fn packed(
        &mut self,
        b: &crate::batch::Batch,
    ) -> Result<Option<CudaView<'_, f16>>, ForwardError> {
        self.dispatch(b, &Timeline::default(), None)
    }
    pub(crate) fn dispatch(
        &mut self,
        b: &crate::batch::Batch,
        timeline: &Timeline,
        graph: Option<&cudarc::driver::CudaGraph>,
    ) -> Result<Option<CudaView<'_, f16>>, ForwardError> {
        let w = &mut self.workspace;
        if b.ids.len() > w.ids.len() {
            return Err(CudaError::Layout.into());
        }
        let rows = b.scores.len();
        if let Some(head) = &self.head {
            self.gpu.check_ids(
                &b.ids,
                &w.ids,
                &head.embedding,
                b.ids.len() * self.config.hidden_size(),
            )?;
        }
        w.packed
            .as_mut()
            .ok_or(CudaError::Layout)?
            .upload(self.gpu, b, &w.angles, &mut w.ids)?;
        timeline.mark(self.gpu, "metadata")?;
        if let Some(g) = graph {
            g.launch().map_err(CudaError::from)?;
            timeline.mark(self.gpu, "graph")?;
        } else {
            self.record_forward(b, timeline)?;
        }
        // Graph probes compare exactly what leaves each stage. The prefix
        // always sends all rows, even on chunks without a score.
        if self.is_prefix() {
            return Ok(Some(self.stage_output(b.ids.len())?));
        }
        Ok((rows > 0).then(|| match &self.head {
            Some(head) => head.logits.slice(..rows * self.config.vocab_size()),
            None => self.workspace.q.slice(..rows * self.config.hidden_size()),
        }))
    }

    pub(crate) fn record_forward(
        &mut self,
        b: &crate::batch::Batch,
        timeline: &Timeline,
    ) -> Result<(), ForwardError> {
        self.run_rows(&b.ids, 0, b.scores.len(), timeline, |_, _, _| {})
    }

    fn execute(
        &mut self,
        ids: &[u32],
        start: usize,
        score: bool,
        mut observe: impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        if self.workspace.packed.is_some() {
            return Err(CudaError::Layout.into());
        }
        self.run_rows(
            ids,
            start,
            usize::from(score),
            &Timeline::default(),
            |i, name, row| {
                if i == 0 && !matches!(name, "down" | "raw_q" | "raw_k" | "raw_v") {
                    observe(name, row);
                }
            },
        )
    }

    fn run_rows(
        &mut self,
        ids: &[u32],
        start: usize,
        scores: usize,
        timeline: &Timeline,
        mut observe: impl FnMut(usize, &str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        let prefix = self.is_prefix();
        let gpu = self.gpu;
        let w = &mut self.workspace;
        let t = ids.len();
        if t == 0 || t > w.ids.len() {
            return Err(ForwardError::Length {
                length: t,
                capacity: w.ids.len(),
            });
        }
        if start != 0 && w.cache.len() != self.layers.len() {
            return Err(CudaError::Layout.into());
        }
        let span = Step {
            timeline,
            first_layer: self.first_layer,
            start,
            tokens: t,
            kv: if w.packed.is_some() {
                0..t * self.config.0.num_key_value_heads * self.config.head_dim()
            } else {
                w.layout.range(start, t)?
            },
        };
        let p = &self.config.0;
        let h = p.hidden_size;
        let n = t * h;
        if let Some(head) = &self.head {
            if w.packed.is_some() {
                gpu.embed_uploaded(t, &w.ids, &head.embedding, w.hidden.slice_mut(..n))?;
            } else {
                gpu.embedding(ids, &mut w.ids, &head.embedding, w.hidden.slice_mut(..n))?;
            }
            timeline.mark(gpu, "embedding")?;
            observe(0, "embedding", w.hidden.slice(..n));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, &self.config, w, &span, i, &mut observe)?;
            if self.first_layer + i + 1 == self.config.layers() / 2 {
                observe(0, "middle", w.hidden.slice(..n));
            }
        }
        timeline.mark(gpu, "transformer")?;
        if scores == 0 || prefix {
            return Ok(());
        }
        let selected = if let Some(batch) = &w.packed {
            batch.gather(gpu, &w.hidden, &mut w.q)?;
            w.q.slice(..scores * h)
        } else {
            w.hidden.slice(n - h..n)
        };
        if let Some(head) = &mut self.head {
            head.project(gpu, &self.config, selected, &mut w.norm, |name, row| {
                observe(0, name, row)
            })?;
        }
        Ok(())
    }
}

struct Step<'a> {
    timeline: &'a Timeline,
    first_layer: usize,
    start: usize,
    tokens: usize,
    kv: Range<usize>,
}

impl Layer {
    fn run(
        &self,
        gpu: &Cuda,
        config: &Config,
        w: &mut Workspace,
        step: &Step<'_>,
        layer: usize,
        observe: &mut impl FnMut(usize, &str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        let p = &config.0;
        let t = step.tokens;
        // A cold pass shares one scratch pair. Cached execution keeps one pair per layer.
        let slot = if w.cache.len() == 1 { 0 } else { layer };
        let cache = &mut w.cache[slot];
        // KV pages are local while errors and observations use checkpoint indices.
        let layer = step.first_layer + layer;
        let h = p.hidden_size;
        let n = t * h;

        let m = t * p.intermediate_size;
        let check = |operation| {
            move |source| ForwardError::Layer {
                layer,
                operation,
                source,
            }
        };
        let mut trace = |name: &str, view: CudaView<'_, f16>| {
            observe(layer, name, view);
        };

        gpu.rms_norm(
            w.hidden.slice(..n),
            &self.input,
            p.rms_norm_eps,
            w.norm.slice_mut(..n),
        )
        .map_err(check("input norm"))?;
        step.timeline.layer(gpu, "norm")?;
        trace("norm", w.norm.slice(..n));
        let fused = matches!(self.attention, AttentionProjections::Fused { .. });
        let tiled = gpu.experimental_mlp()
            && t == 128
            && w.packed.as_ref().is_some_and(|b| b.plan.tiles != 0);
        let mut project = |x: CudaView<'_, f16>,
                           weight: &LinearWeight,
                           width,
                           out: cudarc::driver::CudaViewMut<'_, f16>| {
            if tiled && let LinearWeight::Fp16(dense) = weight {
                return gpu.prefill_linear_into(x, dense, width, out);
            }
            gpu.project_into(
                x,
                weight,
                width,
                out,
                w.scratch.as_mut(),
                (fused, step.timeline),
            )
        };
        let plan = match &self.attention {
            AttentionProjections::Fused { qkv, bias } => {
                let batch = w.packed.as_ref().ok_or(CudaError::Layout)?;
                // The fused store uses a single reusable zero row for bias-free attention.
                let bias = bias
                    .as_ref()
                    .or(w.zero_bias.as_ref())
                    .ok_or(CudaError::Layout)?;
                let len = t * bias.len();
                project(w.norm.slice(..n), qkv, h, w.gate.slice_mut(..len))
                    .map_err(check("QKV"))?;
                step.timeline.layer(gpu, "qkv")?;
                batch
                    .qkv_store(gpu, w.gate.slice(..len), bias, w.q.slice_mut(..n), cache)
                    .map_err(check("QKV store"))?;
                &batch.plan
            }
            AttentionProjections::Split { qkv, bias } => {
                let (keys, values, angles) = match &mut w.packed {
                    Some(batch) => (&mut batch.keys, &mut batch.values, &batch.angles),
                    None => {
                        let crate::cuda::LayerKv::Fp16 { k, v } = cache else {
                            return Err(CudaError::Layout.into());
                        };
                        (k, v, &w.angles)
                    }
                };
                for (name, weight, bias, buf, rows) in [
                    ("q", &qkv[0], bias.as_ref().map(|b| &b[0]), &mut w.q, 0..n),
                    (
                        "k",
                        &qkv[1],
                        bias.as_ref().map(|b| &b[1]),
                        &mut *keys,
                        step.kv.clone(),
                    ),
                    (
                        "v",
                        &qkv[2],
                        bias.as_ref().map(|b| &b[2]),
                        &mut *values,
                        step.kv.clone(),
                    ),
                ] {
                    project(w.norm.slice(..n), weight, h, buf.slice_mut(rows.clone()))
                        .map_err(check(name))?;
                    if let Some(bias) = bias {
                        #[cfg(test)]
                        trace(
                            match name {
                                "q" => "raw_q",
                                "k" => "raw_k",
                                _ => "raw_v",
                            },
                            buf.slice(rows.clone()),
                        );
                        gpu.add(buf.slice_mut(rows.clone()), bias.as_view())
                            .map_err(check(name))?;
                    }
                    trace(name, buf.slice(rows));
                }
                let dim = config.head_dim();
                let rotary = step.start * dim..(step.start + t) * dim;
                step.timeline.layer(gpu, "qkv")?;
                for (name, buf, rows) in [
                    ("q_rope", &mut w.q, 0..n),
                    ("k_rope", &mut *keys, step.kv.clone()),
                ] {
                    gpu.rotary(
                        buf.slice_mut(rows.clone()),
                        angles.slice(rotary.clone()),
                        dim,
                    )
                    .map_err(check(name))?;
                    trace(name, buf.slice(rows));
                }
                if let Some(batch) = &w.packed {
                    batch.scatter(gpu, cache).map_err(check("KV scatter"))?;
                    &batch.plan
                } else {
                    w.plan.as_ref().ok_or(CudaError::Layout)?
                }
            }
        };
        step.timeline.layer(gpu, "rope_kv")?;
        if let Some(context) = &mut w.context {
            gpu.attention_into(
                plan,
                step.start,
                w.q.slice(..n),
                cache,
                context.slice_mut(..n),
                None,
            )
            .map_err(check("causal attention"))?;
            // Q and the normalized input are dead. Reuse their storage for the two projections.
            gpu.cast_half(context.slice(..n), w.norm.slice_mut(..n))
                .map_err(check("context cast"))?;
        } else {
            gpu.attention_into(
                plan,
                step.start,
                w.q.slice(..n),
                cache,
                w.norm.slice_mut(..n),
                Some((&mut w.gate, step.timeline)),
            )
            .map_err(check("tiled attention"))?;
        }
        step.timeline.layer(gpu, "attention")?;
        trace("context", w.norm.slice(..n));
        project(w.norm.slice(..n), &self.output, h, w.q.slice_mut(..n)).map_err(check("o_proj"))?;
        if fused {
            step.timeline.layer(gpu, "output")?;
            gpu.residual_norm(
                w.hidden.slice_mut(..n),
                w.q.slice(..n),
                &self.post,
                p.rms_norm_eps,
                w.norm.slice_mut(..n),
            )
            .map_err(check("residual norm"))?;
        } else {
            gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
                .map_err(check("attention residual"))?;
            step.timeline.layer(gpu, "output")?;
            trace("residual", w.hidden.slice(..n));

            gpu.rms_norm(
                w.hidden.slice(..n),
                &self.post,
                p.rms_norm_eps,
                w.norm.slice_mut(..n),
            )
            .map_err(check("post-attention norm"))?;
            trace("post", w.norm.slice(..n));
        }
        step.timeline.layer(gpu, "post")?;
        match &self.gate_up {
            GateUp::Fused(gate_up) => {
                project(w.norm.slice(..n), gate_up, h, w.up.slice_mut(..2 * m))
                    .map_err(check("gate up"))?;
                gpu.gate_up(
                    w.up.slice(..2 * m),
                    p.intermediate_size,
                    w.gate.slice_mut(..m),
                )
                .map_err(check("activation"))?;
            }
            GateUp::Split(gate_up) => {
                for (name, weight, buf) in [
                    ("gate", &gate_up[0], &mut w.gate),
                    ("up", &gate_up[1], &mut w.up),
                ] {
                    project(w.norm.slice(..n), weight, h, buf.slice_mut(..m))
                        .map_err(check(name))?;
                    trace(name, buf.slice(..m));
                }
                gpu.swiglu(w.gate.slice_mut(..m), w.up.slice(..m))
                    .map_err(check("SwiGLU"))?;
            }
        }
        step.timeline.layer(gpu, "gate_up")?;
        trace("product", w.gate.slice(..m));
        project(
            w.gate.slice(..m),
            &self.down,
            p.intermediate_size,
            w.q.slice_mut(..n),
        )
        .map_err(check("down_proj"))?;
        #[cfg(test)]
        trace("down", w.q.slice(..n));
        gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
            .map_err(check("MLP residual"))?;
        step.timeline.layer(gpu, "down")?;
        trace("layer", w.hidden.slice(..n));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
