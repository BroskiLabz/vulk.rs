//! Qwen2.5 cold and cached execution. No request state is committed here.
use super::{Checkpoint, Config, ModelError};
use crate::cuda::{Cuda, CudaError, Timeline};
use crate::engine::ExecutionOptions;
use cudarc::driver::{CudaSlice, CudaView};
use half::f16;
use std::{ops::Range, path::Path};
use thiserror::Error;

mod workspace;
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

enum Projections {
    Split {
        qkv: [Buffer; 3],
        bias: Box<[Buffer; 3]>,
        gate_up: [Buffer; 2],
    },
    Fused {
        qkv: Buffer,
        bias: Buffer,
        gate_up: Buffer,
    },
}
struct Layer {
    input: Buffer,
    projections: Projections,
    output: Buffer,
    post: Buffer,
    down: Buffer,
}

impl Layer {
    fn load(
        fused: bool,
        mut read: impl FnMut(&[&str]) -> Result<Buffer, ForwardError>,
    ) -> Result<Self, ForwardError> {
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
        let projections = if fused {
            Projections::Fused {
                qkv: read(&[q, k, v])?,
                bias: read(&[qb, kb, vb])?,
                gate_up: read(&[gate, up])?,
            }
        } else {
            Projections::Split {
                qkv: [read(&[q])?, read(&[k])?, read(&[v])?],
                bias: Box::new([read(&[qb])?, read(&[kb])?, read(&[vb])?]),
                gate_up: [read(&[gate])?, read(&[up])?],
            }
        };
        Ok(Self {
            input: read(&["input_layernorm.weight"])?,
            projections,
            output: read(&["self_attn.o_proj.weight"])?,
            post: read(&["post_attention_layernorm.weight"])?,
            down: read(&["mlp.down_proj.weight"])?,
        })
    }
}

/// A worker's immutable weights and reusable scratch on one CUDA stream.
pub struct Qwen2<'gpu> {
    gpu: &'gpu Cuda,
    config: Config,
    embedding: Buffer,
    layers: Vec<Layer>,
    norm: Buffer,
    workspace: Workspace,
    pub(crate) workspace_bytes: u64,
}

impl<'gpu> Qwen2<'gpu> {
    /// Validate the whole snapshot, then convert and transfer one tensor at a time.
    pub fn load(gpu: &'gpu Cuda, dir: &Path) -> Result<Self, ForwardError> {
        Self::open(gpu, dir, Config::load(dir)?, None)
    }

    pub(crate) fn open(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: Option<usize>,
    ) -> Result<Self, ForwardError> {
        Self::load_inner(gpu, dir, config, context, None, ExecutionOptions::default())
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
        let model = Self::load_inner(
            gpu,
            dir,
            config,
            Some(context),
            Some((capacities, pages)),
            options,
        )?;
        let count = model.workspace.cache[0].k.len()
            / (crate::model::cache::BLOCK
                * model.config.0.num_key_value_heads
                * model.config.head_dim());
        Ok((model, count as u32))
    }

    fn layout(
        config: &Config,
        context: Option<usize>,
        pooled: bool,
        options: ExecutionOptions,
    ) -> Result<Layout, ForwardError> {
        let mut layout = Layout::new(config, context)?;
        layout.tiled = options.attention && pooled && crate::model::cache::BLOCK == 16;
        layout.fused = options.fused
            && pooled
            && config.0.intermediate_size
                >= config.0.hidden_size + 2 * config.0.num_key_value_heads * config.head_dim()
            && config.0.intermediate_size <= u32::MAX as usize / (2 * workspace::STEP)
            && config.0.num_attention_heads + 2 * config.0.num_key_value_heads <= 65535;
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
        let mut layout = Self::layout(config, Some(context), true, options)?;
        layout.scores = capacities.1;
        layout.size_pool(config, u64::MAX, Some(pages), capacities.0)?;
        Checkpoint::open(dir, config)?
            .weight_bytes()
            .checked_add(
                layout.bytes() + crate::cuda::Sampler::bytes(config.vocab_size(), capacities.1),
            )
            .ok_or(CudaError::Layout.into())
    }

    fn load_inner(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: Option<usize>,
        pool: Option<((usize, usize), Option<u32>)>,
        options: ExecutionOptions,
    ) -> Result<Self, ForwardError> {
        let mut layout = Self::layout(&config, context, pool.is_some(), options)?;
        let mut checkpoint = Checkpoint::open(dir, &config)?;
        let stream = gpu.stream();
        // Leave room for library workspaces, allocator rounding and lazy module loads.
        let headroom = if pool.is_some() {
            512u64 << 20
        } else {
            256u64 << 20
        };
        let required = checkpoint
            .weight_bytes()
            .checked_add(layout.bytes() + headroom)
            .ok_or(CudaError::Layout)?;
        let (free, _) = stream.context().mem_get_info().map_err(CudaError::from)?;
        if required > free as u64 {
            return Err(ForwardError::Memory { required, free });
        }
        let mut upload = |prefix: &str, names: &[&str]| {
            let mut host = Vec::new();
            for &key in names {
                let name = format!("{prefix}{key}");
                let tensor = checkpoint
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
            stream.clone_htod(&host).map_err(|e| ForwardError::Weight {
                name: format!("{prefix}{names:?}"),
                source: e.into(),
            })
        };
        let embedding = upload("", &["model.embed_tokens.weight"])?;
        let layers = (0..config.0.num_hidden_layers)
            .map(|i| {
                Layer::load(layout.fused, |keys| {
                    upload(&format!("model.layers.{i}."), keys)
                })
            })
            .collect::<Result<_, _>>()?;
        let norm = upload("", &["model.norm.weight"])?;
        if let Some(((sequences, scores), pages)) = pool {
            layout.scores = scores;
            stream.synchronize().map_err(CudaError::from)?;
            let (free, _) = stream.context().mem_get_info().map_err(CudaError::from)?;
            layout.size_pool(
                &config,
                (free as u64).saturating_sub(headroom),
                pages,
                sequences,
            )?;
        }
        let workspace_bytes = layout.bytes();
        let workspace = Workspace::new(gpu, &config, layout)?;
        stream.synchronize().map_err(CudaError::from)?;
        Ok(Self {
            gpu,
            config,
            embedding,
            layers,
            norm,
            workspace,
            workspace_bytes,
        })
    }

    pub(crate) fn pinned_bytes(&self) -> usize {
        self.workspace
            .packed
            .as_ref()
            .map_or(0, |b| b.pinned_bytes())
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
        Ok(&self.workspace.logits)
    }

    /// Only the request owner may supply a committed prefix. An unfinished chunk has no scores.
    pub(crate) fn append(
        &mut self,
        ids: &[u32],
        start: usize,
        score: bool,
    ) -> Result<Option<&Buffer>, ForwardError> {
        self.execute(ids, start, score, |_, _| {})?;
        Ok(score.then_some(&self.workspace.logits))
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
        self.gpu.check_ids(
            &b.ids,
            &w.ids,
            &self.embedding,
            b.ids.len() * self.config.0.hidden_size,
        )?;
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
        Ok((rows > 0).then(|| {
            self.workspace
                .logits
                .slice(..rows * self.config.vocab_size())
        }))
    }

    pub(crate) fn record_forward(
        &mut self,
        b: &crate::batch::Batch,
        timeline: &Timeline,
    ) -> Result<(), ForwardError> {
        self.run_rows(&b.ids, 0, b.scores.len(), timeline, |_, _| {})
    }

    fn execute(
        &mut self,
        ids: &[u32],
        start: usize,
        score: bool,
        observe: impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        if self.workspace.packed.is_some() {
            return Err(CudaError::Layout.into());
        }
        self.run_rows(
            ids,
            start,
            usize::from(score),
            &Timeline::default(),
            observe,
        )
    }

    fn run_rows(
        &mut self,
        ids: &[u32],
        start: usize,
        scores: usize,
        timeline: &Timeline,
        mut observe: impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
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
        if w.packed.is_some() {
            gpu.embed_uploaded(t, &w.ids, &self.embedding, w.hidden.slice_mut(..n))?;
        } else {
            gpu.embedding(ids, &mut w.ids, &self.embedding, w.hidden.slice_mut(..n))?;
        }
        timeline.mark(gpu, "embedding")?;
        observe("embedding", w.hidden.slice(..n));
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, &self.config, w, &span, i, &mut observe)?;
            if i + 1 == self.layers.len() / 2 {
                observe("middle", w.hidden.slice(..n));
            }
        }
        timeline.mark(gpu, "transformer")?;
        if scores == 0 {
            return Ok(());
        }
        let selected = if let Some(batch) = &w.packed {
            batch.gather(gpu, &w.hidden, &mut w.q)?;
            w.q.slice(..scores * h)
        } else {
            w.hidden.slice(n - h..n)
        };
        gpu.rms_norm(
            selected,
            &self.norm,
            p.rms_norm_eps,
            w.norm.slice_mut(..scores * h),
        )?;
        observe("final", w.norm.slice(..scores * h));
        gpu.linear_into(
            w.norm.slice(..scores * h),
            &self.embedding,
            h,
            w.logits.slice_mut(..scores * p.vocab_size),
        )?;
        Ok(())
    }
}

struct Step<'a> {
    timeline: &'a Timeline,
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
        observe: &mut impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        let p = &config.0;
        let t = step.tokens;
        // A cold pass shares one scratch pair. Cached execution keeps one pair per layer.
        let slot = if w.cache.len() == 1 { 0 } else { layer };
        let cache = &mut w.cache[slot];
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
            if layer == 0 {
                observe(name, view);
            }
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
        let plan = match &self.projections {
            Projections::Fused { qkv, bias, .. } => {
                let batch = w.packed.as_ref().ok_or(CudaError::Layout)?;
                let len = t * bias.len();
                gpu.linear_into(w.norm.slice(..n), qkv, h, w.gate.slice_mut(..len))
                    .map_err(check("QKV"))?;
                step.timeline.layer(gpu, "qkv")?;
                batch
                    .qkv_store(
                        gpu,
                        w.gate.slice(..len),
                        bias,
                        w.q.slice_mut(..n),
                        (&mut cache.k, &mut cache.v),
                    )
                    .map_err(check("QKV store"))?;
                &batch.plan
            }
            Projections::Split { qkv, bias, .. } => {
                let (keys, values, angles) = match &mut w.packed {
                    Some(batch) => (&mut batch.keys, &mut batch.values, &batch.angles),
                    None => (&mut cache.k, &mut cache.v, &w.angles),
                };
                for (name, weight, bias, buf, rows) in [
                    ("q", &qkv[0], &bias[0], &mut w.q, 0..n),
                    ("k", &qkv[1], &bias[1], &mut *keys, step.kv.clone()),
                    ("v", &qkv[2], &bias[2], &mut *values, step.kv.clone()),
                ] {
                    gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(rows.clone()))
                        .map_err(check(name))?;
                    gpu.add(buf.slice_mut(rows.clone()), bias.as_view())
                        .map_err(check(name))?;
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
                    batch
                        .scatter(gpu, &mut cache.k, &mut cache.v)
                        .map_err(check("KV scatter"))?;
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
                &cache.k,
                &cache.v,
                context.slice_mut(..n),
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
                &cache.k,
                &cache.v,
                w.norm.slice_mut(..n),
            )
            .map_err(check("tiled attention"))?;
        }
        step.timeline.layer(gpu, "attention")?;
        trace("context", w.norm.slice(..n));
        gpu.linear_into(w.norm.slice(..n), &self.output, h, w.q.slice_mut(..n))
            .map_err(check("o_proj"))?;
        match &self.projections {
            Projections::Fused { gate_up, .. } => {
                step.timeline.layer(gpu, "output")?;
                gpu.residual_norm(
                    w.hidden.slice_mut(..n),
                    w.q.slice(..n),
                    &self.post,
                    p.rms_norm_eps,
                    w.norm.slice_mut(..n),
                )
                .map_err(check("residual norm"))?;
                step.timeline.layer(gpu, "post")?;
                gpu.linear_into(w.norm.slice(..n), gate_up, h, w.up.slice_mut(..2 * m))
                    .map_err(check("gate up"))?;
                gpu.gate_up(
                    w.up.slice(..2 * m),
                    p.intermediate_size,
                    w.gate.slice_mut(..m),
                )
                .map_err(check("activation"))?;
            }
            Projections::Split { gate_up, .. } => {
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
                step.timeline.layer(gpu, "post")?;
                trace("post", w.norm.slice(..n));
                for (name, weight, buf) in [
                    ("gate", &gate_up[0], &mut w.gate),
                    ("up", &gate_up[1], &mut w.up),
                ] {
                    gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(..m))
                        .map_err(check(name))?;
                    trace(name, buf.slice(..m));
                }
                gpu.swiglu(w.gate.slice_mut(..m), w.up.slice(..m))
                    .map_err(check("SwiGLU"))?;
            }
        }
        step.timeline.layer(gpu, "gate_up")?;
        trace("product", w.gate.slice(..m));
        gpu.linear_into(
            w.gate.slice(..m),
            &self.down,
            p.intermediate_size,
            w.q.slice_mut(..n),
        )
        .map_err(check("down_proj"))?;
        gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
            .map_err(check("MLP residual"))?;
        step.timeline.layer(gpu, "down")?;
        trace("layer", w.hidden.slice(..n));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
