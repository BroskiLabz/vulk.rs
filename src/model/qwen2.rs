//! Qwen2.5 cold and cached execution. No request state is committed here.
use super::{Checkpoint, Config, ModelError};
use crate::cuda::{Cuda, CudaError};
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

struct Layer {
    input: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    q_bias: Buffer,
    k_bias: Buffer,
    v_bias: Buffer,
    output: Buffer,
    post: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
}

impl Layer {
    fn load(
        mut read: impl FnMut(&str) -> Result<Buffer, ForwardError>,
    ) -> Result<Self, ForwardError> {
        Ok(Self {
            input: read("input_layernorm.weight")?,
            q: read("self_attn.q_proj.weight")?,
            k: read("self_attn.k_proj.weight")?,
            v: read("self_attn.v_proj.weight")?,
            q_bias: read("self_attn.q_proj.bias")?,
            k_bias: read("self_attn.k_proj.bias")?,
            v_bias: read("self_attn.v_proj.bias")?,
            output: read("self_attn.o_proj.weight")?,
            post: read("post_attention_layernorm.weight")?,
            gate: read("mlp.gate_proj.weight")?,
            up: read("mlp.up_proj.weight")?,
            down: read("mlp.down_proj.weight")?,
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
        Self::load_inner(gpu, dir, config, context, None)
    }
    pub(crate) fn pooled(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: usize,
        sequences: usize,
        pages: Option<u32>,
    ) -> Result<(Self, u32), ForwardError> {
        let model = Self::load_inner(gpu, dir, config, Some(context), Some((sequences, pages)))?;
        let count = model.workspace.cache[0].k.len()
            / (crate::model::cache::BLOCK
                * model.config.0.num_key_value_heads
                * model.config.head_dim());
        Ok((model, count as u32))
    }

    fn load_inner(
        gpu: &'gpu Cuda,
        dir: &Path,
        config: Config,
        context: Option<usize>,
        pool: Option<(usize, Option<u32>)>,
    ) -> Result<Self, ForwardError> {
        let mut layout = Layout::new(&config, context)?;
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
        let mut upload = |name: &str| {
            let host = checkpoint
                .load(name)
                .map_err(|e| ModelError::Weights(format!("{name}: {e}")))?;
            stream.clone_htod(&host).map_err(|e| ForwardError::Weight {
                name: name.into(),
                source: e.into(),
            })
        };
        let embedding = upload("model.embed_tokens.weight")?;
        let layers = (0..config.0.num_hidden_layers)
            .map(|i| Layer::load(|key| upload(&format!("model.layers.{i}.{key}"))))
            .collect::<Result<_, _>>()?;
        let norm = upload("model.norm.weight")?;
        if let Some((sequences, pages)) = pool {
            stream.synchronize().map_err(CudaError::from)?;
            let (free, _) = stream.context().mem_get_info().map_err(CudaError::from)?;
            layout.size_pool(
                &config,
                (free as u64).saturating_sub(headroom),
                pages,
                sequences,
            )?;
        }
        let workspace = Workspace::new(gpu, &config, layout)?;
        stream.synchronize().map_err(CudaError::from)?;
        Ok(Self {
            gpu,
            config,
            embedding,
            layers,
            norm,
            workspace,
        })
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

    pub(crate) fn packed(
        &mut self,
        b: &crate::batch::Batch,
    ) -> Result<Option<CudaView<'_, f16>>, ForwardError> {
        let w = &mut self.workspace;
        if b.ids.len() > w.ids.len() {
            return Err(CudaError::Layout.into());
        }
        w.packed
            .as_mut()
            .ok_or(CudaError::Layout)?
            .upload(self.gpu, b, &w.angles)?;
        let rows = b.scores.len();
        self.run_rows(&b.ids, 0, rows, |_, _| {})?;
        Ok((rows > 0).then(|| {
            self.workspace
                .logits
                .slice(..rows * self.config.vocab_size())
        }))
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
        self.run_rows(ids, start, usize::from(score), observe)
    }

    fn run_rows(
        &mut self,
        ids: &[u32],
        start: usize,
        scores: usize,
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
        gpu.embedding(ids, &mut w.ids, &self.embedding, w.hidden.slice_mut(..n))?;
        observe("embedding", w.hidden.slice(..n));
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, &self.config, w, &span, i, &mut observe)?;
            if i + 1 == self.layers.len() / 2 {
                observe("middle", w.hidden.slice(..n));
            }
        }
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

struct Step {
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
        step: &Step,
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
        trace("norm", w.norm.slice(..n));
        let (keys, values, angles) = match &mut w.packed {
            Some(batch) => (&mut batch.keys, &mut batch.values, &batch.angles),
            None => (&mut cache.k, &mut cache.v, &w.angles),
        };
        for (name, weight, bias, buf, rows) in [
            ("q", &self.q, &self.q_bias, &mut w.q, 0..n),
            ("k", &self.k, &self.k_bias, &mut *keys, step.kv.clone()),
            ("v", &self.v, &self.v_bias, &mut *values, step.kv.clone()),
        ] {
            gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(rows.clone()))
                .map_err(check(name))?;
            gpu.add(buf.slice_mut(rows.clone()), bias.as_view())
                .map_err(check(name))?;
            trace(name, buf.slice(rows));
        }
        let dim = config.head_dim();
        let rotary = step.start * dim..(step.start + t) * dim;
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
        let plan = if let Some(batch) = &w.packed {
            batch
                .scatter(gpu, &mut cache.k, &mut cache.v)
                .map_err(check("KV scatter"))?;
            &batch.plan
        } else {
            w.plan.as_ref().ok_or(CudaError::Layout)?
        };
        gpu.attention_into(
            plan,
            step.start,
            w.q.slice(..n),
            &cache.k,
            &cache.v,
            w.context.slice_mut(..n),
        )
        .map_err(check("causal attention"))?;
        // Q and the normalized input are dead. Reuse their storage for the two projections.
        gpu.cast_half(w.context.slice(..n), w.norm.slice_mut(..n))
            .map_err(check("context cast"))?;
        trace("context", w.norm.slice(..n));
        gpu.linear_into(w.norm.slice(..n), &self.output, h, w.q.slice_mut(..n))
            .map_err(check("o_proj"))?;
        gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
            .map_err(check("attention residual"))?;
        trace("residual", w.hidden.slice(..n));

        gpu.rms_norm(
            w.hidden.slice(..n),
            &self.post,
            p.rms_norm_eps,
            w.norm.slice_mut(..n),
        )
        .map_err(check("post-attention norm"))?;
        trace("post", w.norm.slice(..n));
        for (name, weight, buf) in [
            ("gate", &self.gate, &mut w.gate),
            ("up", &self.up, &mut w.up),
        ] {
            gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(..m))
                .map_err(check(name))?;
            trace(name, buf.slice(..m));
        }
        gpu.swiglu(w.gate.slice_mut(..m), w.up.slice(..m))
            .map_err(check("SwiGLU"))?;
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
        trace("layer", w.hidden.slice(..n));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
