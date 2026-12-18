//! Single-prompt, uncached Qwen2.5 prefill. No request state is committed here.
use super::{Checkpoint, Config, ModelError};
use crate::cuda::{Cuda, CudaError};
use cudarc::driver::{CudaSlice, CudaView};
use half::f16;
use std::path::Path;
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
        let config = Config::load(dir)?;
        let layout = Layout::new(&config)?;
        let mut checkpoint = Checkpoint::open(dir, &config)?;
        let stream = gpu.stream();
        // Leave room for library workspaces, allocator rounding and lazy module loads.
        const HEADROOM: u64 = 256 << 20;
        let required = checkpoint
            .weight_bytes()
            .checked_add(layout.bytes() + HEADROOM)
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

    /// Enqueue one cold prefill (1..=256 valid token IDs, subject to model context).
    /// Borrow the final vocabulary row until the next call. Consume on the same stream
    /// or synchronize before reading elsewhere. Execution errors can surface at sync.
    pub fn forward(&mut self, ids: &[u32]) -> Result<&CudaSlice<f16>, ForwardError> {
        self.execute(ids, |_, _| {})
    }

    fn execute(
        &mut self,
        ids: &[u32],
        mut observe: impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<&Buffer, ForwardError> {
        let gpu = self.gpu;
        let w = &mut self.workspace;
        let t = ids.len();
        if t == 0 || t > w.ids.len() {
            return Err(ForwardError::Length {
                length: t,
                capacity: w.ids.len(),
            });
        }
        let p = &self.config.0;
        let h = p.hidden_size;
        let n = t * h;
        gpu.embedding(ids, &mut w.ids, &self.embedding, w.hidden.slice_mut(..n))?;
        observe("embedding", w.hidden.slice(..n));
        for (i, layer) in self.layers.iter().enumerate() {
            layer.run(gpu, &self.config, w, t, i, &mut observe)?;
            if i + 1 == self.layers.len() / 2 {
                observe("middle", w.hidden.slice(..n));
            }
        }
        // Scoring one row avoids a prompt-length by vocabulary allocation.
        gpu.rms_norm(
            w.hidden.slice(n - h..n),
            &self.norm,
            p.rms_norm_eps,
            w.norm.slice_mut(..h),
        )?;
        observe("final", w.norm.slice(..h));
        gpu.linear_into(
            w.norm.slice(..h),
            &self.embedding,
            h,
            w.logits.as_view_mut(),
        )?;
        Ok(&w.logits)
    }
}

impl Layer {
    fn run(
        &self,
        gpu: &Cuda,
        config: &Config,
        w: &mut Workspace,
        t: usize,
        layer: usize,
        observe: &mut impl FnMut(&str, CudaView<'_, f16>),
    ) -> Result<(), ForwardError> {
        let p = &config.0;
        let h = p.hidden_size;
        let n = t * h;
        let kv = t * config.head_dim() * p.num_key_value_heads;
        let m = t * p.intermediate_size;
        let check = |operation| {
            move |source| ForwardError::Layer {
                layer,
                operation,
                source,
            }
        };
        let mut trace = |name: &str, buf: &Buffer, len| {
            if layer == 0 {
                observe(name, buf.slice(..len));
            }
        };

        gpu.rms_norm(
            w.hidden.slice(..n),
            &self.input,
            p.rms_norm_eps,
            w.norm.slice_mut(..n),
        )
        .map_err(check("input norm"))?;
        trace("norm", &w.norm, n);
        for (name, weight, bias, buf, len) in [
            ("q", &self.q, &self.q_bias, &mut w.q, n),
            ("k", &self.k, &self.k_bias, &mut w.k, kv),
            ("v", &self.v, &self.v_bias, &mut w.v, kv),
        ] {
            gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(..len))
                .map_err(check(name))?;
            gpu.add(buf.slice_mut(..len), bias.as_view())
                .map_err(check(name))?;
            trace(name, buf, len);
        }
        for (name, buf, len) in [("q_rope", &mut w.q, n), ("k_rope", &mut w.k, kv)] {
            gpu.rotary(
                buf.slice_mut(..len),
                w.angles.slice(..t * config.head_dim()),
                config.head_dim(),
            )
            .map_err(check(name))?;
            trace(name, buf, len);
        }
        gpu.attention_into(
            &w.plan,
            w.q.slice(..n),
            &w.k,
            &w.v,
            w.context.slice_mut(..n),
        )
        .map_err(check("causal attention"))?;
        // Q and the normalized input are dead. Reuse their storage for the two projections.
        gpu.cast_half(w.context.slice(..n), w.norm.slice_mut(..n))
            .map_err(check("context cast"))?;
        trace("context", &w.norm, n);
        gpu.linear_into(w.norm.slice(..n), &self.output, h, w.q.slice_mut(..n))
            .map_err(check("o_proj"))?;
        gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
            .map_err(check("attention residual"))?;
        trace("residual", &w.hidden, n);

        gpu.rms_norm(
            w.hidden.slice(..n),
            &self.post,
            p.rms_norm_eps,
            w.norm.slice_mut(..n),
        )
        .map_err(check("post-attention norm"))?;
        trace("post", &w.norm, n);
        for (name, weight, buf) in [
            ("gate", &self.gate, &mut w.gate),
            ("up", &self.up, &mut w.up),
        ] {
            gpu.linear_into(w.norm.slice(..n), weight, h, buf.slice_mut(..m))
                .map_err(check(name))?;
            trace(name, buf, m);
        }
        gpu.swiglu(w.gate.slice_mut(..m), w.up.slice(..m))
            .map_err(check("SwiGLU"))?;
        trace("product", &w.gate, m);
        gpu.linear_into(
            w.gate.slice(..m),
            &self.down,
            p.intermediate_size,
            w.q.slice_mut(..n),
        )
        .map_err(check("down_proj"))?;
        gpu.add(w.hidden.slice_mut(..n), w.q.slice(..n))
            .map_err(check("MLP residual"))?;
        trace("layer", &w.hidden, n);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
