//! Direct launches for the T4 backend. Each worker owns one context and cuBLAS handle.
use cudarc::{
    cublas::{
        self, CudaBlas, Gemm, GemmConfig,
        sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
    },
    driver::{self, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc,
};
use driver::{CudaView, CudaViewMut, DeviceSlice};
use half::f16;
mod compiler;
#[cfg(feature = "nccl")]
mod nccl;
mod residency;
mod topology;
mod transfer;
pub(crate) use residency::Staging;
pub use topology::{DeviceInfo, Topology};
pub use transfer::{DeviceLink, TransferMode};
mod attention;
#[cfg(test)]
pub(crate) use attention::Flash;
mod graph;
pub(crate) use graph::Graphs;
mod quantization;
pub(crate) use quantization::{LinearWeight, fused_supported};
mod timing;
pub(crate) use timing::{Readback, Timeline};

// Generate the module loader and its device-free PTX contract from the same bindings.
macro_rules! kernel_set {
    ($($(#[$attr:meta])* $field:ident: $name:literal),+ $(,)?) => {
        pub(super) struct Kernels {
            $($(#[$attr])* pub(super) $field: CudaFunction,)+
        }

        impl Kernels {
            #[cfg(test)]
            pub(super) const NAMES: &[&str] = &[$($(#[$attr])* $name,)+];

            pub(super) fn load(module: &Arc<driver::CudaModule>) -> Result<Self, CudaError> {
                Ok(Self {
                    $($(#[$attr])* $field: module.load_function($name)?,)+
                })
            }
        }
    };
}

mod ops;
mod sampling;
pub(crate) use ops::{DeviceAttention, DeviceBatch, LayerKv};
pub(crate) use sampling::Greedy;
mod distribution;
pub(crate) use distribution::{Distributions, Sampler, SamplingRows};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("missing CUDA driver, NVRTC or cuBLAS shared library")]
    MissingLibrary,
    #[error("invalid CUDA devices: {0}")]
    Devices(&'static str),
    #[error("CUDA transfer unavailable: {0}")]
    Transfer(&'static str),
    #[cfg(feature = "nccl")]
    #[error("NCCL failed with status {0:?}")]
    Nccl(cudarc::nccl::sys::ncclResult_t),
    #[error("empty candidate set or nonfinite legal logit")]
    InvalidLogits,
    #[error("unsupported compute capability {0:?}")]
    Unsupported((i32, i32)),
    #[error(transparent)]
    Driver(#[from] driver::result::DriverError),
    #[error(transparent)]
    Blas(#[from] cublas::result::CublasError),
    #[error(transparent)]
    Compiler(#[from] nvrtc::result::NvrtcError),
    #[error(transparent)]
    Kernel(#[from] nvrtc::CompileError),
    #[error("invalid shape, device, or page mapping")]
    Layout,
    #[error("token {id} at position {position} exceeds embedding vocabulary of {vocab} rows")]
    Token {
        id: u32,
        position: usize,
        vocab: usize,
    },
    #[error("captured decoder returned different or nonfinite logits during startup")]
    GraphMismatch,
    #[error("GPU buffer guard overwritten")]
    Guard,
}

#[derive(Debug)]
pub struct Versions {
    pub driver: i32,
    pub nvrtc: (i32, i32),
    pub cublas: i32,
}

pub struct Cuda {
    capture_owner: std::sync::Mutex<()>,
    experiment: attention::Experiment,
    #[cfg(test)]
    routes: std::sync::Mutex<attention::Routes>,
    blas: CudaBlas,
    packed_blas: CudaBlas,
    stream: Arc<CudaStream>,
    worker: std::sync::OnceLock<Box<Self>>,
    distribution: distribution::Kernels,
    ops: ops::Kernels,
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // Another stage may have been active on this thread. cudarc destroys
        // cuBLAS handles without first binding the handle's context.
        let _ = self.stream.context().bind_to_thread();
    }
}

#[derive(Clone, Copy)]
pub struct Attention<'a> {
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub block: usize,
    pub tables: &'a [&'a [u32]],
    /// (sequence index, last visible logical position) for each packed query.
    pub rows: &'a [(usize, u32)],
}

impl Attention<'_> {
    fn pack(&self, queries: usize, cache: usize) -> Result<(Vec<u32>, Vec<u32>), CudaError> {
        let Self {
            dim,
            heads,
            kv_heads,
            block,
            tables,
            rows,
        } = *self;
        if !matches!(dim, 64 | 128)
            || !(1..=65535).contains(&heads)
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || block == 0
            || rows.is_empty()
            || rows.len().checked_mul(dim * heads) != Some(queries)
            || [queries, cache, block]
                .iter()
                .any(|&n| n > u32::MAX as usize)
        {
            return Err(CudaError::Layout);
        }
        let stride = block.checked_mul(dim * kv_heads).ok_or(CudaError::Layout)?;
        if !cache.is_multiple_of(stride) {
            return Err(CudaError::Layout);
        }
        let mut offsets = Vec::with_capacity(tables.len());
        let mut pages = Vec::new();
        for table in tables {
            if pages
                .len()
                .checked_add(table.len())
                .is_none_or(|n| n > u32::MAX as usize)
                || table.iter().any(|&id| id as usize >= cache / stride)
            {
                return Err(CudaError::Layout);
            }
            offsets.push(pages.len() as u32);
            pages.extend_from_slice(table);
        }
        let mut packed = Vec::with_capacity(rows.len() * 2);
        for &(sequence, end) in rows {
            // Validate against this sequence before indexing the flattened page tables.
            if end == u32::MAX
                || tables
                    .get(sequence)
                    .is_none_or(|t| end as usize / block >= t.len())
            {
                return Err(CudaError::Layout);
            }
            packed.extend([offsets[sequence], end]);
        }
        Ok((pages, packed))
    }
}

impl Cuda {
    fn check_libraries() -> Result<(), CudaError> {
        // SAFETY: probe the same trusted system libraries that cudarc will load.
        if !unsafe {
            driver::sys::is_culib_present()
                && cublas::sys::is_culib_present()
                && nvrtc::sys::is_culib_present()
        } {
            return Err(CudaError::MissingLibrary);
        }
        Ok(())
    }
    fn context(ordinal: usize) -> Result<Arc<CudaContext>, CudaError> {
        if ordinal > i32::MAX as usize {
            return Err(CudaError::Devices("device ordinal exceeds CUDA range"));
        }
        let context = CudaContext::new(ordinal)?;
        let sm = context.compute_capability()?;
        if sm < (7, 5) {
            return Err(CudaError::Unsupported(sm));
        }
        Ok(context)
    }
    pub fn new(ordinal: usize) -> Result<Self, CudaError> {
        Self::check_libraries()?;
        let context = Self::context(ordinal)?;
        let stream = context.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        // Keep the established dense algorithm selection and graph captures unchanged.
        let packed_blas = CudaBlas::new(stream.clone())?;
        // cuBLAS may otherwise reduce split-K partial sums in the FP16 output type.
        // SAFETY: the new handle is bound to this context and still exclusive.
        unsafe {
            cublas::sys::cublasSetMathMode(
                *packed_blas.handle(),
                cublas::sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let experiment = attention::Experiment::select(
            option_env!("VULK_T4_EXPERIMENT"),
            context.name()? == "Tesla T4",
        )?;
        let source = [experiment.defines(), compiler::PRODUCTION].concat();
        #[cfg(test)]
        let source = compiler::with_quality(&source);
        let ptx = compiler::compile(source)?;
        let module = context.load_module(ptx)?;
        Ok(Self {
            capture_owner: Default::default(),
            experiment,
            #[cfg(test)]
            routes: Default::default(),
            worker: Default::default(),
            stream,
            blas,
            packed_blas,
            distribution: distribution::Kernels::load(&module)?,
            ops: ops::Kernels::load(&module)?,
        })
    }
    /// Settle async frees before sizing the next pool. Only one engine may
    /// ever submit to the capture stream at a time. A second engine can
    /// still use the normal event-tracked path while that lease is held.
    pub(crate) fn acquire(
        &self,
        graphs: bool,
    ) -> Result<(&Self, Option<std::sync::MutexGuard<'_, ()>>), CudaError> {
        self.stream.synchronize()?;
        let Ok(owner) = self.capture_owner.try_lock() else {
            return Ok((self, None));
        };
        if let Some(worker) = self.worker.get() {
            worker.stream.synchronize()?;
        }
        if !graphs {
            return Ok((self, None));
        }
        if self.worker.get().is_none() {
            let private = Self::new(self.stream.context().ordinal())?;
            // SAFETY: the private context wrapper has its own tracking flag.
            // No buffer allocated through it escapes the packed engine. All
            // graph work uses one stream. KV transfers use separate fenced
            // streams and hold private page pins until completion.
            unsafe {
                private.stream.context().disable_event_tracking();
            }
            let _ = self.worker.set(Box::new(private));
        }
        Ok((self.worker.get().ok_or(CudaError::Layout)?, Some(owner)))
    }
    pub(crate) fn experimental_mlp(&self) -> bool {
        self.experiment.mlp
    }

    #[cfg(test)]
    pub(crate) fn prefill_enabled(&self) -> bool {
        self.experiment.prefill
    }

    #[cfg(test)]
    pub(crate) fn decode_enabled(&self) -> bool {
        self.experiment.decode
    }

    #[cfg(test)]
    pub(crate) fn chunk2_enabled(&self) -> bool {
        self.experiment.chunk2
    }

    #[cfg(test)]
    pub(crate) fn direct_mlp(&self) -> ([usize; 2], [usize; 2]) {
        let routes = self.routes.lock().unwrap();
        (routes.accepted, routes.fallback)
    }

    #[cfg(test)]
    pub(crate) fn flash_mode(&self) -> Option<attention::Flash> {
        self.experiment.flash_mode()
    }

    #[cfg(test)]
    pub(crate) fn direct_tiles(&self) -> [usize; 2] {
        self.routes.lock().unwrap().tiles
    }

    #[cfg(test)]
    pub(crate) fn direct_flash(&self) -> [usize; 2] {
        self.routes.lock().unwrap().flash
    }

    #[cfg(test)]
    pub(crate) fn check_long_routes(&self, large: bool, wide_prefill: bool, decode: bool) {
        let routes = self.routes.lock().unwrap();
        println!(
            "attention routes {routes:?} experiment={:?}",
            self.experiment
        );
        if let Some(mode) = large.then(|| self.experiment.flash_mode()).flatten() {
            let slot = mode.slot();
            assert!(routes.flash[slot] > 0);
            assert_eq!(routes.flash[1 - slot], 0);
            assert_eq!(routes.tiles[0] > 0, self.experiment.chunk2);
            assert_eq!(routes.tiles[1], 0);
        } else {
            assert_eq!(routes.flash, [0, 0]);
            assert!(routes.tiles[0] > 0);
            assert_eq!(
                routes.tiles[1] > 0,
                large && wide_prefill && self.experiment.prefill
            );
        }
        if decode {
            let wide = large && self.experiment.decode;
            assert!(routes.scans[usize::from(wide)] > 0);
            assert_eq!(routes.scans[usize::from(!wide)], 0);
        }
        assert_eq!(routes.fallback, [0, 0], "MLP override fell back");
        for count in routes.accepted {
            assert_eq!(count > 0, large && self.experiment.mlp);
        }
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
    pub fn versions(&self) -> Result<Versions, CudaError> {
        self.stream.context().bind_to_thread()?;
        let nvrtc = compiler::version()?;
        let mut cublas = 0;
        // SAFETY: the output points to a live integer and the handle belongs to self.
        unsafe {
            cublas::sys::cublasGetVersion_v2(*self.blas.handle(), &mut cublas).result()?;
        }
        Ok(Versions {
            driver: topology::driver_version()?,
            nvrtc,
            cublas,
        })
    }

    /// `Y = X W^T` for row-major `X[m,k]` and checkpoint weights `W[n,k]`.
    pub fn linear(
        &self,
        x: &CudaSlice<f16>,
        w: &CudaSlice<f16>,
        width: usize,
    ) -> Result<CudaSlice<f16>, CudaError> {
        let cfg = self.projection(&x.as_view(), w, width)?;
        let mut out = self
            .stream
            .alloc_zeros::<f16>(cfg.m as usize * cfg.n as usize)?;
        self.linear_into(x.as_view(), w, width, out.as_view_mut())?;
        Ok(out)
    }

    fn projection(
        &self,
        x: &CudaView<'_, f16>,
        w: &impl DeviceSlice<f16>,
        width: usize,
    ) -> Result<GemmConfig<f16>, CudaError> {
        if width == 0
            || x.is_empty()
            || w.is_empty()
            || !x.len().is_multiple_of(width)
            || !w.len().is_multiple_of(width)
            || !Arc::ptr_eq(x.stream(), &self.stream)
            || !Arc::ptr_eq(w.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        let dim = |v: usize| i32::try_from(v).map_err(|_| CudaError::Layout);
        let (m, n, k) = (dim(x.len() / width)?, dim(w.len() / width)?, dim(width)?);
        (m as usize)
            .checked_mul(n as usize)
            .filter(|&v| v <= isize::MAX as usize / 2)
            .ok_or(CudaError::Layout)?;
        // cuBLAS sees column-major Y^T = W X^T.
        Ok(GemmConfig {
            transa: CUBLAS_OP_T,
            transb: CUBLAS_OP_N,
            m: n,
            n: m,
            k,
            alpha: f16::ONE,
            beta: f16::ZERO,
            lda: k,
            ldb: k,
            ldc: n,
        })
    }

    pub(crate) fn linear_into(
        &self,
        x: CudaView<'_, f16>,
        w: &impl driver::DevicePtr<f16>,
        width: usize,
        out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        self.gemm_into(&self.blas, x, w, width, out, false)
    }

    pub(crate) fn prefill_linear_into(
        &self,
        x: CudaView<'_, f16>,
        w: &CudaSlice<f16>,
        width: usize,
        out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        self.gemm_into(&self.blas, x, w, width, out, true)
    }

    fn gemm_into(
        &self,
        blas: &CudaBlas,
        x: CudaView<'_, f16>,
        w: &impl driver::DevicePtr<f16>,
        width: usize,
        mut out: CudaViewMut<'_, f16>,
        tiled: bool,
    ) -> Result<(), CudaError> {
        let cfg = self.projection(&x, w, width)?;
        if out.len() != cfg.m as usize * cfg.n as usize || !Arc::ptr_eq(out.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        self.stream.context().bind_to_thread()?;
        if tiled
            && self.experiment.mlp
            && let Some(algo) = attention::mlp_algorithm(cfg.n, cfg.k, cfg.m)
        {
            use cublas::sys::{
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED, cudaDataType_t::CUDA_R_16F,
            };
            use driver::{DevicePtr, DevicePtrMut};
            let result = {
                let (a, _a) = w.device_ptr(&self.stream);
                let (b, _b) = x.device_ptr(&self.stream);
                let (c, _c) = out.device_ptr_mut(&self.stream);
                // SAFETY: projection verified strides, dimensions and stream ownership.
                // The handle uses host scalars. Keep all three stream guards alive.
                unsafe {
                    cublas::result::gemm_ex(
                        *blas.handle(),
                        cfg.transa,
                        cfg.transb,
                        cfg.m,
                        cfg.n,
                        cfg.k,
                        (&1f32 as *const f32).cast(),
                        a as _,
                        CUDA_R_16F,
                        cfg.lda,
                        b as _,
                        CUDA_R_16F,
                        cfg.ldb,
                        (&0f32 as *const f32).cast(),
                        c as _,
                        CUDA_R_16F,
                        cfg.ldc,
                        CUBLAS_COMPUTE_32F,
                        algo,
                    )
                }
            };
            #[cfg(test)]
            let shape = usize::from(cfg.k == 11008);
            match result {
                Ok(()) => {
                    #[cfg(test)]
                    {
                        self.routes.lock().unwrap().accepted[shape] += 1;
                    }
                    return Ok(());
                }
                Err(cublas::result::CublasError(CUBLAS_STATUS_NOT_SUPPORTED)) => {
                    #[cfg(test)]
                    {
                        self.routes.lock().unwrap().fallback[shape] += 1;
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        // SAFETY: extents were checked above, output is disjoint and all use the handle's stream.
        unsafe { blas.gemm(cfg, w, &x, &mut out)? };
        Ok(())
    }

    /// Validation path for pre-populated paged KV. Copies probes back for comparison.
    pub fn attention(
        &self,
        layout: Attention<'_>,
        q: &[f16],
        k: &[f16],
        v: &[f16],
    ) -> Result<Vec<f32>, CudaError> {
        if k.len() != v.len() {
            return Err(CudaError::Layout);
        }
        let plan = self.prepare_attention(layout, q.len(), k.len())?;
        let stream = &self.stream;
        let query = stream.clone_htod(q)?;
        let keys = stream.clone_htod(k)?;
        let values = stream.clone_htod(v)?;
        let mut output = stream.alloc_zeros::<f32>(q.len() + 32)?;
        self.attention_into(
            &plan,
            0,
            query.as_view(),
            &LayerKv::Fp16 { k: keys, v: values },
            output.slice_mut(..q.len()),
            None,
        )?;
        let mut result = stream.clone_dtoh(&output)?;
        stream.synchronize()?;
        if result[q.len()..].iter().any(|&v| v != 0.) {
            return Err(CudaError::Guard);
        }
        result.truncate(q.len());
        Ok(result)
    }

    /// Exercise independent reads and fence both before overwriting their shared input.
    pub fn check_readers(&self) -> Result<(), CudaError> {
        let input = (0..1025).map(|v| v as f32).collect::<Vec<_>>();
        let mut source = self.stream.clone_htod(&input)?;
        let ready = self.stream.record_event(None)?;
        let n = input.len() as u32;
        let mut results = Vec::new();
        for _ in 0..2 {
            let stream = self.stream.context().new_stream()?;
            stream.wait(&ready)?;
            let mut out = stream.alloc_zeros::<f32>(input.len() + 32)?;
            // SAFETY: square checks i < n, source and destination have at least n elements.
            unsafe {
                stream
                    .launch_builder(&self.ops.square)
                    .arg(&source)
                    .arg(&mut out)
                    .arg(&n)
                    .launch(LaunchConfig::for_num_elems(n))?
            };
            results.push((stream.record_event(None)?, out));
        }
        for (done, _) in &results {
            self.stream.wait(done)?
        }
        self.stream.memset_zeros(&mut source)?;
        self.stream.synchronize()?;
        for (_, out) in results {
            let host = self.stream.clone_dtoh(&out)?;
            if host[..input.len()]
                .iter()
                .zip(&input)
                .any(|(&v, &x)| v != x * x)
                || host[input.len()..].iter().any(|&v| v != 0.)
            {
                return Err(CudaError::Guard);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_tables_do_not_spill_into_neighbors() {
        let a = Attention {
            dim: 64,
            heads: 14,
            kv_heads: 2,
            block: 16,
            tables: &[&[1], &[0]],
            rows: &[(0, 15), (1, 0)],
        };
        let q = 2 * 14 * 64;
        let cache = 2 * 16 * 2 * 64;
        assert_eq!(a.pack(q, cache).unwrap(), (vec![1, 0], vec![0, 15, 1, 0]));
        for rows in [
            [(0, 16), (1, 0)],
            [(1, 16), (1, 0)],
            [(2, 0), (0, 0)],
            [(0, u32::MAX), (0, 0)],
        ] {
            assert!(Attention { rows: &rows, ..a }.pack(q, cache).is_err());
        }
        assert!(
            Attention {
                tables: &[&[2], &[1]],
                ..a
            }
            .pack(q, cache)
            .is_err()
        );
        assert!(Attention { block: 0, ..a }.pack(q, cache).is_err());
        assert!(Attention { kv_heads: 3, ..a }.pack(q, cache).is_err());
        assert!(a.pack(q, cache - 1).is_err());
        assert!(a.pack(q - 1, cache).is_err());
    }
}
