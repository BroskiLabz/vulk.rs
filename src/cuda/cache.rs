//! A layer has one resident representation. All page offsets are in logical elements.
use super::*;
use crate::model::KvPrecision;

pub(crate) enum LayerKv {
    Fp16 {
        k: CudaSlice<f16>,
        v: CudaSlice<f16>,
    },
    Int8 {
        k: CudaSlice<i8>,
        v: CudaSlice<i8>,
        ks: CudaSlice<f16>,
        vs: CudaSlice<f16>,
    },
}

impl LayerKv {
    pub(crate) fn new(
        gpu: &Cuda,
        precision: KvPrecision,
        len: usize,
        dim: usize,
    ) -> Result<Self, CudaError> {
        if !matches!(dim, 64 | 128)
            || len == 0
            || len > u32::MAX as usize
            || !len.is_multiple_of(dim)
        {
            return Err(CudaError::Layout);
        }
        let s = gpu.stream();
        Ok(match precision {
            KvPrecision::Fp16 => Self::Fp16 {
                k: s.alloc_zeros(len)?,
                v: s.alloc_zeros(len)?,
            },
            KvPrecision::Int8 | KvPrecision::Int8Balanced => Self::Int8 {
                k: s.alloc_zeros(len)?,
                v: s.alloc_zeros(len)?,
                ks: s.alloc_zeros(len / dim)?,
                vs: s.alloc_zeros(len / dim)?,
            },
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Fp16 { k, .. } => k.len(),
            Self::Int8 { k, .. } => k.len(),
        }
    }

    pub(super) fn check(&self, gpu: &Cuda, plan: &DeviceAttention) -> Result<(), CudaError> {
        let n = plan.cache;
        let dim = plan.dim as usize;
        let valid = match self {
            Self::Fp16 { k, v } => gpu.extent(k)? as usize == n && gpu.extent(v)? as usize == n,
            Self::Int8 { k, v, ks, vs } => {
                matches!(dim, 64 | 128)
                    && n.is_multiple_of(dim)
                    && gpu.extent(k)? as usize == n
                    && gpu.extent(v)? as usize == n
                    && gpu.extent(ks)? as usize == n / dim
                    && gpu.extent(vs)? as usize == n / dim
            }
        };
        if !valid {
            return Err(CudaError::Layout);
        }
        Ok(())
    }

    // Only the differential oracle allocates a second, dense cache.
    #[cfg(test)]
    pub(super) fn reconstruct(&self, gpu: &Cuda, dim: usize) -> Result<Self, CudaError> {
        let Self::Int8 { k, v, ks, vs } = self else {
            return Err(CudaError::Layout);
        };
        let n = self.len();
        let mut dense = Self::new(gpu, KvPrecision::Fp16, n, dim)?;
        let Self::Fp16 { k: dk, v: dv } = &mut dense else {
            unreachable!()
        };
        for (src, scales, dst) in [(k, ks, dk), (v, vs, dv)] {
            if gpu.extent(src)? as usize != n || gpu.extent(scales)? as usize != n / dim {
                return Err(CudaError::Layout);
            }
            // SAFETY: one block per validated head, writing a disjoint FP16 output vector.
            unsafe {
                gpu.stream
                    .launch_builder(&gpu.ops.reconstruct)
                    .arg(src)
                    .arg(scales)
                    .arg(dst)
                    .launch(grid((n / dim) as u32, 1, dim as u32))?;
            }
        }
        Ok(dense)
    }
}
