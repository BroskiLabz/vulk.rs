use super::*;

impl DeviceBatch {
    pub fn qkv_store(
        &self,
        gpu: &Cuda,
        x: CudaView<'_, f16>,
        bias: &CudaSlice<f16>,
        mut q: CudaViewMut<'_, f16>,
        cache: (&mut CudaSlice<f16>, &mut CudaSlice<f16>),
    ) -> Result<(), CudaError> {
        let (k, v) = cache;
        let p = &self.plan;
        let n = p.active as u32;
        let heads = p.heads + 2 * p.groups;
        let width = heads * p.dim;
        if n == 0
            || gpu.extent(&x)? != n * width
            || gpu.extent(bias)? != width
            || gpu.extent(&q)? != n * p.heads * p.dim
            || gpu.extent(k)? as usize != p.cache
            || gpu.extent(v)? as usize != p.cache
            || gpu.extent(&self.angles)? < n * p.dim
            || gpu.extent(&self.slots)? < n
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: upload checked each slot and Batch::push excluded shared writes.
        // Each head has exactly dim/2 pairs and all spans were checked above.
        unsafe {
            gpu.stream
                .launch_builder(&gpu.ops.qkv_store)
                .arg(&x)
                .arg(bias)
                .arg(&self.angles)
                .arg(&self.slots)
                .arg(&p.heads)
                .arg(&p.groups)
                .arg(&mut q)
                .arg(k)
                .arg(v)
                .launch(grid(n, heads, p.dim / 2))?;
        }
        Ok(())
    }
}

impl Cuda {
    pub(crate) fn gate_up(
        &self,
        x: CudaView<'_, f16>,
        width: usize,
        mut out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&out)?;
        let width = u32::try_from(width).map_err(|_| CudaError::Layout)?;
        if width == 0
            || !n.is_multiple_of(width)
            || self.extent(&x)? != n.checked_mul(2).ok_or(CudaError::Layout)?
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: each output row has two complete input rows. Tail threads return.
        unsafe {
            self.stream
                .launch_builder(&self.ops.gate_up)
                .arg(&x)
                .arg(&width)
                .arg(&mut out)
                .launch(grid(n / width, width.div_ceil(256), 256))?;
        }
        Ok(())
    }

    pub(crate) fn residual_norm(
        &self,
        mut x: CudaViewMut<'_, f16>,
        y: CudaView<'_, f16>,
        w: &CudaSlice<f16>,
        epsilon: f32,
        mut out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&x)?;
        let width = self.extent(w)?;
        if !n.is_multiple_of(width)
            || self.extent(&out)? != n
            || self.extent(&y)? != n
            || !epsilon.is_finite()
            || epsilon <= 0.
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: each block owns one complete, disjoint row. The reduction has 256 lanes.
        unsafe {
            self.stream
                .launch_builder(&self.ops.residual_norm)
                .arg(&mut x)
                .arg(&y)
                .arg(w)
                .arg(&width)
                .arg(&epsilon)
                .arg(&mut out)
                .launch(grid(n / width, 1, 256))?;
        }
        Ok(())
    }
}
