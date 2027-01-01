use super::*;

/// Persistent device-side mask and one word per score row. The valid ID range excludes
/// the sentinel returned for a nonfinite row or an empty candidate set.
pub(crate) struct Greedy {
    pub(super) legal: CudaSlice<u8>,
    result: CudaSlice<u32>,
}

impl Greedy {
    pub(crate) fn new(gpu: &Cuda, legal: &[u8]) -> Result<Self, CudaError> {
        Self::with_capacity(gpu, legal, 1)
    }
    pub fn with_capacity(gpu: &Cuda, legal: &[u8], count: usize) -> Result<Self, CudaError> {
        if !(1..=256).contains(&count) || legal.is_empty() || legal.len() > i32::MAX as usize {
            return Err(CudaError::Layout);
        }
        Ok(Self {
            legal: gpu.stream.clone_htod(legal)?,
            result: gpu.stream.alloc_zeros(count)?,
        })
    }

    pub(crate) fn select(&mut self, gpu: &Cuda, logits: &CudaSlice<f16>) -> Result<u32, CudaError> {
        let mut host = [0u32];
        self.select_rows(gpu, logits.as_view(), &mut host)?;
        if host[0] as usize >= self.legal.len() {
            return Err(CudaError::InvalidLogits);
        }
        Ok(host[0])
    }

    pub fn select_rows(
        &mut self,
        gpu: &Cuda,
        logits: CudaView<'_, f16>,
        host: &mut [u32],
    ) -> Result<(), CudaError> {
        let result = self.enqueue(gpu, logits, host.len())?;
        gpu.stream.memcpy_dtoh(&result, host)?;
        gpu.stream.synchronize()?;
        Ok(())
    }
    pub(super) fn enqueue(
        &mut self,
        gpu: &Cuda,
        logits: CudaView<'_, f16>,
        count: usize,
    ) -> Result<CudaView<'_, u32>, CudaError> {
        let n = self.legal.len() as u32;
        if count == 0
            || count > self.result.len()
            || logits.len() != self.legal.len() * count
            || !Arc::ptr_eq(logits.stream(), &gpu.stream)
            || !Arc::ptr_eq(self.legal.stream(), &gpu.stream)
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: each block reads one full row and the shared legal mask. It
        // writes a single ID, on the stream that owns all three buffers.
        unsafe {
            gpu.stream
                .launch_builder(&gpu.ops.greedy)
                .arg(&logits)
                .arg(&self.legal)
                .arg(&n)
                .arg(&mut self.result)
                .launch(LaunchConfig {
                    grid_dim: (count as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?
        };
        Ok(self.result.slice(..count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn greedy_ties_mask_tails_and_nonfinite() -> Result<(), CudaError> {
        let gpu = Cuda::new(0)?;
        for n in [1, 255, 256, 257, 151936] {
            let mut valid = vec![1; n];
            let mut pick = Greedy::new(&gpu, &valid)?;
            let mut x = vec![f16::from_f32(-3.); n];
            let mut device = gpu.stream.clone_htod(&x)?;
            assert_eq!(pick.select(&gpu, &device)?, 0);
            x[n - 1] = f16::ZERO;
            gpu.stream.memcpy_htod(&x, &mut device)?;
            assert_eq!(pick.select(&gpu, &device)?, (n - 1) as u32);
            x[n / 2] = f16::ZERO;
            gpu.stream.memcpy_htod(&x, &mut device)?;
            assert_eq!(pick.select(&gpu, &device)?, (n / 2) as u32);
            for invalid in [f16::NAN, f16::INFINITY, f16::NEG_INFINITY] {
                x[n - 1] = invalid;
                gpu.stream.memcpy_htod(&x, &mut device)?;
                assert!(matches!(
                    pick.select(&gpu, &device),
                    Err(CudaError::InvalidLogits)
                ));
            }
            valid[n - 1] = 0;
            let mut masked = Greedy::new(&gpu, &valid)?;
            if n == 1 {
                assert!(masked.select(&gpu, &device).is_err());
            } else {
                assert_eq!(masked.select(&gpu, &device)?, (n / 2) as u32);
            }
        }
        Ok(())
    }
}
