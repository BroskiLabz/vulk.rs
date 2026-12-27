//! Packed projections use a stream-local FP16 buffer only on the cuBLAS path.
use super::*;
use crate::model::{WeightPrecision, quantization::WeightLayout};

pub(crate) enum LinearWeight {
    Fp16(CudaSlice<f16>),
    Packed(Packed),
}

pub(crate) struct Packed {
    data: CudaSlice<u8>,
    scales: CudaSlice<f16>,
    bits: u32,
    group_shift: u32,
    rows: u32,
    width: u32,
}

impl LinearWeight {
    fn check_packed(
        precision: WeightPrecision,
        rows: usize,
        width: usize,
        bytes: usize,
        scales: &[f16],
    ) -> Result<u32, CudaError> {
        let layout = WeightLayout::new(rows, width, precision).map_err(|_| CudaError::Layout)?;
        if !matches!(precision.bits(), 4 | 8)
            || !matches!(precision.group_size(), 32 | 64 | 128)
            || layout.data_bytes != bytes
            || layout.scales != scales.len()
            || rows.max(width) > i32::MAX as usize
            || rows
                .checked_mul(width)
                .is_none_or(|n| n > u32::MAX as usize)
            || scales.iter().any(|&s| !s.is_finite() || s <= f16::ZERO)
        {
            return Err(CudaError::Layout);
        }
        Ok(precision.bits())
    }

    pub(crate) fn packed(
        gpu: &Cuda,
        precision: WeightPrecision,
        rows: usize,
        width: usize,
        bytes: &[u8],
        scales: &[f16],
    ) -> Result<Self, CudaError> {
        let bits = Self::check_packed(precision, rows, width, bytes.len(), scales)?;
        Ok(Self::Packed(Packed {
            data: gpu.stream.clone_htod(bytes)?,
            scales: gpu.stream.clone_htod(scales)?,
            bits,
            group_shift: precision.group_size().ilog2(),
            rows: rows as u32,
            width: width as u32,
        }))
    }
}

fn tensor_core(tokens: usize, width: usize) -> bool {
    // On T4 all three checkpoints cross over by 48 tokens for at least
    // one projection. Larger prefills amortize reconstruction plus cuBLAS.
    (2..=32).contains(&tokens) && width.is_multiple_of(32)
}

pub(crate) fn fused_supported(fused: bool, tokens: usize, width: usize) -> bool {
    fused && (tensor_core(tokens, width) || (tokens <= 8 && width.is_multiple_of(4)))
}

impl Cuda {
    pub(crate) fn project_into(
        &self,
        x: CudaView<'_, f16>,
        w: &LinearWeight,
        width: usize,
        mut out: CudaViewMut<'_, f16>,
        scratch: Option<&mut CudaSlice<f16>>,
        path: (bool, &Timeline),
    ) -> Result<(), CudaError> {
        let w = match w {
            LinearWeight::Fp16(dense) => return self.linear_into(x, dense, width, out),
            LinearWeight::Packed(packed) => packed,
        };
        if width != w.width as usize
            || x.is_empty()
            || !x.len().is_multiple_of(width)
            || x.len() > u32::MAX as usize
            || !Arc::ptr_eq(w.data.stream(), &self.stream)
            || !Arc::ptr_eq(x.stream(), &self.stream)
            || !Arc::ptr_eq(out.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        let tokens = x.len() as u32 / w.width;
        if tokens > i32::MAX as u32
            || tokens.checked_mul(w.rows).map(|n| n as usize) != Some(out.len())
        {
            return Err(CudaError::Layout);
        }
        if fused_supported(path.0, tokens as usize, width) {
            let (kernel, grid_dim) = if tensor_core(tokens as usize, width) {
                (
                    &self.ops.quantized_gemm,
                    (w.rows.div_ceil(8), tokens.div_ceil(32), 1),
                )
            } else {
                (
                    &self.ops.quantized_product,
                    (w.rows.div_ceil(4), tokens.div_ceil(4), 1),
                )
            };
            let cfg = LaunchConfig {
                grid_dim,
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: four warps per block cover disjoint output tiles. Packed
            // loads are aligned by the allocation and 4- or 32-column stride.
            // All extents, scale groups and stream identities were checked.
            unsafe {
                self.stream
                    .launch_builder(kernel)
                    .arg(&w.data)
                    .arg(&w.scales)
                    .arg(&w.bits)
                    .arg(&w.group_shift)
                    .arg(&w.rows)
                    .arg(&w.width)
                    .arg(&tokens)
                    .arg(&x)
                    .arg(&mut out)
                    .launch(cfg)?;
            }
            return Ok(());
        }
        let scratch = scratch.ok_or(CudaError::Layout)?;
        let count = w.rows * w.width;
        if scratch.len() < count as usize || !Arc::ptr_eq(scratch.stream(), &self.stream) {
            return Err(CudaError::Layout);
        }
        let mut expanded = scratch.slice_mut(..count as usize);
        let threads = if width.is_multiple_of(8) {
            count / 8
        } else {
            count
        };
        path.1.layer(self, "projection_setup")?;
        // SAFETY: check_packed verified u32 weight offsets and both packed extents.
        // Each thread writes eight adjacent FP16 values in a naturally aligned
        // allocation for whole vectors, or one value on the scalar path.
        unsafe {
            self.stream
                .launch_builder(&self.ops.dequantize)
                .arg(&w.data)
                .arg(&w.scales)
                .arg(&w.bits)
                .arg(&w.group_shift)
                .arg(&w.width)
                .arg(&count)
                .arg(&mut expanded)
                .launch(LaunchConfig::for_num_elems(threads))?;
        }
        path.1.layer(self, "dequantization")?;
        self.gemm_into(&self.packed_blas, x, &expanded, width, out, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::WeightPrecision::{Fp16, Int4, Int8};

    #[test]
    #[ignore = "projection microbenchmark, requires CUDA 12.8 and a T4"]
    fn quantized_projection_profile() -> Result<(), Box<dyn std::error::Error>> {
        use crate::engine::{ExecutionMetrics, Profiling};
        let gpu = Cuda::new(0)?;
        let stream = gpu.stream();
        let events = Timeline::new(&gpu, Profiling::Detailed, 1)?;
        println!(
            "projection,model,rows,width,tokens,precision,path,total_us,dequant_us,weight_GBps"
        );
        for (model, hidden, qkv, mlp) in [
            ("3B", 2048, 2560, 11008),
            ("0.5B", 896, 1152, 4864),
            ("SmolLM2", 576, 960, 1536),
        ] {
            for (rows, width) in [
                (qkv, hidden),
                (hidden, hidden),
                (2 * mlp, hidden),
                (hidden, mlp),
            ] {
                let mut scratch = stream.alloc_zeros::<f16>(rows * width)?;
                let x = stream.clone_htod(&vec![f16::ONE; 256 * width])?;
                let mut out = stream.alloc_zeros::<f16>(256 * rows)?;
                for p in [
                    Fp16,
                    Int8,
                    Int4,
                    Int8.with_group(64)?,
                    Int4.with_group(64)?,
                    Int8.with_group(32)?,
                    Int4.with_group(32)?,
                ] {
                    let layout = WeightLayout::new(rows, width, p)?;
                    let weight = if p == Fp16 {
                        LinearWeight::Fp16(stream.clone_htod(&vec![f16::ONE; rows * width])?)
                    } else {
                        LinearWeight::packed(
                            &gpu,
                            p,
                            rows,
                            width,
                            &vec![0x11; layout.data_bytes],
                            &vec![f16::from_f32(1. / 16.); layout.scales],
                        )?
                    };
                    for tokens in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256] {
                        for fused in [false, true] {
                            if fused && (p == Fp16 || !fused_supported(true, tokens, width)) {
                                continue;
                            }
                            let path = if p == Fp16 {
                                "dense"
                            } else if fused {
                                "packed"
                            } else {
                                "expanded"
                            };
                            let mut samples = Vec::new();
                            for i in 0..12 {
                                events.mark(&gpu, "start")?;
                                gpu.project_into(
                                    x.slice(..tokens * width),
                                    &weight,
                                    width,
                                    out.slice_mut(..tokens * rows),
                                    Some(&mut scratch),
                                    (fused, &events),
                                )?;
                                events.mark(&gpu, "product")?;
                                let mut stats = ExecutionMetrics::default();
                                events.collect_stage(&mut stats, "total")?;
                                if i >= 3 {
                                    let unpack = stats
                                        .device_ms
                                        .get("dequantization")
                                        .copied()
                                        .unwrap_or(0.);
                                    samples.push((stats.device_ms["total"] * 1e3, unpack * 1e3));
                                }
                            }
                            samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let (us, unpack) = samples[samples.len() / 2];
                            let bw = layout.bytes() as f64 / (us * 1000.);
                            println!(
                                "projection,{model},{rows},{width},{tokens},{p},{path},{us:.3},{unpack:.3},{bw:.2}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_dispatch() {
        for width in [576, 896, 2048, 4864, 11008] {
            for tokens in [1, 2, 4, 8, 9, 16, 32] {
                assert!(fused_supported(true, tokens, width));
                assert!(!fused_supported(false, tokens, width));
            }
        }
        assert!(!fused_supported(true, 33, 2048));
        assert!(!fused_supported(true, 128, 896));
        assert!(fused_supported(true, 8, 132));
        assert!(!fused_supported(true, 9, 132));
        assert!(!fused_supported(true, 1, 127));
        assert!(!fused_supported(true, 256 * 65535, 128));
    }

    #[test]
    fn quantized_layout() {
        let s = [f16::ONE; 4];
        for (p, len) in [(Int4, 130), (Int8, 258)] {
            let validate = |rows, width, bytes, scales: &[f16]| {
                LinearWeight::check_packed(p, rows, width, bytes, scales)
            };
            assert!(validate(2, 129, len, &s).is_ok());
            assert!(validate(2, 129, len - 1, &s).is_err());
            assert!(validate(2, 129, len + 1, &s).is_err());
            assert!(validate(2, 129, len, &s[..3]).is_err());
            assert!(validate(0, 129, 0, &[]).is_err());
            assert!(validate(1, 0, 0, &[]).is_err());
            assert!(validate(usize::MAX, 3, len, &s).is_err());
            assert!(validate(1 << 20, 1 << 12, len, &s).is_err());
            for bad in [f16::ZERO, f16::NEG_ONE, f16::INFINITY, f16::NAN] {
                assert!(validate(1, 1, 1, &[bad]).is_err());
            }
        }
        assert!(LinearWeight::check_packed(Fp16, 1, 1, 2, &[]).is_err());
    }

    #[test]
    #[ignore = "requires CUDA 12.8 and a T4"]
    fn quantized_projections_graph() -> Result<(), Box<dyn std::error::Error>> {
        use crate::model::quantization::PackedWeight;
        use driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};

        let owner = Cuda::new(0)?;
        let (gpu, lease) = owner.acquire(true)?;
        assert!(lease.is_some());
        let stream = gpu.stream();
        let (rows, width, tokens) = (19, 256, 32);
        let values: Vec<_> = (0..rows * width)
            .map(|i| f16::from_f32(((i * 13 % 255) as f32 - 127.) * 0.053))
            .collect();
        for precision in [Int4.with_group(32)?, Int8.with_group(64)?] {
            let packed = PackedWeight::pack(&values, width, precision)?;
            let expected = packed.dequantize();
            let weight =
                LinearWeight::packed(gpu, precision, rows, width, packed.bytes(), packed.scales())?;
            // Force an odd input offset and require a workspace-free capture.
            let mut x = stream.alloc_zeros::<f16>(tokens * width + 1)?;
            let mut out = stream.alloc_zeros::<f16>(tokens * rows)?;
            let mut launch = || {
                gpu.project_into(
                    x.slice(1..),
                    &weight,
                    width,
                    out.as_view_mut(),
                    None,
                    (true, &Timeline::default()),
                )
            };
            // Match the engine's warm-up and private stream capture.
            launch()?;
            stream.synchronize()?;
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let result = launch();
            let graph = stream.end_capture(CUgraphInstantiate_flags(0));
            result?;
            let graph = graph?.ok_or(CudaError::GraphMismatch)?;
            // Replay with fresh basis vectors to read every reconstructed column exactly.
            for first in (0..width).step_by(tokens) {
                let mut input = vec![f16::ZERO; x.len()];
                for t in 0..tokens {
                    input[1 + t * width + first + t] = f16::ONE;
                }
                stream.memcpy_htod(&input, &mut x)?;
                graph.launch()?;
                for (i, &actual) in stream.clone_dtoh(&out)?.iter().enumerate() {
                    assert_eq!(actual, expected[(i % rows) * width + first + i / rows]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 12.8 and a T4"]
    fn quantized_projections() -> Result<(), Box<dyn std::error::Error>> {
        let gpu = Cuda::new(0)?;
        let stream = gpu.stream();
        let other = stream.context().new_stream()?;
        for (precision, max) in [(Int4, 7), (Int8, 127)] {
            for group in [128, 64, 32] {
                let precision = precision.with_group(group)?;
                // Include odd row strides, partial scale groups, decode tile tails,
                // and real hidden sizes. Keep sums exactly representable in FP32.
                for (tokens, rows, width) in [
                    (1, 1, 1),
                    (1, 1, 4),
                    (2, 5, 127),
                    (1, 7, 128),
                    (4, 3, 129),
                    (3, 7, 132),
                    (2, 1, 32),
                    (5, 9, 576),
                    (8, 8, 896),
                    (9, 11, 2048),
                    (16, 16, 64),
                    (17, 17, 96),
                    (32, 19, 11008),
                    (33, 2, 160),
                    (256, 11, 256),
                    (9, 6, 132),
                    (1, 11, 11008),
                ] {
                    let mut bytes = Vec::new();
                    let mut scales = Vec::new();
                    let mut weights = Vec::new();
                    for row in 0..rows {
                        for k in 0..width {
                            if k % group == 0 {
                                // Width four distinguishes FP16 reconstruction
                                // from delaying rounding until after accumulation.
                                scales.push(f16::from_f32(if width == 4 {
                                    0.53
                                } else {
                                    (1 + (row + k / group) % 3) as f32 / 128.
                                }));
                            }
                            let q = ((k + row * 11) % (2 * max + 1)) as i32 - max as i32;
                            let scale = scales.last().unwrap().to_f32();
                            weights.push(f16::from_f32(q as f32 * scale).to_f32());
                            let b = q as u8;
                            if precision.bits() == 8 {
                                bytes.push(b);
                            } else if k % 2 == 0 {
                                bytes.push(b & 15);
                            } else {
                                *bytes.last_mut().unwrap() |= b << 4;
                            }
                        }
                    }
                    let x: Vec<_> = (0..tokens * width)
                        .map(|i| f16::from_f32(((i % 7) as f32 - 3.) / 4.))
                        .collect();
                    let expected: Vec<_> = x
                        .chunks_exact(width)
                        .flat_map(|input| {
                            weights.chunks_exact(width).map(move |row| {
                                f16::from_f32(
                                    input.iter().zip(row).map(|(a, b)| a.to_f32() * b).sum(),
                                )
                            })
                        })
                        .collect();
                    let weight =
                        LinearWeight::packed(&gpu, precision, rows, width, &bytes, &scales)?;
                    let x = stream.clone_htod(&x)?;
                    let n = tokens * rows;
                    let mut out = stream.alloc_zeros::<f16>(n + 2)?;
                    let mut scratch = stream.alloc_zeros::<f16>(weights.len() + 3)?;
                    for fused in [true, false] {
                        stream.memset_zeros(&mut out)?;
                        gpu.project_into(
                            x.as_view(),
                            &weight,
                            width,
                            out.slice_mut(1..n + 1),
                            Some(&mut scratch),
                            (fused, &Timeline::default()),
                        )?;
                        let result = stream.clone_dtoh(&out)?;
                        let expanded = stream.clone_dtoh(&scratch)?;
                        assert_eq!(result[0], f16::ZERO);
                        assert_eq!(result[n + 1], f16::ZERO);
                        for (i, (&actual, &want)) in
                            result[1..n + 1].iter().zip(&expected).enumerate()
                        {
                            assert_eq!(
                                actual, want,
                                "{precision:?} {tokens}x{rows}x{width} output[{i}] fused={fused}"
                            );
                        }
                        assert_eq!(expanded[weights.len()..], [f16::ZERO; 3]);
                        if fused_supported(fused, tokens, width) {
                            assert!(expanded.iter().all(|&x| x == f16::ZERO));
                        } else {
                            for (&a, &b) in expanded.iter().zip(&weights) {
                                assert_eq!(a, f16::from_f32(b));
                            }
                        }
                    }
                    let mut foreign = other.alloc_zeros::<f16>(weights.len())?;
                    let mut short =
                        stream.alloc_zeros::<f16>(weights.len().saturating_sub(1).max(1))?;
                    let mut run = |width, n, scratch: Option<&mut CudaSlice<f16>>| {
                        gpu.project_into(
                            x.as_view(),
                            &weight,
                            width,
                            out.slice_mut(..n),
                            scratch,
                            (false, &Timeline::default()),
                        )
                    };
                    assert!(run(width, n + 1, Some(&mut scratch)).is_err());
                    assert!(run(width + 1, n, Some(&mut scratch)).is_err());
                    assert!(run(width, n, Some(&mut foreign)).is_err());
                    assert!(run(width, n, None).is_err());
                    if weights.len() > 1 {
                        assert!(run(width, n, Some(&mut short)).is_err());
                    }
                    let foreign_x = other.alloc_zeros::<f16>(x.len())?;
                    assert!(
                        gpu.project_into(
                            foreign_x.as_view(),
                            &weight,
                            width,
                            out.slice_mut(..n),
                            Some(&mut scratch),
                            (true, &Timeline::default()),
                        )
                        .is_err()
                    );
                }
            }
        }
        Ok(())
    }
}
