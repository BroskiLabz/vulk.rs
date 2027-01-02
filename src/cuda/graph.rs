//! Graphs are worker-local and destroyed before the captured workspace.
use super::*;
use crate::{
    batch::Batch,
    engine::ExecutionMetrics,
    model::{ForwardError, Qwen2},
};
use driver::{
    CudaGraph,
    sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
};
use std::time::Instant;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct Shape {
    rows: usize,
    split: bool,
    parts: u32,
}
impl Shape {
    fn decode(b: &Batch, fast: bool) -> Option<Self> {
        let rows = b.ids.len();
        (rows == b.scores.len()
            // Captured kernels use packed positions and score count. Page tables,
            // row offsets and causal endpoints are refreshed before each replay.
            && rows.is_power_of_two()
            && rows <= 32
            && b.rows.as_chunks::<2>().0.iter().all(|p| p[1] > 0))
        .then(|| Self {
            rows,
            split: b.split_attention(),
            parts: if fast { attention::partitions(b) } else { 0 },
        })
    }
}

#[derive(Default)]
pub(crate) struct Graphs {
    fast: bool,
    captured: Vec<(Shape, CudaGraph)>,
    context: Option<Arc<CudaContext>>,
}

impl Drop for Graphs {
    fn drop(&mut self) {
        // A worker may have just run another GPU. cudarc binds on launch,
        // but CudaGraph::drop destroys the handles in the current context.
        if let Some(ctx) = &self.context {
            ctx.record_err(ctx.bind_to_thread());
        }
    }
}
impl Graphs {
    pub fn find(&self, b: &Batch) -> Option<&CudaGraph> {
        let shape = Shape::decode(b, self.fast)?;
        self.captured
            .iter()
            .find(|(key, _)| *key == shape)
            .map(|(_, g)| g)
    }

    /// Use the final physical storage only during startup, before any pages
    /// have owners. Every write goes to a distinct page, including warm-up.
    pub fn capture(
        &mut self,
        gpu: &Cuda,
        model: &mut Qwen2<'_>,
        max_active: usize,
        context: usize,
        pages: u32,
        stats: &mut ExecutionMetrics,
    ) -> Result<(), ForwardError> {
        let start = Instant::now();
        let s = gpu.stream();
        if self.context.is_some() {
            return Err(CudaError::Layout.into());
        }
        self.fast = model.long_attention();
        self.context = Some(s.context().clone());
        let free = || {
            s.context()
                .mem_get_info()
                .map(|m| m.0)
                .map_err(CudaError::from)
        };
        let available = free()?;
        let floor = available.saturating_sub(128 << 20).max(512 << 20);
        let off = Timeline::default();
        for n in [1, 2, 4, 8, 16, 32] {
            for pos in [1, 128, 512] {
                if pos >= 512 && (!self.fast || n > 4) {
                    break;
                }
                let history = pos / crate::model::cache::BLOCK;
                if n > max_active
                    || pos >= context
                    || history + n > pages as usize
                    || free()? <= floor
                {
                    continue;
                }
                let mut b = Batch::new(context);
                for i in 0..n {
                    b.push(
                        &[0],
                        pos,
                        (0..history as u32).chain([(history + i) as u32]),
                        true,
                    )?;
                }
                let Some(shape) = Shape::decode(&b, self.fast) else {
                    continue;
                };
                let warm = model.graph_probe(&b, None)?;
                let expected = s.clone_dtoh(&warm).map_err(CudaError::from)?;
                s.synchronize().map_err(CudaError::from)?;
                if let Err(error) =
                    s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                {
                    use driver::sys::CUresult::*;
                    if !matches!(
                        error.0,
                        CUDA_ERROR_NOT_SUPPORTED | CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
                    ) {
                        return Err(CudaError::from(error).into());
                    }
                    stats.capture_failures += 1;
                    continue;
                }
                let result = model.record_forward(&b, &off);
                // Always leave capture mode, including a failed launch.
                let graph = s.end_capture(CUgraphInstantiate_flags(0));
                let graph = match graph {
                    Ok(Some(g)) => {
                        result?;
                        g
                    }
                    Ok(None)
                    | Err(driver::result::DriverError(
                        driver::sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
                        | driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                        | driver::sys::CUresult::CUDA_ERROR_NOT_SUPPORTED,
                    )) => {
                        // No live requests exist. Confirm ordinary launches still
                        // work after an invalidated capture before accepting traffic.
                        stats.capture_failures += 1;
                        model.graph_probe(&b, None)?;
                        s.synchronize().map_err(CudaError::from)?;
                        continue;
                    }
                    Err(error) => return Err(CudaError::from(error).into()),
                };
                let replay = model.graph_probe(&b, Some(&graph))?;
                let actual = s.clone_dtoh(&replay).map_err(CudaError::from)?;
                s.synchronize().map_err(CudaError::from)?;
                if actual.len() != expected.len()
                    || actual
                        .iter()
                        .zip(&expected)
                        .any(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
                {
                    return Err(CudaError::GraphMismatch.into());
                }
                if free()? < floor {
                    drop(graph);
                    stats.capture_failures += 1;
                    continue;
                }
                self.captured.push((shape, graph));
            }
        }
        while !self.captured.is_empty() && free()? < floor {
            self.captured.pop();
            stats.capture_failures += 1;
        }
        stats.capture_time += start.elapsed();
        stats.graph_bytes += available.saturating_sub(free()?);
        stats.captures += self.captured.len();
        Ok(())
    }
}

#[test]
fn capture_keys_require_exact_decode_shapes() {
    let mut b = Batch::new(32768);
    assert!(Shape::decode(&b, true).is_none());
    b.push(&[1], 127, 0..8, true).unwrap();
    assert_eq!(
        Shape::decode(&b, true),
        Some(Shape {
            rows: 1,
            split: false,
            parts: 0,
        })
    );
    b.clear();
    for i in 0..3 {
        b.push(&[1], 128, (0..8).chain([8 + i]), true).unwrap();
        assert_eq!(
            Shape::decode(&b, true).map(|s| s.split),
            (i < 2).then_some(true)
        );
    }
    b.clear();
    b.push(&[1], 17, 0..2, false).unwrap();
    assert!(Shape::decode(&b, true).is_none());
    b.clear();
    b.verify(&[1, 2], 15, [0, 1]).unwrap();
    assert_eq!(
        Shape::decode(&b, true),
        Some(Shape {
            rows: 2,
            split: false,
            parts: 0,
        })
    );
    b.clear();
    for (pos, parts) in [
        (511, 0),
        (512, 8),
        (2047, 8),
        (2048, 8),
        (3967, 8),
        (3968, 8),
        (4095, 8),
        (4096, 8),
        (8192, 8),
        (16384, 8),
    ] {
        b.push(&[1], pos, 0..=(pos / 16) as u32, true).unwrap();
        assert_eq!(Shape::decode(&b, true).unwrap().parts, parts);
        assert_eq!(Shape::decode(&b, false).unwrap().parts, 0);
        b.clear();
    }
    b.push(&[1, 2], 0, [0], true).unwrap();
    assert!(Shape::decode(&b, true).is_none());
}
