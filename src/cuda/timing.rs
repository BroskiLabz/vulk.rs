use super::*;
use crate::engine::{ExecutionMetrics, Profiling};
use driver::{CudaEvent, PinnedHostSlice, sys::CUevent_flags};
use std::cell::Cell;

/// Reuse timing events. Only read them after the step's completion event.
#[derive(Default)]
pub(crate) struct Timeline {
    mode: Profiling,
    events: Vec<(Cell<&'static str>, CudaEvent)>,
    used: Cell<usize>,
}
impl Timeline {
    pub fn new(gpu: &Cuda, mode: Profiling, layers: usize) -> Result<Self, CudaError> {
        let n = match mode {
            Profiling::Off => 0,
            Profiling::Summary => 8,
            // Up to seven unpack operations per layer need two event boundaries each.
            // Partitioned attention has a separate scan before the merge.
            Profiling::Detailed => 8 + 23 * layers,
        };
        let events = (0..n)
            .map(|_| {
                Ok((
                    Cell::new(""),
                    gpu.stream
                        .context()
                        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?,
                ))
            })
            .collect::<Result<_, CudaError>>()?;
        Ok(Self {
            mode,
            events,
            used: Cell::new(0),
        })
    }

    pub fn layer(&self, gpu: &Cuda, name: &'static str) -> Result<(), CudaError> {
        if self.mode == Profiling::Detailed {
            self.mark(gpu, name)?
        }
        Ok(())
    }

    pub fn mark(&self, gpu: &Cuda, name: &'static str) -> Result<(), CudaError> {
        if self.mode != Profiling::Off {
            let i = self.used.get();
            let (label, event) = self.events.get(i).ok_or(CudaError::Layout)?;
            label.set(name);
            event.record(&gpu.stream)?;
            self.used.set(i + 1);
        }
        Ok(())
    }

    pub fn collect_stage(
        &self,
        stats: &mut ExecutionMetrics,
        label: &'static str,
    ) -> Result<(), CudaError> {
        if self.used.get() > 1 {
            let ms = self.events[0]
                .1
                .elapsed_ms(&self.events[self.used.get() - 1].1)?;
            *stats.device_ms.entry(label).or_default() += f64::from(ms);
        }
        self.collect(stats)
    }

    pub fn collect(&self, stats: &mut ExecutionMetrics) -> Result<(), CudaError> {
        for pair in self.events[..self.used.replace(0)].windows(2) {
            *stats.device_ms.entry(pair[1].0.get()).or_default() +=
                f64::from(pair[0].1.elapsed_ms(&pair[1].1)?);
        }
        Ok(())
    }
}

pub(super) fn pinned<T: driver::DeviceRepr + driver::ValidAsZeroBits>(
    gpu: &Cuda,
    words: usize,
    flags: u32,
) -> Result<PinnedHostSlice<T>, CudaError> {
    if words
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes == 0 || bytes >= isize::MAX as usize)
    {
        return Err(CudaError::Layout);
    }
    // SAFETY: length is checked in bytes. Initialize even the unused tail.
    unsafe {
        let mut host = gpu
            .stream
            .context()
            .alloc_pinned_with_flags::<T>(words, flags)?;
        host.as_mut_ptr()?.write_bytes(0, words);
        Ok(host)
    }
}

pub(super) struct Upload(PinnedHostSlice<u32>);
impl Upload {
    pub fn new(gpu: &Cuda, words: usize) -> Result<Self, CudaError> {
        Ok(Self(pinned(gpu, words, 0)?))
    }
    pub fn bytes(&self) -> usize {
        self.0.len() * 4
    }
    pub fn copy<const N: usize>(
        &mut self,
        gpu: &Cuda,
        parts: [(&[u32], &mut CudaSlice<u32>); N],
    ) -> Result<(), CudaError> {
        use driver::HostSlice;
        let stream = gpu.stream();
        let mut tail = self.0.as_mut_slice()?;
        for (src, dst) in &parts {
            if src.len() > tail.len() || src.len() > dst.len() || !Arc::ptr_eq(stream, dst.stream())
            {
                return Err(CudaError::Layout);
            }
            let (next, rest) = tail.split_at_mut(src.len());
            next.copy_from_slice(src);
            tail = rest;
        }
        // SAFETY: all copies use this stream. With tracking disabled the
        // owner fences the stream (readback or link) before reuse or teardown.
        let (mut pending, _guard) = unsafe { self.0.stream_synced_slice(stream) };
        for (src, dst) in parts {
            if !src.is_empty() {
                let (next, rest) = pending.split_at(src.len());
                stream.memcpy_htod(next, dst)?;
                pending = rest;
            }
        }
        Ok(())
    }
}

fn blocking_readback(spec: Option<&str>) -> Result<bool, CudaError> {
    match spec {
        None | Some("spin") => Ok(false),
        Some("blocking") => Ok(true),
        Some(_) => Err(CudaError::Devices("invalid VULK_READBACK_WAIT")),
    }
}

fn event_flags(blocking: bool) -> u32 {
    use driver::sys::CUevent_flags;
    let disable_timing = CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
    if blocking {
        disable_timing | CUevent_flags::CU_EVENT_BLOCKING_SYNC as u32
    } else {
        disable_timing
    }
}

/// Completion event with `CU_EVENT_DISABLE_TIMING` preserved.
///
/// `cudarc`'s `CUevent_flags` enum cannot combine `CU_EVENT_BLOCKING_SYNC`
/// with `CU_EVENT_DISABLE_TIMING`, so this creates the event via the driver API.
struct CompletionEvent {
    raw: driver::sys::CUevent,
    ctx: Arc<CudaContext>,
}

// SAFETY: matches cudarc's CudaEvent; the handle belongs to `ctx`, is immutable
// after creation, and Drop binds `ctx` before destroying it.
unsafe impl Send for CompletionEvent {}
// SAFETY: CUDA event queries, records, and syncs are safe to share across threads
// once the owning context is bound.
unsafe impl Sync for CompletionEvent {}

impl Drop for CompletionEvent {
    fn drop(&mut self) {
        // Bind directly so a prior context error_state does not skip setting
        // the owning context before destroying `self.raw`.
        // SAFETY: `self.ctx` stays alive for the duration of `drop`.
        let bound = unsafe { driver::sys::cuCtxSetCurrent(self.ctx.cu_ctx()) }.result();
        if bound.is_ok() {
            // SAFETY: `self.raw` is owned by `self` and destroyed once with `self.ctx` bound.
            self.ctx
                .record_err(unsafe { driver::result::event::destroy(self.raw) });
        } else {
            self.ctx.record_err(bound);
        }
    }
}

impl CompletionEvent {
    fn new(ctx: &Arc<CudaContext>, blocking: bool) -> Result<Self, CudaError> {
        ctx.bind_to_thread()?;
        let mut raw = std::mem::MaybeUninit::uninit();
        // SAFETY: `ctx` is bound to this thread and `raw` is a valid out-pointer.
        let raw = unsafe {
            driver::sys::cuEventCreate(raw.as_mut_ptr(), event_flags(blocking)).result()?;
            raw.assume_init()
        };
        Ok(Self {
            raw,
            ctx: ctx.clone(),
        })
    }

    fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        if !Arc::ptr_eq(&self.ctx, stream.context()) {
            return Err(CudaError::Layout);
        }
        self.ctx.bind_to_thread()?;
        // SAFETY: `self.raw` and `stream` are live handles from the same context.
        unsafe { driver::result::event::record(self.raw, stream.cu_stream()) }?;
        Ok(())
    }

    fn try_is_complete(&self) -> Result<bool, CudaError> {
        self.ctx.bind_to_thread()?;
        // SAFETY: `self.raw` is a live handle owned by `self`.
        match unsafe { driver::result::event::query(self.raw) } {
            Ok(()) => Ok(true),
            Err(driver::DriverError(driver::sys::CUresult::CUDA_ERROR_NOT_READY)) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind_to_thread()?;
        // SAFETY: `self.raw` is a live handle owned by `self`.
        unsafe { driver::result::event::synchronize(self.raw) }?;
        Ok(())
    }
}

/// One submitted step per owner. The next CPU plan has a separate host batch.
/// Pinned storage belongs to the worker until the last device transfer finishes.
pub(crate) struct Readback {
    host: PinnedHostSlice<u32>,
    done: CompletionEvent,
}
impl Readback {
    pub fn new(gpu: &Cuda, words: usize) -> Result<Self, CudaError> {
        Self::with_blocking(
            gpu,
            words,
            blocking_readback(option_env!("VULK_READBACK_WAIT"))?,
        )
    }
    fn with_blocking(gpu: &Cuda, words: usize, blocking: bool) -> Result<Self, CudaError> {
        let ctx = gpu.stream.context();
        Ok(Self {
            host: pinned(gpu, words, 0)?,
            done: CompletionEvent::new(ctx, blocking)?,
        })
    }
    pub fn submit(&mut self, gpu: &Cuda, src: Option<&CudaView<'_, u32>>) -> Result<(), CudaError> {
        if !Arc::ptr_eq(&self.done.ctx, gpu.stream.context()) {
            return Err(CudaError::Layout);
        }
        if let Some(src) = src {
            if src.len() > self.host.len() || !Arc::ptr_eq(src.stream(), &gpu.stream) {
                return Err(CudaError::Layout);
            }
            use driver::{DevicePtr, HostSlice};
            let (ptr, _read) = src.device_ptr(&gpu.stream);
            // SAFETY: cudarc copies the destination length. Restrict it to the
            // live device span and retain both stream guards through enqueue.
            unsafe {
                let (host, _write) = self.host.stream_synced_mut_slice(&gpu.stream);
                driver::result::memcpy_dtoh_async(
                    &mut host[..src.len()],
                    ptr,
                    gpu.stream.cu_stream(),
                )?;
            }
        }
        if let Err(err) = self.done.record(&gpu.stream) {
            if src.is_some() {
                // Keep `self.host` fenced even if a caller drops `Readback` on error.
                let _ = gpu.stream.synchronize();
            }
            return Err(err);
        }
        Ok(())
    }
    pub fn pending(&self) -> Result<bool, CudaError> {
        Ok(!self.done.try_is_complete()?)
    }
    pub fn wait(&self) -> Result<&[u32], CudaError> {
        self.done.synchronize()?;
        Ok(self.host.as_slice()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_wait_policy_defaults_to_spin_and_validates_override() {
        assert!(!blocking_readback(None).unwrap());
        assert!(!blocking_readback(Some("spin")).unwrap());
        assert!(blocking_readback(Some("blocking")).unwrap());
        for bad in ["", "auto", "yield", "SPIN", " blocking"] {
            assert!(blocking_readback(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn completion_event_flags_preserve_disable_timing() {
        use driver::sys::CUevent_flags;
        let disable = CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        let block = CUevent_flags::CU_EVENT_BLOCKING_SYNC as u32;
        assert_eq!(event_flags(false), disable);
        assert_eq!(event_flags(true), disable | block);
    }

    #[cfg(target_os = "linux")]
    fn thread_cpu_ticks() -> u64 {
        let stat = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
        let after = stat.rsplit_once(')').unwrap().1;
        let fields: Vec<&str> = after.split_whitespace().collect();
        // Fields 14 (utime) and 15 (stime) sit at offsets 11 and 12 after (comm).
        fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap()
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn readback_blocking_event_disables_timing_and_preserves_semantics()
    -> Result<(), Box<dyn std::error::Error>> {
        let gpu = Cuda::new(0)?;
        let s = gpu.stream();
        let mut rb = Readback::with_blocking(&gpu, 4, true)?;
        assert!(!rb.pending()?);

        // Verify CU_EVENT_DISABLE_TIMING is set by asserting elapsed time rejects `rb.done`.
        let start = s
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        start.record(s)?;
        rb.submit(&gpu, None)?;
        rb.wait()?;
        assert!(!rb.pending()?);
        s.context().bind_to_thread()?;
        // SAFETY: both events are live handles recorded on the same stream with `ctx` bound.
        let elapsed = unsafe { driver::result::event::elapsed(start.cu_event(), rb.done.raw) };
        assert!(
            matches!(
                elapsed,
                Err(driver::DriverError(
                    driver::sys::CUresult::CUDA_ERROR_INVALID_HANDLE
                ))
            ),
            "expected CUDA_ERROR_INVALID_HANDLE for timing-disabled event, got {elapsed:?}"
        );

        // Verify DtoH round-trip, stream/context checks, and layout validation.
        let src = s.clone_htod(&[11u32, 22, 33, 44])?;
        let oversized = s.clone_htod(&[1u32, 2, 3, 4, 5])?;
        assert!(rb.submit(&gpu, Some(&oversized.as_view())).is_err());
        let foreign_stream = s.context().new_stream()?;
        let foreign = foreign_stream.clone_htod(&[9u32, 8, 7, 6])?;
        assert!(rb.submit(&gpu, Some(&foreign.as_view())).is_err());
        let other_gpu = Cuda::new(0)?;
        assert!(rb.submit(&other_gpu, None).is_err());
        assert!(rb.done.record(other_gpu.stream()).is_err());
        let other_src = other_gpu.stream().clone_htod(&[1u32, 2, 3, 4])?;
        assert!(rb.submit(&other_gpu, Some(&other_src.as_view())).is_err());
        rb.submit(&gpu, Some(&src.as_view()))?;
        assert_eq!(&rb.wait()?[..4], &[11, 22, 33, 44]);
        assert!(!rb.pending()?);

        #[cfg(target_os = "linux")]
        {
            // Compare spin vs blocking CPU ticks over real queued cuBLAS work.
            let (m, n, k) = (4096usize, 2048usize, 4096usize);
            let x = s.alloc_zeros::<f16>(n * k)?;
            let w = s.alloc_zeros::<f16>(m * k)?;
            let mut out = s.alloc_zeros::<f16>(n * m)?;
            let mut enqueue = || -> Result<(), CudaError> {
                for _ in 0..80 {
                    gpu.linear_into(x.as_view(), &w, k, out.as_view_mut())?;
                }
                Ok(())
            };
            enqueue()?;
            s.synchronize()?;
            let mut measure = |blocking: bool| -> Result<(u64, std::time::Duration), CudaError> {
                let ev = CompletionEvent::new(s.context(), blocking)?;
                s.synchronize()?;
                enqueue()?;
                ev.record(s)?;
                let w0 = std::time::Instant::now();
                let t0 = thread_cpu_ticks();
                ev.synchronize()?;
                let ticks = thread_cpu_ticks().saturating_sub(t0);
                Ok((ticks, w0.elapsed()))
            };
            let (spin_ticks, spin_wall) = measure(false)?;
            let (block_ticks, block_wall) = measure(true)?;
            println!(
                "readback_wait_cpu spin={spin_ticks}t/{spin_wall:?} block={block_ticks}t/{block_wall:?}"
            );
            assert!(
                spin_ticks > 0,
                "expected measurable spin CPU ticks during GPU wait (spin_wall={spin_wall:?})"
            );
            assert!(
                block_ticks < spin_ticks,
                "expected blocking wait to use fewer CPU ticks ({block_ticks} >= {spin_ticks})"
            );
        }
        Ok(())
    }
}
