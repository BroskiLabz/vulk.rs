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

/// One submitted step per owner. The next CPU plan has a separate host batch.
/// Pinned storage belongs to the worker until the last device transfer finishes.
pub(crate) struct Readback {
    host: PinnedHostSlice<u32>,
    done: CudaEvent,
}
impl Readback {
    pub fn new(gpu: &Cuda, words: usize) -> Result<Self, CudaError> {
        let ctx = gpu.stream.context();
        Ok(Self {
            host: pinned(gpu, words, 0)?,
            done: ctx.new_event(None)?,
        })
    }
    pub fn submit(&mut self, gpu: &Cuda, src: Option<&CudaView<'_, u32>>) -> Result<(), CudaError> {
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
        self.done.record(&gpu.stream)?;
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
