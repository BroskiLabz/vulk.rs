//! A bounded transfer stream per stage. A published request never refers to
//! pages being copied. The scheduler fences both stages before releasing pins.
use super::*;
use crate::model::cache::BLOCK;
use driver::{CudaEvent, PinnedHostSlice};
use std::ops::Range;

pub(crate) struct Staging {
    stream: Arc<CudaStream>,
    host: PinnedHostSlice<u8>,
    done: CudaEvent,
    slots: usize,
    row: usize,
    start: usize,
    end: usize,
}

impl Drop for Staging {
    fn drop(&mut self) {
        // Also fence a partial submission if the owner unwinds before event recording.
        let _ = self.stream.synchronize();
    }
}

impl Staging {
    pub fn new(gpu: &Cuda, pages: u32, row: usize, budget: usize) -> Result<Self, CudaError> {
        let slots = pages as usize * BLOCK;
        let ctx = gpu.stream.context();
        let capacity = budget
            .min(4 << 20)
            .min(slots.checked_mul(row).ok_or(CudaError::Layout)?);
        Ok(Self {
            stream: ctx.new_stream()?,
            host: timing::pinned(gpu, capacity, 0)?,
            done: ctx.new_event(None)?,
            slots,
            row,
            start: 0,
            end: 0,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row
    }

    pub fn bytes(&self) -> usize {
        self.host.len()
    }

    pub fn submit(
        &mut self,
        layers: &mut [LayerKv],
        pages: &[u32],
        valid: usize,
        restore: bool,
        data: &mut [u8],
    ) -> Result<(), CudaError> {
        if valid == 0
            || pages.len() != valid.div_ceil(BLOCK)
            || pages.iter().any(|&i| i as usize >= self.slots / BLOCK)
            || self.row.checked_mul(valid) != Some(data.len())
            || self.end != 0
        {
            return Err(CudaError::Layout);
        }
        // Consecutive physical pages share one DMA. The last range excludes
        // uncommitted speculative positions, including their scales.
        let mut spans: Vec<Range<usize>> = Vec::with_capacity(pages.len());
        for (i, &page) in pages.iter().enumerate() {
            let start = page as usize * BLOCK;
            let end = start + BLOCK.min(valid - i * BLOCK);
            if let Some(last) = spans.last_mut()
                && last.end == start
            {
                last.end = end;
            } else {
                spans.push(start..end);
            }
        }
        for layer in layers {
            match layer {
                LayerKv::Fp16 { k, v } => {
                    for plane in [k, v] {
                        self.plane(plane, &spans, restore, data)?;
                    }
                }
                LayerKv::Int8 { k, v, ks, vs } => {
                    for plane in [k, v] {
                        self.plane(plane, &spans, restore, data)?;
                    }
                    for plane in [ks, vs] {
                        self.plane(plane, &spans, restore, data)?;
                    }
                }
            }
        }
        if self.end != data.len() {
            return Err(CudaError::Layout);
        }
        self.done.record(&self.stream)?;
        Ok(())
    }

    fn plane<T: driver::DeviceRepr>(
        &mut self,
        buf: &mut CudaSlice<T>,
        spans: &[Range<usize>],
        restore: bool,
        data: &mut [u8],
    ) -> Result<(), CudaError> {
        if !Arc::ptr_eq(buf.stream().context(), self.stream.context())
            || !buf.len().is_multiple_of(self.slots)
        {
            return Err(CudaError::Layout);
        }
        let bytes = buf
            .len()
            .checked_mul(size_of::<T>())
            .ok_or(CudaError::Layout)?;
        let stride = bytes / self.slots;
        // SAFETY: K/V consist only of initialized f16 and i8. Every bit pattern
        // is valid, and the byte view spans exactly the borrowed allocation.
        let mut plane = unsafe { buf.transmute_mut::<u8>(bytes) }.ok_or(CudaError::Layout)?;
        for span in spans {
            let mut at = span.start * stride;
            let end = span.end * stride;
            while at < end {
                if self.end - self.start == self.bytes() {
                    self.stream.synchronize()?;
                    self.flush(restore, data)?;
                }
                let used = self.end - self.start;
                let n = (end - at).min(self.bytes() - used);
                let slice = data.get(self.end..self.end + n).ok_or(CudaError::Layout)?;
                // SAFETY: use only the unsubmitted part of pinned storage. The next
                // wrap, completion or drop fences the stream before access or reuse.
                let host =
                    unsafe { std::slice::from_raw_parts_mut(self.host.as_mut_ptr()?.add(used), n) };
                let mut device = plane.slice_mut(at..at + n);
                if restore {
                    host.copy_from_slice(slice);
                    self.stream.memcpy_htod(host, &mut device)?;
                } else {
                    self.stream.memcpy_dtoh(&device, host)?;
                }
                self.end += n;
                at += n;
            }
        }
        Ok(())
    }

    fn flush(&mut self, restore: bool, data: &mut [u8]) -> Result<(), CudaError> {
        if !restore {
            data.get_mut(self.start..self.end)
                .ok_or(CudaError::Layout)?
                .copy_from_slice(&self.host.as_slice()?[..self.end - self.start]);
        }
        self.start = self.end;
        Ok(())
    }

    pub fn finish(&mut self, restore: bool, data: &mut [u8]) -> Result<(), CudaError> {
        if self.end == 0 || data.len() != self.end {
            return Err(CudaError::Layout);
        }
        self.done.synchronize()?;
        self.flush(restore, data)?;
        self.start = 0;
        self.end = 0;
        Ok(())
    }

    pub fn fence(&self) -> Result<(), CudaError> {
        Ok(self.stream.synchronize()?)
    }
}

#[test]
#[ignore = "requires CUDA"]
fn kv_pages_round_trip_without_copying_a_rejected_tail() -> Result<(), CudaError> {
    use crate::model::KvPrecision;
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    for precision in [KvPrecision::Fp16, KvPrecision::Int8] {
        let dim = 64;
        let slots = 4 * BLOCK;
        let heads = 2;
        let row = 2
            * heads
            * if precision == KvPrecision::Fp16 {
                2 * dim
            } else {
                dim + 2
            };
        let mut layers = vec![LayerKv::new(&gpu, precision, slots * heads * dim, dim)?];
        let mut stage = Staging::new(&gpu, 4, row, 997)?;
        let valid = BLOCK + 1;
        let mut input = (0..row * valid).map(|i| (i * 37) as u8).collect::<Vec<_>>();
        let expected = input.clone();
        assert!(
            stage
                .submit(&mut layers, &[2, 4], valid, true, &mut input)
                .is_err()
        );
        assert!(
            stage
                .submit(&mut layers, &[2], valid, true, &mut input)
                .is_err()
        );
        stream.synchronize()?;
        stage.submit(&mut layers, &[3, 0], valid, true, &mut input)?;
        stage.finish(true, &mut input)?;
        let mut copy = vec![0; row * valid];
        stage.submit(&mut layers, &[3, 0], valid, false, &mut copy)?;
        stage.finish(false, &mut copy)?;
        assert_eq!(copy, expected);
        stage.submit(&mut layers, &[1, 2], valid, true, &mut copy)?;
        stage.finish(true, &mut copy)?;
        let mut moved = vec![0; row * valid];
        stage.submit(&mut layers, &[1, 2], valid, false, &mut moved)?;
        stage.finish(false, &mut moved)?;
        assert_eq!(moved, expected);
        let mut tail = vec![0; row * BLOCK];
        stage.submit(&mut layers, &[2], BLOCK, false, &mut tail)?;
        stage.finish(false, &mut tail)?;
        let widths = if precision == KvPrecision::Fp16 {
            vec![2 * heads * dim; 2]
        } else {
            vec![heads * dim, heads * dim, 2 * heads, 2 * heads]
        };
        let mut start = 0;
        for stride in widths {
            assert!(
                tail[start + stride..start + BLOCK * stride]
                    .iter()
                    .all(|&v| v == 0)
            );
            start += stride * BLOCK;
        }
    }
    Ok(())
}
