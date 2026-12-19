//! Two blocking, process-local ranks. Own the raw communicators so that an
//! unsuccessful grouped call can abort both ranks without panicking on drop.
use super::{CudaError, CudaStream};
use cudarc::{
    driver::{CudaEvent, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceSlice},
    nccl::{
        result::{self, NcclError, NcclStatus},
        sys,
    },
};
use half::f16;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn completed(status: Result<NcclStatus, NcclError>) -> Result<(), CudaError> {
    match status {
        Ok(NcclStatus::Success) => Ok(()),
        Ok(_) => Err(CudaError::Transfer("expected blocking NCCL completion")),
        Err(e) => Err(CudaError::Nccl(e.0)),
    }
}

pub(super) struct Pair {
    ranks: [sys::ncclComm_t; 2],
    done: [CudaEvent; 2],
}

impl Pair {
    pub(super) fn new(streams: &[Arc<CudaStream>; 2]) -> Result<Self, CudaError> {
        // SAFETY: probe the same trusted NCCL installation used by cudarc.
        if !unsafe { sys::is_culib_present() } {
            return Err(CudaError::Transfer("missing libnccl.so"));
        }
        let devices = streams.each_ref().map(|s| s.context().cu_device());
        let done = [
            streams[0].context().new_event(None)?,
            streams[1].context().new_event(None)?,
        ];
        let mut handles = [std::ptr::null_mut(); 2];
        // SAFETY: one writable output handle for each of two distinct live devices.
        completed(unsafe { result::comm_init_all(handles.as_mut_ptr(), 2, devices.as_ptr()) })?;
        Ok(Self {
            ranks: handles,
            done,
        })
    }

    pub(super) fn transfer(
        &self,
        rank: usize,
        src: &CudaView<'_, f16>,
        dst: &mut CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let peer = 1 - rank;
        let from = src.stream();
        let to = dst.stream().clone();
        let (read, _pending_read) = src.device_ptr(from);
        let (write, _pending_write) = dst.device_ptr_mut(&to);
        let count = src.len();
        let dtype = sys::ncclDataType_t::ncclFloat16;
        completed(result::group_start())?;
        // SAFETY: DeviceLink has validated equal nonzero FP16 extents and exact
        // stream/rank identity. The event guards live across group_end, and
        // DeviceLink fences both streams before releasing the borrowed views.
        let operations = unsafe {
            let send = result::send(
                read as _,
                count,
                dtype,
                peer as i32,
                self.ranks[rank],
                from.cu_stream() as _,
            );
            let recv = result::recv(
                write as _,
                count,
                dtype,
                rank as i32,
                self.ranks[peer],
                to.cu_stream() as _,
            );
            completed(send).and(completed(recv))
        };
        // Every successful start must be paired, including on submission error.
        let end = completed(result::group_end());
        operations.and(end)?;
        self.done[rank].record(from)?;
        self.done[peer].record(&to)?;
        // A blocking stream wait alone can hang forever on a failed rank.
        // Abort via DeviceLink before any blocking cleanup on an async error.
        let start = Instant::now();
        loop {
            let mut ready = true;
            for (&comm, event) in self.ranks.iter().zip(&self.done) {
                let mut status = sys::ncclResult_t::ncclSuccess;
                // SAFETY: group_end succeeded, both handles are owned and live.
                completed(unsafe { sys::ncclCommGetAsyncError(comm, &mut status) }.result())?;
                completed(status.result())?;
                ready &= event.try_is_complete()?;
            }
            if ready {
                return Ok(());
            }
            if start.elapsed() >= Duration::from_secs(30) {
                return Err(CudaError::Transfer("NCCL completion timed out"));
            }
            std::thread::yield_now();
        }
    }

    pub(super) fn abort(&mut self) {
        for comm in &mut self.ranks {
            if !comm.is_null() {
                // SAFETY: each non-null handle is owned by this pair. Clear
                // the slot before abort to prevent a second release on drop.
                unsafe {
                    let _ = result::comm_abort(std::mem::replace(comm, std::ptr::null_mut()));
                }
            }
        }
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.abort();
    }
}
