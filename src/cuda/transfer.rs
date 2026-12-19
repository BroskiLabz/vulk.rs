//! A reusable, bounded two-way activation link. Each call fences the transfer
//! before returning either buffer. Independent GPU streams may keep running.
use super::{Cuda, CudaContext, CudaError, CudaStream, timing, topology};
use cudarc::driver::{CudaView, CudaViewMut, DeviceSlice, PinnedHostSlice, sys};
use half::f16;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransferMode {
    #[default]
    Auto,
    Host,
    Peer,
    Nccl,
}

impl TransferMode {
    fn resolve(self, forward: bool, backward: bool) -> Result<Self, CudaError> {
        match self {
            Self::Auto if forward && backward => Ok(Self::Peer),
            Self::Auto => Ok(Self::Host),
            Self::Peer if !(forward && backward) => Err(CudaError::Transfer(
                "peer access must be available in both directions",
            )),
            Self::Nccl if !cfg!(feature = "nccl") => {
                Err(CudaError::Transfer("rebuild with --features nccl"))
            }
            other => Ok(other),
        }
    }

    /// Capability does not guarantee a free peer slot. Only recover from
    /// availability errors during setup. Never retry a failed live transfer.
    fn activate(self, setup: Result<(), CudaError>) -> Result<Self, CudaError> {
        use sys::CUresult::*;
        match setup {
            Ok(()) => Ok(Self::Peer),
            Err(CudaError::Driver(cudarc::driver::DriverError(
                CUDA_ERROR_PEER_ACCESS_UNSUPPORTED
                | CUDA_ERROR_TOO_MANY_PEERS
                | CUDA_ERROR_NOT_SUPPORTED
                | CUDA_ERROR_NOT_PERMITTED,
            ))) if self == Self::Auto => Ok(Self::Host),
            Err(e) => Err(e),
        }
    }
}

// The primary contexts and their pools may be shared by multiple links.
// Enabling access is idempotent. Do not disable another link's access on drop.
fn enable_access(own: &CudaContext, other: &CudaContext) -> Result<(), CudaError> {
    own.bind_to_thread()?;
    if own.has_async_alloc() {
        let mut pool = std::ptr::null_mut();
        let access = sys::CUmemAccessDesc {
            location: sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: other.cu_device(),
            },
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: both devices are live and peer-capable. The current allocation
        // pool is borrowed from the driver. The descriptor covers one peer.
        unsafe {
            sys::cuDeviceGetMemPool(&mut pool, own.cu_device()).result()?;
            sys::cuMemPoolSetAccess(pool, &access, 1).result()?;
        }
    } else {
        // SAFETY: own is current, other has a different, live, peer-capable context.
        let status = unsafe { sys::cuCtxEnablePeerAccess(other.cu_ctx(), 0) };
        if status != sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            status.result()?;
        }
    }
    Ok(())
}

enum Backend {
    Host(PinnedHostSlice<f16>),
    Peer,
    #[cfg(feature = "nccl")]
    Nccl(super::nccl::Pair),
}

pub struct DeviceLink {
    backend: Backend,
    streams: [Arc<CudaStream>; 2],
    capacity: usize,
    failed: bool,
}

impl DeviceLink {
    /// Reserve capacity in FP16 elements on the exact worker streams that will
    /// produce and consume activations. Explicit modes never silently fall back.
    pub fn new(
        a: &Cuda,
        b: &Cuda,
        mode: TransferMode,
        max_elements: usize,
    ) -> Result<Self, CudaError> {
        if max_elements == 0 || max_elements > isize::MAX as usize / size_of::<f16>() {
            return Err(CudaError::Layout);
        }
        let (x, y) = (a.stream.context(), b.stream.context());
        if x.ordinal() == y.ordinal() || x.uuid()?.bytes == y.uuid()?.bytes {
            return Err(CudaError::Devices("a link requires two distinct GPUs"));
        }
        let streams = [a.stream.clone(), b.stream.clone()];
        let selected = match mode {
            TransferMode::Auto | TransferMode::Peer => {
                mode.resolve(topology::peer(x, y)?, topology::peer(y, x)?)?
            }
            _ => mode.resolve(false, false)?,
        };
        let selected = if selected == TransferMode::Peer {
            mode.activate(enable_access(x, y).and_then(|()| enable_access(y, x)))?
        } else {
            selected
        };
        let backend = match selected {
            TransferMode::Peer => Backend::Peer,
            TransferMode::Host => Backend::Host(timing::pinned(
                a,
                max_elements,
                sys::CU_MEMHOSTALLOC_PORTABLE,
            )?),
            #[cfg(feature = "nccl")]
            TransferMode::Nccl => Backend::Nccl(super::nccl::Pair::new(&streams)?),
            _ => return Err(CudaError::Transfer("unavailable transfer mode")),
        };
        Ok(Self {
            backend,
            streams,
            capacity: max_elements,
            failed: false,
        })
    }

    /// Actual transport chosen during construction.
    pub fn mode(&self) -> TransferMode {
        match self.backend {
            Backend::Host(_) => TransferMode::Host,
            Backend::Peer => TransferMode::Peer,
            #[cfg(feature = "nccl")]
            Backend::Nccl(_) => TransferMode::Nccl,
        }
    }

    pub fn forward(
        &mut self,
        src: CudaView<'_, f16>,
        dst: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        self.copy(0, src, dst)
    }
    pub fn backward(
        &mut self,
        src: CudaView<'_, f16>,
        dst: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        self.copy(1, src, dst)
    }

    fn copy(
        &mut self,
        rank: usize,
        src: CudaView<'_, f16>,
        mut dst: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let (from, to) = (&self.streams[rank], &self.streams[1 - rank]);
        let valid = !src.is_empty()
            && src.len() <= self.capacity
            && src.len() == dst.len()
            && Arc::ptr_eq(src.stream(), from)
            && Arc::ptr_eq(dst.stream(), to);
        if self.failed {
            return Err(CudaError::Transfer(
                "link failed during a previous transfer",
            ));
        }
        if !valid {
            return Err(CudaError::Layout);
        }
        let result = (|| {
            match &mut self.backend {
                Backend::Host(host) => {
                    // A portable allocation stays pinned across both contexts.
                    // Restrict the host view to the live span, including on short reads.
                    let staging = &mut host.as_mut_slice()?[..src.len()];
                    from.memcpy_dtoh(&src, staging)?;
                    from.synchronize()?;
                    to.memcpy_htod(staging, &mut dst)?;
                }
                // cudarc orders a cross-context cuMemcpyPeerAsync on the
                // destination stream after an event on the producer.
                Backend::Peer => {
                    to.memcpy_dtod(&src, &mut dst)?;
                    // A destination wait orders the copy but does not check the
                    // producer's asynchronous error status across contexts.
                    from.synchronize()?;
                }
                #[cfg(feature = "nccl")]
                Backend::Nccl(pair) => {
                    pair.transfer(rank, &src, &mut dst)?;
                    from.synchronize()?;
                }
            }
            to.synchronize()?;
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
            #[cfg(feature = "nccl")]
            if let Backend::Nccl(pair) = &mut self.backend {
                pair.abort();
            }
            // Always attempt both fences, preserving the original failure.
            let _ = from.synchronize();
            let _ = to.synchronize();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::TransferMode::*;

    #[test]
    fn only_auto_recovers_from_peer_slot_exhaustion() {
        use cudarc::driver::{DriverError, sys::CUresult::*};
        let failure = |status| Err(super::CudaError::Driver(DriverError(status)));
        assert_eq!(
            Auto.activate(failure(CUDA_ERROR_TOO_MANY_PEERS)).unwrap(),
            Host
        );
        assert!(Peer.activate(failure(CUDA_ERROR_TOO_MANY_PEERS)).is_err());
        assert!(Auto.activate(failure(CUDA_ERROR_INVALID_CONTEXT)).is_err());
    }

    #[test]
    fn selection_respects_both_directions_and_explicit_requests() {
        for (ab, ba) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(
                Auto.resolve(ab, ba).unwrap(),
                if ab && ba { Peer } else { Host }
            );
            assert_eq!(Peer.resolve(ab, ba).is_ok(), ab && ba);
            assert_eq!(Host.resolve(ab, ba).unwrap(), Host);
            assert_eq!(Nccl.resolve(ab, ba).is_ok(), cfg!(feature = "nccl"));
        }
    }
}
