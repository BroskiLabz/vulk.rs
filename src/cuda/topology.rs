//! Visible CUDA ordinals are process-local. Preserve the caller's rank order.
use super::{Cuda, CudaContext, CudaError};
use cudarc::driver::sys;
use std::{collections::HashSet, ffi::CStr};

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub uuid: [u8; 16],
    pub pci: String,
    pub sm: (i32, i32),
    pub driver: i32,
    pub free: usize,
    pub total: usize,
}

#[derive(Debug, Clone)]
pub struct Topology {
    pub devices: Vec<DeviceInfo>,
    peers: HashSet<(usize, usize)>,
}

pub(super) fn driver_version() -> Result<i32, CudaError> {
    let mut version = 0;
    // SAFETY: the driver is initialized and version points to a live integer.
    unsafe { sys::cuDriverGetVersion(&mut version).result()? };
    Ok(version)
}

pub(super) fn peer(from: &CudaContext, to: &CudaContext) -> Result<bool, CudaError> {
    let mut available = 0;
    // SAFETY: both devices are live and the output integer is writable.
    unsafe {
        sys::cuDeviceCanAccessPeer(&mut available, from.cu_device(), to.cu_device()).result()?;
    }
    Ok(available != 0)
}

impl DeviceInfo {
    fn read(ctx: &CudaContext, driver: i32) -> Result<Self, CudaError> {
        let mut buf = [0_u8; 32];
        // SAFETY: buf has the stated writable byte length. Decode only up to its first NUL.
        unsafe {
            sys::cuDeviceGetPCIBusId(buf.as_mut_ptr().cast(), buf.len() as i32, ctx.cu_device())
                .result()?;
        }
        let pci = CStr::from_bytes_until_nul(&buf)
            .ok()
            .and_then(|s| s.to_str().ok())
            .filter(|s| !s.is_empty())
            .ok_or(CudaError::Devices("invalid PCI bus ID"))?;
        let (free, total) = ctx.mem_get_info()?;
        Ok(Self {
            ordinal: ctx.ordinal(),
            name: ctx.name()?,
            uuid: ctx.uuid()?.bytes.map(|byte| byte as u8),
            pci: pci.to_owned(),
            sm: ctx.compute_capability()?,
            driver,
            free,
            total,
        })
    }
}

impl Topology {
    /// Query all pairs, keeping contexts alive together until the last measurement.
    pub fn discover(ordinals: &[usize]) -> Result<Self, CudaError> {
        if ordinals.is_empty() {
            return Err(CudaError::Devices("expected at least one ordinal"));
        }
        let mut seen = HashSet::new();
        for &ordinal in ordinals {
            if ordinal > i32::MAX as usize || !seen.insert(ordinal) {
                return Err(CudaError::Devices("expected distinct, in-range ordinals"));
            }
        }
        Cuda::check_libraries()?;
        let count = CudaContext::device_count()?;
        if ordinals.iter().any(|&n| n as i32 >= count) {
            return Err(CudaError::Devices("requested GPU is not visible"));
        }
        let contexts = ordinals
            .iter()
            .copied()
            .map(Cuda::context)
            .collect::<Result<Vec<_>, _>>()?;
        let driver = driver_version()?;
        let mut devices = Vec::with_capacity(contexts.len());
        let mut peers = HashSet::new();
        let mut identities = HashSet::new();
        for ctx in &contexts {
            let info = DeviceInfo::read(ctx, driver)?;
            if !identities.insert(info.uuid) {
                return Err(CudaError::Devices("ordinals resolve to the same GPU UUID"));
            }
            for other in &contexts {
                if ctx.ordinal() != other.ordinal() && peer(ctx, other)? {
                    peers.insert((ctx.ordinal(), other.ordinal()));
                }
            }
            devices.push(info);
        }
        Ok(Self { devices, peers })
    }

    /// Directional capability, keyed by CUDA ordinals, independent of rank order.
    pub fn can_access(&self, from: usize, to: usize) -> bool {
        self.peers.contains(&(from, to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn peer_access_is_directional_and_keyed_by_ordinal() {
        let topology = Topology {
            devices: vec![],
            peers: HashSet::from([(7, 2)]),
        };
        assert!(topology.can_access(7, 2));
        assert!(!topology.can_access(2, 7));
        assert!(!topology.can_access(0, 1));
    }
}
