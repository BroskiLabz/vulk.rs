#![cfg(feature = "cuda")]

use half::f16;
use std::error::Error;
use vulk::cuda::{Cuda, CudaError, DeviceLink, Topology, TransferMode};

type Test = Result<(), Box<dyn Error>>;

#[test]
fn invalid_device_lists_are_rejected_before_loading_cuda() {
    for devices in [&[][..], &[0, 0], &[2, 7, 2], &[usize::MAX]] {
        assert!(matches!(
            Topology::discover(devices),
            Err(CudaError::Devices(_))
        ));
    }
}

fn modes(direct: bool) -> Vec<TransferMode> {
    let mut modes = vec![TransferMode::Host];
    if direct {
        modes.push(TransferMode::Peer);
    }
    if cfg!(feature = "nccl") {
        modes.push(TransferMode::Nccl);
    }
    modes
}

#[test]
#[ignore = "requires two CUDA devices"]
fn dual_transport() -> Test {
    let topology = Topology::discover(&[1, 0])?;
    println!("{topology:#?}");
    let [b, a] = &topology.devices[..] else {
        panic!("missing device")
    };
    assert_eq!([a.ordinal, b.ordinal], [0, 1]);
    assert_ne!(a.uuid, b.uuid);
    assert!(!topology.can_access(0, 0));
    assert!(!topology.can_access(2, 0));
    for info in [a, b] {
        assert!(info.free > 0 && info.free <= info.total);
        assert!(!info.pci.is_empty() && info.driver > 0 && info.sm >= (7, 5));
    }
    let (a, b) = (Cuda::new(0)?, Cuda::new(1)?);
    for gpu in [&a, &b] {
        println!("{:?}", gpu.versions()?);
    }
    std::thread::scope(|scope| -> Test {
        let first = scope.spawn(|| a.check_readers());
        b.check_readers()?;
        first.join().unwrap()?;
        Ok(())
    })?;
    let host = TransferMode::Host;
    assert!(DeviceLink::new(&a, &a, host, 1).is_err());
    for cap in [0, usize::MAX] {
        assert!(DeviceLink::new(&a, &b, host, cap).is_err());
    }
    if !cfg!(feature = "nccl") {
        assert!(DeviceLink::new(&a, &b, TransferMode::Nccl, 1).is_err());
    }
    let direct = topology.can_access(0, 1) && topology.can_access(1, 0);
    if !direct {
        assert!(DeviceLink::new(&a, &b, TransferMode::Peer, 1).is_err());
    }
    let mut modes = modes(direct);
    modes.push(TransferMode::Auto);
    const N: usize = 65536;
    let data: Vec<_> = (0..=u16::MAX).map(f16::from_bits).collect();
    let src = a.stream().clone_htod(&data)?;
    let other = a.stream().context().new_stream()?.clone_htod(&data)?;
    let mut dst = b.stream().alloc_zeros::<f16>(N + 2)?;
    let mut back = a.stream().alloc_zeros::<f16>(N + 2)?;
    for mode in modes {
        let mut link = DeviceLink::new(&a, &b, mode, N)?;
        let expected = match mode {
            TransferMode::Auto if direct => TransferMode::Peer,
            TransferMode::Auto => host,
            mode => mode,
        };
        assert_eq!(link.mode(), expected);
        assert!(link.backward(src.as_view(), dst.slice_mut(..N)).is_err());
        assert!(link.forward(other.as_view(), dst.slice_mut(..N)).is_err());
        assert!(link.forward(src.as_view(), dst.slice_mut(..1)).is_err());
        assert!(link.forward(back.as_view(), dst.as_view_mut()).is_err());
        for size in [N, 1, 121, 31, N - 1, 1, N] {
            let from = N - size;
            link.forward(src.slice(from..), dst.slice_mut(1..=size))?;
            link.backward(dst.slice(1..=size), back.slice_mut(1..=size))?;
            let actual = a.stream().clone_dtoh(&back)?;
            a.stream().synchronize()?;
            assert_eq!(actual[0].to_bits() | actual[N + 1].to_bits(), 0);
            assert!(
                actual[1..=size]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(data[from..].iter().map(|x| x.to_bits()))
            );
        }
    }
    Ok(())
}

/// Wall time includes the host and stream fences. Use nearest-rank quantiles
/// over 100 post-warmup operations, with payload in decimal GB per second.
fn measure(name: &str, bytes: usize, mut op: impl FnMut() -> Test) -> Test {
    for _ in 0..5 {
        op()?;
    }
    let mut samples = [0.0_f64; 100];
    for t in &mut samples {
        let start = std::time::Instant::now();
        op()?;
        *t = start.elapsed().as_secs_f64() * 1e6;
    }
    samples.sort_unstable_by(f64::total_cmp);
    println!(
        "{name} {bytes} bytes p50={:.2} p95={:.2} p99={:.2} us effective={:.3} GB/s",
        samples[49],
        samples[94],
        samples[98],
        bytes as f64 / (samples[49] * 1e3)
    );
    Ok(())
}

const CAPACITY: usize = (64 << 20) / size_of::<f16>();
const KIB: [usize; 7] = [4, 16, 64, 256, 1024, 8192, 65536];

#[test]
#[ignore = "requires two CUDA devices"]
fn dual_transfer_latency() -> Test {
    let topology = Topology::discover(&[0, 1])?;
    let (a, b) = (Cuda::new(0)?, Cuda::new(1)?);
    let data: Vec<_> = (0..CAPACITY).map(|i| f16::from_bits(i as u16)).collect();
    let x = a.stream().clone_htod(&data)?;
    let mut y = b.stream().alloc_zeros::<f16>(CAPACITY)?;
    let mut z = a.stream().alloc_zeros::<f16>(CAPACITY)?;
    measure("sync", 0, || {
        a.stream().synchronize()?;
        b.stream().synchronize()?;
        Ok(())
    })?;
    // Issue a fixed cuBLAS workload on an independent GPU 0 stream. Include
    // identical allocation and synchronization in both baseline and overlap.
    let compute = Cuda::new(0)?;
    let matrix = compute.stream().alloc_zeros::<f16>(2048 * 2048)?;
    measure("gemm", 0, || {
        let _out = compute.linear(&matrix, &matrix, 2048)?;
        compute.stream().synchronize()?;
        Ok(())
    })?;
    for mode in modes(topology.can_access(0, 1) && topology.can_access(1, 0)) {
        let mut link = DeviceLink::new(&a, &b, mode, CAPACITY)?;
        for kib in KIB {
            let bytes = kib * 1024;
            let n = bytes / size_of::<f16>();
            measure(&format!("{mode:?} forward"), bytes, || {
                Ok(link.forward(x.slice(..n), y.slice_mut(..n))?)
            })?;
            measure(&format!("{mode:?} backward"), bytes, || {
                Ok(link.backward(y.slice(..n), z.slice_mut(..n))?)
            })?;
            measure(&format!("{mode:?} roundtrip"), 2 * bytes, || {
                link.forward(x.slice(..n), y.slice_mut(..n))?;
                Ok(link.backward(y.slice(..n), z.slice_mut(..n))?)
            })?;
            measure(&format!("{mode:?} gemm+forward"), bytes, || {
                let _out = compute.linear(&matrix, &matrix, 2048)?;
                link.forward(x.slice(..n), y.slice_mut(..n))?;
                compute.stream().synchronize()?;
                Ok(())
            })?;
        }
        let actual = a.stream().clone_dtoh(&z)?;
        a.stream().synchronize()?;
        assert!(
            actual
                .iter()
                .map(|v| v.to_bits())
                .eq(data.iter().map(|v| v.to_bits()))
        );
        // NCCL needs deterministic launch order across communicators. Measure
        // it above as a single-rank-pair round trip, without racing two cliques.
        if mode != TransferMode::Nccl {
            duplex(mode, &mut link, &x, &mut y)?;
        }
    }
    Ok(())
}

/// Independent links and worker streams. The timer includes both inter-thread
/// handshakes. Closing either channel releases the other worker on an error.
fn duplex(
    mode: TransferMode,
    link: &mut DeviceLink,
    src: &cudarc::driver::CudaSlice<f16>,
    dst: &mut cudarc::driver::CudaSlice<f16>,
) -> Test {
    use std::sync::mpsc::sync_channel;
    let (start, run) = sync_channel::<usize>(0);
    let (finish, wait) = sync_channel(0);
    std::thread::scope(move |scope| {
        let worker = scope.spawn(move || -> Result<(), CudaError> {
            let (a, b) = (Cuda::new(0)?, Cuda::new(1)?);
            let mut reverse = DeviceLink::new(&a, &b, mode, CAPACITY)?;
            let from = b.stream().alloc_zeros::<f16>(CAPACITY)?;
            let mut to = a.stream().alloc_zeros::<f16>(CAPACITY)?;
            for n in run {
                reverse.backward(from.slice(..n), to.slice_mut(..n))?;
                if finish.send(()).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let result = KIB.into_iter().try_for_each(|kib| {
            let n = kib * 1024 / size_of::<f16>();
            measure(&format!("{mode:?} duplex"), 2 * kib * 1024, || {
                start.send(n)?;
                link.forward(src.slice(..n), dst.slice_mut(..n))?;
                Ok(wait.recv()?)
            })
        });
        drop((start, wait));
        worker.join().unwrap()?;
        result
    })
}
