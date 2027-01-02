//! Compile the same translation unit with or without a CUDA device.
use super::{CudaError, nvrtc};

// Keep diagnostics relative to the original files in the concatenated source.
macro_rules! sources {
    ($($file:literal),+ $(,)?) => {
        concat!($(
            "#line 1 \"kernels/", $file, "\"\n",
            include_str!(concat!("../../kernels/", $file)), "\n",
        )+)
    };
}

pub(super) const PRODUCTION: &str = sources!(
    "phase0.cu",
    "prefill.cu",
    "transformer.cu",
    "sampling.cu",
    "cache.cu",
    "distribution.cu",
    "verification.cu",
    "fused.cu",
    "quantization.cu",
);

#[cfg(test)]
pub(super) fn with_quality(source: &str) -> String {
    [source, sources!("quality.cu")].concat()
}

pub(super) fn compile(source: impl AsRef<str>) -> Result<nvrtc::Ptx, nvrtc::CompileError> {
    let opts = nvrtc::CompileOptions {
        arch: Some("compute_75"),
        include_paths: vec![
            std::env::var("CUDA_INCLUDE_DIR").unwrap_or_else(|_| "/usr/local/cuda/include".into()),
        ],
        ..Default::default()
    };
    nvrtc::compile_ptx_with_opts(source, opts)
}

pub(super) fn version() -> Result<(i32, i32), CudaError> {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: both output parameters point to live integers.
    unsafe { nvrtc::sys::nvrtcVersion(&mut major, &mut minor).result()? };
    Ok((major, minor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{distribution, ops};
    use std::collections::BTreeSet;
    use std::time::Instant;

    fn entries(ptx: &str) -> Result<BTreeSet<&str>, &'static str> {
        let mut version = false;
        let mut target = false;
        let mut names = BTreeSet::new();
        for line in ptx.lines() {
            let mut words = line.split_whitespace();
            match words.next() {
                Some(".version") => version = words.next().is_some(),
                Some(".target") => target = words.next() == Some("sm_75"),
                Some(".visible") if words.next() == Some(".entry") => {
                    let name = words.next().ok_or("missing PTX entry name")?;
                    names.insert(name.trim_end_matches('('));
                }
                _ => {}
            }
        }
        if !version || !target {
            return Err("expected PTX with .version and .target sm_75");
        }
        Ok(names)
    }

    fn check(source: &str, bundle: &str, quality: bool) {
        let version = version().expect("query NVRTC");
        assert_eq!(version, (12, 8), "expected CUDA 12.8 NVRTC");
        let start = Instant::now();
        let ptx = compile(source)
            .unwrap_or_else(|error| match error {
                nvrtc::CompileError::CompileError { options, log, .. } => {
                    panic!(
                        "{bundle} compilation failed with {options:?}\n{}",
                        log.to_string_lossy()
                    )
                }
                other => panic!("{bundle} NVRTC failed: {other}"),
            })
            .to_src();
        let actual = entries(&ptx).expect("invalid NVRTC output");
        let mut expected = BTreeSet::from_iter(
            ops::Kernels::NAMES
                .iter()
                .chain(distribution::Kernels::NAMES)
                .copied(),
        );
        if !quality {
            assert!(expected.remove("quality_rows"));
        }
        assert_eq!(
            actual, expected,
            "{bundle} PTX exports differ from Rust bindings"
        );
        println!(
            "\nNVRTC {}.{} {bundle} compute_75 -> sm_75, {} entries, {} PTX bytes, {:.2?}",
            version.0,
            version.1,
            actual.len(),
            ptx.len(),
            start.elapsed()
        );
    }

    #[test]
    #[ignore = "requires CUDA 12.8 NVRTC and headers"]
    fn compile_production_kernels() {
        check(PRODUCTION, "production", false);
    }

    #[test]
    #[ignore = "requires CUDA 12.8 NVRTC and headers"]
    fn compile_test_kernels() {
        check(&with_quality(PRODUCTION), "test", true);
    }

    #[test]
    fn ptx_requires_t4_and_exact_visible_entries() {
        let ptx = ".version 8.7\n.target sm_75\n// .visible .entry add(\n\
                   .visible .entry add_rows(\n.visible .entry square (\n.func add(";
        assert_eq!(
            entries(ptx).unwrap(),
            BTreeSet::from(["add_rows", "square"])
        );
        for invalid in [
            "",
            ".version 8.7",
            ".target sm_75",
            ".version 8.7\n.target sm_750",
        ] {
            assert!(entries(invalid).is_err(), "{invalid:?}");
        }
    }
}
