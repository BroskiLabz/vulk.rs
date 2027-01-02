#!/usr/bin/env bash
# Run from the repository root on Linux x86-64. No CUDA driver is needed.
set -euo pipefail
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "NVRTC checks require Linux x86-64." >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pins=()
for package in nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12; do
    pin=$(grep "^$package==" tools/reference/requirements.txt || true)
    if [[ ! $pin =~ ^$package==12\.8\.[0-9]+$ ]]; then
        echo "Expected one CUDA 12.8 $package pin in tools/reference/requirements.txt" >&2
        exit 1
    fi
    pins+=("$pin")
done
python3 -m pip install --only-binary=:all: --no-deps --target "$work" "${pins[@]}"

nvrtc="$work/nvidia/cuda_nvrtc/lib"
export CUDA_INCLUDE_DIR="$work/nvidia/cuda_runtime/include"
for file in "$nvrtc/libnvrtc.so.12" "$nvrtc"/libnvrtc-builtins.so.12.* \
            "$CUDA_INCLUDE_DIR/cuda_fp16.h" "$CUDA_INCLUDE_DIR/math_constants.h"; do
    [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
# cudarc tries the unversioned library before the CUDA 12 SONAME.
ln -s "$nvrtc/libnvrtc.so.12" "$work/libnvrtc.so"
export LD_LIBRARY_PATH="$work:$nvrtc${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cargo test --locked --features cuda --lib -- --ignored --exact \
    cuda::compiler::tests::compile_production_kernels \
    cuda::compiler::tests::compile_test_kernels \
    --test-threads=1 --nocapture --color never | tee "$work/results"
# libtest exits successfully even when an exact filter matches nothing.
grep -q '^test result: ok\. 2 passed; 0 failed; 0 ignored;' "$work/results" || {
    echo "Expected both NVRTC compilation tests to run." >&2
    exit 1
}
if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
    grep '^NVRTC ' "$work/results" >> "$GITHUB_STEP_SUMMARY"
fi
