#!/usr/bin/env bash
# Run from the repository root with the reference virtual environment active.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set VULK_MODELS to the snapshot parent directory}"
export VULK_REFERENCE="${VULK_REFERENCE:-$PWD/target/reference}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python tools/reference/generate.py "$VULK_MODELS" "$VULK_REFERENCE" "$@"
python tools/reference/attention.py "$VULK_REFERENCE"
for size in 0.5B 3B; do
    cmp "tests/fixtures/reference/$size.json" "$VULK_REFERENCE/$size.json"
done

# cudarc tries unversioned libraries first. Keep Kaggle's CUDA 13 out of this process.
nvidia=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
links=$(mktemp -d)
trap 'rm -rf "$links"' EXIT
ln -s "$nvidia/cuda_nvrtc/lib/libnvrtc.so.12" "$links/libnvrtc.so"
ln -s "$nvidia/cublas/lib/libcublas.so.12" "$links/libcublas.so"
export CUDA_INCLUDE_DIR="$nvidia/cuda_runtime/include"
export LD_LIBRARY_PATH="$links:$nvidia/cuda_nvrtc/lib:$nvidia/cublas/lib:$nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tests=(cargo test --locked --release --features cuda)
"${tests[@]}" --lib --tests -- --include-ignored --test-threads=1 --nocapture

if [[ ${VULK_SANITIZE:-0} == 1 ]]; then
    for tool in memcheck racecheck synccheck initcheck; do
        opts="--tool $tool --error-exitcode 97"
        if [[ $tool == memcheck ]]; then opts+=" --leak-check full"; fi
        # Only these two project kernels access shared memory. Avoid instrumenting
        # billions of internal cuBLAS operations in the race detector.
        if [[ $tool == racecheck ]]; then
            opts+=" --kernel-name kne=paged_gqa --kernel-name kne=rms_norm"
        fi
        echo "Testing $tool"
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer $opts" \
            "${tests[@]}" --lib --test cuda --test checkpoint -- --include-ignored --test-threads=1
    done
fi
