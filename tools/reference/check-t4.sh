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
cargo test --locked --release --features cuda --tests -- --include-ignored --test-threads=1 --nocapture
