#!/usr/bin/env bash
# Run a command in the pinned CUDA environment or source from check-t4.sh.
set -euo pipefail
# cudarc tries unversioned libraries first. Keep Kaggle's CUDA 13 out of this process.
nvidia=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
links=$(mktemp -d)
trap 'rm -rf "$links"' EXIT
for lib in "$nvidia/cuda_nvrtc/lib/libnvrtc.so.12" "$nvidia/cublas/lib/libcublas.so.12" "$nvidia/cuda_runtime/include/cuda_fp16.h"; do
    [[ -r "$lib" ]] || { echo "Missing $lib. Activate the reference virtual environment." >&2; exit 1; }
done
ln -s "$nvidia/cuda_nvrtc/lib/libnvrtc.so.12" "$links/libnvrtc.so"
ln -s "$nvidia/cublas/lib/libcublas.so.12" "$links/libcublas.so"
# cudarc probes the unversioned SONAME. Keep NCCL optional for single GPU runs.
if [[ -r "$nvidia/nccl/lib/libnccl.so.2" ]]; then
    ln -s "$nvidia/nccl/lib/libnccl.so.2" "$links/libnccl.so"
fi
export CUDA_INCLUDE_DIR="$nvidia/cuda_runtime/include"
export LD_LIBRARY_PATH="$links:$nvidia/cuda_nvrtc/lib:$nvidia/cublas/lib:$nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    "$@"
fi
