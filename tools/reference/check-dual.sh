#!/usr/bin/env bash
# Use the model snapshots and Python environment prepared by check-t4.sh.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set VULK_MODELS to the snapshot parent directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
source tools/reference/cuda12.sh
tests=(cargo test --locked --release --all-features)
"${tests[@]}" --lib dual_return_failure -- --ignored --nocapture
"${tests[@]}" --test transfer --test distributed -- --ignored --skip dual_throughput --skip dual_transfer_latency --skip dual_soak --nocapture --test-threads=1
cargo build --locked --release --all-features --bin vulk-server
for layout in data pipeline; do
    VULK_PARALLELISM="$layout" VULK_HTTP_SOAK_SECONDS=0 python tools/reference/serving.py
done
VULK_PARALLELISM=pipeline VULK_TRANSFER=nccl VULK_SPECULATION=model VULK_HTTP_SOAK_SECONDS=0 python tools/reference/serving.py
if [[ ${VULK_BENCH:-0} == 1 ]]; then
    "${tests[@]}" --test transfer dual_transfer_latency -- --ignored --nocapture
    "${tests[@]}" --test distributed dual_throughput -- --ignored --nocapture
fi
if [[ ${VULK_SANITIZE:-0} == 1 ]]; then
    check="compute-sanitizer --tool memcheck --leak-check full --error-exitcode 97"
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$check" \
        cargo test --locked --release --features cuda --lib --test transfer -- dual_transport dual_return_failure --ignored --nocapture --test-threads=1
    # NCCL 2.27.5 probes optional kernel images with cudaFuncGetAttributes
    # (src/enqueue.cc). Keep API diagnostics on the strict run above. This
    # second pass checks device accesses and leaks with NCCL enabled.
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$check --report-api-errors no" \
        "${tests[@]}" --test transfer -- dual_transport --ignored --nocapture
fi
if [[ ${VULK_DUAL_SOAK:-0} == 1 ]]; then
    for profile in 'data 0.5B 1800' 'data 3B 3600' 'adaptive 3B 1800' 'pipeline 3B 3600' 'spec 3B 1800' 'pressure 3B 1800'; do
        read -r kind size seconds <<<"$profile"
        VULK_DUAL_MODE="$kind" VULK_DUAL_TARGET="$size" VULK_DUAL_SECONDS="$seconds" \
            "${tests[@]}" --test distributed dual_soak -- --ignored --nocapture
    done
    VULK_PARALLELISM=data VULK_HTTP_SOAK_SECONDS=1800 python tools/reference/serving.py
fi
