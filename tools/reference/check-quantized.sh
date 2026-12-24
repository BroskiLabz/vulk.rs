#!/usr/bin/env bash
# Run from the repository root with the same environment as check-t4.sh.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set VULK_MODELS to the snapshot parent directory}"
export VULK_REFERENCE="${VULK_REFERENCE:-$PWD/target/reference}"
dual=${VULK_DUAL:-0}
if [[ $dual == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
if [[ -z ${VULK_PACKED+x} ]]; then
    python tools/reference/quality.py "$VULK_MODELS" "$VULK_REFERENCE" "$@"
fi
precision() {
    if [[ -z ${VULK_PACKED+x} ]]; then
        echo "$2"
    else
        python - "$VULK_REFERENCE/quality-$1.json" "$2" <<'PYTHON'
import json, sys
from pathlib import Path

bits = sys.argv[2]
group = json.loads(Path(sys.argv[1]).read_text())["measurements"][bits]["group"]
if group not in (32, 64, 128):
    raise ValueError("unsupported packed group")
print(f"packed-{bits}" + ("" if group == 128 else f"-g{group}"))
PYTHON
    fi
}
source tools/reference/cuda12.sh
tests=(cargo test --locked --release --all-features)
"${tests[@]}" --test quality --test cpu --test model_families -- --include-ignored --skip phase9_balanced_cpu --test-threads=1 --nocapture
"${tests[@]}" --lib -- --ignored quantized_projections phase8_quality_layers --test-threads=1 --nocapture
"${tests[@]}" --test quantized_generation phase8_generation_single -- --ignored --nocapture
cargo build --locked --release --all-features --bin vulk-server
http=(python tools/reference/serving.py)
for precision in int8 int4; do
    for size in 0.5B 3B; do
        VULK_HTTP_MODEL=$size VULK_WEIGHT_PRECISION="$(precision "$size" "$precision")" "${http[@]}"
    done
done
VULK_HTTP_MODEL=SmolLM2 VULK_WEIGHT_PRECISION="$(precision SmolLM2 int8)" "${http[@]}"
VULK_HTTP_MODEL=3B VULK_SPECULATION=model VULK_DRAFT_WEIGHT_PRECISION="$(precision 0.5B int8)" "${http[@]}"

profiles=('int8 1800' 'int4 3600' 'graphs 1800' 'spec 1800' 'pressure 1800' 'smol 1800' 'small 1800')
if [[ -n ${VULK_MIXED_REFERENCE:-} ]]; then
    "${tests[@]}" --lib phase81_mixed_quality_layers -- --ignored --nocapture
    VULK_HTTP_MODEL=3B VULK_WEIGHT_PRECISION=mixed-int4-int8 "${http[@]}"
    profiles+=('mixed 1800')
fi
if [[ $dual == 1 ]]; then
    "${tests[@]}" --test quantized_generation phase8_generation_dual -- --ignored --nocapture
    for layout in data pipeline; do
        VULK_PARALLELISM="$layout" VULK_HTTP_MODEL=3B VULK_WEIGHT_PRECISION="$(precision 3B int4)" "${http[@]}"
    done
    profiles+=('data 1800' 'pipeline 1800')
fi
if [[ ${VULK_BENCH:-0} == 1 ]]; then
    "${tests[@]}" --test execution phase8_precision_latency -- --ignored --nocapture
    if [[ -n ${VULK_PACKED+x} ]]; then
        "${tests[@]}" --test execution phase81_context_latency -- --ignored --nocapture
    fi
fi
if [[ ${VULK_SANITIZE:-0} == 1 ]]; then
    for tool in memcheck racecheck synccheck initcheck; do
        opts="--tool $tool --error-exitcode 97"
        if [[ $tool == memcheck ]]; then opts+=" --leak-check full"; fi
        if [[ $tool == racecheck ]]; then
            opts+=" --kernel-name kne=quantized_gemm --kernel-name kne=quantized_product --kernel-name kne=dequantize"
        fi
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer $opts" \
            "${tests[@]}" --lib quantized_projections -- --ignored --nocapture
    done
fi
if [[ ${VULK_QUANT_SOAK:-0} == 1 ]]; then
    for profile in "${profiles[@]}"; do
        read -r kind seconds <<<"$profile"
        VULK_DUAL_MODE="$kind" VULK_DUAL_SECONDS="$seconds" \
            "${tests[@]}" --test quantized_generation phase8_soak -- --ignored --nocapture
    done
    VULK_HTTP_MODEL=3B VULK_WEIGHT_PRECISION="$(precision 3B int4)" VULK_HTTP_SOAK_SECONDS=1800 "${http[@]}"
fi
