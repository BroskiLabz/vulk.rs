#!/usr/bin/env bash
# Run from the repository root after check-t4.sh and the three checkpoint downloads.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set VULK_MODELS to the snapshot parent directory}"
export VULK_REFERENCE="${VULK_REFERENCE:-$PWD/target/reference}"
dual=${VULK_DUAL:-0}
if [[ $dual == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
source tools/reference/cuda12.sh
tests=(cargo test --locked --release --all-features)
flags=(--ignored --nocapture --test-threads=1)
focused=(long_attention_matches phase91_score_reduction int8_kv_matches_cpu kv_pages_round_trip long_history_penalties failed_second_stage)
"${tests[@]}" --lib -- "${flags[@]}" "${focused[@]}"
"${tests[@]}" --test long_context phase9_long_graph_transitions -- "${flags[@]}"
"${tests[@]}" --test cpu phase9_portable_smol_kv -- "${flags[@]}"
"${tests[@]}" --test residency -- "${flags[@]}" phase9_pressure phase9_private_transfer phase9_fixed_arrival
residency() {
    VULK_RESIDENCY_MODE="$1" VULK_DUAL_SECONDS="$2" \
        "${tests[@]}" --test residency phase9_residency_soak -- "${flags[@]}"
}
long_run() {
    VULK_LONG_MODEL="$1" VULK_LONG_CONTEXT="$2" VULK_KV_PRECISION="$3" VULK_LONG_SECONDS="$4" \
        "${tests[@]}" --test long_context phase9_long_soak -- "${flags[@]}"
}
cargo build --locked --release --all-features --bins
soak=${VULK_KV_SOAK:-0}
seconds=0
if [[ $soak == 1 ]]; then seconds=1800; fi
for mode in history spec-auto; do residency "$mode" 0; done
for mode in always graphs spec; do residency "$mode" "$seconds"; done
residency auto "$((2 * seconds))"
if [[ $dual == 1 ]]; then
    for mode in data pipeline; do residency "$mode" "$seconds"; done
fi
VULK_KV_PRECISION=int8 VULK_KV_OFFLOAD=always VULK_HTTP_MODEL=0.5B \
    VULK_HTTP_SOAK_SECONDS="$seconds" python tools/reference/serving.py
if [[ $soak == 1 ]]; then
    long_run 0.5B 8192,16384 fp16 1800
    long_run 0.5B 32768 fp16 1800
    long_run 0.5B 8192,16384 int8 3600
    long_run SmolLM2 8192 int8 1800
fi
if [[ ${VULK_SANITIZE:-0} == 1 ]]; then
    for tool in memcheck racecheck synccheck initcheck; do
        opts="--tool $tool --error-exitcode 97"
        if [[ $tool == memcheck ]]; then opts+=" --leak-check full"; fi
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer $opts" \
            "${tests[@]}" --lib -- "${flags[@]}" "${focused[@]}"
    done
fi
if [[ ${VULK_BENCH:-0} == 1 ]]; then
    "${tests[@]}" --test execution phase9_default_latency -- "${flags[@]}"
    for precision in fp16 int8; do
        VULK_KV_PRECISION="$precision" "${tests[@]}" --test long_context phase9_long_latency -- "${flags[@]}"
        VULK_KV_PRECISION="$precision" VULK_LONG_KV_MIB=25 VULK_LONG_CONTEXT=512 VULK_LONG_BATCH=8 \
            "${tests[@]}" --test long_context phase9_long_latency -- "${flags[@]}"
    done
fi
if [[ ${VULK_KV_QUALITY:-0} == 1 ]]; then
    corpus="$VULK_REFERENCE/corpus"
    python tools/reference/corpus.py --output "$corpus"
    python tools/reference/long_context.py "$VULK_MODELS" "$VULK_REFERENCE"
    python tools/reference/kv_quality.py "$VULK_MODELS" "$corpus" "$VULK_REFERENCE"
    "${tests[@]}" --lib phase9_compressed_attention -- "${flags[@]}"
    VULK_KV_PRECISION=fp16 "${tests[@]}" --lib phase9_long_context -- "${flags[@]}"
    if [[ ${VULK_PACKED:-0} == 1 ]]; then
        "${tests[@]}" --lib phase9_combined_precision -- "${flags[@]}"
    fi
    # Report every missed threshold before failing the experimental promotion check.
    status=0
    VULK_KV_PRECISION=int8 "${tests[@]}" --lib phase9_long_context -- "${flags[@]}" || status=1
    python - "$VULK_REFERENCE" <<'PY' || status=1
import json, sys
from pathlib import Path

failed = []
for model in ("SmolLM2", "0.5B", "3B"):
    report = json.loads((Path(sys.argv[1]) / f"kv-quality-{model}.json").read_text())
    print(model, report["gate"])
    if report["gate"] != "pass":
        failed.append(model)
if failed:
    sys.exit("INT8 KV quality misses: " + ", ".join(failed))
PY
    exit "$status"
fi
