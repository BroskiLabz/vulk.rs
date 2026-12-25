#!/usr/bin/env bash
# Run after check-kv fixtures, installing Phase 8.1 packs and the 0.5B balanced profile.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set the snapshot parent directory}"
export VULK_REFERENCE="${VULK_REFERENCE:?set the frozen fixture directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source tools/reference/cuda12.sh
results="${VULK_RESULTS:?choose a new directory for this build}"
mkdir "$results"
manifest="$PWD/tools/reference/score.sha256"
(cd "$VULK_REFERENCE" && sha256sum --check "$manifest")
tests=(cargo test --locked --release --all-features --lib)
flags=(--ignored --nocapture --test-threads=1)
cargo test --locked --release --all-features --test cpu phase9_balanced_cpu -- "${flags[@]}"
VULK_KV_PRECISION=int8-balanced VULK_RESIDENCY_MODE=always \
    cargo test --locked --release --all-features --test residency -- "${flags[@]}" \
    phase9_balanced_arrivals phase9_residency_soak
"${tests[@]}" phase91_score_reduction -- "${flags[@]}"
for size in 0.5B 3B; do
    VULK_LONG_MODEL="$size" "${tests[@]}" phase9_long_attention_quality -- "${flags[@]}" \
        | tee "$results/attention-$size.log"
    VULK_LONG_MODEL="$size" "${tests[@]}" phase9_long_decode_quality -- "${flags[@]}" \
        | tee "$results/decode-$size.log"
done
"${tests[@]}" phase9_trace_divergence -- "${flags[@]}" | tee "$results/trace.log"
score() {
    local log="$results/$1-$2-$3.log"
    VULK_LONG_MODEL="$1" VULK_WEIGHT_PRECISION="$2" VULK_KV_PRECISION="$3" \
        "${tests[@]}" phase9_runtime_quality -- "${flags[@]}" | tee "$log"
    sed -n 's/^.*runtime \({.*}\)$/\1/p' "$log" >>"$results/runtime.jsonl"
}
for size in 0.5B SmolLM2 3B; do
    weights=(fp16 packed-int8-g32 packed-int4-g32)
    if [[ "$size" == 3B ]]; then weights+=(mixed-int4-int8); fi
    for weight in "${weights[@]}"; do
        for kv in fp16 int8; do score "$size" "$weight" "$kv"; done
    done
done
score 0.5B fp16 int8-balanced
status=0
python tools/reference/compare_results.py runtime "$results/runtime.jsonl" || status=1
python tools/reference/compare_results.py balanced-reference "$VULK_REFERENCE/kv-quality-balanced-0.5B.json" || status=1
VULK_LONG_MODEL=0.5B VULK_KV_PRECISION=int8-balanced \
    "${tests[@]}" phase9_long_context -- "${flags[@]}" | tee "$results/balanced.log" || status=1
exit "$status"
