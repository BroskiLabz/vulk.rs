#!/usr/bin/env bash
# Run from the repository root with the reference virtual environment active.
set -euo pipefail
export VULK_MODELS="${VULK_MODELS:?set VULK_MODELS to the snapshot parent directory}"
export VULK_REFERENCE="${VULK_REFERENCE:-$PWD/target/reference}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python tools/reference/generate.py "$VULK_MODELS" "$VULK_REFERENCE" "$@"
python tools/reference/attention.py "$VULK_REFERENCE"
python tools/reference/sampling.py "$VULK_REFERENCE"
for size in 0.5B 3B; do
    cmp "tests/fixtures/reference/$size.json" "$VULK_REFERENCE/$size.json"
done

source tools/reference/cuda12.sh
tests=(cargo test --locked --release --all-features)
# Run the resident-history profile separately, without sanitizer instrumentation.
separate=(--skip phase8_ --skip phase81_ --skip phase9_ --skip phase922_ --skip quantized_projection_profile)
# A substring filter on dual_ also matches residual_support.
dual=(--skip dual_return_failure --skip dual_trans --skip dual_deployment --skip dual_speculative
      --skip dual_page_pressure --skip dual_rejection --skip dual_soak --skip dual_throughput)
"${tests[@]}" --lib --tests -- --include-ignored "${separate[@]}" "${dual[@]}" --skip replay_latency --skip execution_latency --skip batching_latency --skip serving_soak --skip sampling_latency --skip speculation_latency --skip speculation_soak --test-threads=1 --nocapture
cargo build --locked --release --all-features --bin vulk-server
if [[ ${VULK_BENCH:-0} == 1 ]]; then
    "${tests[@]}" --lib phase922_decode_profile -- --ignored --nocapture --test-threads=1
    VULK_EXECUTION=direct VULK_HTTP_SOAK_SECONDS=0 python tools/reference/serving.py
fi
VULK_EXECUTION=auto VULK_SPECULATION=off python tools/reference/serving.py
for strategy in history model auto; do
    VULK_EXECUTION=auto VULK_SPECULATION="$strategy" VULK_HTTP_SOAK_SECONDS=0 python tools/reference/serving.py
done
if [[ ${VULK_SPEC_SOAK:-0} == 1 ]]; then
    for profile in 'history 0.5B 1800' 'history 3B 1800' 'model 3B 3600' 'pressure 3B 1800' 'auto 3B 900'; do
        read -r kind size seconds <<<"$profile"
        VULK_SPEC_MODE="$kind" VULK_SPEC_TARGET="$size" VULK_SPEC_SECONDS="$seconds" \
            "${tests[@]}" --test speculation speculation_soak -- --ignored --nocapture
    done
    VULK_SPECULATION=history VULK_HTTP_SOAK_SECONDS=900 python tools/reference/serving.py
fi
if [[ ${VULK_SOAK:-0} == 1 ]]; then
    "${tests[@]}" --test serving serving_soak -- --ignored --nocapture
fi
if [[ ${VULK_BENCH:-0} == 1 ]]; then
    "${tests[@]}" --lib replay_latency -- --ignored --nocapture
    "${tests[@]}" --test batching batching_latency -- --ignored --nocapture
    "${tests[@]}" --test execution execution_latency -- --ignored --nocapture
    "${tests[@]}" --test speculation speculation_latency -- --ignored --nocapture
    "${tests[@]}" --test serving sampling_latency -- --ignored --nocapture
fi

if [[ ${VULK_SANITIZE:-0} == 1 ]]; then
    for tool in memcheck racecheck synccheck initcheck; do
        opts="--tool $tool --error-exitcode 97"
        skip=("${separate[@]}" --skip dual_return_failure --skip replay_latency --skip sampled_frequency)
        if [[ $tool == memcheck ]]; then opts+=" --leak-check full"; fi
        skip+=(--skip cuda::compiler::tests::compile_)
        # Check all project kernels that access shared memory. Avoid instrumenting
        # billions of internal cuBLAS operations in the race detector.
        if [[ $tool == racecheck ]]; then
            for kernel in paged_gqa paged_gqa_half paged_gqa_tile paged_gqa_tile4 \
                paged_gqa_parts paged_gqa_parts4 rms_norm residual_norm greedy greedy_tiles greedy_finish rank_tiles sample_ranked sample_speculative; do
                opts+=" --kernel-name kne=$kernel"
            done
            # The focused split-decode probe covers both widths. Avoid tracing
            # every shared access on every prefix of the full replay.
            skip+=(--skip cached_replay)
        fi
        echo "Testing $tool"
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="compute-sanitizer $opts" \
            "${tests[@]}" --lib --test cuda --test checkpoint -- --include-ignored "${skip[@]}" --test-threads=1
    done
fi
