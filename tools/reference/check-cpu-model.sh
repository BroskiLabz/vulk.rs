#!/usr/bin/env bash
# Run from the repository root. --portable needs only huggingface-hub.
set -euo pipefail
if [[ $# -gt 1 || ($# == 1 && $1 != --portable) ]]; then
    echo "Usage: $0 [--portable]" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export VULK_MODELS="${VULK_MODELS:-$work/models}"
export VULK_REFERENCE="$work/reference"
unset VULK_PACKED VULK_MIXED_REFERENCE
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=2

rustc -vV
python3 tools/reference/model_snapshot.py "$VULK_MODELS" | tee "$work/info"
export HF_HUB_OFFLINE=1
if [[ $# == 0 ]]; then
    python3 tools/reference/cpu_reference.py "$VULK_MODELS/SmolLM2" "$VULK_REFERENCE" | tee -a "$work/info"
fi

run_tests() {
    local target=$1 name
    shift
    for name in "$@"; do
        cargo test --locked --release --test "$target" -- --ignored --exact "$name" \
            --test-threads=1 --show-output --color never | tee "$work/$name.log"
        # libtest succeeds when an exact filter matches zero tests.
        grep -Fxq "test $name ... ok" "$work/$name.log" || {
            echo "Missing successful test $target::$name" >&2
            exit 1
        }
    done
}

run_tests model_families phase8_smol_tokenizer_parity phase8_smol_bias_free_checkpoint
run_tests cpu phase8_portable_smol phase9_portable_smol_kv phase8_smol_greedy_generation \
    phase8_smol_generation_reuse phase8_smol_streaming_consistency
run_tests cli phase8_smol_cpu_cli
if [[ $# == 0 ]]; then
    run_tests quality phase8_quality_cpu_smol phase8_quality_packing
fi

if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
    {
        echo "### CPU inference on $(uname -sm)"
        echo '```'
        rustc -V
        cat "$work/info"
        grep -hE '^(SmolLM2 |short max=|test phase|test result:)' "$work"/*.log
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
