#!/usr/bin/env bash
# Share the reference pins without installing the CUDA wheels or using their index.
set -euo pipefail
cd "$(dirname "$0")"
common=$(mktemp)
trap 'rm -f "$common"' EXIT
grep -Ev '^(--|torch==|nvidia-)' requirements.txt > "$common"
python -m pip install --only-binary=:all: -r requirements-ci.txt -r "$common"
python -m pip check
