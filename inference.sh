#!/usr/bin/env bash
# bash inference.sh <backbone> <native|longlive_rag|pot_rag> [inference.py options]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
backbone="${1:-longlive}"
method="${2:-pot_rag}"
if (( $# >= 2 )); then shift 2; else shift "$#"; fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:16:8}"
exec "${PYTHON:-python}" inference.py --backbone "$backbone" --method "$method" "$@"
