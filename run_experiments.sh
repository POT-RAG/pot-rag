#!/usr/bin/env bash
# bash run_experiments.sh <30|60|120> <backbone|all> <method|all> [inference options]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
duration="${1:-30}"
backbone="${2:-all}"
method="${3:-all}"
if (( $# >= 3 )); then shift 3; else shift "$#"; fi
case "$duration" in 30|60|120) ;; *) echo "Duration must be 30, 60, or 120" >&2; exit 2 ;; esac
case "$backbone" in
  all) backbones=(causal_forcing self_forcing longlive) ;;
  causal_forcing|self_forcing|longlive) backbones=("$backbone") ;;
  *) echo "Unknown backbone: $backbone" >&2; exit 2 ;;
esac
case "$method" in
  all) methods=(native longlive_rag pot_rag) ;;
  native|longlive_rag|pot_rag) methods=("$method") ;;
  *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
for model in "${backbones[@]}"; do
  for setting in "${methods[@]}"; do
    bash inference.sh "$model" "$setting" --seconds "$duration" \
      --run-root "${RUN_ROOT:-outputs/main}" "$@"
  done
done
