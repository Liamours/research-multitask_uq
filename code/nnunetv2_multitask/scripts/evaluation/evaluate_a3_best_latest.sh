#!/usr/bin/env bash
# Evaluates the A3 model (best and final checkpoints); options are passed on: --device, --plan-name, --evaluation-name, --run-prefix.
exec "$(dirname "${BASH_SOURCE[0]}")/evaluate_best_latest.sh" --model a3 "$@"
