#!/usr/bin/env bash
# Sequential 100-epoch ablation training; see train_ablation_sequence.sh for the options.
exec "$(dirname "${BASH_SOURCE[0]}")/train_ablation_sequence.sh" --epochs 100 "$@"
