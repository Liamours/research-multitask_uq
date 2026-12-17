#!/usr/bin/env bash
# Starts run_cbam_full_train_sequential_20260711.sh in its own session; output goes to training_logs/. (The PowerShell launcher pointed at the
# repository root; the runner lives next to this script.)
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$d")
mkdir -p "$repo/training_logs"
cd "$repo" || exit 1
nohup setsid "$d/run_cbam_full_train_sequential_20260711.sh" >"$repo/training_logs/cbam_full_train_sequential_20260711.stdout.log" 2>"$repo/training_logs/cbam_full_train_sequential_20260711.stderr.log" </dev/null &
echo "started process $!"
