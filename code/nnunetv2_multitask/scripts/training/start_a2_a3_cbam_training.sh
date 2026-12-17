#!/usr/bin/env bash
# Starts train_a2_a3_cbam_sequential.sh in its own session; output goes to training_logs/.
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$(dirname "$d")")
mkdir -p "$repo/training_logs"
cd "$repo" || exit 1
nohup setsid "$d/train_a2_a3_cbam_sequential.sh" >"$repo/training_logs/a2_a3_cbam_full_train_sequential_20260713.stdout.log" 2>"$repo/training_logs/a2_a3_cbam_full_train_sequential_20260713.stderr.log" </dev/null &
echo "started process $!"
