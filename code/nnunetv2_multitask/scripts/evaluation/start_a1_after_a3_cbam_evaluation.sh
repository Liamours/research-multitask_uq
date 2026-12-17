#!/usr/bin/env bash
# Starts evaluate_a1_after_a3_cbam.sh in its own session; output goes to evaluation_logs/.
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$(dirname "$d")")
mkdir -p "$repo/evaluation_logs"
cd "$repo" || exit 1
nohup setsid "$d/evaluate_a1_after_a3_cbam.sh" >"$repo/evaluation_logs/a1_after_a3_cbam_evaluation_20260713.stdout.log" 2>"$repo/evaluation_logs/a1_after_a3_cbam_evaluation_20260713.stderr.log" </dev/null &
echo "started process $!"
