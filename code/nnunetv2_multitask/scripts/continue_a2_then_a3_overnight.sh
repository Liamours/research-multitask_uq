#!/usr/bin/env bash
# Continues the A2 dual-head 100-epoch training (a second attempt when the first fails), logging each attempt to training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

run_id=$(date +%Y%m%d-%H%M%S)
status_csv=$TRAINING_LOGS/overnight_continue_A2_then_A3_$run_id.csv
cd "$NNUNET_REPO" || exit 1
export nnUNet_compile=0

echo 'timestamp,experiment,attempt,status,exit_code,log_file' >"$status_csv"
write_status() { echo "$(date '+%Y-%m-%d %H:%M:%S'),$1,$2,$3,$4,$5" >>"$status_csv"; }

run_training() { # EXPERIMENT ATTEMPT PLANS_NAME  -> exit code
    local experiment=$1 attempt=$2 plans=$3 log_file code
    log_file=$TRAINING_LOGS/${experiment}_attempt${attempt}_$run_id.log
    write_status "$experiment" "$attempt" started 0 "$log_file"
    local cmd="uv run nnUNetv2_train 260 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p $plans -device cuda --c"
    { echo "Command: $cmd"; echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"; } >"$log_file"
    eval "$cmd" >>"$log_file" 2>&1
    code=$?
    { echo "Finished: $(date '+%Y-%m-%d %H:%M:%S')"; echo "ExitCode: $code"; } >>"$log_file"
    if ((code == 0)); then write_status "$experiment" "$attempt" completed "$code" "$log_file"; else write_status "$experiment" "$attempt" failed "$code" "$log_file"; fi
    return "$code"
}

a2_plans=nnUNetPlansMultiTask2GB
run_training A2_dual_head_100epochs 1 "$a2_plans" || run_training A2_dual_head_100epochs 2 "$a2_plans"
echo "Status CSV: $status_csv"
