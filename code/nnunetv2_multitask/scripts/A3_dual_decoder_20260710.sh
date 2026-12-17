#!/usr/bin/env bash
# Continues the A3 dual-decoder 100-epoch training from its latest checkpoint and records the run in training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

run_name=A3_dual_decoder_20260710
log_file=$TRAINING_LOGS/$run_name.log
status_file=$TRAINING_LOGS/$run_name.csv
cd "$NNUNET_REPO" || exit 1

export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

command='uv run nnUNetv2_train 260 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p nnUNetPlansA3ControlledBatch4 -device cuda --c'
started=$(now_iso)
echo 'run,started_at,command,exit_code,ended_at' >"$status_file"
echo "$run_name,$started,\"$command\",," >>"$status_file"

uv run nnUNetv2_train 260 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p nnUNetPlansA3ControlledBatch4 -device cuda --c 2>&1 | tee "$log_file"
code=${PIPESTATUS[0]}

echo 'run,started_at,command,exit_code,ended_at' >"$status_file"
echo "$run_name,$started,\"$command\",$code,$(now_iso)" >>"$status_file"
exit "$code"
