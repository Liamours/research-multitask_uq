#!/usr/bin/env bash
# Two-epoch smoke runs of A1, A2 and A3 to check that training starts. One CSV per run in training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

names=(A1_smoke_20260711 A2_smoke_20260711 A3_smoke_20260711)
datasets=(261 260 260)
plans=(nnUNetPlansA1Lesion2GB nnUNetPlansMultiTask2GB nnUNetPlansA3ControlledBatch4)
cd "$NNUNET_REPO" || exit 1
for i in 0 1 2; do
    csv=$TRAINING_LOGS/${names[i]}.csv
    echo 'run_name,started_at,ended_at,exit_code,command' >"$csv"
    command="uv run nnUNetv2_train ${datasets[i]} 2d 0 -tr nnUNetTrainerMultiTask_2epochs -p ${plans[i]} -device cuda"
    started=$(now_iso)
    eval "$command"
    code=$?
    echo "${names[i]},$started,$(now_iso),$code,\"$command\"" >>"$csv"
    ((code == 0)) || { echo "Smoke run failed: ${names[i]}" >&2; exit 1; }
done
