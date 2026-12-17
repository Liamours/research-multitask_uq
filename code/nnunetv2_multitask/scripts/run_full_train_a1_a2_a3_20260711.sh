#!/usr/bin/env bash
# Trains A1, A2 and A3 (no CBAM) one after another with --c; a finished run is skipped. One CSV per run in training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

names=(A1_full_20260711 A2_full_20260711 A3_full_20260711)
datasets=(261 260 260)
folders=(Dataset261_BS80KLesionOnly Dataset260_BS80KLesionBoneMT Dataset260_BS80KLesionBoneMT)
plans=(nnUNetPlansA1Lesion2GB nnUNetPlansMultiTask2GB nnUNetPlansA3ControlledBatch4)

for i in 0 1 2; do
    csv=$TRAINING_LOGS/${names[i]}.csv
    csv_header "$csv"
    result_dir=$(nnunet_result_dir "${folders[i]}" "${plans[i]}")
    command="uv run nnUNetv2_train ${datasets[i]} 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p ${plans[i]} -device cuda --c"
    started=$(now_iso)
    if [ -f "$result_dir/checkpoint_final.pth" ] && [ "$(checkpoint_epoch "$result_dir/checkpoint_final.pth")" = 100 ]; then
        csv_log "$csv" "${names[i]}" "$started" "$(now_iso)" 0 skipped_completed "$command"
        continue
    fi
    (cd "$NNUNET_REPO" && eval "$command")
    code=$?
    csv_log "$csv" "${names[i]}" "$started" "$(now_iso)" "$code" ran "$command"
    ((code == 0)) || { echo "Full run failed: ${names[i]}" >&2; exit 1; }
done
