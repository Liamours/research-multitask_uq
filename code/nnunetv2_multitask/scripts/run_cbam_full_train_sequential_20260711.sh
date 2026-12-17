#!/usr/bin/env bash
# Trains the three CBAM variants one after another (A1, A2, A3); a finished run is skipped and an unfinished one continues. One CSV per run in training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

names=(A1_cbam_full_20260711 A2_cbam_full_20260711 A3_cbam_full_20260711)
datasets=(261 260 260)
folders=(Dataset261_BS80KLesionOnly Dataset260_BS80KLesionBoneMT Dataset260_BS80KLesionBoneMT)
plans=(nnUNetPlansA1ControlledBatch4CBAM nnUNetPlansA2ControlledBatch4CBAM nnUNetPlansA3ControlledBatch4CBAM)

for i in 0 1 2; do
    csv=$TRAINING_LOGS/${names[i]}.csv
    csv_header "$csv"
    nnunet_train_run "$csv" "${names[i]}" "${datasets[i]}" "${plans[i]}" "$(nnunet_result_dir "${folders[i]}" "${plans[i]}")" || { echo "CBAM full run failed: ${names[i]}" >&2; exit 1; }
done
