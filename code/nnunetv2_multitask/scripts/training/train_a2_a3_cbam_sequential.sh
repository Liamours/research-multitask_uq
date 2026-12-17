#!/usr/bin/env bash
# Trains the A2 and A3 CBAM variants one after another; a finished run is skipped and an unfinished one continues. One CSV per run in training_logs/.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

# Twelve augmentation workers exhaust host memory while reading Blosc2 arrays on a 16 GiB machine.
# This limits loader concurrency only; it does not alter the saved plans or augmentation transforms.
export nnUNet_n_proc_DA=2

names=(A2_cbam_full_20260713 A3_cbam_full_20260713)
plans=(nnUNetPlansA2ControlledBatch4CBAM nnUNetPlansA3ControlledBatch4CBAM)
for i in 0 1; do
    csv=$TRAINING_LOGS/${names[i]}.csv
    csv_header "$csv"
    nnunet_train_run "$csv" "${names[i]}" 260 "${plans[i]}" "$(nnunet_result_dir Dataset260_BS80KLesionBoneMT "${plans[i]}")" || { echo "CBAM full run failed: ${names[i]}" >&2; exit 1; }
done
