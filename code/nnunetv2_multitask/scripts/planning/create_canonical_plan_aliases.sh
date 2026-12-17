#!/usr/bin/env bash
# Copies each ablation plans file under its canonical alias name (plans_name rewritten) in nnUNet_preprocessed.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

aliases=(
    'Dataset261_BS80KLesionOnly|nnUNetPlansA1Lesion2GB|nnUNetPlans_A1_SingleTask_B4'
    'Dataset261_BS80KLesionOnly|nnUNetPlansA1ControlledBatch4CBAM|nnUNetPlans_A1_SingleTask_CBAM_B4'
    'Dataset260_BS80KLesionBoneMT|nnUNetPlansMultiTask2GB|nnUNetPlans_A2_DualHead_B4'
    'Dataset260_BS80KLesionBoneMT|nnUNetPlansA2ControlledBatch4CBAM|nnUNetPlans_A2_DualHead_CBAM_B4'
    'Dataset260_BS80KLesionBoneMT|nnUNetPlansA3ControlledBatch4|nnUNetPlans_A3_DualDecoder_B4'
    'Dataset260_BS80KLesionBoneMT|nnUNetPlansA3ControlledBatch4CBAM|nnUNetPlans_A3_DualDecoder_CBAM_B4'
)
for entry in "${aliases[@]}"; do
    IFS='|' read -r dataset source alias <<<"$entry"
    folder=$NNUNET_PREPROCESSED/$dataset
    [ -f "$folder/$source.json" ] || { echo "Missing source plan: $folder/$source.json" >&2; exit 1; }
    jq --arg a "$alias" '.plans_name = $a' "$folder/$source.json" >"$folder/$alias.json"
    echo "$alias -> $source"
done
