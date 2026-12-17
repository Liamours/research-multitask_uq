#!/usr/bin/env bash
# Predicts the test split with one nnU-Net model and writes its test metrics to the metrics folder.
#   evaluate_test_split.sh --dataset-id 260 --dataset-name Dataset260_BS80KLesionBoneMT --plan-name P --trainer-name T --model-registry-name NAME [--checkpoint checkpoint_best.pth] [--device cuda]
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

dataset_id='' dataset_name='' plan='' trainer='' registry='' checkpoint=checkpoint_best.pth device=cuda
while (( $# )); do
    case $1 in
        --dataset-id) shift; dataset_id=${1:?} ;;
        --dataset-name) shift; dataset_name=${1:?} ;;
        --plan-name) shift; plan=${1:?} ;;
        --trainer-name) shift; trainer=${1:?} ;;
        --model-registry-name) shift; registry=${1:?} ;;
        --checkpoint) shift; checkpoint=${1:?} ;;
        --device) shift; device=${1:?} ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[ -n "$dataset_id$dataset_name$plan$trainer$registry" ] && [ -n "$dataset_id" ] && [ -n "$dataset_name" ] && [ -n "$plan" ] && [ -n "$trainer" ] && [ -n "$registry" ] || { echo 'missing a required option; see the header of this script' >&2; exit 2; }

raw=$NNUNET_RAW/$dataset_name
temp_input=$WORKSPACE/temp/test_split_inputs/$registry
pred_dir=$INFERENCES_ROOT/nnunet/$registry/test
metrics_dir=$METRICS_ROOT/$registry
metric_file=$metrics_dir/test_metrics.json
cd "$NNUNET_REPO"

rm -rf "$temp_input" "$pred_dir"
mkdir -p "$temp_input" "$pred_dir" "$metrics_dir"
count=0
while IFS= read -r case_id; do
    for channel in 0000 0001; do ln "$raw/imagesTr/${case_id}_$channel.png" "$temp_input/${case_id}_$channel.png"; done
    count=$((count + 1))
done < <(python3 - "$raw/split_seed42.csv" <<'PY'
import csv, sys
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    if row["split"] == "test":
        print(row["case_id"])
PY
)
echo "Test split: $count cases hardlinked to $temp_input"

uv run nnUNetv2_predict -i "$temp_input" -o "$pred_dir" -d "$dataset_id" -c 2d -tr "$trainer" -p "$plan" -f 0 -chk "$checkpoint" -device "$device" --disable_tta
uv run nnUNetv2_evaluate_multitask --raw_dataset "$raw" --predictions "$pred_dir" --split test --output "$metric_file"
rm -rf "$temp_input"

echo
echo "Predictions: $pred_dir"
echo "Metrics: $metric_file"
jq . "$metric_file"
