#!/usr/bin/env bash
# Runs a SegFormer checkpoint on the test split, relays its predictions to the nnU-Net layout and evaluates them.
#   evaluate_segformer_test_split.sh --run-name NAME --model-registry-name NAME [--checkpoint best.pt] [--device cuda] [--multitask]
# --multitask picks the bone+lesion dataset and relays both tasks; without it (single-task checkpoints have no bone head) the lesion-only path is used.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

run_name='' registry='' checkpoint=best.pt device=cuda multitask=0
while (( $# )); do
    case $1 in
        --run-name) shift; run_name=${1:?} ;;
        --model-registry-name) shift; registry=${1:?} ;;
        --checkpoint) shift; checkpoint=${1:?} ;;
        --device) shift; device=${1:?} ;;
        --multitask) multitask=1 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[ -n "$run_name" ] && [ -n "$registry" ] || { echo '--run-name and --model-registry-name are required' >&2; exit 2; }

if ((multitask)); then raw_name=Dataset260_BS80KLesionBoneMT root_dir=bs80k_multitask tasks=(lesion bone); else raw_name=Dataset261_BS80KLesionOnly root_dir=bs80k_lesion tasks=(lesion); fi
raw=$NNUNET_RAW/$raw_name
pred_dir=$INFERENCES_ROOT/segformer/$run_name/test
relay_dir=$WORKSPACE/temp/segformer_relay/$registry
metrics_dir=$METRICS_ROOT/$registry
metric_file=$metrics_dir/test_metrics.json

cd "$REPOSITORIES/experiments/code/segformer_multitask"
uv run python services/inference-segmentation/batch_infer.py --checkpoint "$WEIGHTS_ROOT/$run_name/checkpoints/$checkpoint" \
    --root-dir "$SEGFORMER_ROOT/$root_dir" --split test --output-dir "$pred_dir" --device "$device" --height 1024 --width 512

rm -rf "$relay_dir"
mkdir -p "$relay_dir" "$metrics_dir"
cd "$NNUNET_REPO"
for task in "${tasks[@]}"; do
    uv run python scripts/evaluation/relay_segformer_predictions.py --source "$pred_dir" --dest "$relay_dir" --split-csv "$raw/split_seed42.csv" --split test --task "$task"
done
uv run nnUNetv2_evaluate_multitask --raw_dataset "$raw" --predictions "$relay_dir" --split test --output "$metric_file"
rm -rf "$relay_dir"

echo
echo "Predictions: $pred_dir"
echo "Metrics: $metric_file"
jq . "$metric_file"
