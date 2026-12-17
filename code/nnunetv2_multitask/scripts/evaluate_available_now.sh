#!/usr/bin/env bash
# Evaluates the A2 best/latest and A3 best checkpoints that exist now on the val and test splits, and writes one summary CSV.
#   evaluate_available_now.sh [DEVICE]    (default cuda)
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

device=${1:-cuda}
raw=$NNUNET_RAW/Dataset260_BS80KLesionBoneMT
eval_root=$WORKSPACE/analyses/evaluations/available_now
input_root=$eval_root/inputs
summary_file=$eval_root/available_now_summary.csv
cd "$NNUNET_REPO"
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$eval_root"

# Hard-link the images of each split into its own input folder.
for split in val test; do
    mkdir -p "$input_root/$split"
    while IFS=, read -r case_id; do
        for channel in 0000 0001; do
            [ -e "$input_root/$split/${case_id}_$channel.png" ] || ln "$raw/imagesTr/${case_id}_$channel.png" "$input_root/$split/${case_id}_$channel.png"
        done
    done < <(python3 - "$raw/split_seed42.csv" "$split" <<'PY'
import csv, sys
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    if row["split"] == sys.argv[2]:
        print(row["case_id"])
PY
)
done

runs=(
    'A2_dual_head_best|nnUNetPlansMultiTask2GB|checkpoint_best.pth'
    'A2_dual_head_latest|nnUNetPlansMultiTask2GB|checkpoint_latest.pth'
    'A3_dual_decoder_best|nnUNetPlansMultiTaskDualDecoder|checkpoint_best.pth'
)
echo 'model,split,checkpoint,lesion_dice,lesion_sensitivity,lesion_specificity,lesionwise_f1,lesion_froc_llf,lesion_froc_fp_per_case,bone_dice,bone_sensitivity,bone_specificity,metrics_file' >"$summary_file"
for run in "${runs[@]}"; do
    IFS='|' read -r id plans checkpoint <<<"$run"
    for split in val test; do
        pred_dir=$eval_root/$id/$split/predictions
        metric_file=$eval_root/$id/$split/metrics.json
        mkdir -p "$pred_dir"
        uv run nnUNetv2_predict -i "$input_root/$split" -o "$pred_dir" -d 260 -c 2d -tr nnUNetTrainerMultiTask_100epochs -p "$plans" -f 0 \
            -chk "$checkpoint" -device "$device" -npp 1 -nps 1 --disable_tta --continue_prediction --disable_progress_bar
        uv run nnUNetv2_evaluate_multitask --raw_dataset "$raw" --predictions "$pred_dir" --split "$split" --output "$metric_file"
        jq -r --arg m "$id" --arg s "$split" --arg c "$checkpoint" --arg f "$metric_file" '
            .tasks.lesion as $l | .tasks.bone as $b
            | [$m, $s, $c, $l.pixel_mean.dice, $l.pixel_mean.sensitivity, $l.pixel_mean.specificity,
               $l.lesionwise_class_matched.lesionwise_f1, $l.lesionwise_class_matched.froc.lesion_localization_fraction,
               $l.lesionwise_class_matched.froc.false_positives_per_case, $b.pixel_mean.dice, $b.pixel_mean.sensitivity, $b.pixel_mean.specificity, $f] | @csv' "$metric_file" >>"$summary_file"
    done
done
column -s, -t "$summary_file" | cut -c1-200
echo "Saved summary: $summary_file"
