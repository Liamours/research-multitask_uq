#!/usr/bin/env bash
# Predicts one 100-epoch model with its best and final checkpoints on val and test, evaluates both, and writes summary.csv.
#   evaluate_best_latest.sh --model a1|a2|a3 [--device cuda] [--plan-name NAME] [--evaluation-name NAME] [--run-prefix NAME]
# The three wrappers evaluate_a1_best_latest.sh, evaluate_a2_best_latest.sh and evaluate_a3_best_latest.sh set the defaults of each model.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

model='' device=cuda plan='' evaluation='' prefix=''
while (( $# )); do
    case $1 in
        --model) shift; model=${1:?} ;;
        --device) shift; device=${1:?} ;;
        --plan-name) shift; plan=${1:?} ;;
        --evaluation-name) shift; evaluation=${1:?} ;;
        --run-prefix) shift; prefix=${1:?} ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
case $model in
    a1) dataset=261 folder=Dataset261_BS80KLesionOnly plan=${plan:-nnUNetPlansA1Lesion2GB} evaluation=${evaluation:-a1_lesion_only_100epoch_best_latest} prefix=${prefix:-A1_lesion_only} ;;
    a2) dataset=260 folder=Dataset260_BS80KLesionBoneMT plan=${plan:-nnUNetPlansMultiTask2GB} evaluation=${evaluation:-a2_dual_head_100epoch_best_latest} prefix=${prefix:-A2_dual_head} ;;
    a3) dataset=260 folder=Dataset260_BS80KLesionBoneMT plan=${plan:-nnUNetPlansA3ControlledBatch4} evaluation=${evaluation:-a3_dual_decoder_100epoch_best_latest} prefix=${prefix:-A3_dual_decoder} ;;
    *) echo '--model must be a1, a2 or a3' >&2; exit 2 ;;
esac

raw=$NNUNET_RAW/$folder
eval_root=$WORKSPACE/analyses/evaluations/$evaluation
input_root=$eval_root/inputs
summary_file=$eval_root/summary.csv
cd "$NNUNET_REPO"
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$eval_root"

# Hard-link the images of each split into a fresh input folder.
for split in val test; do
    rm -rf "$input_root/$split"
    mkdir -p "$input_root/$split"
    while IFS= read -r case_id; do
        for channel in 0000 0001; do ln "$raw/imagesTr/${case_id}_$channel.png" "$input_root/$split/${case_id}_$channel.png"; done
    done < <(python3 - "$raw/split_seed42.csv" "$split" <<'PY'
import csv, sys
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    if row["split"] == sys.argv[2]:
        print(row["case_id"])
PY
)
done

header='model,split,checkpoint,lesion_dice,lesion_benign_dice,lesion_malignant_dice,lesion_sensitivity,lesion_specificity,lesionwise_f1,lesion_froc_llf,lesion_froc_fp_per_case'
bone_cols=''
if [ "$model" != a1 ]; then header+=',bone_dice,bone_sensitivity,bone_specificity'; bone_cols='yes'; fi
echo "$header,metrics_file" >"$summary_file"

for pair in "${prefix}_best:checkpoint_best.pth" "${prefix}_latest:checkpoint_final.pth"; do
    id=${pair%%:*} checkpoint=${pair#*:}
    for split in val test; do
        pred_dir=$eval_root/$id/$split/predictions
        metric_file=$eval_root/$id/$split/metrics.json
        rm -rf "$pred_dir"
        mkdir -p "$pred_dir"
        uv run nnUNetv2_predict -i "$input_root/$split" -o "$pred_dir" -d "$dataset" -c 2d -tr nnUNetTrainerMultiTask_100epochs -p "$plan" -f 0 \
            -chk "$checkpoint" -device "$device" -npp 1 -nps 1 --disable_tta --disable_progress_bar
        uv run nnUNetv2_evaluate_multitask --raw_dataset "$raw" --predictions "$pred_dir" --split "$split" --output "$metric_file"
        jq -r --arg m "$id" --arg s "$split" --arg c "$checkpoint" --arg f "$metric_file" --arg bone "$bone_cols" '
            .tasks.lesion as $l | (.tasks.bone // {}) as $b
            | [$m, $s, $c, $l.pixel_mean.dice, $l.by_label.benign.dice, $l.by_label.malignant.dice, $l.pixel_mean.sensitivity, $l.pixel_mean.specificity,
               $l.lesionwise_class_matched.lesionwise_f1, $l.lesionwise_class_matched.froc.lesion_localization_fraction,
               $l.lesionwise_class_matched.froc.false_positives_per_case]
              + (if $bone == "yes" then [$b.pixel_mean.dice, $b.pixel_mean.sensitivity, $b.pixel_mean.specificity] else [] end)
              + [$f] | @csv' "$metric_file" >>"$summary_file"
    done
done
column -s, -t "$summary_file" | cut -c1-220
echo "Saved summary: $summary_file"
