#!/usr/bin/env bash
# Predicts and evaluates the 50-epoch A1/A2/A3 ablation models on val and test, then runs the Cochran Q and Wilcoxon statistics.
#   evaluate_ablation_metrics_and_stats.sh [DEVICE] [CHECKPOINT]    (defaults: cuda, checkpoint_best.pth)
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

device=${1:-cuda}
checkpoint=${2:-checkpoint_best.pth}
eval_root=$WORKSPACE/analyses/evaluations/ablation
raw_a1=$NNUNET_RAW/Dataset261_BS80KLesionOnly
raw_mt=$NNUNET_RAW/Dataset260_BS80KLesionBoneMT
cd "$NNUNET_REPO"
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# name | dataset | raw | trainer | plans | evaluator
runs=(
    "A1_lesion_only|261|$raw_a1|nnUNetTrainer_50epochs|nnUNetPlansA1Lesion2GB|nnUNetv2_evaluate_lesion_only"
    "A2_dual_head|260|$raw_mt|nnUNetTrainerMultiTask_50epochs|nnUNetPlansMultiTask2GB|nnUNetv2_evaluate_multitask"
    "A3_dual_decoder|260|$raw_mt|nnUNetTrainerMultiTask_50epochs|nnUNetPlansMultiTaskDualDecoder|nnUNetv2_evaluate_multitask"
)
for run in "${runs[@]}"; do
    IFS='|' read -r name dataset raw trainer plans evaluator <<<"$run"
    pred_dir=$eval_root/$name/$checkpoint/predictions
    mkdir -p "$pred_dir"
    uv run nnUNetv2_predict -i "$raw/imagesTr" -o "$pred_dir" -d "$dataset" -c 2d -tr "$trainer" -p "$plans" -f 0 -chk "$checkpoint" \
        -device "$device" -npp 1 -nps 1 --disable_progress_bar
    for split in val test; do
        uv run "$evaluator" --raw_dataset "$raw" --predictions "$pred_dir" --split "$split" --output "$eval_root/$name/$checkpoint/metrics_$split.json"
    done
done

for split in val test; do
    stats_dir=$eval_root/statistics/$checkpoint/$split
    mkdir -p "$stats_dir"
    m() { echo "$eval_root/$1/$checkpoint/metrics_$split.json"; }
    for label in benign malignant; do
        uv run nnUNetv2_statistical_tests_multitask --test cochran_q --model "A1=$(m A1_lesion_only)" --model "A2=$(m A2_dual_head)" --model "A3=$(m A3_dual_decoder)" \
            --task lesion --label_name "$label" --binary_field binary_all_gt_detected --output "$stats_dir/cochran_q_lesion_$label.json"
        uv run nnUNetv2_statistical_tests_multitask --test wilcoxon --model "A1=$(m A1_lesion_only)" --model "A2=$(m A2_dual_head)" --model_a A1 --model_b A2 \
            --task lesion --label_name "$label" --metric dice --output "$stats_dir/wilcoxon_A1_A2_lesion_${label}_dice.json"
        uv run nnUNetv2_statistical_tests_multitask --test wilcoxon --model "A2=$(m A2_dual_head)" --model "A3=$(m A3_dual_decoder)" --model_a A2 --model_b A3 \
            --task lesion --label_name "$label" --metric dice --output "$stats_dir/wilcoxon_A2_A3_lesion_${label}_dice.json"
    done
    for n in $(seq 1 12); do
        uv run nnUNetv2_statistical_tests_multitask --test wilcoxon --model "A2=$(m A2_dual_head)" --model "A3=$(m A3_dual_decoder)" --model_a A2 --model_b A3 \
            --task bone --label_name "label_$n" --metric dice --output "$stats_dir/wilcoxon_A2_A3_bone_label_${n}_dice.json"
    done
done
