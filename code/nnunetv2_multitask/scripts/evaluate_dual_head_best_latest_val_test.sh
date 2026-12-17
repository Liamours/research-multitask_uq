#!/usr/bin/env bash
# Predicts the A2 dual-head model with its best and final checkpoints, then evaluates the val and test splits.
#   evaluate_dual_head_best_latest_val_test.sh [DEVICE]    (default cuda)
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

device=${1:-cuda}
raw=$NNUNET_RAW/Dataset260_BS80KLesionBoneMT
eval_root=$WORKSPACE/analyses/evaluations/dual_head
cd "$NNUNET_REPO"
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for pair in best:checkpoint_best.pth latest:checkpoint_final.pth; do
    name=${pair%%:*} checkpoint=${pair#*:}
    pred_dir=$eval_root/$name/predictions
    mkdir -p "$pred_dir"
    uv run nnUNetv2_predict -i "$raw/imagesTr" -o "$pred_dir" -d 260 -c 2d -tr nnUNetTrainerMultiTask_100epochs -p nnUNetPlansMultiTask2GB \
        -f 0 -chk "$checkpoint" -device "$device" -npp 1 -nps 1 --disable_progress_bar
    for split in val test; do
        uv run nnUNetv2_evaluate_multitask --raw_dataset "$raw" --predictions "$pred_dir" --split "$split" --output "$eval_root/$name/metrics_$split.json"
    done
done
