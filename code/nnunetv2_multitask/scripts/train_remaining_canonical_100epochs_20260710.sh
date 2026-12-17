#!/usr/bin/env bash
# Trains the remaining canonical 100-epoch runs (A1/A2/A3 with CBAM, A3 without) one after another; a failed run does not stop the next.
#   train_remaining_canonical_100epochs_20260710.sh [--force]
# Heavy: run it on the GPU machine the project owner allows, not on the laptop.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

force=0
[ "${1:-}" = --force ] && force=1
stamp=$(date +%Y%m%d-%H%M%S)
summary=$TRAINING_LOGS/remaining_canonical_100epochs_$stamp.csv
cd "$NNUNET_REPO" || exit 1
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1

if ((!force)) && pgrep -f nnUNetv2_train | grep -qv "$$"; then
    echo 'Existing nnUNet training process detected. Refusing to start a second runner.'
    pgrep -af nnUNetv2_train
    exit 2
fi
uv run nnUNetv2_train -h >/dev/null 2>&1 || { echo "uv run nnUNetv2_train is not callable from $NNUNET_REPO" >&2; exit 1; }

# name | dataset id | folder | plans name | the 2d folder the plans reuse
runs=(
    'A1_cbam|261|Dataset261_BS80KLesionOnly|nnUNetPlansA1ControlledBatch4CBAM|nnUNetPlansA1Lesion2GB_2d'
    'A2_cbam|260|Dataset260_BS80KLesionBoneMT|nnUNetPlansA2ControlledBatch4CBAM|nnUNetPlansMultiTask2GB_2d'
    'A3_cbam|260|Dataset260_BS80KLesionBoneMT|nnUNetPlansA3ControlledBatch4CBAM|nnUNetPlansMultiTask2GB_2d'
    'A3_non_cbam|260|Dataset260_BS80KLesionBoneMT|nnUNetPlansA3ControlledBatch4|nnUNetPlansMultiTask2GB_2d'
)
echo 'name,status,exit_code,output_folder,stdout_log,stderr_log,finished_at' >"$summary"
add() { echo "$1,$2,$3,\"$4\",\"$5\",\"$6\",$(now_iso)" >>"$summary"; }

for run in "${runs[@]}"; do
    IFS='|' read -r name dataset folder plan reuse <<<"$run"
    out=$(nnunet_result_dir "$folder" "$plan")
    missing=''
    for p in "$nnUNet_preprocessed/$folder/$plan.json" "$nnUNet_preprocessed/$folder/$reuse"; do
        [ -e "$p" ] || { missing=$p; break; }
    done
    if [ -n "$missing" ]; then add "$name" missing_required_path -1 "$out" '' "$missing"; continue; fi
    final_epoch=''
    [ -f "$out/checkpoint_final.pth" ] && final_epoch=$(checkpoint_epoch "$out/checkpoint_final.pth")
    if [ -n "$final_epoch" ] && ((final_epoch >= 100)); then add "$name" skipped_completed 0 "$out" '' ''; continue; fi

    out_log=$TRAINING_LOGS/${name}_$stamp.out.log
    err_log=$TRAINING_LOGS/${name}_$stamp.err.log
    args=(nnUNetv2_train "$dataset" 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p "$plan" -device cuda)
    [ -f "$out/checkpoint_latest.pth" ] && args+=(--c)
    uv run "${args[@]}" >"$out_log" 2>"$err_log"
    code=$?
    if ((code == 0)); then status=completed_or_stopped_cleanly; else status=failed_continue_next; fi
    add "$name" "$status" "$code" "$out" "$out_log" "$err_log"
done
echo "Summary written to $summary"
