#!/usr/bin/env bash
# Trains the three single-task models: nnU-Net plain, nnU-Net with CBAM, and SegFormer. Resumable: a finished run is skipped and an
# unfinished nnU-Net run continues from its latest checkpoint. Every step is logged to a CSV in nnunetv2_multitask/training_logs/.
# Heavy: run it on the GPU machine the project owner allows, not on the laptop.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/dataset_paths.sh"

nnunet_repo=$REPOSITORIES/nnunetv2_multitask
segformer_repo=$REPOSITORIES/segformer_multitask
log_dir=$nnunet_repo/training_logs
mkdir -p "$log_dir"
csv=$log_dir/single_task_trio_20260825.csv
echo 'run_name,started_at,ended_at,exit_code,status,command' >"$csv"

now() { date --iso-8601=seconds; }
write_run_log() { # NAME STARTED ENDED EXIT_CODE STATUS COMMAND
    local escaped=${6//\"/\"\"}
    echo "$1,$2,$3,$4,$5,\"$escaped\"" >>"$csv"
}
get_checkpoint_epoch() {
    uv run python - "$1" <<'EOF'
import sys
import torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(ckpt.get("current_epoch", -1))
EOF
}

# --- nnU-Net side ---
cd "$nnunet_repo" || exit 1
export nnUNet_raw=$NNUNET_RAW
export nnUNet_preprocessed=$NNUNET_PREPROCESSED
export nnUNet_results=$NNUNET_RESULTS
# Twelve augmentation workers exhaust host memory while reading Blosc2 arrays on a 16 GiB machine
# (same constraint as in train_a2_a3_cbam_sequential). Applies to the preprocessing and to every training run's data loader.
export nnUNet_n_proc_DA=2

# 1. The CBAM plan's plans JSON already exists but its cached preprocessed 2D arrays do not: preprocess just that plan.
cbam_preprocessed=$NNUNET_PREPROCESSED/Dataset261_BS80KLesionOnly/nnUNetPlansA1ControlledBatch4CBAM_2d
if [ ! -e "$cbam_preprocessed" ]; then
    started=$(now)
    command='uv run nnUNetv2_preprocess -d 261 -plans_name nnUNetPlansA1ControlledBatch4CBAM -c 2d -np 2'
    eval "$command"
    code=$?
    if ((code == 0)); then status=ran_fresh; else status=failed; fi
    write_run_log preprocess_nnunetcbam_single "$started" "$(now)" "$code" "$status" "$command"
    ((code == 0)) || { echo 'CBAM preprocessing failed.' >&2; exit 1; }
else
    t=$(now)
    write_run_log preprocess_nnunetcbam_single "$t" "$t" 0 skipped_present n/a
fi

# 2/3. nnU-Net single-task runs, plain then CBAM; the result directories are the ones src/wbbs_lguq/integrations/nnunet_wbbs.py expects.
names=(nnunet_single nnunetcbam_single)
plans=(nnUNetPlansA1Lesion2GB nnUNetPlansA1ControlledBatch4CBAM)
for i in 0 1; do
    result_dir=$NNUNET_RESULTS/Dataset261_BS80KLesionOnly/nnUNetTrainerMultiTask_100epochs__${plans[i]}__2d/fold_0
    base="uv run nnUNetv2_train 261 2d 0 -tr nnUNetTrainerMultiTask_100epochs -p ${plans[i]} -device cuda"
    command=$base
    status=ran_fresh
    if [ -f "$result_dir/checkpoint_final.pth" ] && [ "$(get_checkpoint_epoch "$result_dir/checkpoint_final.pth" | tr -d '[:space:]')" = 100 ]; then
        t=$(now)
        write_run_log "${names[i]}" "$t" "$t" 0 skipped_completed "$base --c"
        continue
    fi
    if [ -f "$result_dir/checkpoint_latest.pth" ]; then command="$base --c"; status=continued; fi
    started=$(now)
    eval "$command"
    code=$?
    write_run_log "${names[i]}" "$started" "$(now)" "$code" "$status" "$command"
    ((code == 0)) || { echo "nnU-Net run failed: ${names[i]}" >&2; exit 1; }
done

# --- SegFormer side ---
cd "$segformer_repo" || exit 1
if [ -f "$WEIGHTS_ROOT/single_task/checkpoints/best.pt" ]; then
    t=$(now)
    write_run_log segformer_single "$t" "$t" 0 skipped_completed n/a
else
    started=$(now)
    command='uv run segformer-multitask-train --config configs/folder_single_task.json'
    eval "$command"
    code=$?
    if ((code == 0)); then status=ran_fresh; else status=failed; fi
    write_run_log segformer_single "$started" "$(now)" "$code" "$status" "$command"
    ((code == 0)) || { echo 'SegFormer single-task run failed.' >&2; exit 1; }
fi

echo 'All three single-task runs complete: nnunet_single, nnunetcbam_single, segformer_single.'
