#!/usr/bin/env bash
# Five-fold training for the nnU-Net multi-task-decoder model.
#
# Trains folds 0 to 4 one at a time. The chain stops at the first fold that fails, so a broken configuration costs one fold rather than a whole night.
# Results land under the nnUNetPlansA3CV5Fold plans name, a copy of nnUNetPlansA3ControlledBatch4 with a different name, which keeps the
# already-trained single-fold model from being overwritten.
# Restartable: a fold with a final checkpoint is skipped; a fold with only a latest checkpoint is resumed with nnU-Net's --c flag.
# Meant to be started detached from any session: see start_cv_training.sh.
# Heavy: run it on the GPU machine the project owner allows, not on the laptop.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/dataset_paths.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/dataset_paths.sh" ] || { echo "Missing general/scripts/dataset_paths.sh" >&2; exit 1; }
. "$d/general/scripts/dataset_paths.sh"

python=$REPOSITORIES/experiments/.venv/bin/python
log_dir=$ANALYSES_ROOT/evaluations/cross_validation/training_logs
results=$NNUNET_RESULTS/Dataset260_BS80KLesionBoneMT/nnUNetTrainerMultiTask_100epochs__nnUNetPlansA3CV5Fold__2d
min_free_mem_gb=${MIN_FREE_MEM_GB:-8}   # the Windows run waited for 16.2 GB of free commit charge; Linux has no such measure, so this is free RAM

export nnUNet_raw=$NNUNET_RAW nnUNet_preprocessed=$NNUNET_PREPROCESSED nnUNet_results=$NNUNET_RESULTS
# Six augmentation workers rather than nnU-Net's default for a 16-thread machine: the default spawned 18 workers holding about 4.2 GB.
export nnUNet_n_proc_DA=6

mkdir -p "$log_dir"
status=$log_dir/status.txt
write_status() { local line; line="$(date '+%Y-%m-%d %H:%M:%S')  $*"; echo "$line" >>"$status"; echo "$line"; }
free_mem_gb() { awk '/^MemAvailable:/ { printf "%.2f", $2 / 1048576 }' /proc/meminfo; }

write_status "launcher started, pid $$"

for fold in 0 1 2 3 4; do
    fold_dir=$results/fold_$fold
    if [ -f "$fold_dir/checkpoint_final.pth" ]; then write_status "fold $fold already finished, skipping"; continue; fi

    free=$(df -BG --output=avail "$WORKSPACE" | tail -1 | tr -dc '0-9')
    if ((free < 4)); then write_status "ABORT: only $free GB disk free, refusing to start fold $fold"; exit 2; fi

    # Wait for free memory, bounded to 90 minutes: idling the GPU indefinitely is worse than starting tight, and other jobs are finite.
    waited=0
    while ((waited < 5400)); do
        mem=$(free_mem_gb)
        if awk -v m="$mem" -v need="$min_free_mem_gb" 'BEGIN { exit !(m >= need) }'; then break; fi
        if ((waited % 300 == 0)); then write_status "fold $fold waiting for memory: $mem GB free, need $min_free_mem_gb"; fi
        sleep 60
        waited=$((waited + 60))
    done
    if ((waited >= 5400)); then write_status "fold $fold proceeding after a 90 minute wait despite low headroom"; fi

    args=(-m nnunetv2.run.run_training 260 2d "$fold" -tr nnUNetTrainerMultiTask_100epochs -p nnUNetPlansA3CV5Fold)
    if [ -f "$fold_dir/checkpoint_latest.pth" ]; then
        args+=(--c)
        write_status "fold $fold resuming from checkpoint_latest.pth, $free GB disk free"
    else
        write_status "fold $fold starting fresh, $free GB disk free"
    fi

    "$python" "${args[@]}" 2>&1 | tee -a "$log_dir/fold_$fold.log"
    code=${PIPESTATUS[0]}
    if ((code != 0)); then write_status "FAILED: fold $fold exited with code $code; stopping the chain"; exit "$code"; fi
    write_status "fold $fold finished"
done
write_status 'all five folds finished'
