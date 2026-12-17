# Helpers of the nnU-Net training launchers: environment, checkpoint check, CSV log, and one resumable training run.
# Source it after dataset_paths.sh is found:
#   d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); while [ ! -f "$d/nnunet_runs.sh" ]; do d=$(dirname "$d"); done; . "$d/nnunet_runs.sh"
# Gives $NNUNET_REPO, $TRAINING_LOGS, the nnUNet_* variables, and the functions below.

. "$(dirname "${BASH_SOURCE[0]}")/dataset_paths.sh"
NNUNET_REPO=$REPOSITORIES/nnunetv2_multitask
TRAINING_LOGS=$NNUNET_REPO/training_logs
mkdir -p "$TRAINING_LOGS"
export nnUNet_raw=$NNUNET_RAW nnUNet_preprocessed=$NNUNET_PREPROCESSED nnUNet_results=$NNUNET_RESULTS

now_iso() { date --iso-8601=seconds; }

# nnunet_result_dir DATASET_FOLDER PLAN [TRAINER]  -> the fold_0 result folder
nnunet_result_dir() {
    echo "$NNUNET_RESULTS/$1/${3:-nnUNetTrainerMultiTask_100epochs}__$2__2d/fold_0"
}

# checkpoint_epoch FILE  -> prints current_epoch, or nothing when the file is missing or unreadable
checkpoint_epoch() {
    [ -f "$1" ] || return 0
    (cd "$NNUNET_REPO" && uv run python -W ignore - "$1" 2>/dev/null <<'EOF'
import sys
import torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(ckpt.get("current_epoch", -1))
EOF
    ) | tail -n 1 | tr -d '[:space:]'
}

# csv_log CSV NAME STARTED ENDED EXIT_CODE STATUS COMMAND  (columns of the run logs: run_name,started_at,ended_at,exit_code,status,command)
csv_log() {
    local command=${7//\"/\"\"}
    echo "$2,$3,$4,$5,$6,\"$command\"" >>"$1"
}
csv_header() { echo 'run_name,started_at,ended_at,exit_code,status,command' >"$1"; }

# nnunet_train_run CSV NAME DATASET_ID PLAN RESULT_DIR [TRAINER]
# Trains one fold-0 2d model. A finished run (checkpoint_final at epoch 100) is skipped; a run with checkpoint_latest continues. Returns the exit code.
nnunet_train_run() {
    local csv=$1 name=$2 dataset=$3 plan=$4 result_dir=$5 trainer=${6:-nnUNetTrainerMultiTask_100epochs}
    local base="uv run nnUNetv2_train $dataset 2d 0 -tr $trainer -p $plan -device cuda" command status=ran_fresh started code t
    command=$base
    if [ -f "$result_dir/checkpoint_final.pth" ] && [ "$(checkpoint_epoch "$result_dir/checkpoint_final.pth")" = 100 ]; then
        t=$(now_iso)
        csv_log "$csv" "$name" "$t" "$t" 0 skipped_completed "$base --c"
        return 0
    fi
    if [ -f "$result_dir/checkpoint_latest.pth" ]; then command="$base --c"; status=continued; fi
    started=$(now_iso)
    (cd "$NNUNET_REPO" && eval "$command")
    code=$?
    csv_log "$csv" "$name" "$started" "$(now_iso)" "$code" "$status" "$command"
    return "$code"
}
