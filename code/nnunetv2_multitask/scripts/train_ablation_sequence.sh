#!/usr/bin/env bash
# Sequential nnU-Net ablation training: A1 lesion only, A2 dual head, A3 dual decoder, each with up to N attempts; a failed run is skipped, not fatal.
#   train_ablation_sequence.sh --epochs 100|50 [--force] [--max-attempts N] [--preflight-only] [--restart-partial]
# 100 epochs: also rewrites the fixed split file from split_seed42.csv, and promotes checkpoint_best to checkpoint_latest when it is further along.
# 50 epochs:  --restart-partial trains from scratch even when a checkpoint_latest exists.
# The two wrappers train_ablation_sequence_100epochs.sh and train_ablation_sequence_50epochs.sh call this with --epochs.
# Heavy: run it on the GPU machine the project owner allows, not on the laptop.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

epochs='' force=0 max_attempts=2 preflight_only=0 restart_partial=0
while (($#)); do
    case $1 in
        --epochs) shift; epochs=${1:?} ;;
        --force) force=1 ;;
        --max-attempts) shift; max_attempts=${1:?} ;;
        --preflight-only) preflight_only=1 ;;
        --restart-partial) restart_partial=1 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
case $epochs in 100 | 50) ;; *) echo '--epochs must be 100 or 50' >&2; exit 2 ;; esac
trainer=nnUNetTrainerMultiTask_${epochs}epochs
summary=$TRAINING_LOGS/ablation_sequence_${epochs}epochs_$(date +%Y%m%d-%H%M%S).csv
cd "$NNUNET_REPO" || exit 1

# One thread per library keeps the laptop stable and avoids RAM pressure.
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1

if ((!force)) && pgrep -af nnUNetv2_train | grep -v "$$" >/dev/null; then
    echo 'Existing nnUNet training process detected. Stop it first, or rerun with --force.'
    pgrep -af nnUNetv2_train
    exit 2
fi

# name | folder | dataset id | plans name
runs=(
    'A1_lesion_only_single_task|Dataset261_BS80KLesionOnly|261|nnUNetPlansA1Lesion2GB'
    'A2_multitask_dual_head|Dataset260_BS80KLesionBoneMT|260|nnUNetPlansMultiTask2GB'
    'A3_multitask_dual_decoder|Dataset260_BS80KLesionBoneMT|260|nnUNetPlansMultiTaskDualDecoder'
)

echo 'name,status,attempts,exit_code,stdout,stderr,output_folder,finished_at' >"$summary"
add_summary() { # NAME STATUS ATTEMPTS EXIT STDOUT STDERR OUTPUT_FOLDER
    echo "$1,$2,$3,$4,\"$5\",\"${6//\"/\"\"}\",\"$7\",$(now_iso)" >>"$summary"
}

repair_fixed_split() { # NAME SPLIT_CSV SPLIT_JSON
    python3 - "$1" "$2" "$3" <<'EOF'
import csv, json, os, sys
name, split_csv, split_json = sys.argv[1:4]
if not os.path.isfile(split_csv):
    sys.exit(f"Missing split CSV for {name}: {split_csv}")
rows = list(csv.DictReader(open(split_csv, encoding="utf-8-sig")))
ids = {s: sorted(r["case_id"] for r in rows if r["split"] == s) for s in ("train", "val", "test")}
if (len(ids["train"]), len(ids["val"]), len(ids["test"])) != (2340, 292, 293):
    sys.exit(f"Unexpected split counts for {name}: train={len(ids['train'])}, val={len(ids['val'])}, test={len(ids['test'])}")
tmp = split_json + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump([{"train": ids["train"], "val": ids["val"]}], f, indent=2)
os.replace(tmp, split_json)
parsed = json.load(open(split_json, encoding="utf-8"))
assert isinstance(parsed, list) and len(parsed) == 1 and len(parsed[0]["train"]) == 2340 and len(parsed[0]["val"]) == 292, "split JSON validation failed"
EOF
}

promote_best_for_continue() { # OUTPUT_FOLDER
    local latest=$1/checkpoint_latest.pth best=$1/checkpoint_best.pth best_epoch latest_epoch backup
    [ -f "$best" ] || return 0
    best_epoch=$(checkpoint_epoch "$best")
    latest_epoch=$(checkpoint_epoch "$latest")
    if [ ! -f "$latest" ] || { [ -n "$best_epoch" ] && [ -n "$latest_epoch" ] && ((best_epoch > latest_epoch)); }; then
        if [ -f "$latest" ]; then
            backup=$1/checkpoint_latest.before_promote_$(date +%Y%m%d-%H%M%S).pth
            mv "$latest" "$backup"
            echo "Backed up stale latest checkpoint: $backup"
        fi
        cp "$best" "$latest"
        echo "Promoted checkpoint_best epoch $best_epoch to checkpoint_latest for continuation."
    fi
}

is_complete() { # OUTPUT_FOLDER  (final checkpoint exists, and for 100 epochs its epoch is >= 100)
    [ -f "$1/checkpoint_final.pth" ] || return 1
    ((epochs == 50)) && return 0
    local e
    e=$(checkpoint_epoch "$1/checkpoint_final.pth")
    [ -n "$e" ] && ((e >= 100))
}

for run in "${runs[@]}"; do
    IFS='|' read -r name folder dataset plan <<<"$run"
    out=$(nnunet_result_dir "$folder" "$plan" "$trainer")
    if is_complete "$out"; then
        echo "SKIP completed: $name"
        add_summary "$name" skipped_completed 0 0 '' '' "$out"
        continue
    fi

    # Preflight: required files, a callable nnUNetv2_train, and for 100 epochs the fixed split.
    missing=''
    for p in "$nnUNet_raw/$folder/dataset.json" "$nnUNet_preprocessed/$folder/dataset.json" "$nnUNet_preprocessed/$folder/$plan.json" "$nnUNet_preprocessed/$folder/${plan}_2d"; do
        [ -e "$p" ] || { missing="Missing required path for $name: $p"; break; }
    done
    if [ -z "$missing" ] && ! uv run nnUNetv2_train -h >/dev/null 2>&1; then missing="uv run nnUNetv2_train is not callable from $NNUNET_REPO"; fi
    if [ -z "$missing" ] && ((epochs == 100)); then
        missing=$(repair_fixed_split "$name" "$nnUNet_raw/$folder/split_seed42.csv" "$nnUNet_preprocessed/$folder/splits_final.json" 2>&1) || true
    fi
    if [ -n "$missing" ]; then
        echo "PREFLIGHT FAILED: $name"
        echo "$missing"
        add_summary "$name" preflight_failed 0 -1 '' "$missing" "$out"
        continue
    fi
    if ((preflight_only)); then
        echo "PREFLIGHT OK: $name"
        add_summary "$name" preflight_ok 0 0 '' '' "$out"
        continue
    fi
    if ((epochs == 100)); then promote_best_for_continue "$out"; fi

    attempt=0 completed=0 last_code='' last_out='' last_err=''
    while ((!completed && attempt < max_attempts)); do
        attempt=$((attempt + 1))
        stamp=$(date +%Y%m%d-%H%M%S)
        last_out=$TRAINING_LOGS/${name}_${epochs}epochs_attempt${attempt}_$stamp.out.log
        last_err=$TRAINING_LOGS/${name}_${epochs}epochs_attempt${attempt}_$stamp.err.log
        args=(nnUNetv2_train "$dataset" 2d 0 -tr "$trainer" -p "$plan" -device cuda)
        if [ -f "$out/checkpoint_latest.pth" ] && ((!restart_partial)); then args+=(--c); fi
        echo "Starting $name, attempt $attempt/$max_attempts"
        echo "command: uv run ${args[*]}"
        echo "stdout: $last_out"
        echo "stderr: $last_err"
        uv run "${args[@]}" >"$last_out" 2>"$last_err"
        last_code=$?
        if ((last_code == 0)) && is_complete "$out"; then
            echo "Finished $name"
            completed=1
            break
        fi
        echo "FAILED: $name, attempt $attempt/$max_attempts, exit=$last_code"
        echo 'stderr tail:'; tail -n 80 "$last_err"
        echo 'stdout tail:'; tail -n 80 "$last_out"
        echo 'Continuing retry/next run policy.'
    done
    if ((completed)); then status=completed; else status=failed_skipped; echo "SKIPPING to next experiment after failed attempts: $name"; fi
    add_summary "$name" "$status" "$attempt" "$last_code" "$last_out" "$last_err" "$out"
done

echo "Sequential ${epochs}-epoch ablation runner finished. Summary: $summary"
