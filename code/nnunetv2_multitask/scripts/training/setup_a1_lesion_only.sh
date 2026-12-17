#!/usr/bin/env bash
# Checks that the A1 (lesion only, Dataset261) data, plans and splits are in place before training.
#   setup_a1_lesion_only.sh [--skip-entrypoint-check]
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

skip_entrypoint=0
[ "${1:-}" = --skip-entrypoint-check ] && skip_entrypoint=1
fail() { echo "$*" >&2; exit 1; }

dataset_id=261
dataset_name=Dataset261_BS80KLesionOnly
plans_name=nnUNetPlansA1Lesion2GB
cd "$NNUNET_REPO" || exit 1
export nnUNet_n_proc_DA=1 nnUNet_def_n_proc=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

raw=$nnUNet_raw/$dataset_name
pre=$nnUNet_preprocessed/$dataset_name
dataset_json=$raw/dataset.json
need() { [ -e "$1" ] || fail "Missing $2: $1"; }
need "$raw" 'raw Dataset261 folder'
need "$dataset_json" 'Dataset261 dataset.json'
need "$raw/imagesTr" 'Dataset261 imagesTr'
need "$raw/labelsTr" 'Dataset261 labelsTr'
need "$pre" 'preprocessed Dataset261 folder'
need "$pre/$plans_name.json" 'A1 plans file'
need "$pre/${plans_name}_2d" 'A1 preprocessed 2d data folder'
need "$pre/splits_final.json" 'A1 splits_final.json'

jq -e '(.channel_names | keys | length) == 2 and .channel_names["0"] == "anterior" and .channel_names["1"] == "posterior"' "$dataset_json" >/dev/null ||
    fail "Dataset261 must be paired-patient input with channel_names {'0':'anterior','1':'posterior'}."
jq -e '.multitask.case_unit == "paired_anterior_posterior"' "$dataset_json" >/dev/null || fail 'Dataset261 must use paired_anterior_posterior case semantics.'
jq -e '(.multitask.tasks | keys) == ["lesion"]' "$dataset_json" >/dev/null || fail 'Dataset261 must define exactly one task: lesion.'
jq -e '.multitask.tasks.lesion.labels | .background == 0 and .benign == 1 and .malignant == 2' "$dataset_json" >/dev/null ||
    fail 'Dataset261 lesion labels must be background=0, benign=1, malignant=2.'

num_training=$(jq -r .numTraining "$dataset_json")
images=$(find "$raw/imagesTr" -maxdepth 1 -name '*.png' | wc -l)
labels=$(find "$raw/labelsTr/lesion" -maxdepth 1 -name '*.png' | wc -l)
((images == num_training * 2)) || fail "imagesTr count $images does not equal paired case count x 2: $((num_training * 2))."
((labels == num_training * 2)) || fail "lesion label count $labels does not equal paired case count x 2: $((num_training * 2))."

bad=$(find "$raw/imagesTr" -maxdepth 1 -name '*.png' -printf '%f\n' | grep -Ev '^bs80k_[0-9]{4}_000[01]\.png$' | head -n 1)
[ -z "$bad" ] || fail "A1 image names must be bs80k_####_0000.png and bs80k_####_0001.png. Example bad file: $bad"

missing=0 first=''
while IFS= read -r name; do
    if [ ! -f "$raw/labelsTr/lesion/$name" ]; then missing=$((missing + 1)); [ -n "$first" ] || first=$raw/labelsTr/lesion/$name; fi
done < <(find "$raw/imagesTr" -maxdepth 1 -name '*.png' -printf '%f\n')
((missing == 0)) || fail "Missing labels for $missing A1 images. First missing: $first"

if ((!skip_entrypoint)); then
    uv run nnUNetv2_train -h >/dev/null 2>&1 || fail 'uv run nnUNetv2_train is not available in this repository environment.'
fi

echo 'A1 setup is ready.'
echo "Dataset: $raw"
echo "Preprocessed: $pre"
echo "Cases/images/lesion labels: $num_training / $images / $labels"
echo "Plans: $pre/$plans_name.json"
echo
echo 'Train later with:'
echo "cd $NNUNET_REPO"
echo "export nnUNet_raw='$nnUNet_raw' nnUNet_preprocessed='$nnUNet_preprocessed' nnUNet_results='$nnUNet_results'"
echo "uv run nnUNetv2_train $dataset_id 2d 0 -tr nnUNetTrainerMultiTask_50epochs -p $plans_name -device cuda"
