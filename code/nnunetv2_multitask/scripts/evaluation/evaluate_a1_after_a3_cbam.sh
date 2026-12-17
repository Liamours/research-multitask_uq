#!/usr/bin/env bash
# Waits for the A2/A3 CBAM evaluation to finish, then evaluates A1 and A1 + CBAM and builds the six-experiment tables.
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

while pgrep -f evaluate_a2_a3_cbam_sequential | grep -qv "$$"; do sleep 30; done

a3_summary=$WORKSPACE/analyses/evaluations/a3_dual_decoder_cbam_100epoch_best_latest/summary.csv
[ -f "$a3_summary" ] || { echo 'A3 + CBAM evaluation did not produce its summary; A1 evaluation was not started.' >&2; exit 1; }

cd "$NNUNET_REPO" || exit 1
"$d/evaluation/evaluate_a1_best_latest.sh" --plan-name nnUNetPlansA1Lesion2GB --evaluation-name a1_lesion_only_100epoch_best_latest --run-prefix A1_lesion_only || { echo 'A1 lesion-only evaluation failed.' >&2; exit 1; }
"$d/evaluation/evaluate_a1_best_latest.sh" --plan-name nnUNetPlansA1ControlledBatch4CBAM --evaluation-name a1_lesion_only_cbam_100epoch_best_latest --run-prefix A1_lesion_only_cbam || { echo 'A1 lesion-only + CBAM evaluation failed.' >&2; exit 1; }
"$d/evaluation/build_six_experiment_tables.sh"
