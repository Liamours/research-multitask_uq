#!/usr/bin/env bash
# Evaluates the A2 + CBAM and A3 + CBAM 100-epoch models one after another.
#   evaluate_a2_a3_cbam_sequential.sh [DEVICE]    (default cuda)
set -uo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/nnunet_runs.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/nnunet_runs.sh" ] || { echo "Missing general/scripts/nnunet_runs.sh" >&2; exit 1; }
. "$d/general/scripts/nnunet_runs.sh"

device=${1:-cuda}
cd "$NNUNET_REPO" || exit 1
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
"$here/evaluate_a2_best_latest.sh" --device "$device" --plan-name nnUNetPlansA2ControlledBatch4CBAM --evaluation-name a2_dual_head_cbam_100epoch_best_latest --run-prefix A2_dual_head_cbam || { echo 'Evaluation failed: A2_dual_head_cbam' >&2; exit 1; }
"$here/evaluate_a3_best_latest.sh" --device "$device" --plan-name nnUNetPlansA3ControlledBatch4CBAM --evaluation-name a3_dual_decoder_cbam_100epoch_best_latest --run-prefix A3_dual_decoder_cbam || { echo 'Evaluation failed: A3_dual_decoder_cbam' >&2; exit 1; }
