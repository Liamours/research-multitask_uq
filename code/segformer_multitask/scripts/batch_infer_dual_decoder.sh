#!/usr/bin/env bash
# Batch inference of the SegFormer dual_decoder best checkpoint on the val and test splits.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/dataset_paths.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/dataset_paths.sh" ] || { echo "Missing general/scripts/dataset_paths.sh" >&2; exit 1; }
. "$d/general/scripts/dataset_paths.sh"

cd "$d/segformer_multitask"

for split in val test; do
    uv run python services/inference-segmentation/batch_infer.py --checkpoint "$WEIGHTS_ROOT/dual_decoder/checkpoints/best.pt" --root-dir "$SEGFORMER_ROOT/bs80k_multitask" --split "$split" --output-dir "$INFERENCES_ROOT/segformer/dual_decoder/$split" --device cuda --height 1024 --width 512
done
