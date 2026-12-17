#!/usr/bin/env bash
# Trains the SegFormer dual_decoder model, evaluates its best checkpoint on val and test, and runs one example inference.
set -euo pipefail
d=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
while [ ! -f "$d/general/scripts/dataset_paths.sh" ] && [ "$d" != "/" ]; do d=$(dirname "$d"); done
[ -f "$d/general/scripts/dataset_paths.sh" ] || { echo "Missing general/scripts/dataset_paths.sh" >&2; exit 1; }
. "$d/general/scripts/dataset_paths.sh"

cd "$d/segformer_multitask"

uv run segformer-multitask-train --config configs/folder_dual_decoder.json

uv run segformer-multitask-evaluate --checkpoint "$WEIGHTS_ROOT/dual_decoder/checkpoints/best.pt" --split val --output "$WEIGHTS_ROOT/dual_decoder/eval_val.json"
uv run segformer-multitask-evaluate --checkpoint "$WEIGHTS_ROOT/dual_decoder/checkpoints/best.pt" --split test --output "$WEIGHTS_ROOT/dual_decoder/eval_test.json"

uv run python services/inference-segmentation/main.py --checkpoint "$WEIGHTS_ROOT/dual_decoder/checkpoints/best.pt" --anterior "$SEGFORMER_ROOT/bs80k_multitask/images/bs80k_0007_0000.png" --posterior "$SEGFORMER_ROOT/bs80k_multitask/images/bs80k_0007_0001.png" --output-dir "$INFERENCES_ROOT/segformer/dual_decoder/bs80k_0007" --device cuda --height 1024 --width 512
