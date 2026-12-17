"""Segmentation metrics for the retrained nnU-Net + CBAM multi-task-decoder checkpoint
(`nnunetcbam_multidecoder`), both views, test split.

Companion to `run_segmentation_metrics_matrix.py`, not an edit to it. That script's own CSV
(`per_case_test_nnunet.csv`) backs the primary results table; this script never opens it, in either
mode, so it cannot be affected by anything here. See `scripts/_retrained_a3_cbam.py` for why the
retrained checkpoint gets its own name rather than a tenth row in the nine-model registry, and
`context/experiments/retraining-and-variance-bridge.md` for why any comparison against the original
`a3_dual_decoder_cbam` has to be stated as "seed and framework change," not "seed change": the retrain
ran on different hardware and a different torch build than the nine already-reported models.

Reuses `evaluate_model_view` from the original script unchanged, so the per-case computation is
identical to what produced the primary table; only the model name and the output path differ.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_segmentation_metrics_matrix import (  # noqa: E402
    FIELDNAMES, GROUND_TRUTH_DATASET, NNUNET_RAW_ROOT, VIEWS, evaluate_model_view, split_case_ids,
)

from wbbs_lguq.paths import EVALUATIONS, SCRIPTS  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

sys.path.insert(0, str(SCRIPTS))
import _retrained_a3_cbam  # noqa: E402,F401  (side effect: patches the nnU-Net registry)

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "segmentation_metrics_matrix"
MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
SPLIT = "test"


def main() -> None:
    runlog.configure(__file__)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case_ids = split_case_ids(SPLIT)
    csv_path = OUTPUT_ROOT / f"per_case_{SPLIT}_nnunet_{MODEL_NAME}.csv"
    log.info(f"1 model x {len(VIEWS)} views x {len(case_ids)} {SPLIT} cases -> {csv_path}")

    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for view in VIEWS:
            log.info(f"=== nnunet/{MODEL_NAME}/{view} ===")
            evaluate_model_view("nnunet", MODEL_NAME, view, SPLIT, case_ids, device, writer,
                               csv_handle)

    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
