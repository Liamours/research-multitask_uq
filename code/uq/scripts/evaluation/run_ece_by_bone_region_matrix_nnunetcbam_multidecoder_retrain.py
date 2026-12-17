"""ECE by bone region for the retrained nnU-Net + CBAM multi-task-decoder checkpoint
(`nnunetcbam_multidecoder`), both views, both classes.

Companion to `run_ece_by_bone_region_matrix.py`, not an edit to it. That script rebuilds one shared
CSV/MD covering all six models from scratch every run; this writes a suffixed sibling instead of
opening the canonical file at all. Reuses `run_combo` unchanged, so the per-case computation is
identical to what produced the canonical matrix.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

# Import order matters: see run_full_lguq_matrix_nnunetcbam_multidecoder_retrain.py's comment. `run_combo` in the
# imported module binds `get_wbbs_model_spec` from `nnunet_wbbs` at that module's own import time, so
# the patch has to be in place before that import executes.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ece_by_bone_region_matrix import run_combo  # noqa: E402

from wbbs_lguq.paths import EVALUATIONS  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "ece_calibration"
MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for view in VIEWS:
        for lesion_target in LESION_TARGETS:
            log.info(f"=== {MODEL_NAME}/{view}/{lesion_target} ===")
            rows = run_combo(MODEL_NAME, view, lesion_target, device)
            all_rows.extend(rows)
            if rows:
                worst = max(rows, key=lambda r: r["ece"])
                best = min(rows, key=lambda r: r["ece"])
                log.info(f"  best={best['region_name']} ({best['ece']:.4f}), "
                        f"worst={worst['region_name']} ({worst['ece']:.4f})")

    csv_path = OUTPUT_ROOT / f"ece_by_bone_region_matrix_{MODEL_NAME}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
