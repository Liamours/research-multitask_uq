"""Lesion-induced bone-region island/hole check for the retrained `nnunetcbam_multidecoder`
checkpoint, both views, both lesion targets.

Companion to `run_lesion_induced_bone_island_matrix.py`, not an edit to it. That script rebuilds one
shared CSV/MD covering all four bone-capable models from scratch every run; this writes a suffixed
sibling instead of opening the canonical file. Reuses `run_combo` unchanged. `render_overlays` is
always False here: the four-model matrix only renders overlays for its flagship `nnunet_multihead`
combo, and adding a second flagship would need a real decision about which combo earns overlay
images, not something to default silently.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

# Import order matters: see run_full_lguq_matrix_nnunetcbam_multidecoder_retrain.py's comment.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_lesion_induced_bone_island_matrix import run_combo  # noqa: E402

from wbbs_lguq.paths import ANALYSES  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = OUTPUT_ROOT / f"lesion_induced_bone_island_matrix_{MODEL_NAME}.csv"
    rows = []
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = None
        for view in VIEWS:
            for lesion_target in LESION_TARGETS:
                log.info(f"=== {MODEL_NAME}/{view}/{lesion_target} ===")
                row = run_combo(MODEL_NAME, view, lesion_target, device, render_overlays=False)
                log.info(f"  island in/out: {row['island_in_lesion_fraction']:.4f} / "
                        f"{row['island_outside_lesion_fraction']:.4f} (ratio {row['island_rate_ratio']:.2f}, "
                        f"p={row['island_chi2_p']:.3g}); hole in/out: {row['hole_in_lesion_fraction']:.4f} / "
                        f"{row['hole_outside_lesion_fraction']:.4f} (ratio {row['hole_rate_ratio']:.2f}, "
                        f"p={row['hole_chi2_p']:.3g})")
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(csv_handle, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                csv_handle.flush()
    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
