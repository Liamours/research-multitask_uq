"""Grad-CAM to mask correlation and LGUQ agreement for the retrained `nnunetcbam_multidecoder`
checkpoint, both views, both lesion classes.

Companion to `run_segformer_interpretability.py --backend nnunet`, not an edit to it. That script
loops a hardcoded six-model tuple and rewrites one shared CSV/MD covering all of them from scratch
every run; this writes a suffixed sibling instead. The per-case Grad-CAM loop is duplicated from the
original's `main()` (it was not factored into an importable function), scoped to the nnU-Net branch
only, since the retrained checkpoint is nnU-Net and the SegFormer view-slicing branch does not apply.
Every other helper (`read_label`, `test_case_ids`, `pearson_r`, `select_gradient_target`,
`mean_lguq_by_case`) is imported unchanged.

`mean_lguq_by_case` reads `WBBS_FILTERING/<model>/methods/test/<view>/<target>/records.jsonl`, the
uq lane's `scoring_run.py` output. That tree does not exist yet for this model until the
`GRADIENT_TARGETS` cross-lane request is addressed (see `scripts/_retrained_a3_cbam.py`), so the LGUQ
agreement column will read n=0 until then; the Grad-CAM to mask/ground-truth correlations do not
depend on it and are unaffected.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Import order matters: see run_full_lguq_matrix_nnunetcbam_multidecoder_retrain.py's comment.
_SCRIPTS_ROOT = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)
import _retrained_a3_cbam  # noqa: E402  (side effect: patches the nnU-Net registry)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_segformer_interpretability import (  # noqa: E402
    GROUND_TRUTH_DATASET, LESION_CLASSES, NNUNET_RAW_ROOT, VIEWS, mean_lguq_by_case, pearson_r,
    read_label, select_gradient_target, test_case_ids,
)

from wbbs_lguq.integrations.backend import resolve_lesion_model  # noqa: E402
from wbbs_lguq.paths import EVALUATIONS  # noqa: E402
from wbbs_lguq import runlog  # noqa: E402

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "segformer_interpretability"
MODEL_NAME = _retrained_a3_cbam.RETRAINED_NAME


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}, cuda_available={torch.cuda.is_available()}")

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    case_ids = test_case_ids()

    rows = []
    for view in VIEWS:
        suffix = "_0000" if view == "anterior" else "_0001"
        log.info(f"=== {MODEL_NAME} / {view} ===")
        resolved = resolve_lesion_model("nnunet", MODEL_NAME, view=view, lesion_target="malignant",
                                        device=device)

        target_name = select_gradient_target("nnunet", resolved.adapter)
        module = resolved.adapter.target_modules()[target_name]
        captured: dict[str, torch.Tensor] = {}
        handle = module.register_forward_hook(lambda _m, _i, out: captured.__setitem__("activation", out))
        log.info(f"  gradient target: {target_name}")

        records = {c: {"pred": [], "gt": []} for c in LESION_CLASSES}
        gradcam_gt_r: dict[str, dict[str, float]] = {c: {} for c in LESION_CLASSES}

        for index, case_id in enumerate(case_ids):
            if index % 60 == 0:
                log.info(f"  {index}/{len(case_ids)}")
            image = resolved.prepare(
                dataset_root / "imagesTr" / f"{case_id}_0000.png",
                dataset_root / "imagesTr" / f"{case_id}_0001.png",
            )
            ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")

            for class_name, class_index in LESION_CLASSES.items():
                captured.clear()
                logits = resolved.adapter.forward(image)
                probabilities = resolved.adapter.probabilities(logits)
                target_scalar = probabilities[:, class_index].sum()
                gradient, = torch.autograd.grad(target_scalar, captured["activation"])
                activation = captured["activation"].detach()

                # nnU-Net stacks views as channels, so the hooked activation already covers one
                # view; no slicing needed (unlike SegFormer, whose activation spans both views).
                activation_view, gradient_view = activation, gradient

                weights = gradient_view.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * activation_view).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam, size=probabilities.shape[-2:], mode="bilinear",
                                    align_corners=False)[0, 0]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cam_flat = cam.detach().cpu().numpy().ravel()

                with torch.no_grad():
                    predicted = probabilities.argmax(dim=1)[0]
                predicted_mask = (predicted == class_index).cpu().numpy().ravel().astype(np.float64)
                gt_mask = (ground_truth == class_index).ravel().astype(np.float64)

                if predicted_mask.sum() > 0:
                    records[class_name]["pred"].append(pearson_r(cam_flat, predicted_mask))
                if gt_mask.sum() > 0:
                    value = pearson_r(cam_flat, gt_mask)
                    records[class_name]["gt"].append(value)
                    gradcam_gt_r[class_name][case_id] = value

        handle.remove()
        del resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for class_name in LESION_CLASSES:
            lguq = mean_lguq_by_case(MODEL_NAME, view, class_name)
            shared = [c for c, v in gradcam_gt_r[class_name].items()
                      if c in lguq and np.isfinite(v)]
            agreement = (
                pearson_r(np.array([lguq[c] for c in shared]),
                          np.array([gradcam_gt_r[class_name][c] for c in shared]))
                if len(shared) > 2 else float("nan")
            )
            row = {"model": MODEL_NAME, "view": view, "lesion_class": class_name,
                   "gradcam_target": target_name}
            for source in ("pred", "gt"):
                values = np.array([v for v in records[class_name][source] if np.isfinite(v)])
                row[f"n_{source}"] = len(values)
                row[f"mean_r_{source}"] = float(values.mean()) if values.size else float("nan")
                row[f"median_r_{source}"] = float(np.median(values)) if values.size else float("nan")
            row["n_agreement_cases"] = len(shared)
            row["lguq_gradcam_agreement_r"] = agreement
            rows.append(row)
            log.info(f"  {class_name}: pred r={row['mean_r_pred']:.4f}, gt r={row['mean_r_gt']:.4f}, "
                    f"LGUQ agreement r={agreement:.4f} (n={len(shared)})")

    csv_path = OUTPUT_ROOT / f"nnunet_interpretability_test_{MODEL_NAME}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
