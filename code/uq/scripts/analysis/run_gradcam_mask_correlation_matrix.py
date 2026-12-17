"""Posterior-view extension of run_gradcam_mask_correlation.py. That script already computes both
benign and malignant per case (CLASS_INDEX covers both); the only real gap is view, since it
hardcodes anterior. This adds posterior and reports both views side by side. Imports the tested
helpers rather than duplicating them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_gradcam_mask_correlation import CLASS_INDEX, MODEL_NAME, TARGET_NAME, pearson_r, read_grayscale, test_case_ids
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair,
)
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "gradcam_mask_correlation_nnunet_multihead_matrix"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
VIEWS = ["anterior", "posterior"]


def run_view(view: str, device: torch.device) -> dict:
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)

    adapter = WBBSLesionAdapter(model, view=view, lesion_target="malignant")
    target_module = adapter.target_modules()[TARGET_NAME]
    captured = {}

    def hook(_module, _input, output):
        captured["activation"] = output

    handle = target_module.register_forward_hook(hook)
    ground_truth_suffix = "_0000" if view == "anterior" else "_0001"
    records = {label: {"pred": [], "gt": []} for label in CLASS_INDEX}
    skipped = {label: {"pred": 0, "gt": 0} for label in CLASS_INDEX}

    for case_id in case_ids:
        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).to(device)

        for label, class_index in CLASS_INDEX.items():
            captured.clear()
            logits = adapter.forward(prepared.image)
            probabilities = adapter.probabilities(logits)
            target_scalar = probabilities[:, class_index].sum()
            gradient, = torch.autograd.grad(target_scalar, captured["activation"], retain_graph=False)
            activation = captured["activation"].detach()

            channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_flat = cam.detach().cpu().numpy().ravel()

            with torch.no_grad():
                predicted_class = probabilities.argmax(dim=1)[0]
            predicted_mask = (predicted_class == class_index).cpu().numpy().ravel().astype(np.float64)
            ground_truth_mask = (ground_truth == class_index).cpu().numpy().ravel().astype(np.float64)

            if predicted_mask.sum() == 0:
                skipped[label]["pred"] += 1
            else:
                records[label]["pred"].append(pearson_r(cam_flat, predicted_mask))
            if ground_truth_mask.sum() == 0:
                skipped[label]["gt"] += 1
            else:
                records[label]["gt"].append(pearson_r(cam_flat, ground_truth_mask))

    handle.remove()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"records": records, "skipped": skipped, "n_cases": len(case_ids)}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lines = [
        "# Grad-CAM to lesion mask correlation: matrix across views",
        "",
        f"Model: {MODEL_NAME}, both views, full test split. Extends the anterior-only "
        "run_gradcam_mask_correlation.py to posterior. Same method: Pearson r between the per-pixel "
        "Grad-CAM heatmap and each mask type.",
        "",
        "| View | Class | Mask source | Cases with a non-empty mask | Mean r | Median r | Std r |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for view in VIEWS:
        log.info(f"=== {view} ===")
        result = run_view(view, device)
        for label in CLASS_INDEX:
            for source in ("pred", "gt"):
                values = np.array([v for v in result["records"][label][source] if not np.isnan(v)])
                source_name = "predicted mask" if source == "pred" else "ground truth mask"
                mean_r = values.mean() if len(values) else float("nan")
                median_r = np.median(values) if len(values) else float("nan")
                std_r = values.std() if len(values) else float("nan")
                lines.append(
                    f"| {view} | {label} | {source_name} | {len(values)} | {mean_r:.4f} | "
                    f"{median_r:.4f} | {std_r:.4f} |"
                )
        log.info(f"  done, n_cases={result['n_cases']}")

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "gradcam_mask_correlation_matrix.md").write_text(report, encoding="utf-8")
    log.info(OUTPUT_ROOT / "gradcam_mask_correlation_matrix.md")


if __name__ == "__main__":
    main()
