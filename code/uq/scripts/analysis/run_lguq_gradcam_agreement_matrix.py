"""Posterior + benign extension of run_lguq_gradcam_agreement.py: does LGUQ uncertainty agree with
Grad-CAM-to-ground-truth alignment, per case, swept across view x lesion-target for nnunet_multihead.
Imports the tested helpers rather than duplicating them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW, WBBS_FILTERING

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_lguq_gradcam_agreement import MODEL_NAME, TARGET_NAME, pearson_r, read_grayscale
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair,
)
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "lguq_gradcam_agreement_nnunet_multihead_matrix"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
WBBS_FILTERING_ROOT = WBBS_FILTERING
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]
CLASS_INDEX = {"benign": 1, "malignant": 2}


def run_combo(view: str, lesion_target: str, device: torch.device) -> dict:
    records_path = WBBS_FILTERING_ROOT / MODEL_NAME / "lguq" / "test" / view / lesion_target / "filtered_records.jsonl"
    lguq_mean_score_by_case = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["regions"]:
            lguq_mean_score_by_case[record["case_id"]] = float(np.mean([r["raw_score"] for r in record["regions"]]))

    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name

    adapter = WBBSLesionAdapter(model, view=view, lesion_target=lesion_target)
    target_module = adapter.target_modules()[TARGET_NAME]
    captured = {}

    def hook(_module, _input, output):
        captured["activation"] = output

    handle = target_module.register_forward_hook(hook)
    ground_truth_suffix = "_0000" if view == "anterior" else "_0001"
    class_index = CLASS_INDEX[lesion_target]
    per_case_gradcam_r = {}
    case_ids = list(lguq_mean_score_by_case.keys())

    for case_id in case_ids:
        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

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

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).numpy()
        target_ground_truth = (ground_truth == class_index).ravel().astype(np.float64)
        if target_ground_truth.sum() == 0:
            continue
        per_case_gradcam_r[case_id] = pearson_r(cam_flat, target_ground_truth)

    handle.remove()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    common_cases = [c for c in per_case_gradcam_r if not np.isnan(per_case_gradcam_r[c])]
    lguq_values = np.array([lguq_mean_score_by_case[c] for c in common_cases])
    gradcam_values = np.array([per_case_gradcam_r[c] for c in common_cases])
    return {
        "view": view, "lesion_target": lesion_target, "n_cases": len(common_cases),
        "pearson_r": pearson_r(lguq_values, gradcam_values),
        "pearson_r_log_lguq": pearson_r(np.log1p(lguq_values), gradcam_values),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for view in VIEWS:
        for lesion_target in LESION_TARGETS:
            log.info(f"=== {view}/{lesion_target} ===")
            row = run_combo(view, lesion_target, device)
            log.info(f"  n={row['n_cases']}, r={row['pearson_r']:.4f}, r(log lguq)={row['pearson_r_log_lguq']:.4f}")
            rows.append(row)

    lines = [
        "# LGUQ vs Grad-CAM agreement: matrix across views and lesion targets",
        "",
        f"{MODEL_NAME}, test split. Extends the anterior/malignant-only run_lguq_gradcam_agreement.py "
        "to all 4 view x lesion-target combinations.",
        "",
        "| View | Target | n cases | r(mean LGUQ score, Grad-CAM-to-GT r) | r(log1p score, Grad-CAM-to-GT r) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['view']} | {row['lesion_target']} | {row['n_cases']} | {row['pearson_r']:.4f} | "
            f"{row['pearson_r_log_lguq']:.4f} |"
        )

    flagship = next((r for r in rows if r["view"] == "anterior" and r["lesion_target"] == "malignant"), None)
    if flagship is not None:
        lines.append("")
        lines.append(
            f"Cross-check: anterior/malignant row r={flagship['pearson_r']:.4f} — must match the previously "
            "published -0.4372."
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lguq_gradcam_agreement_matrix.md").write_text(report, encoding="utf-8")
    log.info(OUTPUT_ROOT / "lguq_gradcam_agreement_matrix.md")


if __name__ == "__main__":
    main()
