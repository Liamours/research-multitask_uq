"""Matrix version of run_ece_by_bone_region.py: same 15-bin max-softmax ECE-by-bone-region
computation, swept across all 6 models x 2 views x 2 lesion targets. Imports the tested helpers
from that script rather than duplicating them.

nnunet_single variants have no bone labels of their own (Dataset261 is lesion-only); this reuses
Dataset260's bone labels matched by case_id, the same substitution
run_region_bias_architecture_compare.py already uses. Since Dataset260 is also a2/a3's own dataset,
using it uniformly for every model is a no-op for a2/a3 and the necessary substitution for a1.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from wbbs_lguq.paths import EVALUATIONS

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ece_by_bone_region import (
    BONE_REGION_NAMES, NNUNET_RAW_ROOT, NUM_BINS, ece_from_bins, read_grayscale, read_label, test_case_ids,
)
from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "ece_calibration"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
BONE_LABEL_DATASET = "Dataset260_BS80KLesionBoneMT"

MODELS = [
    "nnunet_single", "nnunetcbam_single",
    "nnunet_multihead", "nnunetcbam_multihead",
    "nnunet_multidecoder", "a3_dual_decoder_cbam",
]
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]
FLAGSHIP = ("nnunet_multihead", "anterior", "malignant")


def run_combo(model_name: str, view: str, lesion_target: str, device: torch.device) -> list[dict]:
    spec = get_wbbs_model_spec(model_name)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    bone_root = NNUNET_RAW_ROOT / BONE_LABEL_DATASET / "labelsTr" / "bone"
    case_ids = test_case_ids(spec.dataset_name)

    adapter = WBBSLesionAdapter(model, view=view, lesion_target=lesion_target)
    positive_class_index = adapter.positive_class_index
    suffix = "_0000" if view == "anterior" else "_0001"

    counts = {r: np.zeros(NUM_BINS, dtype=np.int64) for r in range(13)}
    confidence_sums = {r: np.zeros(NUM_BINS, dtype=np.float64) for r in range(13)}
    correct_sums = {r: np.zeros(NUM_BINS, dtype=np.float64) for r in range(13)}

    with torch.no_grad():
        for case_id in case_ids:
            anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
            posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
            prepared = prepare_wbbs_pair(anterior, posterior).to(device)
            height, width = prepared.original_hw
            adapter.crop_hw = (height, width)
            logits = adapter.forward(prepared.image)
            probabilities = adapter.probabilities(logits)[0]
            confidence, predicted_class = probabilities.max(dim=0)

            ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")
            target_mask = ground_truth == positive_class_index
            ground_truth_tensor = torch.from_numpy(ground_truth).to(device)
            correct = (predicted_class == ground_truth_tensor).cpu().numpy().astype(np.float64).ravel()
            confidence_np = confidence.cpu().numpy().astype(np.float64).ravel()

            bone = read_label(bone_root / f"{case_id}{suffix}.png").ravel()
            foreground_mask = target_mask.ravel()
            if not foreground_mask.any():
                continue
            for region_id in np.unique(bone[foreground_mask]):
                region_pixel_mask = foreground_mask & (bone == region_id)
                if not region_pixel_mask.any():
                    continue
                region_confidence = confidence_np[region_pixel_mask]
                region_correct = correct[region_pixel_mask]
                bin_indices = np.minimum((region_confidence * NUM_BINS).astype(np.int64), NUM_BINS - 1)
                np.add.at(counts[region_id], bin_indices, 1)
                np.add.at(confidence_sums[region_id], bin_indices, region_confidence)
                np.add.at(correct_sums[region_id], bin_indices, region_correct)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows = []
    for region_id in range(13):
        total_pixels = int(counts[region_id].sum())
        if total_pixels == 0:
            continue
        ece = ece_from_bins(counts[region_id], confidence_sums[region_id], correct_sums[region_id])
        rows.append({
            "model": model_name, "view": view, "lesion_target": lesion_target,
            "region_id": region_id, "region_name": BONE_REGION_NAMES[region_id],
            "foreground_pixels": total_pixels, "ece": ece,
        })
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for model_name in MODELS:
        for view in VIEWS:
            for lesion_target in LESION_TARGETS:
                log.info(f"=== {model_name}/{view}/{lesion_target} ===")
                rows = run_combo(model_name, view, lesion_target, device)
                all_rows.extend(rows)
                worst = max(rows, key=lambda r: r["ece"]) if rows else None
                best = min(rows, key=lambda r: r["ece"]) if rows else None
                if worst and best:
                    log.info(f"  best={best['region_name']} ({best['ece']:.4f}), "
                          f"worst={worst['region_name']} ({worst['ece']:.4f})")

    csv_path = OUTPUT_ROOT / "ece_by_bone_region_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        "# ECE by bone region: matrix across models, views, lesion targets",
        "",
        f"{len(MODELS)} models x {len(VIEWS)} views x {len(LESION_TARGETS)} lesion targets, test split. "
        "nnunet_single variants use Dataset260's bone labels matched by case_id (no bone labels of their own). "
        "Unlike the original single-combo run_ece_by_bone_region.py (whose foreground mask was actually "
        "ground_truth>0, i.e. both benign and malignant pixels combined, despite being labeled 'malignant'), "
        "this matrix restricts the foreground mask to ground_truth==positive_class_index per row, so the "
        "benign and malignant rows are genuinely class-specific and will not numerically match that earlier "
        "report — see the cross-check note below.",
        "",
        "| Model | View | Target | Best-calibrated region | Worst-calibrated region | ECE range |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model_name in MODELS:
        for view in VIEWS:
            for lesion_target in LESION_TARGETS:
                combo_rows = [r for r in all_rows if r["model"] == model_name and r["view"] == view and r["lesion_target"] == lesion_target]
                if not combo_rows:
                    continue
                best = min(combo_rows, key=lambda r: r["ece"])
                worst = max(combo_rows, key=lambda r: r["ece"])
                lines.append(
                    f"| {model_name} | {view} | {lesion_target} | {best['region_name']} ({best['ece']:.4f}) | "
                    f"{worst['region_name']} ({worst['ece']:.4f}) | {worst['ece'] - best['ece']:.4f} |"
                )

    flagship_rows = [
        r for r in all_rows
        if (r["model"], r["view"], r["lesion_target"]) == FLAGSHIP
    ]
    if flagship_rows:
        femur = next((r for r in flagship_rows if r["region_name"] == "Femur"), None)
        clavicle = next((r for r in flagship_rows if r["region_name"] == "Clavicle"), None)
        lines.append("")
        if femur and clavicle:
            lines.append(
                f"Flagship combo (nnunet_multihead/anterior/malignant, class-specific mask) Femur ECE="
                f"{femur['ece']:.4f}, Clavicle ECE={clavicle['ece']:.4f}. Not expected to exactly match the "
                "previously published 0.2266/0.9389 (that run's mask combined both classes); femur should "
                "still read as clearly better-calibrated than clavicle if the underlying finding is real."
            )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "ece_by_bone_region_matrix.md").write_text(report, encoding="utf-8")
    log.info(csv_path)


if __name__ == "__main__":
    main()
