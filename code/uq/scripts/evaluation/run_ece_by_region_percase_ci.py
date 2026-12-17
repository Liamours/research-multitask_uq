"""Closes a gap flagged in exploratory-uq-analyses.md section 8.6/8.7: the ECE-by-region tables
only saved bin counts pooled across the whole test split, not per-case, so no case-level bootstrap
CI was possible. This reruns the class-specific ECE computation (nnunet_multihead, anterior, malignant,
test split, same corrected per-class mask as run_ece_by_bone_region_matrix.py) but keeps one
[counts, confidence_sum, correct_sum] bin triple per case per region, then case-resamples: pool the
resampled cases' bins per region and recompute ECE from the pooled totals (valid, since ECE itself
is a pooled-bin statistic, not a per-case one — resampling cases and re-pooling is the correct unit
of resampling here, unlike resampling pixels directly).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from wbbs_lguq.paths import EVALUATIONS

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ece_by_bone_region import BONE_REGION_NAMES, NNUNET_RAW_ROOT, NUM_BINS, ece_from_bins, read_grayscale, read_label, test_case_ids
from wbbs_lguq.evaluation.significance import bootstrap_ci
from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "ece_calibration"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
LESION_TARGET = "malignant"
CLASS_INDEX = {"benign": 1, "malignant": 2}
NUM_REGIONS = 13


def region_ece_statistic(region_id: int):
    def statistic(counts_arr: np.ndarray, confidence_arr: np.ndarray, correct_arr: np.ndarray) -> float:
        start, end = region_id * NUM_BINS, (region_id + 1) * NUM_BINS
        counts = counts_arr[:, start:end].sum(axis=0)
        confidence_sums = confidence_arr[:, start:end].sum(axis=0)
        correct_sums = correct_arr[:, start:end].sum(axis=0)
        return ece_from_bins(counts, confidence_sums, correct_sums)

    return statistic


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{len(case_ids)} test cases")

    adapter = WBBSLesionAdapter(model, view=VIEW, lesion_target=LESION_TARGET)
    positive_class_index = adapter.positive_class_index
    suffix = "_0000" if VIEW == "anterior" else "_0001"

    per_case_counts = np.zeros((len(case_ids), NUM_REGIONS, NUM_BINS), dtype=np.int64)
    per_case_confidence = np.zeros((len(case_ids), NUM_REGIONS, NUM_BINS), dtype=np.float64)
    per_case_correct = np.zeros((len(case_ids), NUM_REGIONS, NUM_BINS), dtype=np.float64)

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 50 == 0:
                log.info(f"{index}/{len(case_ids)}")
            anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
            posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
            prepared = prepare_wbbs_pair(anterior, posterior).to(device)
            height, width = prepared.original_hw
            adapter.crop_hw = (height, width)
            logits = adapter.forward(prepared.image)
            probabilities = adapter.probabilities(logits)[0]
            confidence, predicted_class = probabilities.max(dim=0)

            ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")
            target_mask = (ground_truth == positive_class_index).ravel()
            ground_truth_tensor = torch.from_numpy(ground_truth).to(device)
            correct = (predicted_class == ground_truth_tensor).cpu().numpy().astype(np.float64).ravel()
            confidence_np = confidence.cpu().numpy().astype(np.float64).ravel()

            bone = read_label(dataset_root / "labelsTr" / "bone" / f"{case_id}{suffix}.png").ravel()
            if not target_mask.any():
                continue
            for region_id in np.unique(bone[target_mask]):
                region_pixel_mask = target_mask & (bone == region_id)
                if not region_pixel_mask.any():
                    continue
                region_confidence = confidence_np[region_pixel_mask]
                region_correct = correct[region_pixel_mask]
                bin_indices = np.minimum((region_confidence * NUM_BINS).astype(np.int64), NUM_BINS - 1)
                np.add.at(per_case_counts[index, region_id], bin_indices, 1)
                np.add.at(per_case_confidence[index, region_id], bin_indices, region_confidence)
                np.add.at(per_case_correct[index, region_id], bin_indices, region_correct)

    npz_path = OUTPUT_ROOT / "ece_by_bone_region_percase_nnunet_multihead_anterior_malignant.npz"
    np.savez_compressed(
        npz_path, case_ids=np.array(case_ids), counts=per_case_counts,
        confidence=per_case_confidence, correct=per_case_correct,
    )

    counts_flat = per_case_counts.reshape(len(case_ids), -1).astype(np.float64)
    confidence_flat = per_case_confidence.reshape(len(case_ids), -1)
    correct_flat = per_case_correct.reshape(len(case_ids), -1)

    lines = [
        "# ECE by bone region, per-case with bootstrap CI (nnunet_multihead, anterior, malignant, test split)",
        "",
        f"n={len(case_ids)} test cases. Same class-specific mask as run_ece_by_bone_region_matrix.py "
        "(ground_truth==2 only), but with per-case bin triples kept so ECE can get a case-level "
        "95% bootstrap CI (2000 resamples: resample cases, pool their bins per region, recompute ECE).",
        "",
        "| Region | Foreground pixels | ECE | 95% CI |",
        "| --- | ---: | ---: | --- |",
    ]
    rows = []
    for region_id in range(NUM_REGIONS):
        total_pixels = int(per_case_counts[:, region_id, :].sum())
        if total_pixels == 0:
            continue
        point = ece_from_bins(
            per_case_counts[:, region_id, :].sum(axis=0),
            per_case_confidence[:, region_id, :].sum(axis=0),
            per_case_correct[:, region_id, :].sum(axis=0),
        )
        ci_low, ci_high = bootstrap_ci(
            (counts_flat, confidence_flat, correct_flat), region_ece_statistic(region_id),
            resamples=2000, seed=0,
        )
        rows.append((BONE_REGION_NAMES[region_id], total_pixels, point, ci_low, ci_high))
    for name, total_pixels, point, ci_low, ci_high in sorted(rows, key=lambda r: r[2]):
        lines.append(f"| {name} | {total_pixels} | {point:.4f} | [{ci_low:.4f}, {ci_high:.4f}] |")

    femur_row = next((r for r in rows if r[0] == "Femur"), None)
    clavicle_row = next((r for r in rows if r[0] == "Clavicle"), None)
    if femur_row and clavicle_row:
        lines.append("")
        femur_ci_text = f"{femur_row[3]:.4f}-{femur_row[4]:.4f}"
        clavicle_ci_text = f"{clavicle_row[3]:.4f}-{clavicle_row[4]:.4f}"
        if np.isnan(femur_row[3]) or np.isnan(clavicle_row[3]):
            lines.append(
                f"Femur CI {femur_ci_text} vs Clavicle CI {clavicle_ci_text} — Clavicle's CI is "
                "undefined (too few cases touch that region for every bootstrap resample to have a "
                "non-empty pool), so no CI-overlap comparison can be made; only the point estimates "
                "differ."
            )
        elif femur_row[4] < clavicle_row[3] or clavicle_row[4] < femur_row[3]:
            lines.append(
                f"Femur CI {femur_ci_text} vs Clavicle CI {clavicle_ci_text} — non-overlapping, "
                "confirming femur is reliably better-calibrated than clavicle at 95% confidence, not "
                "just a point-estimate difference."
            )
        else:
            lines.append(
                f"Femur CI {femur_ci_text} vs Clavicle CI {clavicle_ci_text} — the CIs overlap, so "
                "this specific comparison can't rule out no real difference at 95% confidence, despite "
                "the point-estimate gap."
            )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "ece_by_bone_region_percase_nnunet_multihead_anterior_malignant.md").write_text(report, encoding="utf-8")
    log.info(npz_path)


if __name__ == "__main__":
    main()
