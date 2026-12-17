"""Task 7: does calibration (ECE) vary by bone region?
nnunet_multihead, anterior, malignant lesion head, test split.
Same ECE method as context/general/wbbs-experiment-reference.md section 1.6, bucketed by bone
region instead of just foreground/background.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "ece_calibration"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
NUM_BINS = 15
BONE_REGION_NAMES = {
    0: "Background", 1: "Skull", 2: "Cervical Vert", 3: "Thoracic Vert", 4: "Ribs", 5: "Sternum",
    6: "Clavicle", 7: "Scapula", 8: "Humerus", 9: "Lumbar Vert", 10: "Sacrum", 11: "Pelvis", 12: "Femur",
}


def read_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def test_case_ids(dataset_name: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            case_ids.append(case_id)
    return case_ids


def ece_from_bins(count: np.ndarray, confidence_sum: np.ndarray, correct_sum: np.ndarray) -> float:
    total = count.sum()
    if total == 0:
        return float("nan")
    nonzero = count > 0
    bin_confidence = confidence_sum[nonzero] / count[nonzero]
    bin_accuracy = correct_sum[nonzero] / count[nonzero]
    weights = count[nonzero] / total
    return float(np.sum(weights * np.abs(bin_accuracy - bin_confidence)))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{len(case_ids)} test cases")

    adapter = WBBSLesionAdapter(model, view=VIEW, lesion_target="malignant")
    suffix = "_0000" if VIEW == "anterior" else "_0001"

    counts = {r: np.zeros(NUM_BINS, dtype=np.int64) for r in range(13)}
    confidence_sums = {r: np.zeros(NUM_BINS, dtype=np.float64) for r in range(13)}
    correct_sums = {r: np.zeros(NUM_BINS, dtype=np.float64) for r in range(13)}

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
            ground_truth_tensor = torch.from_numpy(ground_truth).to(device)
            correct = (predicted_class == ground_truth_tensor).cpu().numpy().astype(np.float64).ravel()
            confidence_np = confidence.cpu().numpy().astype(np.float64).ravel()

            bone = read_label(dataset_root / "labelsTr" / "bone" / f"{case_id}{suffix}.png").ravel()
            foreground_mask = ground_truth.ravel() > 0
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

    lines = [
        "# Task 7: ECE by bone region (foreground lesion pixels only)",
        "",
        f"{MODEL_NAME}, {VIEW}, malignant lesion head, test split. Same 15-bin max-softmax ECE method as",
        "section 1.6 of wbbs-experiment-reference.md, bucketed by which bone region each foreground pixel falls in.",
        "",
        "| Region | Foreground pixels | ECE |",
        "| --- | ---: | ---: |",
    ]
    rows = []
    for region_id in range(13):
        total_pixels = int(counts[region_id].sum())
        if total_pixels == 0:
            continue
        ece = ece_from_bins(counts[region_id], confidence_sums[region_id], correct_sums[region_id])
        rows.append((BONE_REGION_NAMES[region_id], total_pixels, ece))
    for name, total_pixels, ece in sorted(rows, key=lambda r: r[2]):
        lines.append(f"| {name} | {total_pixels} | {ece:.4f} |")

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "ece_by_bone_region_nnunet_multihead.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
