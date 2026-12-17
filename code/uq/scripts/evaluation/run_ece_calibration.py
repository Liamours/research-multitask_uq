"""Expected Calibration Error (ECE) for the six WBBS nnU-Net models' lesion head.

No calibration-error computation existed anywhere in this project before this script
(only LGUQ's unrelated uncertainty-filtering threshold calibration, a different
concept sharing the word "calibration"). This runs real inference over the full held-out
test split (293 cases x 2 views) per model, using the same `load_wbbs_nnunet_model` +
`WBBSLesionAdapter` already verified for LGUQ/PGUQ, and bins per-pixel max-softmax
confidence against per-pixel correctness (15 equal-width bins, standard multiclass ECE).

Reports both:
- overall ECE: every pixel (background pixels dominate and are usually classified with
  very high, easy confidence, which pulls overall ECE toward being an optimistic number)
- foreground ECE: only pixels where the lesion ground truth is not background, the
  clinically relevant subset
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    WBBSLesionAdapter,
    default_wbbs_model_specs,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)


NNUNET_RAW_ROOT = NNUNET_RAW
OUTPUT_ROOT = EVALUATIONS / "ece_calibration"
NUM_BINS = 15
VIEWS = {"anterior": "_0000", "posterior": "_0001"}
NUM_CLASSES = 3  # background, benign, malignant


def _split_test_case_ids(dataset_name: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            case_ids.append(case_id)
    return case_ids


def _read_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def _read_label(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.int64).copy())


class _BinAccumulator:
    def __init__(self, num_bins: int) -> None:
        self.num_bins = num_bins
        self.count = np.zeros(num_bins, dtype=np.int64)
        self.confidence_sum = np.zeros(num_bins, dtype=np.float64)
        self.correct_sum = np.zeros(num_bins, dtype=np.float64)

    def add(self, confidence: np.ndarray, correct: np.ndarray) -> None:
        bin_indices = np.minimum((confidence * self.num_bins).astype(np.int64), self.num_bins - 1)
        np.add.at(self.count, bin_indices, 1)
        np.add.at(self.confidence_sum, bin_indices, confidence)
        np.add.at(self.correct_sum, bin_indices, correct)

    def ece(self) -> float:
        total = self.count.sum()
        if total == 0:
            return float("nan")
        nonzero = self.count > 0
        bin_confidence = self.confidence_sum[nonzero] / self.count[nonzero]
        bin_accuracy = self.correct_sum[nonzero] / self.count[nonzero]
        weights = self.count[nonzero] / total
        return float(np.sum(weights * np.abs(bin_accuracy - bin_confidence)))

    def to_dict(self) -> dict[str, object]:
        return {
            "num_bins": self.num_bins,
            "bin_count": self.count.tolist(),
            "bin_confidence_sum": self.confidence_sum.tolist(),
            "bin_correct_sum": self.correct_sum.tolist(),
            "total_pixels": int(self.count.sum()),
            "ece": self.ece(),
        }


def _run_model_view(spec, view: str, device: torch.device) -> dict[str, object]:
    case_ids = _split_test_case_ids(spec.dataset_name)
    images_dir = NNUNET_RAW_ROOT / spec.dataset_name / "imagesTr"
    labels_dir = NNUNET_RAW_ROOT / spec.dataset_name / "labelsTr" / "lesion"
    suffix = VIEWS[view]
    other_view = "posterior" if view == "anterior" else "anterior"
    other_suffix = VIEWS[other_view]

    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()

    overall = _BinAccumulator(NUM_BINS)
    foreground = _BinAccumulator(NUM_BINS)

    with torch.no_grad():
        for case_id in case_ids:
            anterior_path = images_dir / f"{case_id}{VIEWS['anterior']}.png"
            posterior_path = images_dir / f"{case_id}{VIEWS['posterior']}.png"
            anterior = _read_grayscale(anterior_path)
            posterior = _read_grayscale(posterior_path)
            prepared = prepare_wbbs_pair(anterior, posterior).to(device)
            height, width = prepared.original_hw

            adapter = WBBSLesionAdapter(model, view=view, lesion_target="malignant", crop_hw=(height, width))
            logits = adapter.forward(prepared.image)
            probabilities = adapter.probabilities(logits)[0]  # [3, H, W]
            confidence, predicted_class = probabilities.max(dim=0)

            ground_truth = _read_label(labels_dir / f"{case_id}{suffix}.png").to(device)
            correct = (predicted_class == ground_truth).cpu().numpy().astype(np.float64).ravel()
            confidence_np = confidence.cpu().numpy().astype(np.float64).ravel()

            overall.add(confidence_np, correct)
            foreground_mask = ground_truth.cpu().numpy().ravel() > 0
            if foreground_mask.any():
                foreground.add(confidence_np[foreground_mask], correct[foreground_mask])

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": spec.name,
        "view": view,
        "case_count": len(case_ids),
        "overall": overall.to_dict(),
        "foreground": foreground.to_dict(),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in default_wbbs_model_specs():
        for view in VIEWS:
            log.info(f"{spec.name} / {view}: running...")
            result = _run_model_view(spec, view, device)
            rows.append(result)
            log.info(f"{spec.name} / {view}: overall ECE={result['overall']['ece']:.4f}, "
                f"foreground ECE={result['foreground']['ece']:.4f} "
                f"({result['foreground']['total_pixels']:,} foreground pixels)")

    (OUTPUT_ROOT / "ece_calibration.json").write_text(
        json.dumps({"num_bins": NUM_BINS, "num_classes": NUM_CLASSES, "lesion_target": "malignant", "rows": rows}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Expected Calibration Error (ECE): lesion classification, per model per view",
        "",
        f"{NUM_BINS} equal-width confidence bins, max-softmax confidence over 3 lesion classes "
        "(background/benign/malignant), full held-out test split (293 cases per view).",
        "",
        "| Model | View | Overall ECE | Foreground ECE | Foreground pixels |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | {row['overall']['ece']:.4f} | "
            f"{row['foreground']['ece']:.4f} | {row['foreground']['total_pixels']:,} |"
        )
    (OUTPUT_ROOT / "ece_calibration.md").write_text("\n".join(lines), encoding="utf-8")
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
