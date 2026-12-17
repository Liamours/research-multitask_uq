"""Per-case segmentation quality metrics for all nine trained models, both views, both lesion
classes, on one split. This is the core results table: everything before it in this repo reported
Dice-family numbers only, which saturate on small structures and say nothing about boundary error.

Comparability was verified before writing this (recorded in
``context/general/session-coordination.md``): the nnU-Net and SegFormer splits are identical case
sets, per-view resolution matches at 1024x256 with no resampling, and the SegFormer lesion export is
pixel-identical to nnU-Net's ``labelsTr/lesion``. nnU-Net's lesion labels are therefore used as the
single shared ground truth for both backends, so the two never disagree about what the target is.

One forward pass per (model, view, case) serves both lesion classes, since the 3-class argmax gives
the benign and malignant masks together. Both adapters return full 3-class logits for any
``lesion_target`` other than ``"any"``.

Per-case rows are written incrementally so a crash or a queued GPU does not lose completed work, and
so the aggregate layer can bootstrap and rank at the case level (``evaluation.significance``).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image


from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.metrics.boundary import boundary_metrics
from wbbs_lguq.metrics.segmentation import (
    balanced_accuracy,
    dice_score,
    iou_score,
    lesion_detection_counts,
    negative_predictive_value,
    precision_score,
    sensitivity_score,
    specificity_score,
)
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"
OUTPUT_ROOT = EVALUATIONS / "segmentation_metrics_matrix"

MODELS: tuple[tuple[str, str], ...] = (
    ("nnunet", "nnunet_single"),
    ("nnunet", "nnunetcbam_single"),
    ("nnunet", "nnunet_multihead"),
    ("nnunet", "nnunetcbam_multihead"),
    ("nnunet", "nnunet_multidecoder"),
    ("nnunet", "a3_dual_decoder_cbam"),
    ("segformer", "segformer_single"),
    ("segformer", "segformer_multihead"),
    ("segformer", "segformer_multidecoder"),
)
VIEWS = ("anterior", "posterior")
LESION_CLASSES = {"benign": 1, "malignant": 2}
NSD_TOLERANCE_PX = 2.0

FIELDNAMES = [
    "backend", "model", "view", "lesion_class", "split", "case_id",
    "dice", "iou", "sensitivity", "specificity", "precision", "npv", "balanced_accuracy",
    "hausdorff_95", "assd", "nsd",
    "detection_precision", "detection_recall", "detection_f1",
    "predicted_regions", "target_regions",
    "true_positive_regions", "false_positive_regions", "false_negative_regions",
    "predicted_pixels", "target_pixels",
]


def split_case_ids(split: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, case_split = line.strip().split(",")
        if case_split == split:
            case_ids.append(case_id)
    return case_ids


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def evaluate_model_view(
    backend: str,
    model_name: str,
    view: str,
    split: str,
    case_ids: list[str],
    device: torch.device,
    writer: csv.DictWriter,
    csv_handle,
) -> None:
    resolved = resolve_lesion_model(backend, model_name, view=view, lesion_target="malignant", device=device)
    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    suffix = "_0000" if view == "anterior" else "_0001"

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 50 == 0:
                log.info(f"  {backend}/{model_name}/{view}: {index}/{len(case_ids)}")

            anterior_path = dataset_root / "imagesTr" / f"{case_id}_0000.png"
            posterior_path = dataset_root / "imagesTr" / f"{case_id}_0001.png"
            image = resolved.prepare(anterior_path, posterior_path)
            logits = resolved.adapter.forward(image)
            predicted_class = resolved.adapter.probabilities(logits).argmax(dim=1)[0]

            ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")
            ground_truth_tensor = torch.from_numpy(ground_truth).to(predicted_class.device)
            if predicted_class.shape != ground_truth_tensor.shape:
                raise ValueError(
                    f"{backend}/{model_name}/{view}/{case_id}: prediction {tuple(predicted_class.shape)} "
                    f"does not match ground truth {tuple(ground_truth_tensor.shape)}. Comparability "
                    "was verified at 1024x256 for both backends; investigate before trusting output."
                )

            for class_name, class_index in LESION_CLASSES.items():
                prediction_mask = (predicted_class == class_index).cpu()
                target_mask = (ground_truth_tensor == class_index).cpu()

                boundary = boundary_metrics(prediction_mask, target_mask, tolerance_px=NSD_TOLERANCE_PX)
                detection = lesion_detection_counts(prediction_mask, target_mask)

                writer.writerow({
                    "backend": backend, "model": model_name, "view": view,
                    "lesion_class": class_name, "split": split, "case_id": case_id,
                    "dice": dice_score(prediction_mask, target_mask),
                    "iou": iou_score(prediction_mask, target_mask),
                    "sensitivity": sensitivity_score(prediction_mask, target_mask),
                    "specificity": specificity_score(prediction_mask, target_mask),
                    "precision": precision_score(prediction_mask, target_mask),
                    "npv": negative_predictive_value(prediction_mask, target_mask),
                    "balanced_accuracy": balanced_accuracy(prediction_mask, target_mask),
                    "hausdorff_95": boundary.hausdorff_95,
                    "assd": boundary.average_symmetric_surface_distance,
                    "nsd": boundary.normalized_surface_dice,
                    "detection_precision": detection.precision,
                    "detection_recall": detection.recall,
                    "detection_f1": detection.f1,
                    "predicted_regions": detection.predicted_regions,
                    "target_regions": detection.target_regions,
                    "true_positive_regions": detection.true_positive_regions,
                    "false_positive_regions": detection.false_positive_regions,
                    "false_negative_regions": detection.false_negative_regions,
                    "predicted_pixels": int(prediction_mask.sum().item()),
                    "target_pixels": int(target_mask.sum().item()),
                })
            csv_handle.flush()

    del resolved
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--backend", default=None, choices=("nnunet", "segformer"),
                        help="Restrict to one backend, useful while the GPU is shared.")
    parser.add_argument("--limit-cases", type=int, default=None, help="Debug only; truncates the split.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case_ids = split_case_ids(args.split)
    if args.limit_cases is not None:
        case_ids = case_ids[: args.limit_cases]
    models = [m for m in MODELS if args.backend is None or m[0] == args.backend]

    suffix = f"_{args.backend}" if args.backend else ""
    csv_path = OUTPUT_ROOT / f"per_case_{args.split}{suffix}.csv"
    log.info(f"{len(models)} models x {len(VIEWS)} views x {len(case_ids)} {args.split} cases "
          f"-> {csv_path}")

    failures: list[str] = []
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for backend, model_name in models:
            for view in VIEWS:
                log.info(f"=== {backend}/{model_name}/{view} ===")
                try:
                    evaluate_model_view(backend, model_name, view, args.split, case_ids,
                                        device, writer, csv_handle)
                except Exception as error:  # noqa: BLE001 - one bad model must not lose the rest
                    message = f"{backend}/{model_name}/{view}: {type(error).__name__}: {error}"
                    log.info(f"  FAILED {message}")
                    failures.append(message)

    log.info(f"\nWrote {csv_path}")
    if failures:
        log.info(f"{len(failures)} configuration(s) failed:")
        for message in failures:
            log.info(f"  - {message}")


if __name__ == "__main__":
    main()
