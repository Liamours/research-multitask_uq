"""Dice and the lesion-bearing mean of Table III of the paper (same definition as scripts/recheck_inference_dice.py)."""
import numpy as np

CLASSES = {"benign": 1, "malignant": 2}


def dice(predicted: np.ndarray, truth: np.ndarray) -> float:
    total = predicted.sum() + truth.sum()
    return float(2.0 * np.logical_and(predicted, truth).sum() / total) if total else 1.0


def view_rows(case: str, view: str, predicted: np.ndarray, truth: np.ndarray) -> list[dict]:
    """Per-class rows for one view, with the columns of the per-image tables of the paper."""
    rows = []
    for target, value in CLASSES.items():
        found, false_regions, lesions = region_matches(predicted, truth, value)
        rows.append({"case": case, "view": view, "target": target, "truth_pixels": int((truth == value).sum()),
                     "predicted_pixels": int((predicted == value).sum()), "dice": dice(predicted == value, truth == value),
                     "matched_lesions": found, "false_regions": false_regions, "true_lesions": lesions})
    return rows


def table_five_summary(rows: list[dict], skeleton_dice: float | None = None) -> dict:
    """The keys build_table_compare.py reads: malignant Dice on views with a malignant hotspot, false-positive regions per case
    (both views summed, divided by the cases), the share of true lesions matched, and the skeleton Dice (null for hotspot-only models)."""
    malignant = [r for r in rows if r["target"] == "malignant"]
    lesions = sum(int(r["true_lesions"]) for r in malignant)
    return {"malignant_dice": lesion_bearing_dice(rows)["malignant"],
            "skeleton_dice": skeleton_dice,
            "fp_per_case": sum(int(r["false_regions"]) for r in malignant) / (len(malignant) / 2),
            "matched": sum(int(r["matched_lesions"]) for r in malignant) / lesions if lesions else float("nan"),
            "cases": len(malignant) // 2}


def region_matches(predicted: np.ndarray, truth: np.ndarray, value: int = 2) -> tuple[int, int, int]:
    """Matched true lesions, unmatched predicted regions (false positives) and true lesions of one view.

    Regions are 8-connected components. A predicted region is a candidate for a true lesion when they overlap by at least one pixel;
    matching is one-to-one and greedy by overlap, the rule of the FROC values of the paper (filtered_dice/false_positives.py).
    """
    from scipy import ndimage

    eight = np.ones((3, 3), dtype=int)
    pred_labels, pred_count = ndimage.label(predicted == value, structure=eight)
    true_labels, true_count = ndimage.label(truth == value, structure=eight)
    matched_regions: set[int] = set()
    found = 0
    for lesion in range(1, true_count + 1):
        inside = pred_labels[true_labels == lesion]
        counts = np.bincount(inside[inside > 0], minlength=pred_count + 1)
        counts[list(matched_regions)] = 0
        if counts.max() > 0:
            matched_regions.add(int(counts.argmax()))
            found += 1
    return found, pred_count - len(matched_regions), true_count


def lesion_bearing_dice(rows: list[dict]) -> dict[str, float]:
    """Mean Dice per class over the views whose ground truth contains the class."""
    out = {}
    for target in CLASSES:
        values = [float(row["dice"]) for row in rows if row["target"] == target and int(row["truth_pixels"]) > 0]
        out[target] = float(np.mean(values)) if values else float("nan")
    return out
