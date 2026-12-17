"""Matrix version of run_lguq_removal_precision_and_size_correlation.py: same computation (TP/FP
breakdown among LGUQ-removed regions, LGUQ score vs lesion region size correlation), swept across
every model x view x lesion-target combination instead of just nnunet_multihead/anterior/malignant.
Reads only the already-computed filtered_records.jsonl per combo; no model inference, no GPU.
"""
import csv
import json
from pathlib import Path

import numpy as np
from wbbs_lguq.paths import EVALUATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

WBBS_FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "lguq_removal_precision_matrix"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "nnunet_single", "nnunetcbam_single",
    "nnunet_multihead", "nnunetcbam_multihead",
    "nnunet_multidecoder",
    # Original, collapsed CBAM-multidecoder checkpoint - kept under its own old technical name
    # (not renamed), matching the frozen integrations/nnunet_wbbs.py registration.
    "a3_dual_decoder_cbam",
]
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]
SPLIT = "test"


def compute_combo(records_path: Path) -> dict:
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    removed_tp = removed_fp = kept_tp = kept_fp = 0
    areas = []
    scores = []
    for record in records:
        for region in record["regions"]:
            is_tp = region["ground_truth_overlap_pixels"] > 0
            if region["kept"]:
                kept_tp += is_tp
                kept_fp += not is_tp
            else:
                removed_tp += is_tp
                removed_fp += not is_tp
            areas.append(region["area"])
            scores.append(region["raw_score"])

    total_removed = removed_tp + removed_fp
    total_regions = total_removed + kept_tp + kept_fp
    areas_arr = np.array(areas, dtype=np.float64)
    scores_arr = np.array(scores, dtype=np.float64)
    pearson_r = float(np.corrcoef(areas_arr, scores_arr)[0, 1]) if len(areas_arr) > 1 else float("nan")
    log_pearson_r = (
        float(np.corrcoef(np.log1p(areas_arr), np.log1p(scores_arr))[0, 1]) if len(areas_arr) > 1 else float("nan")
    )
    total_fp = removed_fp + kept_fp
    total_tp = removed_tp + kept_tp

    return {
        "total_regions": total_regions,
        "total_removed": total_removed,
        "removed_tp": removed_tp,
        "removed_fp": removed_fp,
        "kept_tp": kept_tp,
        "kept_fp": kept_fp,
        "fp_removed_fraction": removed_fp / total_removed if total_removed else float("nan"),
        "tp_removed_fraction": removed_tp / total_removed if total_removed else float("nan"),
        "fp_catch_rate": removed_fp / total_fp if total_fp else float("nan"),
        "tp_loss_rate": removed_tp / total_tp if total_tp else float("nan"),
        "removal_asymmetry_ratio": (
            (removed_fp / total_removed) / (removed_tp / total_removed)
            if total_removed and removed_tp else float("nan")
        ),
        "n_regions_for_correlation": len(areas_arr),
        "pearson_r_area_score": pearson_r,
        "pearson_r_log_area_log_score": log_pearson_r,
    }


def main() -> None:
    rows = []
    skipped = []
    for model in MODELS:
        for view in VIEWS:
            for target in LESION_TARGETS:
                records_path = WBBS_FILTERING_ROOT / model / "lguq" / SPLIT / view / target / "filtered_records.jsonl"
                if not records_path.is_file():
                    skipped.append(f"{model}/{SPLIT}/{view}/{target}")
                    continue
                stats = compute_combo(records_path)
                rows.append({"model": model, "split": SPLIT, "view": view, "lesion_target": target, **stats})

    csv_path = OUTPUT_ROOT / "lguq_removal_and_size_correlation_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# LGUQ removal-precision and score-vs-size correlation matrix",
        "",
        f"{len(rows)} of {len(MODELS) * len(VIEWS) * len(LESION_TARGETS)} model/view/lesion-target combinations, "
        f"{SPLIT} split. Read directly from existing filtered_records.jsonl, no new inference.",
        "",
        "| Model | View | Target | Regions | Removed | FP removed frac | TP removed frac (cost) | "
        "FP catch rate | TP loss rate | r(area,score) | r(log area,log score) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | {row['lesion_target']} | {row['total_regions']} | "
            f"{row['total_removed']} | {row['fp_removed_fraction']:.4f} | {row['tp_removed_fraction']:.4f} | "
            f"{row['fp_catch_rate']:.4f} | {row['tp_loss_rate']:.4f} | {row['pearson_r_area_score']:.4f} | "
            f"{row['pearson_r_log_area_log_score']:.4f} |"
        )

    if skipped:
        lines.append("")
        lines.append(f"Skipped {len(skipped)} combination(s), no filtered_records.jsonl found:")
        for combo in skipped:
            lines.append(f"- {combo}")
            if combo == "a3_dual_decoder_cbam/test/anterior/malignant":
                lines.append(
                    "  (documented calibration failure: validation had zero true-positive predicted "
                    "regions for this combo, see lguq_full_matrix_calibration_failures.json)"
                )

    multihead_row = next(
        (r for r in rows if r["model"] == "nnunet_multihead" and r["view"] == "anterior" and r["lesion_target"] == "malignant"),
        None,
    )
    if multihead_row is not None:
        lines.append("")
        lines.append(
            f"Cross-check: nnunet_multihead/anterior/malignant row: {multihead_row['total_removed']} removed "
            f"({multihead_row['removed_fp']} FP, {multihead_row['removed_tp']} TP) — must match the previously "
            "published Q3 numbers (51 removed, 33 FP, 18 TP)."
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lguq_removal_and_size_correlation_matrix.md").write_text(report, encoding="utf-8")
    log.info(csv_path)


if __name__ == "__main__":
    main()
