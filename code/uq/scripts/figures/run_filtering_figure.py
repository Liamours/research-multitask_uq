"""Uncertainty filtering, before and after, for two models and both outcomes.

Replaces three earlier renders that showed a solid green field with no anatomy in them and carried
the method's internal name in the panel titles. Those were deleted.

The figure deliberately shows the failure case as well as the success case. Filtering removes more
false positives than true positives, but it does remove true positives, and a figure that only showed
the good outcome would misrepresent what the method does.

Region identity is not recomputed from scratch. `filtered_records.jsonl` stores a `region_id` and a
`kept` flag per predicted region, and this script re-labels the prediction with the same raster-scan
8-connectivity routine the filtering pipeline used, then asserts that every region's area matches the
stored area before drawing anything. If the labelling ever drifted out of step the assertion fires
rather than the figure quietly showing the wrong region being removed.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image


from wbbs_lguq.integrations.backend import resolve_lesion_model  # noqa: E402
from wbbs_lguq.postprocess.regions import connected_components_2d  # noqa: E402
from wbbs_lguq.paths import NNUNET_RAW, WBBS_FILTERING, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.image_grid import GridSpec, bare_image_axis, build_grid
from wbbs_lguq import runlog

log = runlog.configure(__file__)

NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"
FILTERING_ROOT = WBBS_FILTERING
FIGURE_ROOT = figure_path("filtering_before_after", "candidates").parent

VIEW = "anterior"
LESION_TARGET = "malignant"
MALIGNANT = 2
# A tight window, chosen from the data rather than by eye. Across all six models, both views and
# both classes, no removed region exceeds 45 pixels and the 90th percentile sits between 2 and 22, so
# filtering only ever discards very small components. At a 288-pixel window a 15-pixel region is four
# pixels across and invisible in print; at 64 it reads clearly. The caption has to say the panels are
# zoomed, because the zoom is doing real work here.
CROP = 64
# Bone scintigraphy crops are mostly dark, and a window centred on a small region often contains no
# bright bone at all. Stretching to these percentiles of the window makes the anatomy visible. The
# same stretch is applied across a row, since all three panels show one image.
CONTRAST_PERCENTILES = (2.0, 99.5)
MODELS = [("nnunet_multihead", "nnU-Net, multi-task-head"),
          ("nnunet_single", "nnU-Net, single-task")]
OUTCOMES = [("false_positive", "a false positive is removed"),
            ("true_positive", "a true positive is removed")]


def records_for(model_name: str) -> list[dict]:
    path = (FILTERING_ROOT / model_name / "lguq" / "test" / VIEW / LESION_TARGET
            / "filtered_records.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pick_case(records: list[dict], outcome: str) -> tuple[dict, dict]:
    """The case whose removed region of the requested kind is largest, so it is visible in print."""
    best: tuple[int, dict, dict] | None = None
    for record in records:
        for region in record["regions"]:
            if region["kept"]:
                continue
            is_true_positive = region["ground_truth_overlap_pixels"] > 0
            if (outcome == "true_positive") != is_true_positive:
                continue
            if best is None or region["area"] > best[0]:
                best = (region["area"], record, region)
    if best is None:
        raise SystemExit(f"No {outcome} removal found; cannot build that row.")
    return best[1], best[2]


def predicted_malignant(resolved, case_id: str) -> np.ndarray:
    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    prepared = resolved.prepare(
        dataset_root / "imagesTr" / f"{case_id}_0000.png",
        dataset_root / "imagesTr" / f"{case_id}_0001.png",
    )
    with torch.no_grad():
        probabilities = resolved.adapter.probabilities(resolved.adapter.forward(prepared))
    return (probabilities.argmax(dim=1)[0] == MALIGNANT).cpu().numpy()


def region_masks(prediction: np.ndarray, record: dict) -> dict[int, np.ndarray]:
    """Re-label and verify against the stored areas before trusting the identity mapping."""
    regions = connected_components_2d(torch.from_numpy(prediction), connectivity=8)
    by_id = {index + 1: region for index, region in enumerate(regions)}
    stored = {region["region_id"]: region["area"] for region in record["regions"]}
    rebuilt = {region_id: int(region.mask.sum()) for region_id, region in by_id.items()}
    if stored != rebuilt:
        raise SystemExit(
            f"{record['case_id']}: re-labelled regions do not match the stored record.\n"
            f"  stored areas  {stored}\n  rebuilt areas {rebuilt}\n"
            "The region_id in filtered_records.jsonl no longer identifies the same component, so the "
            "figure would show the wrong region being removed."
        )
    return {region_id: region.mask.numpy() for region_id, region in by_id.items()}


def build() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from wbbs_lguq.viz.figure_style import (
        OKABE_ITO, TEXT_WIDTH_IN, apply_house_style, save_figure,
    )

    def to_rgb(hex_colour: str):
        hex_colour = hex_colour.lstrip("#")
        return np.array([int(hex_colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])

    reference_rgb = to_rgb(OKABE_ITO["sky_blue"])
    predicted_rgb = to_rgb(OKABE_ITO["vermillion"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}")
    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET

    rows = []
    for model_name, model_label in MODELS:
        records = records_for(model_name)
        resolved = resolve_lesion_model("nnunet", model_name, view=VIEW,
                                        lesion_target=LESION_TARGET, device=device)
        for outcome, outcome_label in OUTCOMES:
            record, region = pick_case(records, outcome)
            case_id = record["case_id"]
            prediction = predicted_malignant(resolved, case_id)
            masks = region_masks(prediction, record)
            removed = np.zeros_like(prediction)
            for entry in record["regions"]:
                if not entry["kept"]:
                    removed |= masks[entry["region_id"]]
            truth = np.asarray(Image.open(
                dataset_root / "labelsTr" / "lesion" / f"{case_id}_0000.png")) == MALIGNANT
            grey = np.asarray(Image.open(
                dataset_root / "imagesTr" / f"{case_id}_0000.png").convert("L"))

            focus = masks[region["region_id"]]
            ys, xs = np.nonzero(focus)
            top = int(np.clip(ys.mean() - CROP // 2, 0, grey.shape[0] - CROP))
            leftmost = int(np.clip(xs.mean() - CROP // 2, 0, grey.shape[1] - CROP))
            window = (slice(top, top + CROP), slice(leftmost, leftmost + CROP))
            # Stretch on the raw counts, then invert, so the figure matches every other scan panel:
            # a dark skeleton on white rather than a bright one on black.
            crop_grey = grey[window].astype(np.float32)
            low, high = np.percentile(crop_grey, CONTRAST_PERCENTILES)
            crop_grey = 1.0 - np.clip((crop_grey - low) / max(high - low, 1e-6), 0.0, 1.0)
            rows.append({
                "label": f"{model_label}\n{outcome_label}",
                "grey": crop_grey,
                "panels": [truth[window], prediction[window],
                           (prediction & ~removed)[window]],
            })
            log.info(f"  {model_name} / {outcome}: {case_id}, removed region area {region['area']}, "
                  f"overlap {region['ground_truth_overlap_pixels']}")
        del resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # The panel size is pinned rather than derived: the row labels need a wide gutter, and a square
    # 1.58 in panel is what keeps a lesion legible beside it. The right margin absorbs the remainder.
    grid = build_grid(GridSpec(
        figure_width_in=TEXT_WIDTH_IN, rows=len(rows), columns=3, panel_aspect=1.0,
        fixed_panel_width_in=1.58, gutter_in=1.32, header_in=0.20, footer_in=0.28, gap_in=0.05,
    ))
    figure = grid.figure
    figure_height = grid.spec.figure_height_in

    headers = ["reference", "prediction", "after filtering"]
    for row_index, row in enumerate(rows):
        figure.text(grid.row_label_x(), grid.row_label_y(row_index), row["label"],
                    ha="right", va="center", fontsize=7)
        for column, labels in enumerate(row["panels"]):
            axis = grid.axes[row_index, column]
            canvas = np.repeat(row["grey"][:, :, None], 3, axis=2)
            canvas[labels] = reference_rgb if column == 0 else predicted_rgb
            axis.imshow(np.clip(canvas, 0, 1), interpolation="nearest", aspect="auto")
            bare_image_axis(axis)
            if row_index == 0:
                axis.set_title(headers[column], fontsize=7, pad=3)

    handles = [Patch(facecolor=reference_rgb, label="reference lesion"),
               Patch(facecolor=predicted_rgb, label="predicted lesion")]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
                  frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.6)

    # 1000 rather than the house default 600, so the row labels stay crisp at 7 pt.
    for path in save_figure(figure, FIGURE_ROOT / "filtering_before_after", tight=False,
                            dpi=1000):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    build()
