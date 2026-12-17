"""A worked local-gradient uncertainty example: predict, score, filter.

Four panels reading left to right: the view, the predicted lesion mask on it, the same prediction
with the region the uncertainty score flags outlined, and what is left after that region is removed.

**Called local-gradient uncertainty throughout, never by its acronym.** The audience reads the paper,
not the repository, and the figure standard bans code names from figure text.

Region identity is not recomputed from scratch. `filtered_records.jsonl` stores a `region_id` and a
`kept` flag per predicted region, and this script re-labels the prediction with the same raster-scan
8-connectivity routine the filtering pipeline used, then asserts every region's area matches the
stored area before drawing. If the labelling ever drifted the assertion fires rather than the figure
quietly outlining the wrong region.

Predictions come from the live `resolve_lesion_model` path, not the stored PNGs, because a
qualitative panel has to show the predictions the reported numbers describe.

**Runs on CPU by default.** One case through one model is a few seconds there, and the GPU is
routinely claimed by a training lane; `--device cuda` overrides that when it is free.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wbbs_lguq import runlog
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING, WORKSPACE
from wbbs_lguq.postprocess.regions import connected_components_2d
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.panels import bare, load_view, overlay_binary, to_rgb

log = runlog.configure(__file__)

MALIGNANT = 2
VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}
PREDICTED = "#D55E00"        # Okabe-Ito vermillion, the malignant colour used throughout
FLAGGED = "#0072B2"          # Okabe-Ito blue, the outline of the region the score flags
STEPS = ("prediction", "uncertainty scored", "after filtering")


def records_for(model: str, view: str, lesion_target: str) -> list[dict]:
    path = (WBBS_FILTERING / model / "lguq" / "test" / view / lesion_target
            / "filtered_records.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pick_case(records: list[dict]) -> tuple[dict, dict]:
    """The case whose removed region is largest, so it is visible once the panel is placed."""
    best: tuple[int, dict, dict] | None = None
    for record in records:
        for region in record["regions"]:
            if region["kept"]:
                continue
            if best is None or region["area"] > best[0]:
                best = (region["area"], record, region)
    if best is None:
        raise SystemExit("No removed region in these records; nothing to illustrate.")
    return best[1], best[2]


def region_masks(prediction: np.ndarray, record: dict) -> dict[int, np.ndarray]:
    regions = connected_components_2d(torch.from_numpy(prediction), connectivity=8)
    by_id = {index + 1: region for index, region in enumerate(regions)}
    stored = {region["region_id"]: region["area"] for region in record["regions"]}
    rebuilt = {region_id: int(region.mask.sum()) for region_id, region in by_id.items()}
    if stored != rebuilt:
        raise SystemExit(
            f"{record['case_id']}: re-labelled regions do not match the stored record.\n"
            f"  stored  {stored}\n  rebuilt {rebuilt}\n"
            "The region_id no longer identifies the same component, so the figure would outline the "
            "wrong region."
        )
    return {region_id: region.mask.numpy() for region_id, region in by_id.items()}


def build(model: str, view: str, lesion_target: str, device_name: str, crop: int,
          width_in: float, tier: str, dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from wbbs_lguq.integrations.backend import resolve_lesion_model
    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    device = torch.device(device_name)
    log.info(f"device={device}")

    record, flagged = pick_case(records_for(model, view, lesion_target))
    case_id = record["case_id"]
    log.info(f"{model}, {view}, {lesion_target}: case {case_id}, "
             f"flagged region area {flagged['area']}, "
             f"reference overlap {flagged['ground_truth_overlap_pixels']} px")

    dataset_root = NNUNET_LESION_BONE_DATASET
    resolved = resolve_lesion_model("nnunet", model, view=view, lesion_target=lesion_target,
                                    device=device)
    prepared = resolved.prepare(dataset_root / "imagesTr" / f"{case_id}_0000.png",
                                dataset_root / "imagesTr" / f"{case_id}_0001.png")
    with torch.no_grad():
        probabilities = resolved.adapter.probabilities(resolved.adapter.forward(prepared))
    prediction = (probabilities.argmax(dim=1)[0] == MALIGNANT).cpu().numpy()

    masks = region_masks(prediction, record)
    flagged_mask = masks[flagged["region_id"]]
    removed = np.zeros_like(prediction)
    for entry in record["regions"]:
        if not entry["kept"]:
            removed |= masks[entry["region_id"]]

    grey = load_view(dataset_root / "imagesTr" / f"{case_id}_{VIEW_SUFFIX[view]}.png")

    # Window on the flagged region, so a component of a few dozen pixels is legible in print.
    ys, xs = np.nonzero(flagged_mask)
    top = int(np.clip(ys.mean() - crop // 2, 0, grey.shape[0] - crop))
    left = int(np.clip(xs.mean() - crop // 2, 0, grey.shape[1] - crop))
    window = (slice(top, top + crop), slice(left, left + crop))
    view_crop, prediction_crop = grey[window], prediction[window]
    flagged_crop, kept_crop = flagged_mask[window], (prediction & ~removed)[window]

    # The scored panel is the prediction panel with the flagged region's outline painted over it, so
    # a reader sees the same fill in both and only the outline is new.
    scored = overlay_binary(view_crop, prediction_crop, PREDICTED, 0.85)
    scored[_boundary(flagged_crop)] = np.array(
        [int(FLAGGED.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])

    panels = [
        to_rgb(view_crop),
        overlay_binary(view_crop, prediction_crop, PREDICTED, 0.85),
        scored,
        overlay_binary(view_crop, kept_crop, PREDICTED, 0.85),
    ]

    titles = ("view", *STEPS)
    outer, gap = 0.014, 0.024
    panel_w = (1.0 - 2 * outer - 3 * gap) / 4
    panel_h_in = panel_w * width_in
    title_in, key_in, top_pad_in = 0.16, 0.26, 0.05
    figure_height = panel_h_in + title_in + key_in + top_pad_in

    def fraction(inches: float) -> float:
        return inches / figure_height

    figure = plt.figure(figsize=(width_in, figure_height))
    figure.set_layout_engine("none")
    bottom = fraction(key_in)

    for index, (canvas, title) in enumerate(zip(panels, titles)):
        left_f = outer + index * (panel_w + gap)
        axis = figure.add_axes((left_f, bottom, panel_w, fraction(panel_h_in)))
        axis.imshow(np.clip(canvas, 0, 1), interpolation="nearest", aspect="auto")
        bare(axis)
        figure.text(left_f + panel_w / 2, bottom + fraction(panel_h_in + 0.02), title,
                    ha="center", va="bottom", fontsize=6.5)
        if index:
            figure.add_artist(plt.Line2D(
                [left_f - gap * 0.78, left_f - gap * 0.22],
                [bottom + fraction(panel_h_in) / 2] * 2, transform=figure.transFigure,
                color="0.45", linewidth=0.7, zorder=4))

    handles = [Patch(facecolor=PREDICTED, edgecolor="none", label="predicted lesion"),
               Line2D([], [], color=FLAGGED, linewidth=1.4,
                      label="region flagged by local-gradient uncertainty")]
    figure.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, fraction(key_in) / 2),
                  ncol=2, frameon=False, fontsize=7, handlelength=1.6, columnspacing=2.0)

    written = save_figure(figure, figure_path("local_gradient_uncertainty_example", tier),
                          tight=False, dpi=dpi)
    plt.close(figure)
    return written


def _boundary(mask: np.ndarray) -> np.ndarray:
    """One-pixel outline of a binary mask, so the fill underneath stays visible."""
    padded = np.pad(mask, 1, mode="constant")
    interior = (padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    return mask & ~interior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="nnunet_multihead")
    parser.add_argument("--view", default="anterior", choices=sorted(VIEW_SUFFIX))
    parser.add_argument("--lesion-target", default="malignant", choices=["benign", "malignant"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="CPU by default; the GPU is often claimed by a training lane.")
    # 64 rather than something wider, matching the filtering figure. Across all six models, both
    # views and both classes, no removed region exceeds 45 pixels and the 90th percentile sits
    # between 2 and 22: at a 288-pixel window a 15-pixel region is four pixels across and invisible
    # in print, and at 64 it reads. The caption has to say the panels are zoomed.
    parser.add_argument("--crop", type=int, default=64, help="Side of the window, in pixels.")
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--dpi", type=int, default=1000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(args.model, args.view, args.lesion_target, args.device, args.crop,
                      args.width or TEXT_WIDTH_IN, args.tier, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
