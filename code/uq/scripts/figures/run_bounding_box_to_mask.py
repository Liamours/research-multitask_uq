"""How an annotated bounding box becomes a lesion mask, one example per class.

A whole-body view on the left with the two annotated boxes marked, and on the right a zoom of each:
the box as drawn, then the mask generated inside it. Leader lines join each mark to its zoom.

**The class words on the canvas are the source's own.** The annotation carries `Normal` and
`Abnormal`; the study's foreground classes are named benign and malignant, and the Methods section
states that mapping. Writing the source words here keeps the figure a statement about the annotation
rather than about the interpretation.

Boxes come from `bounding_boxes.csv`, whose coordinates are in the raw raster's own pixel space. The
raw rasters and the nnU-Net images are both 256 x 1024, checked before this was written, so a box
indexes the mask directly with no rescaling.

The view is inverted for display, a dark skeleton on white.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from wbbs_lguq import runlog
from wbbs_lguq.paths import DATASET_ROOT, NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.panels import (
    BoxRecord, LESION_COLOURS, bare, dashed_group, load_view, overlay_binary, to_rgb,
)

# dataset_compressed_io.py sits at repo/ root, outside this package - reached by path. See that
# file's own docstring for why.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dataset_compressed_io import exists as _exists_compressed
from dataset_compressed_io import read_rows as _read_rows_compressed

log = runlog.configure(__file__)

BOX_CSV = DATASET_ROOT / "bs80k" / "labels" / "whole_body-lesion-bb" / "bounding_boxes.csv"
RAW_ROOT = DATASET_ROOT / "bs80k" / "data" / "whole_body-raster-raw"
VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}

# The source's own class words, and the study class each maps to.
SOURCE_CLASS = {"Abnormal": 2, "Normal": 1}
EXCLUDED_CASES = {"bs80k_0007"}


def boxes_for(view: str) -> dict[tuple[str, str], list[BoxRecord]]:
    grouped: dict[tuple[str, str], list[BoxRecord]] = defaultdict(list)
    for row in _read_rows_compressed(BOX_CSV):
        if row["view"] != view:
            continue
        grouped[(row["patient_id"], row["study_id"])].append(BoxRecord(
            row["patient_id"], row["study_id"], row["view"], row["name"],
            int(row["x"]), int(row["y"]), int(row["width"]), int(row["height"])))
    return grouped


def case_id_for(patient_id: str) -> str:
    return f"bs80k_{int(patient_id.split('_')[1]):04d}"


def read_mask(case_id: str, view: str) -> np.ndarray:
    path = (NNUNET_LESION_BONE_DATASET / "labelsTr" / "lesion"
            / f"{case_id}_{VIEW_SUFFIX[view]}.png")
    array = np.asarray(Image.open(path))
    return (array[..., 0] if array.ndim == 3 else array).astype(np.int32)


def choose_case(view: str, minimum_area: int) -> tuple[str, dict[str, BoxRecord]]:
    """A case carrying one box of each class, both large enough to read when zoomed.

    Largest-first within a case so the zoom shows a lesion rather than a few pixels, and the first
    qualifying case in sorted order so the choice is reproducible.
    """
    for key, records in sorted(boxes_for(view).items()):
        case_id = case_id_for(key[0])
        if case_id in EXCLUDED_CASES:
            continue
        if not (NNUNET_LESION_BONE_DATASET / "labelsTr" / "lesion"
                / f"{case_id}_{VIEW_SUFFIX[view]}.png").is_file():
            continue
        mask = read_mask(case_id, view)
        chosen: dict[str, BoxRecord] = {}
        for name in SOURCE_CLASS:
            same = sorted((r for r in records if r.name == name),
                          key=lambda r: r.width * r.height, reverse=True)
            for record in same:
                inside = mask[record.slices] == SOURCE_CLASS[name]
                if record.width * record.height >= minimum_area and inside.sum() >= 8:
                    chosen[name] = record
                    break
        if len(chosen) == len(SOURCE_CLASS):
            return case_id, chosen
    raise SystemExit(f"No {view} case carries a readable box of each class with a mask inside it.")


def build(view: str, minimum_area: int, zoom: int, width_in: float, tier: str,
          dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    case_id, chosen = choose_case(view, minimum_area)
    patient = chosen["Abnormal"].patient_id
    log.info(f"{view}, case {case_id} ({patient})")
    for name, record in chosen.items():
        log.info(f"  {name}: {record.width} x {record.height} at ({record.x}, {record.y})")

    raw_path = RAW_ROOT / patient / chosen["Abnormal"].study_id / f"{view}.jpg"
    grey = load_view(raw_path if _exists_compressed(raw_path)
                     else NNUNET_LESION_BONE_DATASET / "imagesTr"
                     / f"{case_id}_{VIEW_SUFFIX[view]}.png")
    mask = read_mask(case_id, view)

    full_aspect = grey.shape[0] / grey.shape[1]
    outer, gap = 0.014, 0.030
    full_w = 0.20
    full_h_in = full_w * width_in * full_aspect
    zoom_w = (1.0 - 2 * outer - full_w - 3 * gap) / 2
    zoom_h_in = zoom_w * width_in                      # square crop
    row_title_in, column_title_in, row_gap_in = 0.17, 0.15, 0.20
    figure_height = max(full_h_in + 0.30,
                        2 * (zoom_h_in + row_title_in + column_title_in) + row_gap_in + 0.14)

    def fraction(inches: float) -> float:
        return inches / figure_height

    figure = plt.figure(figsize=(width_in, figure_height))
    figure.set_layout_engine("none")

    full_bottom = (1.0 - fraction(full_h_in)) / 2
    full_axis = figure.add_axes((outer, full_bottom, full_w, fraction(full_h_in)))
    full_axis.imshow(to_rgb(grey), interpolation="nearest", aspect="auto")
    bare(full_axis)
    figure.text(outer + full_w / 2, full_bottom + fraction(full_h_in) + 0.006,
                f"{view}, case {case_id}", ha="center", va="bottom", fontsize=6.5)

    rows = [("Abnormal", 1), ("Normal", 0)]      # abnormal on top, matching the source figure
    zoom_block = zoom_h_in + row_title_in + column_title_in
    for name, row in rows:
        record = chosen[name]
        colour = LESION_COLOURS[SOURCE_CLASS[name]]
        window = record.window(grey.shape, zoom)
        crop = grey[window]
        inside = (mask[window] == SOURCE_CLASS[name])

        bottom = fraction(0.07 + row * (zoom_block + row_gap_in))
        panels = [(to_rgb(crop), "box as drawn"), (overlay_binary(crop, inside, colour, 0.75),
                                                   "mask generated inside it")]
        first_left = outer + full_w + gap
        for column, (canvas, title) in enumerate(panels):
            left = first_left + column * (zoom_w + gap)
            axis = figure.add_axes((left, bottom, zoom_w, fraction(zoom_h_in)))
            axis.imshow(canvas, interpolation="nearest", aspect="auto")
            if column == 0:
                axis.add_patch(Rectangle(
                    (record.x - window[1].start, record.y - window[0].start),
                    record.width, record.height, facecolor="none", edgecolor=colour,
                    linewidth=1.0))
            bare(axis)
            figure.text(left + zoom_w / 2, bottom + fraction(zoom_h_in) + 0.006, title,
                        ha="center", va="bottom", fontsize=6.0)
        # The dashed box wraps the panels and their column titles only. Wrapping the row title too
        # put its baseline on the border, which reads as the text crossing the line.
        box_bottom = bottom - fraction(0.06)
        box_height = fraction(0.06 + zoom_h_in + column_title_in + 0.04)
        dashed_group(figure, (first_left - 0.010, box_bottom, 2 * zoom_w + gap + 0.020, box_height))
        figure.text(first_left - 0.010, box_bottom + box_height + 0.008,
                    f"annotated {name}", ha="left", va="bottom", fontsize=7.0)

        # Mark the box on the whole-body view and lead the eye to its zoom.
        mark_x = outer + full_w * (record.x + record.width / 2) / grey.shape[1]
        mark_y = full_bottom + fraction(full_h_in) * (
            1 - (record.y + record.height / 2) / grey.shape[0])
        figure.patches.append(Rectangle(
            (mark_x - 0.006, mark_y - 0.006 * width_in / figure_height), 0.012,
            0.012 * width_in / figure_height, transform=figure.transFigure, facecolor="none",
            edgecolor=colour, linewidth=0.8, zorder=5))
        figure.add_artist(plt.Line2D(
            [mark_x + 0.008, first_left - 0.012],
            [mark_y, bottom + fraction(zoom_h_in) / 2], transform=figure.transFigure,
            color=colour, linewidth=0.6, zorder=4))

    written = save_figure(figure, figure_path(f"bounding_box_to_mask__{view}", tier),
                          tight=False, dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", default="anterior", choices=sorted(VIEW_SUFFIX))
    parser.add_argument("--zoom", type=int, default=96, help="Side of the zoom window, in pixels.")
    parser.add_argument("--minimum-area", type=int, default=140,
                        help="Smallest box area accepted, so the zoom shows a readable lesion.")
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--dpi", type=int, default=1000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(args.view, args.minimum_area, args.zoom, args.width or TEXT_WIDTH_IN,
                      args.tier, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
