"""Lesion labels on a whole-body case: raw view, mask, and the two overlaid, for both views.

Replaces the proposal figure of the same subject. Three changes, each deliberate:

- **Views are inverted**, a dark skeleton on white rather than a bright one on black. Half of the
  original panel was solid black, which is a large block of ink and a poor ground for the mask.
- **Colours are Okabe-Ito sky blue and vermillion** rather than green and red, which is the worst
  pairing for the most common colour-vision deficiency.
- **The panel is cropped** to the rows that carry signal, so the figure does not spend a third of its
  height on empty space below the legs.

Everything is read from the nnU-Net raw dataset, which is what the networks were trained on, so the
figure shows the labels the models actually saw.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from wbbs_lguq import runlog
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.panels import (
    LESION_COLOURS, LESION_NAMES, bare, colour_lookup, column_titles, crop_rows_with_signal,
    dashed_group, load_view, overlay_labels, to_rgb,
)

log = runlog.configure(__file__)

VIEWS = ("anterior", "posterior")
VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}
COLUMNS = ("raw", "labels", "overlay")
COLUMN_TITLES = ("Raw", "Labels", "Overlay")


def image_path(case_id: str, view: str) -> Path:
    return NNUNET_LESION_BONE_DATASET / "imagesTr" / f"{case_id}_{VIEW_SUFFIX[view]}.png"


def label_path(case_id: str, view: str) -> Path:
    return NNUNET_LESION_BONE_DATASET / "labelsTr" / "lesion" / f"{case_id}_{VIEW_SUFFIX[view]}.png"


def read_labels(path: Path) -> np.ndarray:
    """Label map as integers. Stored as a single-channel PNG holding the class index directly."""
    array = np.asarray(Image.open(path))
    if array.ndim == 3:
        array = array[..., 0]
    return array.astype(np.int32)


def case_has_both_classes(case_id: str) -> bool:
    """Prefer a case carrying both classes, so the key is not half unused."""
    present: set[int] = set()
    for view in VIEWS:
        if not label_path(case_id, view).is_file():
            return False
        present |= set(np.unique(read_labels(label_path(case_id, view))).tolist())
    return {1, 2} <= present


def choose_case(candidates: list[str]) -> str:
    for case_id in candidates:
        if case_has_both_classes(case_id):
            return case_id
    raise SystemExit("No candidate case carries both lesion classes.")


def build(case_id: str, width_in: float, tier: str, alpha: float, dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    lookup = colour_lookup(LESION_COLOURS)

    loaded = {}
    for view in VIEWS:
        loaded[view] = (load_view(image_path(case_id, view)), read_labels(label_path(case_id, view)))

    rows = crop_rows_with_signal(*(labels for _, labels in loaded.values()))
    height, panel_width = rows, next(iter(loaded.values()))[0].shape[1]
    aspect = height / panel_width

    # Geometry solved here rather than by a layout engine, so every panel keeps the crop aspect
    # exactly and the two groups sit at identical size. The vertical budget is written in inches and
    # converted once: computing fractions by hand is where a title ends up off the canvas.
    outer, gap_group = 0.012, 0.030
    group_width = (1.0 - 2 * outer - gap_group) / 2
    panel_gap = 0.010
    panel_w = (group_width - 4 * panel_gap) / 3
    panel_h_in = panel_w * width_in * aspect

    key_in, box_pad_in, column_title_in, group_title_in, top_pad_in = 0.26, 0.07, 0.16, 0.19, 0.05
    figure_height = (key_in + box_pad_in + panel_h_in + column_title_in + group_title_in
                     + top_pad_in)

    def fraction(inches: float) -> float:
        return inches / figure_height

    figure = plt.figure(figsize=(width_in, figure_height))
    figure.set_layout_engine("none")
    panel_h = fraction(panel_h_in)
    bottom = fraction(key_in + box_pad_in)

    for group, view in enumerate(VIEWS):
        grey, labels = loaded[view]
        grey, labels = grey[:rows], labels[:rows]
        panels = [to_rgb(grey), overlay_labels(np.ones_like(grey), labels, lookup, 1.0),
                  overlay_labels(grey, labels, lookup, alpha)]
        group_left = outer + group * (group_width + gap_group)
        axes = []
        for column, canvas in enumerate(panels):
            left = group_left + panel_gap + column * (panel_w + panel_gap)
            axis = figure.add_axes((left, bottom, panel_w, panel_h))
            axis.imshow(canvas, interpolation="nearest", aspect="auto")
            bare(axis)
            axes.append(axis)
        column_titles(figure, axes, COLUMN_TITLES, pad=fraction(0.02))
        figure.text(group_left + group_width / 2,
                    bottom + panel_h + fraction(column_title_in + 0.02),
                    f"{view}, case {case_id}", ha="center", va="bottom", fontsize=7.5)
        dashed_group(figure, (group_left, fraction(key_in), group_width,
                              fraction(box_pad_in + panel_h_in + column_title_in + group_title_in)))

    handles = [Line2D([], [], marker="s", markersize=4.5, linestyle="none",
                      markerfacecolor=LESION_COLOURS[label], markeredgecolor="0.4",
                      markeredgewidth=0.3, label=LESION_NAMES[label])
               for label in sorted(LESION_COLOURS)]
    figure.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, fraction(key_in) / 2),
                  ncol=2, frameon=False, fontsize=7, handletextpad=0.5, columnspacing=1.6)

    written = save_figure(figure, figure_path("lesion_label_example", tier), tight=False, dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=None, help="Case id, for example bs80k_0012.")
    parser.add_argument("--candidates", nargs="*", default=["bs80k_0012", "bs80k_0045",
                                                            "bs80k_0771", "bs80k_1259"],
                        help="Tried in order when --case is not given.")
    parser.add_argument("--width", type=float, default=None, help="Figure width in inches.")
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--alpha", type=float, default=0.75, help="Overlay opacity.")
    parser.add_argument("--dpi", type=int, default=1000, help="Raster resolution of the PNG.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    case_id = args.case or choose_case(args.candidates)
    log.info(f"case {case_id}")
    for path in build(case_id, args.width or TEXT_WIDTH_IN, args.tier, args.alpha, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
