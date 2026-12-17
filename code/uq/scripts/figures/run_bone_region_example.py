"""Bone-region labels: a manually drawn example beside an automatically generated one.

Raw view, label map, and the two overlaid, for one case of each label source. The proposal figure
showed one case in two views; this shows the distinction that matters for the Methods section, since
roughly 3,414 of 5,850 label views were drawn by hand and the rest were produced by a network.

`dataset == "pseudo_label"` is not the filter for that. It names a directory holding both sources.
The separating column is `source`, with values `manual` and `pseudo`.

Label source is recorded per view, not per case, so this works one view at a time.

Views are inverted, a dark skeleton on white. Twelve region colours cannot fight a black ground, and
the overlay sits at 0.75 opacity because below about 0.7 an inverted near-white body washes them out
until a region no longer matches its own swatch in the key.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from wbbs_lguq import runlog
from wbbs_lguq.paths import DATASET_ROOT, NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.panels import (
    bare, bone_palette, column_titles, crop_rows_with_signal, dashed_group, load_view,
    overlay_labels, to_rgb,
)

# dataset_compressed_io.py sits at repo/ root, outside this package - reached by path. See that
# file's own docstring for why.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dataset_compressed_io import read_rows as _read_rows_compressed

log = runlog.configure(__file__)

BONE_LABEL_ROOT = DATASET_ROOT / "bs80k" / "labels" / "bone_region-segmentation"
VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}
COLUMN_TITLES = ("Raw", "Regions", "Overlay")
SOURCE_TITLE = {"manual": "manually drawn", "pseudo": "automatically generated"}
# The case used to diagnose the two prediction paths, kept out of every reader-facing figure.
EXCLUDED_CASES = {"bs80k_0007"}


def manifest_rows(view: str) -> list[dict]:
    return [row for row in _read_rows_compressed(BONE_LABEL_ROOT / "manifest.csv")
            if row["dataset"] == "pseudo_label" and row["view"] == view]


def split_assignment() -> dict[str, str]:
    path = NNUNET_LESION_BONE_DATASET / "split_seed42.csv"
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return {line.split(",")[1]: line.split(",")[2] for line in rows if line.strip()}


def patient_id(case_id: str) -> str:
    return f"patient_{int(case_id.split('_')[1]):05d}"


def choose_cases(view: str, split: str) -> dict[str, str]:
    """One case per label source, drawn from the requested split.

    Chosen at a fixed position in the sorted candidate list rather than by eye, so the figure is
    reproducible and is not a hand-picked flattering sample.
    """
    assignment = split_assignment()
    source_of = {row["patient_id"]: row["source"] for row in manifest_rows(view)}
    chosen = {}
    for source in ("manual", "pseudo"):
        candidates = sorted(
            case for case, case_split in assignment.items()
            if case_split == split and source_of.get(patient_id(case)) == source
            and case not in EXCLUDED_CASES
        )
        if not candidates:
            raise SystemExit(f"No {split}-split case with a {source} bone label in {view}.")
        chosen[source] = candidates[len(candidates) // 2]
    return chosen


def read_labels(case_id: str, view: str) -> np.ndarray:
    path = (NNUNET_LESION_BONE_DATASET / "labelsTr" / "bone"
            / f"{case_id}_{VIEW_SUFFIX[view]}.png")
    array = np.asarray(Image.open(path))
    return (array[..., 0] if array.ndim == 3 else array).astype(np.int32)


def build(view: str, split: str, width_in: float, tier: str, alpha: float,
          dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    lookup, regions = bone_palette(BONE_LABEL_ROOT)
    chosen = choose_cases(view, split)
    log.info(f"{view}, {split} split: " + ", ".join(f"{s}={c}" for s, c in chosen.items()))

    loaded = {source: (load_view(NNUNET_LESION_BONE_DATASET / "imagesTr"
                                 / f"{case}_{VIEW_SUFFIX[view]}.png"),
                       read_labels(case, view))
              for source, case in chosen.items()}
    rows = crop_rows_with_signal(*(labels for _, labels in loaded.values()), margin=60)
    aspect = rows / next(iter(loaded.values()))[0].shape[1]

    outer, gap_group = 0.012, 0.030
    group_width = (1.0 - 2 * outer - gap_group) / 2
    panel_gap = 0.010
    panel_w = (group_width - 4 * panel_gap) / 3
    panel_h_in = panel_w * width_in * aspect

    key_rows = (len(regions) + 3) // 4
    key_in = 0.16 + 0.135 * key_rows
    box_pad_in, column_title_in, group_title_in, top_pad_in = 0.07, 0.16, 0.19, 0.05
    figure_height = (key_in + box_pad_in + panel_h_in + column_title_in + group_title_in
                     + top_pad_in)

    def fraction(inches: float) -> float:
        return inches / figure_height

    figure = plt.figure(figsize=(width_in, figure_height))
    figure.set_layout_engine("none")
    panel_h = fraction(panel_h_in)
    bottom = fraction(key_in + box_pad_in)

    for group, source in enumerate(("manual", "pseudo")):
        grey, labels = loaded[source]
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
                    f"{SOURCE_TITLE[source]}, {view}, case {chosen[source]}",
                    ha="center", va="bottom", fontsize=7.5)
        dashed_group(figure, (group_left, fraction(key_in), group_width,
                              fraction(box_pad_in + panel_h_in + column_title_in + group_title_in)))

    handles = [Patch(facecolor=colour, edgecolor="0.4", linewidth=0.3, label=name)
               for _, name, colour in regions]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, fraction(0.05)),
                  ncol=4, frameon=False, fontsize=6.5, handlelength=1.1, handleheight=0.9,
                  columnspacing=1.4, borderaxespad=0.0)

    written = save_figure(figure, figure_path(f"bone_region_example__{view}", tier),
                          tight=False, dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", default="anterior", choices=sorted(VIEW_SUFFIX))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"],
                        help="Draw the examples from this split; test keeps training data out.")
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--dpi", type=int, default=1000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(args.view, args.split, args.width or TEXT_WIDTH_IN, args.tier,
                      args.alpha, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
