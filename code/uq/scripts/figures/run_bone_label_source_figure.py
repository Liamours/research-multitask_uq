"""Where the bone-region labels came from: manually drawn against automatically generated.

Five examples of each, all from the test split, anterior view, overlaid with the authoritative
12-region palette. Also writes the manual-against-automatic breakdown per split, which is the number
the manuscript needs when it describes the label source.

Two things worth knowing before reading the code:

**`dataset == "pseudo_label"` is not the pseudo-label filter.** That column names a directory, and
that directory holds 3593 manually drawn views alongside 2901 automatically generated ones. The
column that separates them is `source`, with values `manual` and `pseudo`. Filtering on `dataset`
would have put manual labels in the automatic row.

**Label source is per view, not per case.** Of the 3247 patients, 883 have a manual label on one view
and an automatic one on the other, so a per-case label would be wrong for 27 percent of them. This
script works one view at a time and reports per view.

Verified before use: the manifest label files are pixel-identical to `labelsTr/bone` in
`Dataset260_BS80KLesionBoneMT`, checked on four cases spanning both sources. The figure therefore
shows the labels the networks were actually trained on, not a parallel copy.

Region names and colours come from `bone_region_palette.json`, which states in its own note that
`palette_to_label.json` and `qc_palette.json` must not be used for id-to-name mapping because they
sort by hex and so disagree with the trained label order.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from wbbs_lguq.paths import ANALYSES, DATASET_ROOT, NNUNET_RAW, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.image_grid import GridSpec, bare_image_axis, build_grid
from wbbs_lguq.viz.panels import bone_palette
from wbbs_lguq import runlog

# dataset_compressed_io.py sits at repo/ root, outside this package - reached by path. See that
# file's own docstring for why.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dataset_compressed_io import read_image as _read_image_compressed
from dataset_compressed_io import read_rows as _read_rows_compressed

log = runlog.configure(__file__)


BONE_LABEL_ROOT = DATASET_ROOT / "bs80k" / "labels" / "bone_region-segmentation"
NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"

FIGURE_ROOT = figure_path("bone_label_source__anterior", "candidates").parent
TABLE_ROOT = ANALYSES / "nnunetv2"

VIEW = "anterior"
N_EXAMPLES = 5
# 0.75 rather than 0.62: over an inverted, near-white body the lower value washed the region
# colours out, so a panel no longer matched its own swatch in the key. Anatomy still shows
# through at this value.
OVERLAY_ALPHA = 0.75
SOURCE_LABEL = {"manual": "manually drawn", "pseudo": "automatically generated"}
# The case used to diagnose the two prediction paths. Kept out of every reader-facing figure so one
# case does not end up standing for the whole dataset.
EXCLUDED_CASES = {"bs80k_0007"}
CROP_MARGIN_ROWS = 40


def split_assignment() -> dict[str, str]:
    path = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "split_seed42.csv"
    assignment = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.strip().split(",")
        assignment[parts[1]] = parts[2]
    return assignment


def patient_id(case_id: str) -> str:
    return f"patient_{int(case_id.split('_')[1]):05d}"


def label_source_by_patient(view: str) -> dict[str, str]:
    rows = _read_rows_compressed(BONE_LABEL_ROOT / "manifest.csv")
    return {
        row["patient_id"]: row["source"]
        for row in rows
        if row["dataset"] == "pseudo_label" and row["view"] == view
    }


def label_path_by_patient(view: str) -> dict[str, Path]:
    rows = _read_rows_compressed(BONE_LABEL_ROOT / "manifest.csv")
    return {
        row["patient_id"]: BONE_LABEL_ROOT / row["path"]
        for row in rows
        if row["dataset"] == "pseudo_label" and row["view"] == view
    }


def write_breakdown() -> dict[str, Counter]:
    """Manual against automatic per split, per view. Written before the figure so it exists even if
    the figure step is skipped."""
    assignment = split_assignment()
    per_view = {view: label_source_by_patient(view) for view in ("anterior", "posterior")}
    counts: dict[str, Counter] = defaultdict(Counter)
    for case_id, split in assignment.items():
        for view, sources in per_view.items():
            source = sources.get(patient_id(case_id))
            if source:
                counts[f"{split}/{view}"][source] += 1

    mixed = sum(
        1 for case_id in assignment
        if len({sources.get(patient_id(case_id)) for sources in per_view.values()} - {None}) == 2
    )
    lines = [
        "# Bone-region label source by split and view",
        "",
        "Counts of views, not cases. Label source is recorded per view, and within the "
        f"{len(assignment)} split cases {mixed} carry a manual label on one view and an automatic "
        f"one on the other, so a per-case figure would misdescribe {mixed / len(assignment):.0%} of "
        "them. Across the whole manifest, which reaches 3247 patients including those outside the "
        "split, the same mixture affects 883.",
        "",
        "The separating column is `source` (`manual` / `pseudo`), not `dataset`: the `pseudo_label` "
        "directory holds 3593 manually drawn views alongside 2901 automatically generated ones.",
        "",
        "| Split | View | Manual | Automatic | Manual share |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for key in sorted(counts):
        split, view = key.split("/")
        manual, pseudo = counts[key]["manual"], counts[key]["pseudo"]
        total = manual + pseudo
        share = f"{manual / total:.1%}" if total else "n/a"
        lines.append(f"| {split} | {view} | {manual} | {pseudo} | {share} |")

    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    destination = TABLE_ROOT / "bone_label_source_by_split.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"wrote {destination.relative_to(WORKSPACE)}")
    for line in lines[-7:]:
        log.info("  " + line)
    return counts


def choose_cases(source: str) -> list[str]:
    """Evenly spaced through the sorted test-split case list, so the choice is reproducible and not
    a hand-picked flattering sample."""
    assignment = split_assignment()
    sources = label_source_by_patient(VIEW)
    candidates = sorted(
        case_id for case_id, split in assignment.items()
        if split == "test" and sources.get(patient_id(case_id)) == source
        and case_id not in EXCLUDED_CASES
    )
    step = len(candidates) / N_EXAMPLES
    return [candidates[int(index * step)] for index in range(N_EXAMPLES)]


def overlay(grey: np.ndarray, labels: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Inverted greyscale under a colour-coded region overlay.

    Scintigraphy is acquired as counts, so raw display puts a bright skeleton on a black field. Half
    the panel is then solid black, the twelve region colours have to fight it, and the printed page
    carries a large block of ink. Inverting gives a white ground with a dark skeleton, which is the
    conventional reading orientation for these studies and lets the palette carry the colour.
    """
    inverted = 1.0 - grey.astype(np.float32) / 255.0
    canvas = np.repeat(inverted[:, :, None], 3, axis=2)
    coloured = lookup[np.clip(labels, 0, len(lookup) - 1)]
    mask = labels > 0
    canvas[mask] = (1 - OVERLAY_ALPHA) * canvas[mask] + OVERLAY_ALPHA * coloured[mask]
    return np.clip(canvas, 0.0, 1.0)


def build_figure() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN, apply_house_style, save_figure

    lookup, regions = bone_palette(BONE_LABEL_ROOT)

    paths = label_path_by_patient(VIEW)
    apply_house_style()

    # Load first, then size the panels. Bone labels stop at the femur, so the lower third of a
    # whole-body view carries no annotation. One crop shared by every panel keeps the comparison
    # honest while removing the empty band that otherwise dominates the figure.
    chosen: dict[str, list[str]] = {
        source: choose_cases(source) for source in ("manual", "pseudo")
    }
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for case_ids in chosen.values():
        for case_id in case_ids:
            grey = np.asarray(Image.open(
                NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "imagesTr" / f"{case_id}_0000.png"
            ).convert("L"))
            loaded[case_id] = (grey, _read_image_compressed(paths[patient_id(case_id)]))
    full_height = next(iter(loaded.values()))[1].shape[0]
    lowest_labelled = max(
        int(np.nonzero((labels > 0).any(axis=1))[0].max()) for _, labels in loaded.values()
    )
    crop_rows = int(min(full_height, lowest_labelled + CROP_MARGIN_ROWS))
    log.info(f"crop: rows 0 to {crop_rows} of {full_height} (lowest labelled row {lowest_labelled})")

    # Geometry solved here rather than by a layout engine, same reason as the qualitative figure:
    # the panels must keep the aspect of the crop exactly. The region key sits below rather than
    # beside, which hands its 1.4 in back to the panels: each view goes from 1.02 in to 1.26 in wide,
    # so the image is sized by what it needs to be legible instead of by what the key left over.
    # The region key sits below rather than beside, which hands its 1.4 in back to the panels: each
    # view goes from 1.02 in to 1.26 in wide, so the image is sized by what it needs to be legible
    # instead of by what the key left over.
    grid = build_grid(GridSpec(
        figure_width_in=TEXT_WIDTH_IN, rows=2, columns=N_EXAMPLES,
        panel_aspect=crop_rows / 256,
        left_in=0.02, right_in=0.02, footer_in=0.46,
        row_caption_in=0.17, gap_in=0.05, row_gap_in=0.10,
    ))
    figure = grid.figure

    for row_index, source in enumerate(("manual", "pseudo")):
        figure.text(grid.left, grid.row_caption_y(row_index),
                    f"({'ab'[row_index]}) {SOURCE_LABEL[source]}", ha="left", va="center",
                    fontsize=8)
        for column, case_id in enumerate(chosen[source]):
            axis = grid.axes[row_index, column]
            grey, labels = loaded[case_id]
            axis.imshow(overlay(grey[:crop_rows], labels[:crop_rows], lookup),
                        interpolation="nearest", aspect="auto")
            bare_image_axis(axis)

    handles = [
        Patch(facecolor=colour, edgecolor="0.4", linewidth=0.3, label=name)
        for _, name, colour in regions
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=6,
                  frameon=False, fontsize=7, handlelength=1.1, handleheight=0.9,
                  columnspacing=1.4, borderaxespad=0.0)

    # 1000 rather than the house default 600: this figure is mostly image, and at 600 the region
    # names beside a 1.26 in panel are only just crisp on screen. The PDF is unaffected, since its
    # text is vector and its images embed at source resolution either way.
    written = save_figure(figure, FIGURE_ROOT / "bone_label_source__anterior", tight=False, dpi=1000)
    (FIGURE_ROOT / "bone_label_source__anterior_cases.json").write_text(
        json.dumps(chosen, indent=2), encoding="utf-8")
    for source, case_ids in chosen.items():
        log.info(f"{SOURCE_LABEL[source]}: {case_ids}")
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


def main() -> None:
    write_breakdown()
    build_figure()


if __name__ == "__main__":
    main()
