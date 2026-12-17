"""Rebuild the confirmed manuscript figures to `context/general/figure-standard.md`.

Covers the ECE heatmap, embedding, coverage, reliability, and error-retention figures from section 6a
of that document. The architecture schematic is a separate figure, built by
`run_architecture_schematics.py`.

No figure number appears anywhere in this file: `figure_output.figure_number()` derives one on
demand by counting `\\includegraphics` calls in `main.tex`, which is the only place a number can go
stale, since it is the one place LaTeX itself keeps it correct automatically.

Every figure is built at its final placed width, so it goes into the manuscript without scaling. A
figure built wide and then shrunk to 0.48 has its effective font size halved, which would break the
6 pt floor.

This script is the only producer of the ECE heatmap, coverage, reliability, error-retention and
embedding figures. Destinations come from `figure_path`, which routes the manuscript condition to
`output/figures/manuscript/` and every other view and class to `output/figures/supplementary/`.

Reads only stored per-region records and per-case CSVs. No GPU, no model loading.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wbbs_lguq.viz.figure_style import (
    MODEL_ORDER, PROSE_NAMES, TEXT_WIDTH_IN, apply_house_style, compact_model_legend,
    legend_outside, model_style, new_figure, save_figure,
)
from wbbs_lguq.paths import EVALUATIONS, FIGURES
from wbbs_lguq.viz.figure_output import figure_path, validate_manifest, write_manifest
from wbbs_lguq.viz.records import load_regions, reference_p95
from wbbs_lguq import runlog

log = runlog.configure(__file__)

ECE_MATRIX = EVALUATIONS / "ece_calibration" / "ece_by_bone_region_matrix.csv"
ECE_MATRIX_NNUNETCBAM_MULTIDECODER = (EVALUATIONS / "ece_calibration"
                             / "ece_by_bone_region_matrix_nnunetcbam_multidecoder.csv")

VIEW, LESION_CLASS = "anterior", "malignant"
FLAGSHIP = ("nnunet", "nnunet_multihead")
THRESHOLDS = np.linspace(0.0, 2.0, 41)
NNUNET_MODELS = [m for m in MODEL_ORDER if m[0] == "nnunet"]


def ece_heatmap(view: str = VIEW, lesion_class: str = LESION_CLASS) -> None:
    """ECE by bone region, six nnU-Net models, as a model x region heatmap with the value in every
    cell. Replaces an earlier radar version: at six near-tied models the radar's overlapping fills
    hid lines behind each other, and a grid reads exactly at any number of models or regions."""
    # The matrix CSV has no backend column; nnU-Net models are identified by name. Background is
    # not a bone region, so it is dropped here rather than plotted as one of the twelve or thirteen
    # spokes.
    # `nnunetcbam_multidecoder` (the registry's swapped-in replacement for the original
    # `a3_dual_decoder_cbam`, per the 2026-08-15 retrain-as-default decision) was scored into its own
    # file rather than merged into the main matrix; read both and combine.
    nnunet_names = {m[1] for m in NNUNET_MODELS}

    def _matching_rows(path):
        with path.open(encoding="utf-8") as handle:
            return [r for r in csv.DictReader(handle)
                    if r["view"] == view and r["lesion_target"] == lesion_class
                    and r["model"] in nnunet_names and r["region_name"] != "Background"]

    rows = _matching_rows(ECE_MATRIX) + _matching_rows(ECE_MATRIX_NNUNETCBAM_MULTIDECODER)
    if not rows:
        log.info("  ece_heatmap skipped, no rows"); return

    regions = sorted({r["region_name"] for r in rows},
                     key=lambda n: np.mean([float(x["ece"]) for x in rows if x["region_name"] == n]))
    models = [m for m in NNUNET_MODELS if any(r["model"] == m[1] for r in rows)]
    grid = np.full((len(models), len(regions)), np.nan)
    for row in rows:
        key = ("nnunet", row["model"])
        if key in models:
            grid[models.index(key), regions.index(row["region_name"])] = float(row["ece"])
    if not np.isfinite(grid).all():
        # A radar polygon needs every vertex; a missing cell would silently drop a spoke rather
        # than skip one bar the way the old 3D-bar loop did. Fail loudly instead of guessing a fill
        # value for a metric where 0 has a real meaning (perfect calibration).
        missing = [(models[r][1], regions[c]) for r, c in zip(*np.where(~np.isfinite(grid)))]
        raise SystemExit(f"ece_heatmap, {view}/{lesion_class}: missing ECE cells {missing}")

    apply_house_style()
    width_in = TEXT_WIDTH_IN
    figure, axis = plt.subplots(figsize=(width_in, width_in * 0.40))
    image = axis.imshow(grid, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")

    row_labels = [model_style(backend, name).label for backend, name in models]
    axis.set_xticks(range(len(regions)))
    axis.set_xticklabels(regions, rotation=45, ha="right", fontsize=7)
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels(row_labels, fontsize=7)

    for i in range(len(models)):
        for j in range(len(regions)):
            value = grid[i, j]
            axis.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=6,
                     color="white" if value < 0.55 else "black")

    axis.set_xticks(np.arange(-0.5, len(regions), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    for spine in axis.spines.values():
        spine.set_visible(False)

    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("ECE", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    log.info("  " + ", ".join(p.name for p in save_figure(
        figure, figure_path(f"ece_by_region_heatmap__{view}_{lesion_class}"))))
    plt.close(figure)


def embedding(backend: str = FLAGSHIP[0], model_name: str = FLAGSHIP[1]) -> None:
    """Decoder region features, t-SNE and UMAP, four view/class panels, full text width."""
    from sklearn.manifold import TSNE
    import umap

    panels = [(v, c) for v in ("anterior", "posterior") for c in ("benign", "malignant")]
    data = {k: load_regions(model_name, "test", *k) for k in panels}
    p95 = {k: reference_p95(model_name, *k) for k in panels}
    usable = [k for k in panels if data[k] is not None and data[k]["scores"].size >= 12 and p95[k]]
    if not usable:
        log.info("  embedding skipped"); return

    apply_house_style()
    figure, axes = plt.subplots(2, len(usable), figsize=(TEXT_WIDTH_IN, 3.9),
                                layout="constrained", squeeze=False)
    scatter = None
    for column, key in enumerate(usable):
        entry = data[key]
        normalized = entry["scores"] / p95[key]
        count = entry["features"].shape[0]
        projections = [
            TSNE(n_components=2, perplexity=min(30, max(5, count - 1)), random_state=42,
                 init="pca").fit_transform(entry["features"]),
            umap.UMAP(n_components=2, n_neighbors=min(15, max(2, count - 1)),
                      random_state=42).fit_transform(entry["features"]),
        ]
        for row, (coords, method) in enumerate(zip(projections, ("t-SNE", "UMAP"))):
            axis = axes[row][column]
            # False positives are drawn as open markers in their own colour rather than as a black
            # ring around a filled point. A ring adds a second mark on top of every false positive,
            # and in the dense clusters the rings merged into a black mass that hid both the colour
            # and the point count. Open against filled is one mark each and reads at print size.
            true_positive = entry["is_true_positive"]
            face = matplotlib.cm.viridis(
                matplotlib.colors.Normalize(vmin=0, vmax=2)(normalized))
            scatter = axis.scatter(coords[true_positive, 0], coords[true_positive, 1],
                                   c=normalized[true_positive], cmap="viridis", s=7, alpha=0.9,
                                   edgecolors="none", vmin=0, vmax=2)
            axis.scatter(coords[~true_positive, 0], coords[~true_positive, 1], facecolors="none",
                         edgecolors=face[~true_positive], s=11, linewidths=0.55)
            axis.set_xticks([]); axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(f"{key[0]}, {key[1]}", fontsize=8)
            if column == 0:
                axis.set_ylabel(method)
    bar = figure.colorbar(scatter, ax=axes, fraction=0.02, pad=0.01)
    bar.set_label("uncertainty score")
    bar.outline.set_visible(False)
    # Two entries naming the marker encoding. Without them the open marker is unexplained, and the
    # colour bar already accounts for the other channel.
    from matplotlib.lines import Line2D
    figure.legend(
        handles=[Line2D([], [], marker="o", linestyle="none", markersize=3.2,
                        markerfacecolor="0.35", markeredgecolor="none", label="true positive"),
                 Line2D([], [], marker="o", linestyle="none", markersize=3.6,
                        markerfacecolor="none", markeredgecolor="0.35", markeredgewidth=0.7,
                        label="false positive")],
        # "outside lower center" rather than a bbox anchor: constrained layout reserves room for an
        # outside legend, where an anchored one is simply placed and lands on the bottom row.
        loc="outside lower center", ncol=2, frameon=False, fontsize=7,
        handletextpad=0.4, columnspacing=2.0)
    log.info("  " + ", ".join(p.name for p in save_figure(figure, figure_path(f"embedding__{backend}_{model_name}"))))
    plt.close(figure)


def coverage(view: str = VIEW, lesion_class: str = LESION_CLASS) -> None:
    """Retained-region precision against threshold, all nine models, 0.72 text width."""
    figure, axis = new_figure(width_in=0.72 * TEXT_WIDTH_IN, height_in=2.9)
    drawn = 0
    for backend, model_name in MODEL_ORDER:
        test = load_regions(model_name, "test", view, lesion_class)
        p95 = reference_p95(model_name, view, lesion_class)
        if test is None or not p95:
            continue
        normalized = test["scores"] / p95
        precision = [test["is_true_positive"][normalized <= t].mean() if (normalized <= t).any() else np.nan
                     for t in THRESHOLDS]
        style = model_style(backend, model_name)
        axis.plot(THRESHOLDS, precision, color=style.color, linestyle=style.linestyle, linewidth=1.1)
        drawn += 1
    axis.axvline(1.0, color="0.4", linestyle=":", linewidth=1.0)
    axis.set_xlabel("uncertainty threshold")
    axis.set_ylabel("precision of retained regions")
    compact_model_legend(axis, where="below")
    log.info(f"  {drawn} models; " + ", ".join(p.name for p in save_figure(figure, figure_path(f"coverage__{view}_{lesion_class}"))))
    plt.close(figure)


def reliability(view: str = VIEW, lesion_class: str = LESION_CLASS) -> None:
    """Reliability diagram with confidence histogram, flagship model, 0.48 text width."""
    backend, model_name = FLAGSHIP          # the reliability panel is a single-model diagram
    test = load_regions(model_name, "test", view, lesion_class)
    p95 = reference_p95(model_name, view, lesion_class)
    if test is None or not p95:
        log.info("  reliability skipped"); return

    # Region-level reliability: confidence is 1 minus the normalised uncertainty, clipped to [0, 1].
    confidence = np.clip(1.0 - test["scores"] / p95, 0.0, 1.0)
    correct = test["is_true_positive"].astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    index = np.clip(np.digitize(confidence, edges) - 1, 0, 9)
    centres, accuracy, share = [], [], []
    for b in range(10):
        mask = index == b
        centres.append((edges[b] + edges[b + 1]) / 2)
        accuracy.append(correct[mask].mean() if mask.any() else np.nan)
        share.append(mask.mean())

    apply_house_style()
    figure, axes = plt.subplots(2, 1, figsize=(0.48 * TEXT_WIDTH_IN, 3.0), height_ratios=[3, 1],
                               sharex=True, layout="constrained")
    style = model_style(backend, model_name)
    axes[0].plot([0, 1], [0, 1], color="0.6", linestyle=":", linewidth=1.0)
    axes[0].plot(centres, accuracy, color=style.color, marker=style.marker, markersize=3,
                 linewidth=1.1)
    axes[0].set_ylabel("observed precision")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].bar(centres, share, width=0.09, color="0.65", edgecolor="none")
    axes[1].set_ylabel("share")
    axes[1].set_xlabel("confidence")
    axes[1].set_xlim(-0.02, 1.02)
    log.info("  " + ", ".join(p.name for p in save_figure(figure, figure_path(f"reliability__{backend}_{model_name}__{view}_{lesion_class}"))))
    plt.close(figure)


def error_retention(view: str = VIEW, lesion_class: str = LESION_CLASS) -> None:
    """Error-retention curves, all nine models, 0.48 text width."""
    figure, axis = new_figure(width_in=0.48 * TEXT_WIDTH_IN, height_in=3.0)
    drawn = 0
    for backend, model_name in MODEL_ORDER:
        test = load_regions(model_name, "test", view, lesion_class)
        if test is None:
            continue
        order = np.argsort(test["scores"])          # keep the most certain regions first
        errors = (~test["is_true_positive"])[order].astype(float)
        fractions = np.linspace(0.05, 1.0, 20)
        rates = [errors[: max(1, int(f * errors.size))].mean() for f in fractions]
        style = model_style(backend, model_name)
        axis.plot(fractions, rates, color=style.color, linestyle=style.linestyle, linewidth=1.1)
        drawn += 1
    axis.set_xlabel("fraction of regions retained")
    axis.set_ylabel("false-positive rate among retained")
    compact_model_legend(axis, where="below")
    log.info(f"  {drawn} models; " + ", ".join(p.name for p in save_figure(figure, figure_path(f"error_retention__{view}_{lesion_class}"))))
    plt.close(figure)


def main() -> None:
    """Build the manuscript conditions, or every condition with `--all`.

    `--all` exists because 18 of the 26 files in the figure directory had no vector twin. They are
    the sibling conditions of the manuscript figures, left over from scripts that predate the house
    style. Converting the PNGs would embed a raster inside a PDF and gain nothing, so they are
    regenerated from source instead, which produces both formats and the correct typography.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="Every view and lesion class, and the embedding for all nine models.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    log.info(f"text width {TEXT_WIDTH_IN} in; each figure built at its final placed width")
    log.info(f"writing under {FIGURES}")

    conditions = ([(v, c) for v in ("anterior", "posterior") for c in ("benign", "malignant")]
                  if args.all else [(VIEW, LESION_CLASS)])
    for view, lesion_class in conditions:
        log.info(f"condition {view}, {lesion_class}")
        for name, builder in (
            ("  ECE heatmap", ece_heatmap),
            ("  coverage", coverage),
            ("  reliability", reliability),
            ("  error retention", error_retention),
        ):
            log.info(name)
            builder(view, lesion_class)

    models = MODEL_ORDER if args.all else [FLAGSHIP]
    try:
        for backend, model_name in models:
            log.info(f"embedding {backend} {model_name}")
            embedding(backend, model_name)
    finally:
        # The manifest records what is on disk, so it is worth writing even after a figure fails:
        # a run that dies partway should still leave a checkable record of what it did produce.
        log.info("\nThe architecture schematic is built separately by run_architecture_schematics.py.")
        write_manifest()
        problems = validate_manifest()
        log.info("manifest: " + ("clean" if not problems else "\n  " + "\n  ".join(problems)))


if __name__ == "__main__":
    main()
