"""The three figure types the batch was still missing: reliability diagrams, per-region heatmaps,
and error-retention curves.

All three read artefacts already on disk rather than re-running inference, so this is CPU work.

- **Reliability diagram**, from the per-case ECE bin counts saved by `run_ece_by_region_percase_ci.py`.
  Bins are pooled across cases, then accuracy is plotted against mean confidence. A model sitting
  below the diagonal is overconfident in that bin.
- **Per-region heatmap**, ECE by bone region across models, from
  `output/evaluations/ece_calibration/ece_by_bone_region_matrix.csv`.
- **Error-retention curve**, from the UQ lane's region records. Regions are sorted by uncertainty,
  the most uncertain are discarded first, and the false-positive rate among what remains is plotted
  against the fraction retained. A useful uncertainty score pushes that curve down on the left.

Styling comes from `viz/figure_style.py`, so these match the critical-difference diagrams.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wbbs_lguq.viz.figure_style import MODEL_ORDER, PROSE_NAMES, apply_house_style, model_style, new_figure
from wbbs_lguq.paths import EVALUATIONS, VISUALIZATIONS, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

ECE_ROOT = EVALUATIONS / "ece_calibration"
FILTERING_ROOT = WBBS_FILTERING
# Superseded: run_manuscript_figures.py is the producer of these subjects and builds them at their
# placed width. This script writes full-width versions, so its output is a working artefact and
# goes under output/visualizations/, never into output/figures/.
OUTPUT_ROOT = VISUALIZATIONS / "figure_drafts"

NUM_BINS = 15


def reliability_diagram() -> Path | None:
    """Accuracy against confidence, pooled over cases, from the saved per-case bin counts."""
    npz_path = ECE_ROOT / "ece_by_bone_region_percase_nnunet_multihead_anterior_malignant.npz"
    if not npz_path.is_file():
        log.info(f"  skipped, missing {npz_path.name}")
        return None

    data = np.load(npz_path, allow_pickle=True)
    counts = data["counts"].sum(axis=(0, 1))          # [bins]
    confidence = data["confidence"].sum(axis=(0, 1))
    correct = data["correct"].sum(axis=(0, 1))

    nonzero = counts > 0
    bin_confidence = confidence[nonzero] / counts[nonzero]
    bin_accuracy = correct[nonzero] / counts[nonzero]
    weights = counts[nonzero] / counts.sum()
    ece = float(np.sum(weights * np.abs(bin_accuracy - bin_confidence)))

    figure, (axis, bar_axis) = new_figure(width_in=4.2, height_in=5.0, nrows=2,
                                          gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.5", linewidth=1, label="perfect calibration")
    style = model_style("nnunet", "nnunet_multihead")
    axis.plot(bin_confidence, bin_accuracy, marker=style.marker, color=style.color,
              linewidth=1.4, label=style.label)
    axis.fill_between(bin_confidence, bin_accuracy, bin_confidence, color=style.color, alpha=0.15)
    axis.set_ylabel("accuracy")
    axis.set_ylim(0, 1)
    axis.set_title(f"Reliability, malignant foreground pixels\nanterior, test split, ECE = {ece:.4f}")
    axis.legend(loc="upper left")

    bar_axis.bar(bin_confidence, weights, width=1.0 / NUM_BINS * 0.9, color=style.color, alpha=0.6)
    bar_axis.set_xlabel("confidence")
    bar_axis.set_ylabel("share of pixels")
    bar_axis.set_xlim(0, 1)

    destination = OUTPUT_ROOT / "reliability_nnunet_multihead_anterior_malignant.png"
    figure.savefig(destination)
    plt.close(figure)
    log.info(f"  {destination.name}, ECE={ece:.4f}")
    return destination


def per_region_heatmap() -> Path | None:
    """ECE by bone region across every model, one cell per model and region."""
    matrix_path = ECE_ROOT / "ece_by_bone_region_matrix.csv"
    if not matrix_path.is_file():
        log.info(f"  skipped, missing {matrix_path.name}")
        return None

    with matrix_path.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["view"] == "anterior" and r["lesion_target"] == "malignant"]
    if not rows:
        log.info("  skipped, no anterior/malignant rows")
        return None

    models = [m for m in MODEL_ORDER if any(r["model"] == m[1] for r in rows)]
    regions = sorted({r["region_name"] for r in rows})
    grid = np.full((len(models), len(regions)), np.nan)
    for row in rows:
        key = next((i for i, m in enumerate(models) if m[1] == row["model"]), None)
        if key is None:
            continue
        grid[key, regions.index(row["region_name"])] = float(row["ece"])

    apply_house_style()
    figure, axis = plt.subplots(figsize=(7.6, 0.42 * len(models) + 1.9), layout="constrained")
    image = axis.imshow(grid, cmap="magma_r", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(regions)))
    axis.set_xticklabels(regions, rotation=45, ha="right")
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels([PROSE_NAMES[m] for m in models])
    axis.set_title("Expected calibration error by bone region\nanterior, malignant, test split")
    axis.grid(False)
    for i in range(len(models)):
        for j in range(len(regions)):
            if np.isfinite(grid[i, j]):
                axis.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=6,
                          color="white" if grid[i, j] > 0.55 else "black")
    # The house style turns constrained layout on, which cannot be combined with tight_layout once
    # a colorbar exists; matplotlib raises rather than silently picking one.
    figure.colorbar(image, ax=axis, label="ECE, lower is better", shrink=0.85)

    destination = OUTPUT_ROOT / "ece_by_region_heatmap_anterior_malignant.png"
    figure.savefig(destination)
    plt.close(figure)
    log.info(f"  {destination.name}, {len(models)} models x {len(regions)} regions")
    return destination


def error_retention_curves(view: str, lesion_target: str) -> Path | None:
    """False-positive rate among retained regions as the most uncertain are discarded."""
    curves = []
    for backend, model_name in MODEL_ORDER:
        path = FILTERING_ROOT / model_name / "methods" / "test" / view / lesion_target / "records.jsonl"
        if not path.is_file():
            continue
        scores, is_false_positive = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            for region in record.get("regions") or []:
                if "lguq" not in region:
                    continue
                scores.append(float(region["lguq"]))
                is_false_positive.append(int(region.get("ground_truth_overlap_pixels", 0)) == 0)
        if len(scores) < 20:
            continue
        order = np.argsort(np.asarray(scores))          # least uncertain first
        ordered = np.asarray(is_false_positive)[order]
        retained = np.arange(1, ordered.size + 1) / ordered.size
        fp_rate = np.cumsum(ordered) / np.arange(1, ordered.size + 1)
        curves.append(((backend, model_name), retained, fp_rate, ordered.size))

    if not curves:
        log.info(f"  skipped {view}/{lesion_target}, no records")
        return None

    figure, axis = new_figure(width_in=5.4, height_in=4.0)
    for key, retained, fp_rate, count in curves:
        style = model_style(*key)
        axis.plot(retained, fp_rate, color=style.color, linestyle=style.linestyle,
                  linewidth=1.4, label=f"{style.label} (n={count})")
    axis.set_xlabel("fraction of regions retained, least uncertain first")
    axis.set_ylabel("false-positive rate among retained")
    axis.set_title(f"Error retention by LGUQ score\n{view}, {lesion_target}, test split")
    axis.legend(loc="upper left", fontsize=6)

    destination = OUTPUT_ROOT / f"error_retention_{view}_{lesion_target}.png"
    figure.savefig(destination)
    plt.close(figure)
    log.info(f"  {destination.name}, {len(curves)} models")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    written = []
    log.info("reliability diagram")
    written.append(reliability_diagram())
    log.info("per-region heatmap")
    written.append(per_region_heatmap())
    log.info("error-retention curves")
    for view in ("anterior", "posterior"):
        for lesion_target in ("benign", "malignant"):
            written.append(error_retention_curves(view, lesion_target))

    produced = [w for w in written if w is not None]
    log.info(f"\nWrote {len(produced)} figure(s) to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
