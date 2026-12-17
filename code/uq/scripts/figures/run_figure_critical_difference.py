"""Critical-difference diagram for the nine-model Friedman/Nemenyi comparison.

The Demsar (2006) diagram: models on an axis by average rank, best on the left, joined by a bar
wherever their ranks differ by less than the Nemenyi critical difference. A bar means "these models
are not distinguishable at this alpha", which is the part a table of ranks does not communicate well.

Recomputes ranks from the per-case CSVs rather than parsing them out of `summary_{split}.md`, so the
figure cannot drift from the numbers if the summary is regenerated.

CPU only.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wbbs_lguq.evaluation.significance import friedman_nemenyi
from wbbs_lguq.viz.figure_style import (
    MODEL_ORDER, TEXT_WIDTH_IN, model_style, new_figure, save_figure,
)
from wbbs_lguq.paths import EVALUATIONS
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq import runlog

log = runlog.configure(__file__)

MATRIX_ROOT = EVALUATIONS / "segmentation_metrics_matrix"
OUTPUT_ROOT = figure_path("critical_difference", "candidates").parent


def load_scores(split: str, view: str, lesion_class: str, metric: str) -> np.ndarray:
    per_case: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for backend in ("nnunet", "segformer"):
        path = MATRIX_ROOT / f"per_case_{split}_{backend}.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["view"] != view or row["lesion_class"] != lesion_class:
                    continue
                if int(row["target_pixels"]) == 0:  # lesion-present cases only
                    continue
                value = float(row[metric])
                if np.isfinite(value):
                    per_case[row["case_id"]][(row["backend"], row["model"])] = value

    complete = [c for c, per_model in per_case.items() if len(per_model) == len(MODEL_ORDER)]
    if len(complete) < 2:
        raise SystemExit(f"Only {len(complete)} shared cases for {split}/{view}/{lesion_class}.")
    return np.array([[per_case[c][m] for m in MODEL_ORDER] for c in sorted(complete)])


def draw_critical_difference(ranks: np.ndarray, critical_difference: float,
                             destination: Path) -> list[Path]:
    order = np.argsort(ranks)
    ordered_models = [MODEL_ORDER[i] for i in order]
    ordered_ranks = ranks[order]

    low = float(np.floor(ordered_ranks.min() - 0.5))
    high = float(np.ceil(ordered_ranks.max() + 0.5))

    # Cliques: maximal runs of adjacent models whose rank span is within the critical difference.
    cliques = []
    for start in range(len(ordered_ranks)):
        end = start
        while end + 1 < len(ordered_ranks) and ordered_ranks[end + 1] - ordered_ranks[start] <= critical_difference:
            end += 1
        if end > start:
            cliques.append((start, end))
    merged = [c for c in cliques if not any(c != o and c[0] >= o[0] and c[1] <= o[1] for o in cliques)]

    # Full text width, not 6.9: the standard requires a figure to be built at the width it will
    # be placed at, so it is never scaled and never drops below the 6 pt floor.
    figure, axis = new_figure(width_in=TEXT_WIDTH_IN, height_in=3.9)
    axis.set_xlim(high, low)  # best (lowest rank) on the left
    axis.set_ylim(0, 1)
    axis.get_yaxis().set_visible(False)
    for spine in ("left", "right", "bottom"):
        axis.spines[spine].set_visible(False)
    axis.spines["top"].set_visible(True)
    axis.xaxis.set_ticks_position("top")
    axis.xaxis.set_label_position("top")
    axis.set_xlabel("average rank (1 = best)")
    axis.grid(False)

    axis_y = 0.82
    left_count = (len(ordered_models) + 1) // 2
    for index, (model_key, rank) in enumerate(zip(ordered_models, ordered_ranks)):
        style = model_style(*model_key)
        on_left = index < left_count
        row = index if on_left else len(ordered_models) - 1 - index
        text_y = axis_y - 0.11 * (row + 1)
        elbow_x = low + 0.12 * (high - low) if on_left else high - 0.12 * (high - low)
        axis.plot([rank, rank], [axis_y, text_y], color=style.color, linewidth=1.2)
        axis.plot([rank, elbow_x], [text_y, text_y], color=style.color, linewidth=1.2)
        axis.plot([rank], [axis_y], marker=style.marker, color=style.color, markersize=4)
        axis.text(
            elbow_x, text_y, f" {style.label} ({rank:.2f})" if on_left else f"{style.label} ({rank:.2f}) ",
            ha="left" if on_left else "right", va="center", color=style.color, fontsize=8,
        )

    for depth, (start, end) in enumerate(merged):
        bar_y = axis_y + 0.035 + 0.030 * depth
        axis.plot([ordered_ranks[start], ordered_ranks[end]], [bar_y, bar_y],
                  color="0.25", linewidth=2.6, solid_capstyle="butt")

    axis.annotate(
        f"critical difference = {critical_difference:.3f}",
        xy=(0.5, 0.03), xycoords="axes fraction", ha="center", fontsize=8, color="0.3",
    )
    # No title and no subtitle on the canvas, by rule 1 and rule 4. The condition, the shared-case
    # count, and the Friedman statistic belong in the caption; main() prints them so the caption can
    # be written from the run log. The critical-difference value stays: the joining bars encode it,
    # so the diagram is hard to read without it, which is the exception the checklist allows.
    written = save_figure(figure, destination)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--metric", default="dice")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    written = []
    for view in ("anterior", "posterior"):
        for lesion_class in ("benign", "malignant"):
            scores = load_scores(args.split, view, lesion_class, args.metric)
            result = friedman_nemenyi(scores)
            destination = OUTPUT_ROOT / f"critical_difference__{args.split}_{view}_{lesion_class}_{args.metric}"
            paths = draw_critical_difference(
                result.average_ranks, result.critical_difference, destination=destination,
            )
            log.info(f"{destination.name}: n={result.case_count} shared cases, "
                  f"Friedman chi2={result.statistic:.1f}, p={result.p_value:.3g}, "
                  f"CD={result.critical_difference:.3f}")
            written.extend(paths)

    log.info(f"\nWrote {len(written)} figure(s) to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
