"""Region-malignancy shortcut: ground-truth against predicted malignant share, one point per region.

A scatter of what fraction of a bone region's lesion pixels are malignant in the ground truth (x)
against what fraction the model predicts as malignant on the held-out test split (y), against a y=x
reference line. A point above the line means the model over-predicts malignant relative to that
region's real base rate.

The finding this draws: regions with a real malignant-leaning base rate sit furthest above the
reference line, evidence the model uses bone location as a shortcut for the smaller, rarer regions
rather than relying on image appearance alone. A scatter against y=x shows that relationship
directly; an earlier radar version of this figure could only show a per-region gap, not the trend
across regions.

The table is parsed from `context/general/exploratory-uq-analyses.md`, not retyped, so a correction
made there is picked up here rather than silently drifting from it. That table is itself verified:
its own text notes it reproduces the published Skull share (19.03% against 19.0%). Source run:
`nnunet_multihead`, both views, predicted lesion class cross-referenced against ground-truth bone
region, held-out test split, n=293
(`output/analyses/nnunetv2/predicted_lesion_region_bias_a2_dual_head.md`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wbbs_lguq import runlog
from wbbs_lguq.paths import CONTEXT, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path

log = runlog.configure(__file__)

SOURCE_DOC = CONTEXT / "general" / "exploratory-uq-analyses.md"
TABLE_HEADER = "| Region | Ground truth malignant share | Predicted malignant share (test, n=293) |"

PREDICTED_COLOUR = "#D55E00"          # Okabe-Ito vermillion, the malignant colour used throughout


def read_table() -> list[tuple[str, float, float]]:
    """Region name, ground-truth share, predicted share, in the source document's own row order."""
    lines = SOURCE_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index(TABLE_HEADER)
    rows = []
    for line in lines[start + 2:]:            # + 2 skips the header and its --- separator row
        if not line.startswith("|"):
            break
        name, truth, predicted = (cell.strip() for cell in line.strip("|").split("|"))
        rows.append((name, float(truth.rstrip("%")), float(predicted.rstrip("%"))))
    if not rows:
        raise SystemExit(f"No rows read after {TABLE_HEADER!r} in {SOURCE_DOC}")
    return rows


def build(width_in: float, tier: str, dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt

    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    rows = read_table()
    log.info(f"{len(rows)} regions read from {SOURCE_DOC.relative_to(WORKSPACE)}")

    figure, axis = plt.subplots(figsize=(width_in, width_in * 0.85))
    axis.plot([0, 100], [0, 100], color="0.6", linewidth=0.8, linestyle="--", zorder=1)
    axis.scatter([t for _, t, _ in rows], [p for _, _, p in rows], color=PREDICTED_COLOUR, s=18,
                zorder=2)
    # Several regions sit within a few points of each other on this axis (100% predicted share
    # alone holds six), so a fixed offset collides labels. Cycling the vertical offset by x-rank
    # separates any run of close neighbours regardless of how tight the cluster is.
    offsets = [(5, 3), (5, 15), (5, -12)]
    for rank, (name, truth, predicted) in enumerate(sorted(rows, key=lambda r: r[1])):
        dx, dy = offsets[rank % len(offsets)]
        axis.annotate(name, (truth, predicted), textcoords="offset points", xytext=(dx, dy),
                     fontsize=6.5)

    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.set_xlabel("ground truth malignant share")
    axis.set_ylabel("predicted malignant share, test split")
    axis.set_xticks([0, 20, 40, 60, 80, 100])
    axis.set_yticks([0, 20, 40, 60, 80, 100])
    axis.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=7)
    axis.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=7)
    axis.set_aspect("equal")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    written = save_figure(figure, figure_path("region_malignancy_shortcut", tier), dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--dpi", type=int, default=600)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(args.width or 0.62 * TEXT_WIDTH_IN, args.tier, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
