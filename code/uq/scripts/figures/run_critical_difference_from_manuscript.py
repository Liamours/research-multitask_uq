"""Critical-difference diagrams for the nine-model Friedman/Nemenyi Dice comparison, rebuilt from
the manuscript's own published numbers rather than recomputed from source.

`run_figure_critical_difference.py` recomputes ranks and the critical difference from
`output/evaluations/segmentation_metrics_matrix/per_case_{split}_{backend}.csv`. Those files, and
everything else under `output/`, were permanently deleted 2026-08-21/22
(`C:\\agent\\skills\\files_mover\\context\\incident-2026-08-21-junction-data-loss.md`). The manuscript
was compiled 2026-08-19, before the incident, and its written numbers are exactly the recomputation's
output at that time, so they are reused here as the source instead of failing on the missing CSVs.
Confirmed matching main.tex on 2026-08-22 (data unchanged since 2026-08-19; surrounding prose,
other figures, and file layout have changed).

Numbers, from the pre-ANM manuscript, archived 2026-08-25 at
`draft/archive/2026-08-25/latex/main.tex` (see `context/general/manuscript-plan.md`):
- Average Dice ranks per model per condition: `tab:ranks` (around line 682).
- Nemenyi critical difference per condition: `tab:friedman`, rightmost column (around line 659).

This script only supplies the numbers; `draw_critical_difference()`, the actual rendering (Demsar
2006 layout, colourblind-safe per-model styling from `model_style`, the clique-bar algorithm), is
imported unchanged from `run_figure_critical_difference.py` rather than reimplemented.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_figure_critical_difference import draw_critical_difference  # noqa: E402

from wbbs_lguq import runlog  # noqa: E402
from wbbs_lguq.paths import WORKSPACE  # noqa: E402
from wbbs_lguq.viz.figure_output import figure_path  # noqa: E402
from wbbs_lguq.viz.figure_style import MODEL_ORDER  # noqa: E402

log = runlog.configure(__file__)

# (backend, name) -> {condition: rank}, transcribed directly from tab:ranks. Keyed explicitly by
# model rather than pasted positionally, since the table's row order (grouped by CBAM family) does
# not match MODEL_ORDER's (paired by topology within each family) and a positional paste would
# silently transpose values between models.
RANKS: dict[tuple[str, str], dict[str, float]] = {
    ("nnunet", "nnunet_single"): {"anterior_benign": 5.43, "anterior_malignant": 5.18,
                                  "posterior_benign": 5.82, "posterior_malignant": 4.69},
    ("nnunet", "nnunet_multihead"): {"anterior_benign": 4.09, "anterior_malignant": 4.70,
                                     "posterior_benign": 4.03, "posterior_malignant": 4.31},
    ("nnunet", "nnunet_multidecoder"): {"anterior_benign": 4.37, "anterior_malignant": 4.68,
                                        "posterior_benign": 4.85, "posterior_malignant": 4.35},
    ("nnunet", "nnunetcbam_single"): {"anterior_benign": 4.78, "anterior_malignant": 4.88,
                                      "posterior_benign": 5.04, "posterior_malignant": 4.80},
    ("nnunet", "nnunetcbam_multihead"): {"anterior_benign": 8.04, "anterior_malignant": 6.66,
                                         "posterior_benign": 8.14, "posterior_malignant": 7.10},
    ("nnunet", "nnunetcbam_multidecoder"): {"anterior_benign": 4.55, "anterior_malignant": 4.50,
                                            "posterior_benign": 4.62, "posterior_malignant": 4.48},
    ("segformer", "segformer_single"): {"anterior_benign": 4.66, "anterior_malignant": 4.99,
                                        "posterior_benign": 4.49, "posterior_malignant": 5.25},
    ("segformer", "segformer_multihead"): {"anterior_benign": 4.38, "anterior_malignant": 4.75,
                                           "posterior_benign": 4.01, "posterior_malignant": 4.92},
    ("segformer", "segformer_multidecoder"): {"anterior_benign": 4.70, "anterior_malignant": 4.67,
                                              "posterior_benign": 4.01, "posterior_malignant": 5.09},
}

CRITICAL_DIFFERENCE = {"anterior_benign": 0.746, "anterior_malignant": 1.145,
                       "posterior_benign": 0.821, "posterior_malignant": 1.246}

CONDITIONS = ("anterior_benign", "anterior_malignant", "posterior_benign", "posterior_malignant")


def main() -> None:
    parser = runlog.add_logging_arguments(__import__("argparse").ArgumentParser(description=__doc__))
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    missing = [key for key in MODEL_ORDER if key not in RANKS]
    if missing:
        raise SystemExit(f"RANKS is missing {missing}; MODEL_ORDER has changed since this was written")

    written = []
    for condition in CONDITIONS:
        ranks = np.array([RANKS[key][condition] for key in MODEL_ORDER])
        destination = figure_path(f"critical_difference__test_{condition}_dice", "candidates")
        paths = draw_critical_difference(ranks, CRITICAL_DIFFERENCE[condition], destination=destination)
        log.info(f"{destination.name}: CD={CRITICAL_DIFFERENCE[condition]:.3f}")
        written.extend(paths)

    log.info(f"\nWrote {len(written)} file(s):")
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
