"""Malignant Dice against task-sharing design, one line per backbone family.

Shows the paper's central mixed result directly: without CBAM, Dice rises monotonically
single-task -> multi-task-head -> multi-task-decoder on both nnU-Net and SegFormer, but CBAM
inverts that at multi-task-head specifically, dropping below single-task before recovering at
multi-task-decoder. Malignant Dice only (anterior and posterior test cases averaged), per the
project owner's choice; benign is not shown here.

Source numbers are the anterior/posterior malignant columns of `tab:dice` in the pre-ANM manuscript,
archived 2026-08-25 at `draft/archive/2026-08-25/latex/main.tex` (see
`context/general/manuscript-plan.md`) (case-averaged Dice on test cases containing a lesion of that
class), transcribed by hand since no machine-readable per-model Dice file survived the 2026-08-2x
data loss. Anterior and posterior are the unweighted mean of the two column means, not a
case-weighted average (259/110/214/93 lesion-present cases per column, see the table caption) —
close enough for this comparison, but not the same number a case-weighted recompute would give.
"""
from __future__ import annotations

from wbbs_lguq.viz.figure_style import (
    TEXT_WIDTH_IN, OKABE_ITO, apply_house_style, save_figure,
)
from wbbs_lguq.paths import WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq import runlog

log = runlog.configure(__file__)

DESIGNS = ["single-task", "multi-task-head", "multi-task-decoder"]

# anterior-malignant, posterior-malignant mean Dice, from tab:dice in main.tex.
FAMILIES = {
    "nnU-Net": {
        "single-task": (0.3485, 0.4422),
        "multi-task-head": (0.3939, 0.4542),
        "multi-task-decoder": (0.4054, 0.4649),
    },
    "nnU-Net + CBAM": {
        "single-task": (0.3860, 0.4296),
        "multi-task-head": (0.2838, 0.3081),
        "multi-task-decoder": (0.4135, 0.4570),
    },
    "SegFormer": {
        "single-task": (0.3544, 0.4033),
        "multi-task-head": (0.3734, 0.4045),
        "multi-task-decoder": (0.3723, 0.4114),
    },
}

FAMILY_COLOR = {
    "nnU-Net": OKABE_ITO["blue"],
    "nnU-Net + CBAM": "#882E72",  # Tol muted purple, matches the project's existing backbone palette
    "SegFormer": OKABE_ITO["vermillion"],
}
FAMILY_MARKER = {"nnU-Net": "o", "nnU-Net + CBAM": "s", "SegFormer": "^"}


def build() -> list:
    apply_house_style()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(0.62 * TEXT_WIDTH_IN, 2.9))
    x = list(range(len(DESIGNS)))

    for family, values in FAMILIES.items():
        y = [sum(values[design]) / 2 for design in DESIGNS]
        axis.plot(x, y, marker=FAMILY_MARKER[family], color=FAMILY_COLOR[family],
                  linewidth=1.4, markersize=5, label=family)

    axis.set_xticks(x)
    axis.set_xticklabels(DESIGNS)
    axis.set_ylabel("malignant Dice (anterior + posterior mean)")
    axis.set_xlim(-0.25, len(DESIGNS) - 0.75)
    axis.legend(loc="lower right", frameon=False)

    return save_figure(figure, figure_path("dice_by_task_design", "candidates"))


def main() -> None:
    written = build()
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
