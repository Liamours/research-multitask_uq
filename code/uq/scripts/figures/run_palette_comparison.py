"""The same plot under all three palette options, so the choice can be made by looking.

Nine models and an eight-colour palette means some encoding has to be shared. The three options in
`figure_style.py` share it differently, and the trade-off is not obvious from the code:

- `architecture` spends three colours on the architecture, line style on the backend, and a lighter
  tint on CBAM. Its legend needs five entries rather than nine, which is what makes it fit a
  0.48-width figure, but the CBAM tint has to be explained in the caption instead of the legend.
- `backend` gives each backend a colour family and separates models within it by shade and line
  style. Two families read cleanly, but six shades of one hue are hard to tell apart in print.
- `distinct` gives each model its own colour, which is the most direct mapping, but Okabe-Ito holds
  eight colours for nine models so one hue is reused, and nine legend entries do not fit a narrow
  figure.

Each panel is drawn with the legend it would really carry, since legend size is most of the argument.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from wbbs_lguq.paths import WORKSPACE

# Must come after SCRIPTS is imported and before the sibling-script import below.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_manuscript_figures as manuscript  # noqa: E402

from wbbs_lguq.viz.figure_style import (  # noqa: E402
    MODEL_ORDER, PROSE_NAMES, TEXT_WIDTH_IN, apply_house_style, model_style, save_figure,
)
from wbbs_lguq.viz.figure_style import _ARCHITECTURE_COLOR  # noqa: E402
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = figure_path("palette_options", "candidates").parent
VIEW, LESION_CLASS = "anterior", "malignant"
OPTIONS = ("architecture", "backend", "distinct")
DESCRIPTION = {
    "architecture": "colour by design, line style by network family",
    "backend": "colour family by network family, shade by design",
    "distinct": "one colour per model",
}


def curves() -> list[tuple[tuple[str, str], np.ndarray, np.ndarray]]:
    """Error-retention curves, the same data the manuscript figure uses."""
    result = []
    for key in MODEL_ORDER:
        test = manuscript.load_regions(key[1], "test", VIEW, LESION_CLASS)
        if test is None:
            continue
        order = np.argsort(test["scores"])
        errors = (~test["is_true_positive"])[order].astype(float)
        fractions = np.linspace(0.05, 1.0, 20)
        rates = np.array([errors[: max(1, int(f * errors.size))].mean() for f in fractions])
        result.append((key, fractions, rates))
    return result


def legend_handles(option: str, drawn: list[tuple[str, str]]) -> list[Line2D]:
    if option == "architecture":
        return [
            Line2D([], [], color=colour, linestyle="-", label=name)
            for name, colour in _ARCHITECTURE_COLOR.items()
        ] + [
            Line2D([], [], color="0.35", linestyle="-", label="nnU-Net"),
            Line2D([], [], color="0.35", linestyle="--", label="SegFormer"),
        ]
    return [
        Line2D([], [], color=(style := model_style(*key, option=option)).color,
               linestyle=style.linestyle, label=PROSE_NAMES[key])
        for key in drawn
    ]


def build() -> None:
    import matplotlib.pyplot as plt

    data = curves()
    drawn = [key for key, _, _ in data]
    apply_house_style()

    figure, axes = plt.subplots(len(OPTIONS), 1, figsize=(TEXT_WIDTH_IN, 6.2),
                                layout="constrained")
    for axis, option in zip(axes, OPTIONS):
        for key, fractions, rates in data:
            style = model_style(*key, option=option)
            axis.plot(fractions, rates, color=style.color, linestyle=style.linestyle, linewidth=1.1)
        axis.set_ylabel("false-positive rate\namong retained")
        axis.set_xlabel("fraction of regions retained")
        axis.legend(handles=legend_handles(option, drawn), loc="center left",
                    bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, fontsize=7,
                    handlelength=1.6)
        axis.text(0.0, 1.06, f"{option}: {DESCRIPTION[option]}", transform=axis.transAxes,
                  ha="left", va="bottom", fontsize=8)

    for path in save_figure(figure, OUTPUT_ROOT / "palette_options"):
        log.info(f"  {path.relative_to(WORKSPACE)}")
    log.info(f"{len(drawn)} models drawn, {VIEW} {LESION_CLASS}")
    log.info("legend entries: architecture 5, backend "
          f"{len(drawn)}, distinct {len(drawn)}")


if __name__ == "__main__":
    build()
