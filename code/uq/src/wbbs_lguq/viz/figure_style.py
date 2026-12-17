"""Shared figure styling for the manuscript.

The authority for these choices is `context/general/figure-standard.md`. If this file and that
document disagree, the document is right and this file needs fixing.

Summary of what is enforced here: Times New Roman, no main titles, no gridlines, no top or right
spines, legends outside the axes, Okabe-Ito for categories, viridis for continuous scales, PDF output
with embedded fonts. One model keeps the same colour, marker, and line style in every figure.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe and Ito (2008), colour-vision-deficiency safe.
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

SINGLE_COLUMN_IN = 3.5
DOUBLE_COLUMN_IN = 7.16
MAX_HEIGHT_IN = 9.0

# Full text width of the target layout. Every manuscript figure is built at
# `fraction * TEXT_WIDTH_IN` so it is placed without scaling; scaling would shrink the fonts below
# the 6 pt floor. Change this one value if the target class changes, then rebuild every figure.
#
# Measured from the compiled manuscript on 2026-08-12: \textwidth is 472.03 pt, which is 6.53 in,
# on letterpaper with 2.5 cm margins, single column. An earlier value of 7.16 assumed a two-column
# article and made every figure about 9.6 percent too wide, so placement scaled them down and the
# stated 6 pt floor landed near 5.5 pt on the page.
#
# This is only stable once the target class is fixed. A4 with the same margins gives 6.30 in, and a
# genuine two-column Springer class would be near 7.16 in. Re-measure if the class changes.
TEXT_WIDTH_IN = 6.53

CONTINUOUS_COLORMAP = "viridis"

PROSE_NAMES: dict[tuple[str, str], str] = {
    ("nnunet", "nnunet_single"): "nnU-Net, single-task",
    ("nnunet", "nnunetcbam_single"): "nnU-Net + CBAM, single-task",
    ("nnunet", "nnunet_multihead"): "nnU-Net, multi-task-head",
    # Alias for the same checkpoint as nnunet_multihead, see nnunet_wbbs.py's matching entry.
    ("nnunet", "nnunet_late"): "nnU-Net, Late Fission",
    ("nnunet", "nnunetcbam_multihead"): "nnU-Net + CBAM, multi-task-head",
    ("nnunet", "nnunet_multidecoder"): "nnU-Net, multi-task-decoder",
    # Alias for the same checkpoint as nnunet_multidecoder, see nnunet_wbbs.py's matching entry.
    ("nnunet", "nnunet_early"): "nnU-Net, Early Fission",
    ("nnunet", "nnunetcbam_multidecoder"): "nnU-Net + CBAM, multi-task-decoder",
    ("nnunet", "nnunet_earlymid"): "nnU-Net, Early-Mid Fission",
    ("nnunet", "nnunetcbam_earlymid"): "nnU-Net + CBAM, Early-Mid Fission",
    ("nnunet", "nnunet_mid"): "nnU-Net, Mid Fission",
    ("nnunet", "nnunetcbam_mid"): "nnU-Net + CBAM, Mid Fission",
    ("segformer", "segformer_single"): "SegFormer, single-task",
    ("segformer", "segformer_multihead"): "SegFormer, multi-task-head",
    ("segformer", "segformer_late"): "SegFormer, Late Fission",
    ("segformer", "segformer_multidecoder"): "SegFormer, multi-task-decoder",
    ("segformer", "segformer_early"): "SegFormer, Early Fission",
    ("segformer", "segformer_mid"): "SegFormer, Middle Fission",
}
MODEL_ORDER = list(PROSE_NAMES)

# Architecture and CBAM flag per model, used to build the palettes.
_ARCHITECTURE: dict[tuple[str, str], str] = {
    ("nnunet", "nnunet_single"): "single-task",
    ("nnunet", "nnunetcbam_single"): "single-task",
    ("nnunet", "nnunet_multihead"): "multi-task-head",
    ("nnunet", "nnunet_late"): "multi-task-head",
    ("nnunet", "nnunetcbam_multihead"): "multi-task-head",
    ("nnunet", "nnunet_multidecoder"): "multi-task-decoder",
    ("nnunet", "nnunet_early"): "multi-task-decoder",
    ("nnunet", "nnunetcbam_multidecoder"): "multi-task-decoder",
    # No dedicated 4th category exists yet in _ARCHITECTURE_COLOR/_TOPOLOGY_LINESTYLE (both still
    # 3-way: single-task/multi-task-head/multi-task-decoder). Grouped with multi-task-decoder as the
    # closest existing category (both are decoder-fission variants, unlike Late Fission's single
    # shared decoder) rather than inventing a new color/linestyle unprompted - revisit when the
    # planned 4-fission-point figure (intent.md) is actually designed.
    ("nnunet", "nnunet_earlymid"): "multi-task-decoder",
    ("nnunet", "nnunetcbam_earlymid"): "multi-task-decoder",
    ("nnunet", "nnunet_mid"): "multi-task-decoder",
    ("nnunet", "nnunetcbam_mid"): "multi-task-decoder",
    ("segformer", "segformer_single"): "single-task",
    ("segformer", "segformer_multihead"): "multi-task-head",
    ("segformer", "segformer_late"): "multi-task-head",
    ("segformer", "segformer_multidecoder"): "multi-task-decoder",
    ("segformer", "segformer_early"): "multi-task-decoder",
    ("segformer", "segformer_mid"): "multi-task-decoder",
}
_USES_CBAM = {k for k in MODEL_ORDER if k[1].startswith("nnunetcbam")}

PaletteOption = Literal["architecture", "backend", "distinct"]
# Chosen by the project owner on 2026-08-13 from `candidates/palette_options.pdf`, with one change:
# nnU-Net + CBAM was a lightened blue and is now its own hue, so the CBAM distinction is carried by
# colour rather than by shade. Three hues and three line styles then separate all nine models with no
# shading at all, and the legend needs six entries rather than nine.
PALETTE_OPTION: PaletteOption = "backend"


@dataclass(frozen=True)
class ModelStyle:
    color: str
    marker: str
    linestyle: str
    label: str


def _lighten(hex_color: str, amount: float = 0.45) -> str:
    """Blend a colour toward white, used for the CBAM variant of an architecture."""
    hex_color = hex_color.lstrip("#")
    red, green, blue = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda channel: int(round(channel + (255 - channel) * amount))  # noqa: E731
    return f"#{mix(red):02X}{mix(green):02X}{mix(blue):02X}"


_ARCHITECTURE_COLOR = {
    "single-task": OKABE_ITO["blue"],
    "multi-task-head": OKABE_ITO["bluish_green"],
    "multi-task-decoder": OKABE_ITO["vermillion"],
}
_BACKEND_BASE = {"nnunet": OKABE_ITO["blue"], "segformer": OKABE_ITO["vermillion"]}
_BACKEND_MARKER = {"nnunet": "o", "segformer": "s"}

# Paul Tol's muted purple. Okabe-Ito's only purple is `reddish_purple` #CC79A7, which renders as a
# light pink rather than a purple and sits noticeably lower in contrast against white than the blue
# and the vermillion at the 1.1 pt line width these figures use. Tol's palettes are the other
# standard colour-vision-safe reference, and this hue reads as purple, holds at thin line widths, and
# stays separable from both neighbours.
TOL_MUTED_PURPLE = "#882E72"

# The `backend` palette: one hue per model family, one line style per task-sharing topology. CBAM is
# a family rather than a shade of nnU-Net, because a lightened blue against blue is hard to follow as
# a thin line and impossible in greyscale.
_FAMILY_COLOR = {
    "nnU-Net": OKABE_ITO["blue"],
    "nnU-Net + CBAM": TOL_MUTED_PURPLE,
    "SegFormer": OKABE_ITO["vermillion"],
}
_TOPOLOGY_LINESTYLE = {"single-task": "-", "multi-task-head": "--", "multi-task-decoder": ":"}


def family_of(backend: str, model_name: str) -> str:
    """Reader-facing family name: the part of a model's label before the comma."""
    if backend == "segformer":
        return "SegFormer"
    return "nnU-Net + CBAM" if model_name.startswith("nnunetcbam") else "nnU-Net"

# Paul Tol's "muted" qualitative scheme, built for up to nine categories with no reused hue.
# https://personal.sron.nl/~pault/
TOL_MUTED_QUALITATIVE_9 = [
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#44AA99",  # teal
    "#117733",  # green
    "#999933",  # olive
    "#DDCC77",  # sand
    "#CC6677",  # rose
    "#882255",  # wine
    "#AA4499",  # purple
]
_DISTINCT_COLORS = TOL_MUTED_QUALITATIVE_9


def model_style(backend: str, model_name: str, option: PaletteOption | None = None) -> ModelStyle:
    """Colour, marker, line style, and reader-facing label for one model.

    Stable across every figure, so a reader can follow one model through the paper. See
    `figure-standard.md` section 4 for what each option encodes and why `architecture` is default.
    """
    key = (backend, model_name)
    if key not in PROSE_NAMES:
        raise KeyError(f"No style registered for {key!r}. Known: {MODEL_ORDER}")
    option = option or PALETTE_OPTION
    label = PROSE_NAMES[key]
    marker = _BACKEND_MARKER[backend]

    if option == "architecture":
        base = _ARCHITECTURE_COLOR[_ARCHITECTURE[key]]
        color = _lighten(base) if key in _USES_CBAM else base
        linestyle = "--" if backend == "segformer" else "-"
    elif option == "backend":
        color = _FAMILY_COLOR[family_of(backend, model_name)]
        linestyle = _TOPOLOGY_LINESTYLE[_ARCHITECTURE[key]]
    elif option == "distinct":
        color = _DISTINCT_COLORS[MODEL_ORDER.index(key)]
        linestyle = "-"
    else:
        raise ValueError(f"Unknown palette option {option!r}.")

    return ModelStyle(color=color, marker=marker, linestyle=linestyle, label=label)


def apply_house_style() -> None:
    """Set the shared rcParams. Call once before creating a figure."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,     # embed TrueType so text stays selectable
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,     # no gridlines, see standard section 5
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "figure.constrained_layout.use": True,
        "image.cmap": CONTINUOUS_COLORMAP,
    })


def new_figure(width_in: float = DOUBLE_COLUMN_IN, height_in: float = 4.0, **kwargs):
    """A figure at a column width from the standard. No title is ever set here, by rule 1."""
    if height_in > MAX_HEIGHT_IN:
        raise ValueError(f"height_in {height_in} exceeds the {MAX_HEIGHT_IN} in limit.")
    apply_house_style()
    return plt.subplots(figsize=(width_in, height_in), **kwargs)


def panel_label(axis, letter: str) -> None:
    """Put a panel letter at the top left, outside the data area."""
    axis.text(-0.08, 1.04, letter, transform=axis.transAxes, fontsize=9, fontweight="bold",
              va="bottom", ha="left")


def legend_outside(axis, where: Literal["right", "below"] = "right", ncol: int = 1, **kwargs):
    """Place a legend outside the axes so it can never cover data, per rule 2."""
    if where == "right":
        return axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=ncol,
                           borderaxespad=0.0, **kwargs)
    return axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol,
                       borderaxespad=0.0, **kwargs)


def compact_model_legend(axis, where: Literal["right", "below"] = "below", **kwargs):
    """A legend that names the two encodings rather than all nine models.

    Nine individual entries do not fit a 3.44 in figure at 7 pt. Both supported palettes separate the
    models by two independent factors, so the legend lists the factors instead: six entries under
    `backend`, five under `architecture`. `distinct` has no factor structure to summarise and needs
    `legend_outside` with per-model entries.
    """
    from matplotlib.lines import Line2D

    if PALETTE_OPTION == "backend":
        handles = [Line2D([], [], color=colour, linestyle="-", label=name)
                   for name, colour in _FAMILY_COLOR.items()]
        handles += [Line2D([], [], color="0.35", linestyle=style, label=topology)
                    for topology, style in _TOPOLOGY_LINESTYLE.items()]
        columns = 3
    elif PALETTE_OPTION == "architecture":
        handles = [Line2D([], [], color=colour, linestyle="-", label=name)
                   for name, colour in _ARCHITECTURE_COLOR.items()]
        handles += [Line2D([], [], color="0.35", linestyle="-", label="nnU-Net"),
                    Line2D([], [], color="0.35", linestyle="--", label="SegFormer")]
        columns = 3
    else:
        raise ValueError(
            f"compact_model_legend has no factor summary for the {PALETTE_OPTION!r} palette. "
            "Use legend_outside with per-model entries instead."
        )

    if where == "right":
        return axis.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                           borderaxespad=0.0, **kwargs)
    return axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=columns, borderaxespad=0.0, columnspacing=1.0, handlelength=1.6, **kwargs)


def save_figure(figure, destination: Path, tight: bool = True, dpi: int | None = None) -> list[Path]:
    """Write PDF for the manuscript and PNG for previewing. Returns what was written.

    `tight` trims whitespace, which is right for a plot whose legend sits outside the axes and whose
    exact margins are not load bearing. Pass `tight=False` when the figure solved its own geometry,
    for example an image grid whose panels must keep a fixed aspect and whose saved width must equal
    the figsize exactly; trimming would change that width and break the placement guarantee.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = destination.with_suffix(".pdf")
    png_path = destination.with_suffix(".png")
    # `bbox_inches=None` does not disable trimming: matplotlib falls back to rcParams['savefig.bbox'],
    # which this house style sets to "tight". Overriding the rcParam is the only way to get a file
    # whose width equals the figsize exactly.
    # `dpi` raises the raster resolution of the PNG for figures built out of images. The default 600
    # is ample for line art, but a 256-pixel-wide scintigraphy view placed at about an inch lands
    # near 250 pixels per inch natively, and at 600 the label text around it is only just crisp.
    # Raising it sharpens the type and gives the image room, at the cost of a larger file.
    overrides = {"savefig.bbox": "tight" if tight else None}
    if dpi is not None:
        overrides["savefig.dpi"] = dpi
    with mpl.rc_context(overrides):
        figure.savefig(pdf_path)
        figure.savefig(png_path)
    return [pdf_path, png_path]
