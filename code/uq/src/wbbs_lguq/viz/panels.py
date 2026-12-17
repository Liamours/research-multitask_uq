"""Building blocks for the dataset and pseudo-label example figures.

These five figures share one shape: whole-body views laid out in a grid, sometimes with a mask beside
them and an overlay of the two, grouped inside a dashed box with a title.

**Views are displayed inverted.** Scintigraphy is acquired as counts, so a raw view is a bright
skeleton on a black field: half the panel is solid black, an overlay colour has to fight it, and a
printed page carries a large block of ink. Inverting gives a dark skeleton on white, which is the
conventional reading orientation for these studies and lets a mask palette carry the colour. Every
loader here returns display-ready inverted intensity; `invert=False` recovers the raw polarity for a
figure that needs it.

Nothing here reads a model. These are dataset figures: raw rasters, stored masks, and stored boxes.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# dataset_compressed_io.py sits at repo/ root, outside this package - reached by path. See that
# file's own docstring for why.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dataset_compressed_io import resolve as _resolve_compressed

__all__ = [
    "load_view", "to_rgb", "overlay_labels", "overlay_binary", "colour_lookup",
    "bone_palette", "LESION_COLOURS", "LESION_NAMES",
    "dashed_group", "column_titles", "bare", "crop_rows_with_signal", "BoxRecord",
]

# Okabe-Ito sky blue and vermillion. The proposal figures used green and red, which is the worst
# pairing for the most common colour-vision deficiency; these read as two colours for everyone.
LESION_COLOURS = {1: "#56B4E9", 2: "#D55E00"}
LESION_NAMES = {1: "benign", 2: "malignant"}


def load_view(path: str | Path, invert: bool = True) -> np.ndarray:
    """One whole-body view as float intensity in [0, 1], inverted for display by default.

    Read through `Image.open(...).convert("I")` rather than `convert("L")`: the latter clips 16-bit
    input instead of rescaling it, which saturated a third of the pixels on one external dataset.
    Scaling by the observed maximum keeps every source on the same footing whatever its bit depth.
    """
    image = Image.open(_resolve_compressed(Path(path)))
    array = np.asarray(image if image.mode in ("L", "I") else image.convert("I"), dtype=np.float64)
    if array.ndim == 3:                      # a stored RGB raster, already 8-bit per channel
        array = array[..., :3].mean(axis=2)
    ceiling = array.max()
    normalised = array / ceiling if ceiling > 0 else array
    return 1.0 - normalised if invert else normalised


def to_rgb(grey: np.ndarray) -> np.ndarray:
    return np.repeat(np.clip(grey, 0.0, 1.0)[:, :, None], 3, axis=2)


def _hex_to_rgb(colour: str) -> np.ndarray:
    colour = colour.lstrip("#")
    return np.array([int(colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def colour_lookup(colours: dict[int, str], size: int | None = None) -> np.ndarray:
    """Label value to RGB table, row 0 left black so background never paints."""
    size = size or (max(colours) + 1)
    table = np.zeros((size, 3), dtype=np.float64)
    for label, colour in colours.items():
        table[label] = _hex_to_rgb(colour)
    return table


def overlay_labels(grey: np.ndarray, labels: np.ndarray, lookup: np.ndarray,
                   alpha: float = 0.75) -> np.ndarray:
    """Blend a label map over an inverted view.

    0.75 rather than something lighter: over a near-white inverted body a lower value washes the
    colours out until a region no longer matches its own swatch in the key. Anatomy still shows
    through at this value.
    """
    canvas = to_rgb(grey)
    coloured = lookup[np.clip(labels, 0, len(lookup) - 1)]
    painted = labels > 0
    canvas[painted] = (1 - alpha) * canvas[painted] + alpha * coloured[painted]
    return np.clip(canvas, 0.0, 1.0)


def overlay_binary(grey: np.ndarray, mask: np.ndarray, colour: str,
                   alpha: float = 1.0) -> np.ndarray:
    canvas = to_rgb(grey)
    rgb = _hex_to_rgb(colour)
    canvas[mask] = (1 - alpha) * canvas[mask] + alpha * rgb
    return np.clip(canvas, 0.0, 1.0)


def bone_palette(root: Path) -> tuple[np.ndarray, list[tuple[int, str, str]]]:
    """The authoritative bone-region palette: a lookup table and (label, name, colour) rows.

    The palette file states in its own note that `palette_to_label.json` and `qc_palette.json` must
    not be used for id-to-name mapping, because they sort by hex and so disagree with the trained
    label order.
    """
    data = json.loads(_resolve_compressed(root / "bone_region_palette.json").read_text(encoding="utf-8"))
    regions = [r for r in data["regions"] if r["label"] > 0]
    colours = {r["label"]: "#%02X%02X%02X" % tuple(r["rgb"]) for r in regions}
    rows = [(r["label"], r["name"], colours[r["label"]]) for r in regions]
    return colour_lookup(colours), rows


def crop_rows_with_signal(*masks: np.ndarray, margin: int = 40, minimum: int = 64) -> int:
    """Last row holding any labelled pixel, plus a margin.

    Whole-body views are mostly empty below the knees on a cropped label set, and a figure that keeps
    that emptiness spends most of its height on black. Returns a row count to slice to.
    """
    lowest = 0
    for mask in masks:
        rows = np.nonzero(mask.any(axis=1))[0]
        if rows.size:
            lowest = max(lowest, int(rows[-1]))
    height = masks[0].shape[0] if masks else minimum
    return int(np.clip(lowest + margin, minimum, height))


@dataclass(frozen=True)
class BoxRecord:
    """One annotated box in the raw raster's own pixel coordinates."""
    patient_id: str
    study_id: str
    view: str
    name: str                # the source's own class word, `Normal` or `Abnormal`
    x: int
    y: int
    width: int
    height: int

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.y, self.y + self.height), slice(self.x, self.x + self.width)

    def window(self, shape: tuple[int, int], size: int) -> tuple[slice, slice]:
        """A square window of `size` pixels centred on the box, clipped to the raster."""
        centre_y, centre_x = self.y + self.height // 2, self.x + self.width // 2
        top = int(np.clip(centre_y - size // 2, 0, max(0, shape[0] - size)))
        left = int(np.clip(centre_x - size // 2, 0, max(0, shape[1] - size)))
        return slice(top, top + size), slice(left, left + size)


def dashed_group(figure, rectangle, linewidth: float = 0.7, colour: str = "0.35",
                 radius: float = 0.012) -> None:
    """A rounded dashed box around a set of panels, in figure fractions.

    `rectangle` is (left, bottom, width, height). Drawn on the figure rather than on an axes so it
    can enclose several panels without belonging to any of them.
    """
    from matplotlib.patches import FancyBboxPatch

    left, bottom, width, height = rectangle
    figure.patches.append(FancyBboxPatch(
        (left, bottom), width, height, transform=figure.transFigure,
        boxstyle=f"round,pad=0,rounding_size={radius}", linestyle=(0, (4, 2.5)),
        linewidth=linewidth, edgecolor=colour, facecolor="none", zorder=0))


def column_titles(figure, axes, titles, pad: float = 0.012, size: float = 7.0) -> None:
    """One title above each column, positioned from the axes rather than from a guess."""
    for axis, title in zip(axes, titles):
        box = axis.get_position()
        figure.text(box.x0 + box.width / 2, box.y1 + pad, title, ha="center", va="bottom",
                    fontsize=size)


def bare(axis, frame: bool = True) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        if frame:
            spine.set_linewidth(0.4)
            spine.set_edgecolor("0.7")
        else:
            spine.set_visible(False)
