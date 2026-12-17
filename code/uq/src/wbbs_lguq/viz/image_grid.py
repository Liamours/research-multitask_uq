"""Panel geometry for figures built out of scan images.

Three figure scripts each solved this separately. They are not the same layout: the qualitative
figure is a plain grid, the filtering figure adds a left gutter for row labels, and the bone-label
figure puts a caption band above each row. What they share is the arithmetic and, more importantly,
the reason the arithmetic is written by hand at all.

**Why not `subplots` and `subplots_adjust`.** Under this house style's rcParams a layout engine
survives both `layout="none"` and `figure.subplots_adjust()` and then silently overrides them. On the
qualitative figure a requested top of 0.9574 measured 0.9628 and the bottom margin vanished
completely, dropping the legend onto the last row of panels. `figure.add_axes` has no engine, so the
fractions asked for are the fractions used. Panels then hold their aspect exactly, which matters
because a scan view stretched even slightly misrepresents the data.

**Sizes are given in inches and converted here.** Figure fractions depend on the final figure height,
which is itself derived from the panel size, so computing fractions by hand in a script is where the
arithmetic slips. Give inches; get axes.

Pair this with `save_figure(..., tight=False)`: trimming would change the saved width and break the
placed-width guarantee that the whole layout exists to satisfy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["GridSpec", "ImageGrid", "build_grid", "bare_image_axis"]


@dataclass(frozen=True)
class GridSpec:
    """One image grid, in inches. Fractions are never given by a caller.

    `panel_aspect` is panel height divided by panel width, so a 1024 by 256 view cropped to 640 rows
    at 256 columns passes 640 / 256.
    """
    figure_width_in: float
    rows: int
    columns: int
    panel_aspect: float
    left_in: float = 0.0
    right_in: float = 0.0
    header_in: float = 0.0
    footer_in: float = 0.0
    gutter_in: float = 0.0          # left column reserved for row labels
    row_caption_in: float = 0.0     # band above each row, for a per-row caption
    gap_in: float = 0.0             # between columns
    row_gap_in: float | None = None  # between rows, defaults to gap_in
    # A gap can be given instead as a fraction of the panel side, which is how a figure whose panels
    # must stay square-ish is naturally specified. The two forms solve to the same panel width; give
    # one or the other, never both.
    gap_ratio: float | None = None
    row_gap_ratio: float | None = None
    # The two specification modes. By default the panel width falls out of the margins, which is what
    # a figure filling its text width wants. Pinning the panel instead lets the right margin absorb
    # the remainder, which is what a figure with a fixed-size image and a label gutter wants.
    fixed_panel_width_in: float | None = None

    def __post_init__(self) -> None:
        if self.gap_ratio is not None and self.gap_in:
            raise ValueError("Give gap_in or gap_ratio, not both.")
        if self.row_gap_ratio is not None and self.row_gap_in:
            raise ValueError("Give row_gap_in or row_gap_ratio, not both.")

    @property
    def panel_width_in(self) -> float:
        if self.fixed_panel_width_in is not None:
            return self.fixed_panel_width_in
        usable = self.figure_width_in - self.left_in - self.right_in - self.gutter_in
        # With a ratio the gap scales with the panel, so the two unknowns are solved together:
        # panel * columns + (columns - 1) * ratio * panel = usable.
        divisor = (self.columns + (self.columns - 1) * self.gap_ratio
                   if self.gap_ratio is not None else self.columns)
        if self.gap_ratio is None:
            usable -= (self.columns - 1) * self.gap_in
        if usable <= 0:
            raise ValueError(
                f"No width left for {self.columns} panels: {self.figure_width_in} in minus margins, "
                f"gutter, and gaps leaves {usable:.3f} in."
            )
        return usable / divisor

    @property
    def column_gap_in(self) -> float:
        return (self.gap_ratio * self.panel_width_in if self.gap_ratio is not None else self.gap_in)

    @property
    def row_gap(self) -> float:
        if self.row_gap_ratio is not None:
            return self.row_gap_ratio * self.panel_height_in
        if self.row_gap_in is not None:
            return self.row_gap_in
        return self.column_gap_in

    @property
    def panel_height_in(self) -> float:
        return self.panel_width_in * self.panel_aspect

    @property
    def figure_height_in(self) -> float:
        rows = self.rows * (self.panel_height_in + self.row_caption_in)
        return rows + (self.rows - 1) * self.row_gap + self.header_in + self.footer_in


@dataclass
class ImageGrid:
    """A figure and its panel axes, plus the fractions used, so a caller can place its own text."""
    figure: object
    axes: np.ndarray
    spec: GridSpec
    panel_width: float = 0.0        # all five are figure fractions
    panel_height: float = 0.0
    row_caption: float = 0.0
    row_tops: tuple[float, ...] = field(default_factory=tuple)
    column_lefts: tuple[float, ...] = field(default_factory=tuple)

    @property
    def left(self) -> float:
        """X of the left edge of the first panel."""
        return self.column_lefts[0]

    def row_label_x(self, pad: float = 0.03) -> float:
        """X for a row label sitting in the gutter, right-aligned against the first panel."""
        return self.column_lefts[0] - pad

    def row_label_y(self, row: int) -> float:
        """Y for a label vertically centred on one row of panels."""
        return self.row_tops[row] - self.row_caption - self.panel_height / 2

    def row_caption_y(self, row: int, offset: float = 0.4) -> float:
        """Y for a caption sitting in the band above one row."""
        return self.row_tops[row] - offset * self.row_caption


def build_grid(spec: GridSpec) -> ImageGrid:
    """Create the figure and place every panel with `add_axes`.

    The figure height is derived, never passed: it follows from the panel size, which follows from
    the width left after margins. That is the whole point of specifying in inches.
    """
    import matplotlib.pyplot as plt

    from wbbs_lguq.viz.figure_style import MAX_HEIGHT_IN, apply_house_style

    apply_house_style()
    height_in = spec.figure_height_in
    if height_in > MAX_HEIGHT_IN:
        raise ValueError(f"Grid is {height_in:.2f} in tall, over the {MAX_HEIGHT_IN} in limit. "
                         f"Reduce rows, crop the panels, or narrow the figure.")

    figure = plt.figure(figsize=(spec.figure_width_in, height_in))
    figure.set_layout_engine("none")            # see the module docstring; an engine overrides this

    panel_width = spec.panel_width_in / spec.figure_width_in
    panel_height = spec.panel_height_in / height_in
    gap_x = spec.column_gap_in / spec.figure_width_in
    gap_y = spec.row_gap / height_in
    caption = spec.row_caption_in / height_in
    first_left = (spec.left_in + spec.gutter_in) / spec.figure_width_in
    grid_top = 1.0 - spec.header_in / height_in

    column_lefts = tuple(first_left + column * (panel_width + gap_x)
                         for column in range(spec.columns))
    row_tops = tuple(grid_top - row * (panel_height + caption + gap_y) for row in range(spec.rows))

    axes = np.empty((spec.rows, spec.columns), dtype=object)
    for row, top in enumerate(row_tops):
        for column, left in enumerate(column_lefts):
            axes[row, column] = figure.add_axes(
                (left, top - caption - panel_height, panel_width, panel_height))

    return ImageGrid(figure=figure, axes=axes, spec=spec, panel_width=panel_width,
                     panel_height=panel_height, row_caption=caption, row_tops=row_tops,
                     column_lefts=column_lefts)


def bare_image_axis(axis, frame: bool = True) -> None:
    """Strip ticks from an image panel, leaving a thin grey frame that separates adjacent panels."""
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        if frame:
            spine.set_linewidth(0.4)
            spine.set_edgecolor("0.6")
        else:
            spine.set_visible(False)
