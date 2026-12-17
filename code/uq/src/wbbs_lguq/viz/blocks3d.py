"""Oblique 3D blocks for architecture schematics.

A convolutional stage is a stack of feature maps, and drawing it as a stack of 2D planes spends a lot
of ink on repetition that carries no information: eight planes say nothing that one block plus a
channel count does not. Each stage is therefore one block whose front face is drawn to scale and
whose depth is a fixed oblique offset.

The projection is oblique rather than true isometric. Oblique keeps the front face an undistorted
rectangle, so a reader compares heights and widths across blocks directly. Isometric would skew every
face and make that comparison a mental rotation.

Two encodings are carried by the front face, and both are stated in the caption rather than on the
canvas:

- **height** stands for spatial resolution, which halves at most stages
- **width** stands for channel count on a log scale, since channels double while resolution halves

Faces are shaded from one base colour: the top lightened, the right side darkened. A single hue per
block keeps the figure readable in greyscale, which section 6 of the figure standard requires.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.patches as mpatches

__all__ = ["Block", "draw_block", "lighten", "darken", "block_face_colors"]

DEPTH = 0.16            # oblique offset, in data units, shared by every block in a figure
TOP_LIGHTEN = 0.34
SIDE_DARKEN = 0.22


def _to_rgb(hex_colour: str) -> tuple[float, float, float]:
    hex_colour = hex_colour.lstrip("#")
    return tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def lighten(hex_colour: str, amount: float = TOP_LIGHTEN) -> tuple[float, float, float]:
    red, green, blue = _to_rgb(hex_colour)
    return tuple(channel + (1.0 - channel) * amount for channel in (red, green, blue))


def darken(hex_colour: str, amount: float = SIDE_DARKEN) -> tuple[float, float, float]:
    red, green, blue = _to_rgb(hex_colour)
    return tuple(channel * (1.0 - amount) for channel in (red, green, blue))


def block_face_colors(hex_colour: str) -> tuple:
    """Front, top, and side colours for one block, all derived from a single hue."""
    return _to_rgb(hex_colour), lighten(hex_colour), darken(hex_colour)


@dataclass(frozen=True)
class Block:
    """One drawn stage. `x` and `y` are the centre of the front face."""
    x: float
    y: float
    width: float
    height: float
    colour: str
    depth: float = DEPTH
    edge: str = "#2B2B2B"
    linewidth: float = 0.45

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2

    @property
    def top(self) -> float:
        return self.y + self.height / 2

    @property
    def bottom(self) -> float:
        return self.y - self.height / 2

    @property
    def back_right(self) -> float:
        """Rightmost extent including the oblique side, which is what a following arrow starts from."""
        return self.right + self.depth


def draw_block(axis, block: Block, zorder: float = 3.0) -> Block:
    """Draw one oblique box: top and side first, then the front face over them.

    Order matters. The front face is drawn last so its edge is unbroken, which is what makes a row of
    overlapping blocks read as separate objects rather than as one ragged shape.
    """
    front, top, side = block_face_colors(block.colour)
    left, right = block.left, block.right
    bottom, upper = block.bottom, block.top
    depth = block.depth

    axis.add_patch(mpatches.Polygon(
        [(left, upper), (right, upper), (right + depth, upper + depth), (left + depth, upper + depth)],
        closed=True, facecolor=top, edgecolor=block.edge, linewidth=block.linewidth,
        zorder=zorder, joinstyle="miter"))
    axis.add_patch(mpatches.Polygon(
        [(right, bottom), (right + depth, bottom + depth), (right + depth, upper + depth),
         (right, upper)],
        closed=True, facecolor=side, edgecolor=block.edge, linewidth=block.linewidth,
        zorder=zorder, joinstyle="miter"))
    axis.add_patch(mpatches.Rectangle(
        (left, bottom), block.width, block.height,
        facecolor=front, edgecolor=block.edge, linewidth=block.linewidth, zorder=zorder + 0.1))
    return block
