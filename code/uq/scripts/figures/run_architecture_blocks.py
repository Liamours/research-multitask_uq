"""Nine architecture schematics: three model families against three task-sharing topologies.

Each stage is one oblique 3D block rather than a stack of 2D planes. A stack of planes spends its ink
saying "there are several feature maps here", which a channel count says better and smaller.

Everything drawn was read out of the trained artefacts rather than assumed.

**nnU-Net**, from `plans.json` of the trained runs, configuration `2d`: patch 896 x 256, 8 encoder
stages with 32, 64, 128, 256, 512, 512, 512, 512 features, strides 1x1 then 2x2 six times then 2x1,
two convolutions per stage in both encoder and decoder, so the decoder has 7 stages. The deepest
encoder stage is the bottleneck. Skip connections join each encoder stage to the decoder stage at the
same resolution.

**nnU-Net + CBAM**, from the same plans: `encoder: true, decoder: true, bottleneck: true`, so
attention is applied to every encoder stage output, the bottleneck, and after every decoder stage. It
is not confined to the decoder and it is not on the skip path before concatenation.

**SegFormer**, from `output/weights/*/[run]_config.json` and `repositories/segformer_multitask/src/`: MiT-B2,
4 stages, 3, 4, 6 and 3 transformer blocks, channels 64, 128, 320, 512, strides 4, 2, 2, 2, so the
stages sit at 1/4, 1/8, 1/16 and 1/32 of the input. The decoder is `SegFormerDecoder`: a 1x1
projection of every stage to 256 channels, bilinear resize of all four to the 1/4 resolution,
concatenation, then one fused 1x1 convolution with batch normalisation and ReLU.

**The two backends are drawn differently because they are different.** nnU-Net decodes back up a
resolution ladder with skip connections, so it is a U. SegFormer has no ladder and no skips: all four
stages are projected and fused in one step. Drawing SegFormer as a recoloured U-Net would state
something false, which is the mistake that got the earlier traced renders deleted.

Topologies, from the model classes:

- single-task: one decoder, one head, lesion only
- multi-task-head: one decoder, two heads reading the same decoded features
- multi-task-decoder: one shared encoder, two full decoders, one head each
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from wbbs_lguq.paths import WORKSPACE
from wbbs_lguq.viz.blocks3d import Block, draw_block, lighten
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN, _FAMILY_COLOR, apply_house_style, save_figure
from wbbs_lguq import runlog

log = runlog.configure(__file__)

FAMILIES = ("nnU-Net", "nnU-Net + CBAM", "SegFormer")
TOPOLOGIES = ("single-task", "multi-task-head", "multi-task-decoder")

# Verified settings, see the module docstring for where each came from.
NNUNET_FEATURES = (32, 64, 128, 256, 512, 512, 512, 512)
NNUNET_DECODER_STAGES = len(NNUNET_FEATURES) - 1
SEGFORMER_CHANNELS = (64, 128, 320, 512)
SEGFORMER_BLOCKS = (3, 4, 6, 3)
SEGFORMER_REDUCTION = (4, 8, 16, 32)
SEGFORMER_EMBED = 256

ENCODER_GREY = "#9AA1A9"
BOTTLENECK_GREY = "#6E757D"
HEAD_FACE = "#FFFFFF"
EDGE = "#2B2B2B"
ARROW_GREY = "0.42"
SKIP_GREY = "0.60"

# Drawn blocks per side. The networks have 8 encoder and 7 decoder stages; drawing all 15 across a
# 6.53 in figure leaves each about a third of an inch and the resolution taper stops being visible.
# Four blocks a side carry the taper legibly and the true counts are written on the canvas.
DRAWN_ENCODER = 4
DRAWN_DECODER = 4

TALLEST, SHORTEST = 1.30, 0.42
WIDEST, NARROWEST = 0.46, 0.20
STEP = 1.00
LABEL_SIZE = 6.5
STAGE_SIZE = 5.8


def _arrow(axis, start, end, colour: str = ARROW_GREY, linewidth: float = 0.6,
           style: str = "-|>") -> None:
    axis.annotate("", xy=end, xytext=start, zorder=2, arrowprops=dict(
        arrowstyle=f"{style},head_width=0.09,head_length=0.20", color=colour, linewidth=linewidth,
        shrinkA=0, shrinkB=0))


def _height_for(fraction: float) -> float:
    """Block height stands for spatial resolution, compressed so the deepest stage stays visible."""
    return TALLEST - (TALLEST - SHORTEST) * fraction


def _width_for(channels: int, most: int) -> float:
    """Block width stands for channel count on a log scale, since channels double as maps halve."""
    import math
    span = math.log2(most) - math.log2(32)
    position = (math.log2(channels) - math.log2(32)) / span if span else 0.0
    return NARROWEST + (WIDEST - NARROWEST) * position


def _cbam_marker(axis, block: Block) -> None:
    """A filled square on the block's top face, which no arrow or skip line ever crosses."""
    axis.plot([block.x + block.depth * 0.5], [block.top + block.depth * 0.5],
              marker="s", markersize=1.7, color="#111111", zorder=6)


def _caption(axis, y: float, text: str) -> None:
    """Stage counts on one line below the drawing.

    They used to sit beside the row they described, where a skip bracket crossed them. Nothing is
    drawn below the lowest row, so a single line there cannot collide with anything.
    """
    axis.text(-1.50, y - 0.20, text, ha="left", va="top", fontsize=STAGE_SIZE)


def _head(axis, x: float, y: float, label: str, width: float = 1.30) -> None:
    axis.add_patch(mpatches.FancyBboxPatch(
        (x - width / 2, y - 0.15), width, 0.30, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=HEAD_FACE, edgecolor=EDGE, linewidth=0.6, zorder=4))
    axis.text(x, y, label, ha="center", va="center", fontsize=LABEL_SIZE, zorder=5)


def _draw_nnunet(axis, topology: str, cbam: bool, colour: str) -> tuple[float, float, float]:
    """Encoder taper down to the bottleneck, decoder taper back up, skips between equal resolutions.

    Returns the right edge and the vertical extent actually used, so the caller sets limits from the
    drawing rather than guessing and leaving half the canvas empty.
    """
    most = max(NNUNET_FEATURES)
    # Representative depths, evenly spread over the real 8 stages, so the taper is the real taper.
    depths = [round(index * (len(NNUNET_FEATURES) - 1) / DRAWN_ENCODER) for index in range(DRAWN_ENCODER)]

    encoder = []
    for index, depth in enumerate(depths):
        fraction = depth / (len(NNUNET_FEATURES) - 1)
        block = draw_block(axis, Block(
            x=index * STEP, y=0.0, width=_width_for(NNUNET_FEATURES[depth], most),
            height=_height_for(fraction), colour=ENCODER_GREY))
        encoder.append(block)
        if cbam:
            _cbam_marker(axis, block)
        if index:
            _arrow(axis, (encoder[index - 1].back_right, 0.0), (block.left, 0.0))

    bottleneck = draw_block(axis, Block(
        x=DRAWN_ENCODER * STEP, y=0.0, width=_width_for(most, most), height=SHORTEST,
        colour=BOTTLENECK_GREY))
    _arrow(axis, (encoder[-1].back_right, 0.0), (bottleneck.left, 0.0))
    if cbam:
        _cbam_marker(axis, bottleneck)

    axis.text(bottleneck.x + bottleneck.depth / 2, bottleneck.top + 0.16, "bottleneck",
              ha="center", va="bottom", fontsize=STAGE_SIZE)

    def decoder_arm(row_y: float, skip_up: bool) -> list[Block]:
        blocks = []
        start_x = bottleneck.x + STEP
        for index in range(DRAWN_DECODER):
            depth = depths[DRAWN_DECODER - 1 - index]      # deep to shallow, left to right
            fraction = depth / (len(NNUNET_FEATURES) - 1)
            block = draw_block(axis, Block(
                x=start_x + index * STEP, y=row_y,
                width=_width_for(NNUNET_FEATURES[depth], most), height=_height_for(fraction),
                colour=colour))
            blocks.append(block)
            if cbam:
                _cbam_marker(axis, block)
            if index:
                _arrow(axis, (blocks[index - 1].back_right, row_y), (block.left, row_y))
            # Skip from the encoder block at the same resolution. Spans shrink with depth, so the
            # brackets nest and never cross; the shallowest pair takes the outermost lane.
            source = encoder[DRAWN_DECODER - 1 - index]
            lane = 0.22 + 0.17 * (DRAWN_DECODER - 1 - index)
            if abs(row_y) < 1e-6:
                # Same row: the only clear route is over the top of both blocks.
                clearance = max(source.top, block.top) + lane
                start_y, end_y = source.top, block.top
            else:
                # Separate rows: route through the gap between them. Going around the outside would
                # draw a rectangle enclosing the whole figure instead of a connection.
                near_edge = block.bottom if skip_up else block.top
                far_edge = source.top if skip_up else source.bottom
                span = near_edge - far_edge
                clearance = far_edge + span * (0.30 + 0.16 * (DRAWN_DECODER - 1 - index))
                start_y, end_y = far_edge, near_edge
            axis.plot([source.x, source.x, block.x, block.x],
                      [start_y, clearance, clearance, end_y],
                      color=SKIP_GREY, linewidth=0.45, linestyle=(0, (2.2, 1.5)), zorder=1)
        return blocks

    skip_lane = 0.22 + 0.17 * (DRAWN_DECODER - 1)
    if topology == "multi-task-decoder":
        offset = TALLEST + 0.52          # clear of the encoder row, with room for the skip lanes
        right = 0.0
        for row_y, label, up in ((offset, "lesion", True), (-offset, "bone regions", False)):
            blocks = decoder_arm(row_y, up)
            _arrow(axis, (bottleneck.back_right, 0.0), (blocks[0].left, row_y))
            _head(axis, blocks[-1].back_right + 0.90, row_y, label)
            right = max(right, blocks[-1].back_right + 1.60)
        _caption(axis, -offset - TALLEST / 2,
                 "encoder 8 stages, 32 to 512 channels; two decoders, 7 stages each")
        return right, offset + TALLEST / 2 + 0.26, -offset - TALLEST / 2 - 0.62

    blocks = decoder_arm(0.0, True)
    _arrow(axis, (bottleneck.back_right, 0.0), (blocks[0].left, 0.0))
    heads = [(0.0, "lesion")] if topology == "single-task" else [(0.46, "lesion"),
                                                                 (-0.46, "bone regions")]
    for head_y, label in heads:
        _arrow(axis, (blocks[-1].back_right, 0.0), (blocks[-1].back_right + 0.28, head_y))
        _head(axis, blocks[-1].back_right + 0.90, head_y, label)
    _caption(axis, -TALLEST / 2 - 0.22,
             "encoder 8 stages, 32 to 512 channels; decoder 7 stages")
    return blocks[-1].back_right + 1.60, TALLEST / 2 + skip_lane + 0.30, -TALLEST / 2 - 0.84


def _draw_segformer(axis, topology: str, colour: str) -> tuple[float, float, float]:
    """Four transformer stages, then an all-MLP fusion. No ladder back up, no skip connections."""
    most = max(SEGFORMER_CHANNELS)
    encoder = []
    for index, channels in enumerate(SEGFORMER_CHANNELS):
        fraction = index / (len(SEGFORMER_CHANNELS) - 1)
        block = draw_block(axis, Block(
            x=index * STEP * 1.25, y=0.0, width=_width_for(channels, most),
            height=_height_for(fraction), colour=ENCODER_GREY))
        encoder.append(block)
        if index:
            _arrow(axis, (encoder[index - 1].back_right, 0.0), (block.left, 0.0))
        # Left-aligned at the block edge, not centred under it: the fan into the lower fusion leaves
        # each block on the right and a centred label sits directly in its path.
        axis.text(block.left, block.bottom - 0.14,
                  f"{SEGFORMER_BLOCKS[index]} blocks\n{channels} ch, 1/{SEGFORMER_REDUCTION[index]}",
                  ha="left", va="top", fontsize=STAGE_SIZE, linespacing=1.3)

    # The shallowest stage is the tallest, so its two-line label sits lowest of the four.
    lowest_label = min(block.bottom for block in encoder) - 0.14 - 0.36
    apex = [max(block.top for block in encoder)]

    def _projection(start, end, rad: float) -> None:
        """One stage's 1x1 projection into the fusion, curved clear of the stage-to-stage chain.

        Drawn as an arc rather than a straight line: at y = 0 a straight projection lies exactly on
        top of the chain arrow and disappears, which hid the fact that all four stages feed the
        fusion rather than only the last one.

        An `arc3` arc bulges about `|rad| * chord / 2` from its chord, which is what decides how much
        vertical room the drawing needs. Recording it here keeps the caller from having to guess a
        bound and clipping the longest arc, which is what happened when the bound was a constant.
        """
        chord = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
        bulge = abs(rad) * chord / 2
        midpoint = (start[1] + end[1]) / 2
        apex.append(midpoint + bulge if rad < 0 else midpoint - bulge)
        axis.annotate("", xy=end, xytext=start, zorder=2, arrowprops=dict(
            arrowstyle="-|>,head_width=0.07,head_length=0.16", color=SKIP_GREY, linewidth=0.45,
            shrinkA=0, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}"))

    def fusion_arm(row_y: float, label: str) -> Block:
        fuse = draw_block(axis, Block(x=encoder[-1].back_right + 1.55, y=row_y,
                                      width=WIDEST, height=_height_for(0.72), colour=colour))
        # Every stage is projected to 256 channels and resized to a common resolution before being
        # concatenated, so all four converge on the one fused block. No chain into the fusion and no
        # skip: this is the structural difference from the U-shaped backbone.
        for index, block in enumerate(encoder):
            curve = -0.15 + 0.03 * index if row_y >= 0 else 0.15 - 0.03 * index
            _projection((block.x + block.depth / 2, block.top + block.depth / 2),
                        (fuse.left, row_y + fuse.height * 0.30 * (1 if row_y >= 0 else -1)), curve)
        axis.text(fuse.x + fuse.depth / 2, fuse.top + 0.16,
                  f"fuse, {SEGFORMER_EMBED} ch", ha="center", va="bottom", fontsize=STAGE_SIZE)
        if label:
            _head(axis, fuse.back_right + 0.95, row_y, label)
        return fuse

    if topology == "multi-task-decoder":
        offset = TALLEST / 2 + 0.42
        for row_y, label in ((offset, "lesion"), (-offset, "bone regions")):
            fuse = fusion_arm(row_y, label)
        bottom = min(-offset - _height_for(0.72) / 2, lowest_label)
        _caption(axis, bottom, "MiT-B2 encoder; two fused decoders, one per task; no skip connections")
        return fuse.back_right + 1.65, max(apex) + 0.34, bottom - 0.62

    # One fusion for both remaining topologies. multi-task-head differs only in reading it twice.
    fuse = fusion_arm(0.0, "lesion" if topology == "single-task" else "")
    if topology == "multi-task-head":
        for head_y, label in ((0.46, "lesion"), (-0.46, "bone regions")):
            _arrow(axis, (fuse.back_right, 0.0), (fuse.back_right + 0.28, head_y))
            _head(axis, fuse.back_right + 0.95, head_y, label)
    _caption(axis, lowest_label, "MiT-B2 encoder; all four stages projected to 256 channels, "
                                 "resized and fused; no skip connections")
    return fuse.back_right + 1.65, max(apex) + 0.34, lowest_label - 0.62


def draw(axis, family: str, topology: str) -> tuple[float, float]:
    """Draw one schematic and return the data span, so the caller can size the figure to it."""
    colour = _FAMILY_COLOR[family]
    axis.axis("off")
    axis.set_aspect("equal")           # the oblique depth offset shears if x and y scale differently

    axis.text(-1.50, 0.0, "anterior\n+ posterior", ha="left", va="center", fontsize=STAGE_SIZE,
              linespacing=1.3)
    _arrow(axis, (-0.44, 0.0), (-0.26, 0.0))

    if family == "SegFormer":
        right, upper, lower = _draw_segformer(axis, topology, colour)
    else:
        right, upper, lower = _draw_nnunet(axis, topology, family.endswith("CBAM"), colour)

    left = -1.60
    axis.set_xlim(left, right)
    axis.set_ylim(lower, upper)
    return right - left, upper - lower


def legend(axis, family: str, y_anchor: float = -0.04) -> None:
    colour = _FAMILY_COLOR[family]
    handles = [
        mpatches.Patch(facecolor=lighten(ENCODER_GREY, 0.0), edgecolor=EDGE, linewidth=0.5,
                       label="encoder stage"),
        mpatches.Patch(facecolor=lighten(colour, 0.0), edgecolor=EDGE, linewidth=0.5,
                       label="decoder" if family != "SegFormer" else "fused decoder"),
    ]
    if family != "SegFormer":
        handles.append(Line2D([], [], color=SKIP_GREY, linestyle=(0, (2.2, 1.5)), linewidth=0.6,
                              label="skip connection"))
    if family.endswith("CBAM"):
        handles.append(Line2D([], [], color="#111111", marker="s", markersize=2.2, linestyle="none",
                              label="attention"))
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y_anchor),
                ncol=len(handles), borderaxespad=0.0, columnspacing=1.3, handlelength=1.4,
                fontsize=6.5)


def stem_for(family: str, topology: str) -> str:
    family_token = {"nnU-Net": "nnunet", "nnU-Net + CBAM": "nnunet_cbam",
                    "SegFormer": "segformer"}[family]
    return f"architecture__{family_token}_{topology.replace('-', '_')}"


AXES_LEFT, AXES_WIDTH = 0.004, 0.992
LEGEND_IN = 0.30


def build(family: str, topology: str) -> list[Path]:
    """Size the figure to the drawing rather than the other way round.

    The axes hold an equal aspect, so a figure whose height does not match the data span pads the
    difference with blank canvas. The first pass measures the span on a throwaway figure and the
    second draws at the height that span implies, plus a fixed band for the legend.
    """
    apply_house_style()
    import matplotlib.pyplot as plt

    scratch = plt.figure(figsize=(TEXT_WIDTH_IN, 2.0))
    span_x, span_y = draw(scratch.add_axes((0.0, 0.0, 1.0, 1.0)), family, topology)
    plt.close(scratch)

    axes_width_in = TEXT_WIDTH_IN * AXES_WIDTH
    axes_height_in = axes_width_in * span_y / span_x
    height_in = axes_height_in + LEGEND_IN

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, height_in))
    axis = figure.add_axes((AXES_LEFT, LEGEND_IN / height_in, AXES_WIDTH,
                            axes_height_in / height_in))
    draw(axis, family, topology)
    legend(axis, family, y_anchor=-0.03)
    return save_figure(figure, figure_path(stem_for(family, topology), "candidates"), tight=False)


def main() -> None:
    written = []
    for family in FAMILIES:
        for topology in TOPOLOGIES:
            written += build(family, topology)
            log.info(f"  {family}, {topology}")
    log.info(f"\n{len(written)} file(s) at text width {TEXT_WIDTH_IN} in")
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
