"""Hand-drawn architecture schematics for the manuscript's task-sharing-topology figure.

`figure_output.figure_number("architecture_topologies")` gives the current number, derived from
`main.tex` rather than stored here, since a number written in this docstring is exactly the kind of
value that drifted out of sync before (recorded as figure 1, actually figure 4 once three more
figures were inserted ahead of it).

These replace an earlier attempt that rendered the real graphs with visualtorch. That attempt was
deleted because its automatic branch detector labelled a skip connection on the single-task network
as the point where the lesion and bone paths separate, which is false. A schematic drawn from
verified facts is safer than an automatic drawing that can be confidently wrong.

Everything drawn here was read out of the trained plans on 2026-08-12, not assumed:

- `nnUNetPlans{A1,A2,A3}ControlledBatch4CBAM__2d` all use 8 encoder stages, 32 to 512 channels,
  so the decoder has 7 stages.
- Single-task is `MultiTaskDualHeadUNet` with a single task entry. It is the same network as
  multi-task-head with one head rather than two, which is why the two panels look alike.
- Multi-task-decoder is `MultiTaskDualDecoderUNet`: one encoder, two full decoders, one head each.
- CBAM in the trained variants is `encoder: true, decoder: true, bottleneck: true`, so it is applied
  to every encoder stage output, the bottleneck, and after every decoder stage. It is not confined to
  the decoder and it is not on the skip path before concatenation
  (`multitask_components.py` applies it after the stage conv block, `multitask_unet.py` applies the
  encoder adapter to the encoder outputs).

SegFormer carries no CBAM; no `cbam` symbol exists anywhere in `repositories/segformer_multitask`. The three
SegFormer runs use the same three task-sharing topologies, so this figure describes the topology
comparison for both backends and says so in the caption rather than on the canvas.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


from wbbs_lguq.viz.figure_style import (  # noqa: E402
    TEXT_WIDTH_IN,
    apply_house_style,
    save_figure,
)
from wbbs_lguq.viz.figure_style import _ARCHITECTURE_COLOR  # noqa: E402
from wbbs_lguq.paths import WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq import runlog

log = runlog.configure(__file__)



N_ENCODER_STAGES = 8            # from the trained plans, features 32 -> 512
N_DECODER_STAGES = 7            # one fewer than the encoder, by construction

ENCODER_GREY = "#B9BEC4"
ENCODER_EDGE = "#5B6169"
CBAM_COLOR = "#000000"

BLOCK_WIDTH = 0.62
TALLEST = 0.62                  # height of the shallowest block, in y units
SHORTEST = 0.16                 # height of the bottleneck
HEAD_X = 16.4
HEAD_WIDTH = 2.0
HEAD_HEIGHT = 0.40
X_LIMIT = (-2.5, 17.6)


def _block_height(depth: int) -> float:
    """Block height stands in for spatial size, which shrinks with depth in the real network."""
    fraction = depth / (N_ENCODER_STAGES - 1)
    return TALLEST - (TALLEST - SHORTEST) * fraction


def _encoder_x(depth: int) -> float:
    return float(depth)


def _decoder_x(depth: int) -> float:
    """Decoder blocks run left to right from the deepest to the shallowest."""
    return 8.0 + (N_DECODER_STAGES - 1 - depth)


def _block(axis, x_centre: float, y_centre: float, height: float, face: str, edge: str,
           linewidth: float = 0.6, width: float = BLOCK_WIDTH) -> None:
    axis.add_patch(mpatches.Rectangle(
        (x_centre - width / 2, y_centre - height / 2), width, height,
        facecolor=face, edgecolor=edge, linewidth=linewidth, zorder=3,
    ))


def _cbam_marker(axis, x_centre: float, y_centre: float, height: float) -> None:
    """A small filled square inside the block, so it can never collide with a skip arc."""
    axis.plot([x_centre], [y_centre + height / 2 - 0.085], marker="s", markersize=1.9,
              color=CBAM_COLOR, zorder=5)


def _arrow(axis, start, end, color: str = "0.35", linewidth: float = 0.6) -> None:
    axis.annotate("", xy=end, xytext=start, zorder=2, arrowprops=dict(
        arrowstyle="-|>,head_width=0.10,head_length=0.22", color=color, linewidth=linewidth,
        shrinkA=0, shrinkB=0,
    ))


def _skip_arc(axis, depth: int, row_y: float, direction: int) -> None:
    """A nested bracket from an encoder block to the decoder block at the same depth.

    Arcs never cross because the span shrinks monotonically with depth: the shallowest stage has the
    longest span and sits furthest from the row, the deepest has the shortest and sits closest.
    """
    start_x, end_x = _encoder_x(depth), _decoder_x(depth)
    height = _block_height(depth)
    clearance = row_y + direction * (TALLEST / 2 + 0.13 + 0.088 * (N_DECODER_STAGES - 1 - depth))
    edge = row_y + direction * height / 2
    axis.plot([start_x, start_x, end_x, end_x], [edge, clearance, clearance, edge],
              color="0.62", linewidth=0.5, linestyle=(0, (2.4, 1.6)), zorder=1,
              solid_capstyle="butt")


def _draw_decoder_arm(axis, row_y: float, colour: str, show_cbam: bool, label: str,
                      skip_direction: int) -> None:
    for depth in range(N_DECODER_STAGES - 1, -1, -1):
        x = _decoder_x(depth)
        height = _block_height(depth)
        _block(axis, x, row_y, height, colour, "#2B2B2B", linewidth=0.5)
        if show_cbam:
            _cbam_marker(axis, x, row_y, height)
        _skip_arc(axis, depth, row_y, skip_direction)
        if depth < N_DECODER_STAGES - 1:
            _arrow(axis, (_decoder_x(depth + 1) + BLOCK_WIDTH / 2, row_y),
                   (x - BLOCK_WIDTH / 2, row_y))

    shallowest_x = _decoder_x(0)
    _arrow(axis, (shallowest_x + BLOCK_WIDTH / 2, row_y), (HEAD_X - HEAD_WIDTH / 2, row_y))
    _block(axis, HEAD_X, row_y, HEAD_HEIGHT, "white", "#2B2B2B", linewidth=0.7, width=HEAD_WIDTH)
    axis.text(HEAD_X, row_y, label, ha="center", va="center", fontsize=6.5, zorder=4)


def draw_panel(axis, topology: str, show_cbam: bool = True) -> None:
    """Draw one of the three task-sharing topologies onto `axis`.

    `topology` is one of "single-task", "multi-task-head", "multi-task-decoder". These are the
    reader-facing names; no registry identifier appears anywhere on the canvas.
    """
    colour = _ARCHITECTURE_COLOR[topology]
    dual_decoder = topology == "multi-task-decoder"
    axis.set_xlim(*X_LIMIT)
    axis.set_ylim(*((-2.32, 2.32) if dual_decoder else (-1.12, 1.12)))
    axis.axis("off")
    axis.set_aspect("auto")

    encoder_y = 0.0 if not dual_decoder else 0.0

    # Input.
    axis.text(-2.4, encoder_y, "anterior\n+ posterior", ha="left", va="center", fontsize=6.5)
    _arrow(axis, (-0.95, encoder_y), (-BLOCK_WIDTH / 2, encoder_y))

    # Encoder, shallow to deep, left to right. The last stage is the bottleneck.
    for depth in range(N_ENCODER_STAGES):
        x = _encoder_x(depth)
        height = _block_height(depth)
        _block(axis, x, encoder_y, height, ENCODER_GREY, ENCODER_EDGE)
        if show_cbam:
            _cbam_marker(axis, x, encoder_y, height)
        if depth < N_ENCODER_STAGES - 1:
            _arrow(axis, (x + BLOCK_WIDTH / 2, encoder_y),
                   (_encoder_x(depth + 1) - BLOCK_WIDTH / 2, encoder_y))

    bottleneck_x = _encoder_x(N_ENCODER_STAGES - 1)

    if dual_decoder:
        # Two full decoders, each with its own head, fed by the one shared encoder.
        for row_y, label, direction in ((1.05, "lesion", +1), (-1.05, "bone regions", -1)):
            _draw_decoder_arm(axis, row_y, colour, show_cbam, label, direction)
            _arrow(axis, (bottleneck_x + BLOCK_WIDTH / 2, encoder_y),
                   (_decoder_x(N_DECODER_STAGES - 1) - BLOCK_WIDTH / 2, row_y))
        return

    # One decoder. Single-task carries one head, multi-task-head carries two on the same features.
    _arrow(axis, (bottleneck_x + BLOCK_WIDTH / 2, encoder_y),
           (_decoder_x(N_DECODER_STAGES - 1) - BLOCK_WIDTH / 2, encoder_y))
    for depth in range(N_DECODER_STAGES - 1, -1, -1):
        x = _decoder_x(depth)
        height = _block_height(depth)
        _block(axis, x, encoder_y, height, colour, "#2B2B2B", linewidth=0.5)
        if show_cbam:
            _cbam_marker(axis, x, encoder_y, height)
        _skip_arc(axis, depth, encoder_y, +1)
        if depth < N_DECODER_STAGES - 1:
            _arrow(axis, (_decoder_x(depth + 1) + BLOCK_WIDTH / 2, encoder_y),
                   (x - BLOCK_WIDTH / 2, encoder_y))

    shallowest_x = _decoder_x(0)
    heads = [(0.0, "lesion")] if topology == "single-task" else [(0.42, "lesion"),
                                                                (-0.42, "bone regions")]
    for head_y, label in heads:
        _arrow(axis, (shallowest_x + BLOCK_WIDTH / 2, encoder_y), (HEAD_X - HEAD_WIDTH / 2, head_y))
        _block(axis, HEAD_X, head_y, HEAD_HEIGHT, "white", "#2B2B2B", linewidth=0.7,
               width=HEAD_WIDTH)
        axis.text(HEAD_X, head_y, label, ha="center", va="center", fontsize=6.5, zorder=4)


def panel_legend(axis, show_cbam: bool, y_anchor: float = -0.16) -> None:
    handles = [
        mpatches.Patch(facecolor=ENCODER_GREY, edgecolor=ENCODER_EDGE, linewidth=0.6,
                       label="shared encoder"),
        mpatches.Patch(facecolor="0.72", edgecolor="#2B2B2B", linewidth=0.5, label="decoder"),
        Line2D([], [], color="0.62", linestyle=(0, (2.4, 1.6)), linewidth=0.6,
               label="skip connection"),
    ]
    if show_cbam:
        handles.append(Line2D([], [], color=CBAM_COLOR, marker="s", markersize=2.4, linestyle="none",
                              label="attention, in the CBAM variant only"))
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y_anchor), ncol=4,
                borderaxespad=0.0, columnspacing=1.4, handlelength=1.5, fontsize=7)


def build_combined() -> list[Path]:
    """All three topologies stacked, at full text width."""
    apply_house_style()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 4.9),
                                gridspec_kw={"height_ratios": [1.0, 1.0, 1.62]})
    names = ["single-task", "multi-task-head", "multi-task-decoder"]
    for index, (axis, name) in enumerate(zip(axes, names)):
        draw_panel(axis, name)
        axis.text(X_LIMIT[0], axis.get_ylim()[1], f"({'abc'[index]}) {name}",
                  ha="left", va="top", fontsize=8)
    panel_legend(axes[2], show_cbam=True, y_anchor=-0.02)
    return save_figure(figure, figure_path("architecture_topologies"))


def build_single(topology: str, stem: str, width_fraction: float = 0.48) -> list[Path]:
    """One topology on its own, for a placement that needs the panels separately."""
    apply_house_style()
    import matplotlib.pyplot as plt

    height = 2.0 if topology == "multi-task-decoder" else 1.35
    figure, axis = plt.subplots(figsize=(width_fraction * TEXT_WIDTH_IN, height))
    draw_panel(axis, topology)
    return save_figure(figure, figure_path(stem, "candidates"))


def main() -> None:

    written = build_combined()
    written += build_single("multi-task-head", "topology__multi_task_head", 1.0)
    written += build_single("multi-task-decoder", "topology__multi_task_decoder", 1.0)
    written += build_single("single-task", "topology__single_task", 1.0)
    log.info(f"text width {TEXT_WIDTH_IN} in")
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
