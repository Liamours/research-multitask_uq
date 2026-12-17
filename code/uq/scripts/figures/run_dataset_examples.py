"""Sample views from each dataset the study uses, one dashed group per dataset.

BS-80K is read from the nnU-Net raw tree, which is what the networks were trained on. The three
external sets are read from their prepared exports under `output/external_datasets/`, whose manifests
also carry the case label, so the caption can say what each example is.

Two properties of the sources are handled rather than assumed:

- **SynthWBS-1K is anterior only.** Its manifest leaves `posterior_path` empty, so its group is filled
  with four anterior views rather than two pairs. Asking for a posterior view there would silently
  produce a blank panel.
- **Bit depth differs across sets.** One export is 16-bit. Views are loaded by rescaling to the
  observed maximum rather than by clipping, so a 16-bit source is not saturated.

Views are inverted for display, a dark skeleton on white.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from wbbs_lguq import runlog
from wbbs_lguq.paths import EXTERNAL_DATASETS, NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.panels import bare, dashed_group, load_view, to_rgb

log = runlog.configure(__file__)

VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}


# The case used to diagnose the two prediction paths, kept out of every reader-facing figure.
EXCLUDED_CASES = {"bs80k_0007"}


@dataclass(frozen=True)
class Example:
    title: str          # what appears above the panel: the view, nothing more
    path: Path


def bs80k_examples(count: int) -> list[Example]:
    """Anterior and posterior of the first `count // 2` test-split cases."""
    split = NNUNET_LESION_BONE_DATASET / "split_seed42.csv"
    cases = [line.split(",")[1] for line in split.read_text(encoding="utf-8").splitlines()[1:]
             if line.strip() and line.split(",")[2] == "test"]
    examples = []
    for case in sorted(set(cases) - EXCLUDED_CASES)[: max(1, count // 2)]:
        for view in ("anterior", "posterior"):
            examples.append(Example(
                view,
                NNUNET_LESION_BONE_DATASET / "imagesTr" / f"{case}_{VIEW_SUFFIX[view]}.png"))
    return examples[:count]


def external_examples(name: str, count: int) -> list[Example]:
    """Sample views from one prepared export.

    Rows are filtered to those actually exported before any are chosen. The manifests list every case
    considered, and at least one export covers a subset: `libs160k` has 3,491 case directories
    starting at `patient_03248`, so taking the manifest's first rows asks for views that do not exist.
    """
    images = EXTERNAL_DATASETS / name / "images"
    rows = [row for row in
            csv.DictReader((EXTERNAL_DATASETS / name / "manifest.csv").open(encoding="utf-8"))
            if (images / row["case_id"]).is_dir()]
    if not rows:
        raise SystemExit(f"{name}: the manifest names no case that was exported to {images}")

    # The manifest's `transform` column records what the export step did to the source, not the
    # polarity of the stored file. Every export is stored in raw polarity, so every view is inverted
    # here in the same way; reading `transform` as "already inverted" renders one group upside down
    # in tone against the other three, which is what happened when it was first tried.
    paired = [r for r in rows if r.get("posterior_path")]
    examples: list[Example] = []
    if paired:
        for row in paired[: max(1, count // 2)]:
            for view in ("anterior", "posterior"):
                examples.append(Example(view, images / row["case_id"] / f"{view}.png"))
    else:
        # Anterior only, so fill the group with distinct cases instead of pairs.
        for row in rows[:count]:
            examples.append(Example("anterior", images / row["case_id"] / "anterior.png"))
    return examples[:count]


DATASETS = {
    "BS-80K": bs80k_examples,
    "IICSUNA-582": lambda n: external_examples("iicsuna582", n),
    "LIBS-160K": lambda n: external_examples("libs160k", n),
    "SynthWBS-1K": lambda n: external_examples("synthwbs1k", n),
}


def build(names: list[str], per_dataset: int, width_in: float, tier: str,
          dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt

    from wbbs_lguq.viz.figure_style import apply_house_style, save_figure

    apply_house_style()
    groups = {}
    for name in names:
        examples = DATASETS[name](per_dataset)
        missing = [e.path for e in examples if not e.path.is_file()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} view(s) missing, first {missing[0]}")
        groups[name] = [(e.title, load_view(e.path)) for e in examples]
        log.info(f"{name}: {len(examples)} view(s)")

    sample = next(iter(groups.values()))[0][1]
    aspect = sample.shape[0] / sample.shape[1]

    columns = 2
    rows_of_groups = (len(names) + columns - 1) // columns
    outer, gap_x, gap_y = 0.012, 0.026, 0.030
    group_width = (1.0 - 2 * outer - (columns - 1) * gap_x) / columns
    panel_gap = 0.008
    panel_w = (group_width - (per_dataset + 1) * panel_gap) / per_dataset
    panel_h_in = panel_w * width_in * aspect

    panel_title_in, group_title_in, box_pad_in, top_pad_in = 0.15, 0.19, 0.07, 0.05
    group_height_in = box_pad_in + panel_h_in + panel_title_in + group_title_in
    group_gap_in = 0.16
    # The bottom pad is part of the budget rather than an afterthought; without it the lowest dashed
    # box sits on the canvas edge and its border is cut.
    figure_height = (rows_of_groups * group_height_in + (rows_of_groups - 1) * group_gap_in
                     + top_pad_in + 0.06)

    def fraction(inches: float) -> float:
        return inches / figure_height

    figure = plt.figure(figsize=(width_in, figure_height))
    figure.set_layout_engine("none")
    group_height = fraction(group_height_in)

    for index, name in enumerate(names):
        row, column = divmod(index, columns)
        group_left = outer + column * (group_width + gap_x)
        group_bottom = 1.0 - fraction(top_pad_in) - (row + 1) * group_height - row * fraction(group_gap_in)
        panel_bottom = group_bottom + fraction(box_pad_in)
        axes = []
        for position, (title, grey) in enumerate(groups[name]):
            left = group_left + panel_gap + position * (panel_w + panel_gap)
            axis = figure.add_axes((left, panel_bottom, panel_w, fraction(panel_h_in)))
            axis.imshow(to_rgb(grey), interpolation="nearest", aspect="auto")
            bare(axis)
            axes.append(axis)
            figure.text(left + panel_w / 2, panel_bottom + fraction(panel_h_in + 0.02), title,
                        ha="center", va="bottom", fontsize=6.0)
        figure.text(group_left + group_width / 2,
                    panel_bottom + fraction(panel_h_in + panel_title_in + 0.02), name,
                    ha="center", va="bottom", fontsize=7.5)
        dashed_group(figure, (group_left, group_bottom, group_width, group_height))

    written = save_figure(figure, figure_path("dataset_examples_generated", tier),
                          tight=False, dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--per-dataset", type=int, default=4, help="Views drawn per dataset.")
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--dpi", type=int, default=1000)
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(args.datasets, args.per_dataset, args.width or TEXT_WIDTH_IN,
                      args.tier, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
