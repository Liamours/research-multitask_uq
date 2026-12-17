"""Bone-region segmentation Dice, model x region heatmap.

No per-region Dice matrix existed anywhere in the project before this script. What did exist:
`nnunet_multihead`'s own per-region Dice (`output/analyses/nnunetv2/a2_best_test_bone_by_view_named_metrics.csv`,
one model only) and whole-image bone Dice aggregated across all twelve regions per model
(`output/evaluations/six_experiment_best_test.csv`, `segformer_eval_summary.csv`). Neither answers
"which region is each model worst at", which needs the full model-by-region grid. This computes it
once and caches it, so a second run reads the cache instead of paying for inference again.

Six models have a bone head: nnU-Net `nnunet_multihead`/`nnunetcbam_multihead`,
`nnunet_multidecoder`/`nnunetcbam_multidecoder`, and SegFormer `segformer_multihead`,
`segformer_multidecoder`. The other three (`nnunet_single`/`nnunetcbam_single`, `segformer_single`)
are lesion-only and are not in this figure, the same set `bone_dice_by_label_source` uses.

Both backends go through `resolve_bone_model`, the shared interface verified identical across
backends on 2026-08-12 (`context/segformer/bone-label-semantics-verification.md`): the same
`bone_label` names the same anatomical region on either one. `bone_label` only selects which channel
a caller treats as positive; the adapter's forward pass returns the full 13-class map regardless, so
one forward pass per case yields Dice for every region at once rather than needing thirteen.

Anterior view, held-out test split, matching the condition every other manuscript figure in this set
defaults to. Background (label 0) is excluded.

A heatmap replaces an earlier radar version of this figure: at six near-tied models and twelve
regions the radar's overlapping fills hid lines behind each other and its polygon area exaggerated
differences the numbers themselves did not support. A grid with the value printed in every cell reads
exactly, at any number of models or regions.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from wbbs_lguq import runlog
from wbbs_lguq.paths import EVALUATIONS, NNUNET_LESION_BONE_DATASET, WORKSPACE
from wbbs_lguq.registry import MODELS
from wbbs_lguq.viz.figure_output import figure_path

log = runlog.configure(__file__)

VIEW = "anterior"
VIEW_SUFFIX = {"anterior": "0000", "posterior": "0001"}
REGION_LABELS = tuple(range(1, 13))          # 1..12, background (0) excluded
CACHE = EVALUATIONS / "segmentation_metrics_matrix" / "dice_by_bone_region_matrix.csv"

BONE_MODELS = [entry for entry in MODELS if entry.has_bone_head]


def region_names() -> dict[int, str]:
    """Region id to name, read from the same palette every bone-region figure in the set uses."""
    from wbbs_lguq.paths import DATASET_ROOT
    from wbbs_lguq.viz.panels import bone_palette

    _, rows = bone_palette(DATASET_ROOT / "bs80k" / "labels" / "bone_region-segmentation")
    return {label: name for label, name, _ in rows}


def test_case_ids() -> list[str]:
    path = NNUNET_LESION_BONE_DATASET / "split_seed42.csv"
    return [line.split(",")[1] for line in path.read_text(encoding="utf-8").splitlines()[1:]
            if line.strip() and line.split(",")[2] == "test"]


def read_bone_label(case_id: str) -> np.ndarray:
    from PIL import Image

    path = (NNUNET_LESION_BONE_DATASET / "labelsTr" / "bone"
            / f"{case_id}_{VIEW_SUFFIX[VIEW]}.png")
    array = np.asarray(Image.open(path))
    return (array[..., 0] if array.ndim == 3 else array).astype(np.int64)


def _write_cache(rows: list[dict]) -> None:
    """Overwrite the cache with every row computed so far. Called after each model, not once at the
    end, so a crash midway through the six models does not throw away the ones already done."""
    if not rows:
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute(device_name: str, rows: list[dict], done: set[str]) -> list[dict]:
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    import _retrained_a3_cbam  # noqa: F401  side effect: lets registry.py's renamed slot resolve

    import torch

    from wbbs_lguq.integrations.backend import resolve_bone_model

    device = torch.device(device_name)
    cases = test_case_ids()
    dataset_root = NNUNET_LESION_BONE_DATASET
    names = region_names()

    for entry in BONE_MODELS:
        if entry.name in done:
            log.info(f"{entry.backend}/{entry.name}: already cached, skipping")
            continue
        log.info(f"{entry.backend}/{entry.name} on {device}, {len(cases)} test cases")
        resolved = resolve_bone_model(entry.backend, entry.name, view=VIEW, bone_label=1,
                                      device=device)
        intersection = {label: 0 for label in REGION_LABELS}
        predicted_area = {label: 0 for label in REGION_LABELS}
        truth_area = {label: 0 for label in REGION_LABELS}

        for index, case_id in enumerate(cases):
            if index % 50 == 0:
                log.info(f"  {index}/{len(cases)}")
            prepared = resolved.prepare(dataset_root / "imagesTr" / f"{case_id}_0000.png",
                                        dataset_root / "imagesTr" / f"{case_id}_0001.png")
            with torch.no_grad():
                probabilities = resolved.adapter.probabilities(resolved.adapter.forward(prepared))
            predicted = probabilities.argmax(dim=1)[0].cpu().numpy()
            truth = read_bone_label(case_id)
            for label in REGION_LABELS:
                predicted_mask = predicted == label
                truth_mask = truth == label
                intersection[label] += int((predicted_mask & truth_mask).sum())
                predicted_area[label] += int(predicted_mask.sum())
                truth_area[label] += int(truth_mask.sum())

        del resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for label in REGION_LABELS:
            denominator = predicted_area[label] + truth_area[label]
            # Dice is 1.0 when neither side ever predicts or contains this region, by the same
            # convention `wbbs_lguq.metrics.segmentation.dice_score` uses elsewhere in the project,
            # rather than an undefined 0/0.
            dice = 1.0 if denominator == 0 else 2 * intersection[label] / denominator
            rows.append({
                "backend": entry.backend, "model": entry.name, "view": VIEW,
                "region_id": label, "region_name": names[label],
                "truth_pixels": truth_area[label], "dice": dice,
            })
        worst = min((r for r in rows if r["model"] == entry.name), key=lambda r: r["dice"])
        best = max((r for r in rows if r["model"] == entry.name), key=lambda r: r["dice"])
        log.info(f"  worst={worst['region_name']} ({worst['dice']:.4f}), "
                 f"best={best['region_name']} ({best['dice']:.4f})")
        done.add(entry.name)
        _write_cache(rows)          # after every model, not only at the end
    return rows


def load_or_compute(device_name: str, force: bool) -> list[dict]:
    rows: list[dict] = []
    done: set[str] = set()
    if CACHE.is_file() and not force:
        with CACHE.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        done = {r["model"] for r in rows}
        if done >= {entry.name for entry in BONE_MODELS}:
            log.info(f"reading complete cache {CACHE.relative_to(WORKSPACE)}")
            return rows
        log.info(f"resuming from partial cache, {len(done)}/{len(BONE_MODELS)} models done")
    rows = compute(device_name, rows, done)
    log.info(f"wrote {CACHE.relative_to(WORKSPACE)}")
    return rows


def build(rows: list[dict], width_in: float, tier: str, dpi: int) -> list[Path]:
    import matplotlib.pyplot as plt

    from wbbs_lguq.viz.figure_style import (
        CONTINUOUS_COLORMAP, apply_house_style, model_style, save_figure,
    )

    apply_house_style()
    regions = sorted({r["region_name"] for r in rows},
                     key=lambda n: np.mean([float(x["dice"]) for x in rows if x["region_name"] == n]))
    models = [(m.backend, m.name) for m in BONE_MODELS]
    grid = {(r["backend"], r["model"]): {} for r in rows}
    for row in rows:
        grid[(row["backend"], row["model"])][row["region_name"]] = float(row["dice"])

    matrix = np.array([[grid[key][region] for region in regions] for key in models])
    row_labels = [model_style(backend, name).label for backend, name in models]

    figure, axis = plt.subplots(figsize=(width_in, width_in * 0.40))
    image = axis.imshow(matrix, cmap=CONTINUOUS_COLORMAP, vmin=0.0, vmax=1.0, aspect="auto")

    axis.set_xticks(range(len(regions)))
    axis.set_xticklabels(regions, rotation=45, ha="right", fontsize=7)
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels(row_labels, fontsize=7)

    for i in range(len(models)):
        for j in range(len(regions)):
            value = matrix[i, j]
            axis.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=6,
                     color="white" if value < 0.55 else "black")

    axis.set_xticks(np.arange(-0.5, len(regions), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    for spine in axis.spines.values():
        spine.set_visible(False)

    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Dice", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    written = save_figure(figure, figure_path("region_dice_heatmap", tier), dpi=dpi)
    plt.close(figure)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--force", action="store_true", help="Recompute even if the cache exists.")
    parser.add_argument("--width", type=float, default=None)
    parser.add_argument("--tier", default="candidates",
                        choices=["manuscript", "supplementary", "candidates"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--scores-only", action="store_true",
                        help="Run the compute stage only, skip the figure build. For environments "
                             "without matplotlib, e.g. the SegFormer venv.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    import torch

    device_name = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    rows = load_or_compute(device_name, args.force)

    if args.scores_only:
        return

    missing = {entry.name for entry in BONE_MODELS} - {r["model"] for r in rows}
    if missing:
        log.info(f"Dice matrix incomplete, missing {missing}; skipping figure build until every "
                 "bone-capable model has been scored.")
        return

    from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN

    for path in build(rows, args.width or 1.0 * TEXT_WIDTH_IN, args.tier, args.dpi):
        log.info(f"  {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
