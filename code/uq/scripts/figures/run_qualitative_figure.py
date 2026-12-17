"""Qualitative panel: image, reference, and predictions from four models.

Split into two stages because no single environment can run both backends. The nnU-Net environment
has matplotlib and scipy but no transformers; the SegFormer environment has transformers but neither
matplotlib nor scipy. So `--stage export` runs inference in whichever environment suits the backend
and caches the predicted label maps, and `--stage figure` builds the figure from the cache with no
GPU and no model loading.

Predictions come from the live `resolve_lesion_model` path, not from the stored PNGs under
`output/evaluations/`. The two disagree, by 0.0139 mean Dice on the case set measured here, and a
qualitative panel has to show the same predictions the reported numbers describe. See
`session-coordination.md` under closed decisions.

Case choice is deterministic and uses ground truth only, so both export stages select the same cases
without having to share state. Cases are ranked by anterior malignant area and sampled at spread-out
ranks rather than taking the top three, which would give three near-identical large-burden cases.
`bs80k_0007` is excluded by name: it is the case used to diagnose the two prediction paths and should
not also be the case the reader sees.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from wbbs_lguq.paths import INFERENCES, NNUNET_RAW, WORKSPACE
from wbbs_lguq.viz.figure_output import figure_path
from wbbs_lguq.viz.image_grid import GridSpec, build_grid
from wbbs_lguq.viz.panels import load_view
from wbbs_lguq import runlog

log = runlog.configure(__file__)


NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"
CACHE_ROOT = INFERENCES / "qualitative_cache"
FIGURE_ROOT = figure_path("qualitative_predictions__anterior", "candidates").parent

VIEW = "anterior"
EXCLUDED_CASES = {"bs80k_0007"}
SELECTION_RANKS = (0, 6, 14)      # spread through the ranking rather than the top three
CROP_HEIGHT = 512                 # a 256 x 512 band, so lesions are legible at 1 in column width

BENIGN, MALIGNANT = 1, 2

# (backend, registry name). Order is the column order in the figure.
PANEL_MODELS = [
    ("nnunet", "nnunet_single"),
    ("nnunet", "nnunet_multihead"),
    ("nnunet", "nnunet_multidecoder"),
    ("segformer", "segformer_multihead"),
]


def test_case_ids() -> list[str]:
    path = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "split_seed42.csv"
    return [
        line.strip().split(",")[1]
        for line in path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip().split(",")[2] == "test"
    ]


def ground_truth_path(case_id: str) -> Path:
    return NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "labelsTr" / "lesion" / f"{case_id}_0000.png"


def image_path(case_id: str, view: str) -> Path:
    suffix = "0000" if view == "anterior" else "0001"
    return NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "imagesTr" / f"{case_id}_{suffix}.png"


def select_cases() -> list[str]:
    """Deterministic, ground truth only, so both export stages agree without sharing state."""
    scored = []
    for case_id in test_case_ids():
        if case_id in EXCLUDED_CASES:
            continue
        truth = np.asarray(Image.open(ground_truth_path(case_id)))
        area = int((truth == MALIGNANT).sum())
        if area > 0:
            scored.append((area, case_id))
    scored.sort(reverse=True)
    return [scored[rank][1] for rank in SELECTION_RANKS]


def export(backend: str) -> None:
    import torch

    from wbbs_lguq.integrations.backend import resolve_lesion_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"backend={backend} device={device} cuda={torch.cuda.is_available()}")

    case_ids = select_cases()
    log.info(f"cases: {case_ids}")
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    (CACHE_ROOT / "cases.json").write_text(json.dumps(case_ids, indent=2), encoding="utf-8")

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    for panel_backend, model_name in PANEL_MODELS:
        if panel_backend != backend:
            continue
        resolved = resolve_lesion_model(backend, model_name, view=VIEW,
                                        lesion_target="malignant", device=device)
        for case_id in case_ids:
            prepared = resolved.prepare(
                dataset_root / "imagesTr" / f"{case_id}_0000.png",
                dataset_root / "imagesTr" / f"{case_id}_0001.png",
            )
            with torch.no_grad():
                logits = resolved.adapter.forward(prepared)
                probabilities = resolved.adapter.probabilities(logits)
                predicted = probabilities.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
            destination = CACHE_ROOT / f"{backend}__{model_name}__{VIEW}__{case_id}.npy"
            np.save(destination, predicted)
            log.info(f"  {destination.name}  shape={predicted.shape} "
                  f"benign={int((predicted == BENIGN).sum())} "
                  f"malignant={int((predicted == MALIGNANT).sum())}")
        del resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()


def crop_window(truth: np.ndarray, predictions: list[np.ndarray]) -> tuple[int, int]:
    """A fixed-height band covering the lesions, identical across every column of a row.

    Using one window per row rather than per panel is the point: a reader comparing columns must be
    looking at the same anatomy in each.
    """
    height = truth.shape[0]
    rows = np.nonzero(((truth > 0) | np.any([p > 0 for p in predictions], axis=0)).any(axis=1))[0]
    centre = int(rows.mean()) if rows.size else height // 2
    top = int(np.clip(centre - CROP_HEIGHT // 2, 0, height - CROP_HEIGHT))
    return top, top + CROP_HEIGHT


def overlay(grey: np.ndarray, labels: np.ndarray, benign_rgb, malignant_rgb) -> np.ndarray:
    """Label colours over an inverted view. `grey` is already float intensity in [0, 1]."""
    canvas = np.repeat(grey[:, :, None], 3, axis=2)
    for value, colour in ((BENIGN, benign_rgb), (MALIGNANT, malignant_rgb)):
        mask = labels == value
        if mask.any():
            canvas[mask] = colour
    return np.clip(canvas, 0.0, 1.0)


def build_figure() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from wbbs_lguq.viz.figure_style import (
        OKABE_ITO, PROSE_NAMES, TEXT_WIDTH_IN, apply_house_style, save_figure,
    )

    def to_rgb(hex_colour: str):
        hex_colour = hex_colour.lstrip("#")
        return tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    benign_rgb = to_rgb(OKABE_ITO["sky_blue"])
    malignant_rgb = to_rgb(OKABE_ITO["vermillion"])

    case_ids = json.loads((CACHE_ROOT / "cases.json").read_text(encoding="utf-8"))
    apply_house_style()

    # Panel geometry is solved rather than left to the layout engine. Every panel holds the same
    # 256 x 512 crop, so every axes box must be exactly 1:2, and the figure height follows from the
    # column width. Constrained layout is off here: it pads each axes to fit its title and leaves
    # large gaps between rows once the aspect is pinned.
    margin_in = 0.004 * TEXT_WIDTH_IN
    grid = build_grid(GridSpec(
        figure_width_in=TEXT_WIDTH_IN, rows=len(case_ids), columns=2 + len(PANEL_MODELS),
        panel_aspect=CROP_HEIGHT / 256,
        left_in=margin_in, right_in=margin_in, header_in=0.30, footer_in=0.30,
        gap_ratio=0.03, row_gap_ratio=0.03,
    ))
    figure, axes = grid.figure, grid.axes
    figure_height = grid.spec.figure_height_in

    # Wrapped at the comma so a name cannot run into its neighbour at this column width.
    headers = ["image", "reference"] + [
        PROSE_NAMES[key].replace(", ", "\n") for key in PANEL_MODELS
    ]
    for row_index, case_id in enumerate(case_ids):
        # Inverted through the shared loader, so this figure matches every other scan panel and
        # reads a 16-bit source by rescaling rather than by clipping it.
        grey = load_view(image_path(case_id, VIEW))
        truth = np.asarray(Image.open(ground_truth_path(case_id)))
        predictions = [
            np.load(CACHE_ROOT / f"{backend}__{name}__{VIEW}__{case_id}.npy")
            for backend, name in PANEL_MODELS
        ]
        top, bottom = crop_window(truth, predictions)
        panels = [np.zeros_like(truth), truth] + predictions

        for column_index, labels in enumerate(panels):
            axis = axes[row_index, column_index]
            axis.imshow(overlay(grey[top:bottom], labels[top:bottom], benign_rgb, malignant_rgb),
                        interpolation="nearest", aspect="auto")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.4)
                spine.set_edgecolor("0.6")
            if row_index == 0:
                axis.set_title(headers[column_index], fontsize=7, pad=3)

    handles = [
        Patch(facecolor=benign_rgb, edgecolor="none", label="benign lesion"),
        Patch(facecolor=malignant_rgb, edgecolor="none", label="malignant lesion"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7,
                  bbox_to_anchor=(0.5, 0.005), handlelength=1.4, columnspacing=1.6)

    # 1000 rather than the house default 600, so the column headers stay crisp beside a 1 in panel.
    written = save_figure(figure, FIGURE_ROOT / "qualitative_predictions__anterior",
                          tight=False, dpi=1000)
    log.info(f"cases: {case_ids}")
    for path in written:
        log.info(f"  {path.relative_to(WORKSPACE)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("export", "figure"), required=True)
    parser.add_argument("--backend", choices=("nnunet", "segformer"))
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    if args.stage == "export":
        if not args.backend:
            parser.error("--stage export needs --backend")
        export(args.backend)
    else:
        build_figure()


if __name__ == "__main__":
    main()
