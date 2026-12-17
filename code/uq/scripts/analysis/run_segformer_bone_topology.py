"""Lesion-induced bone-map island and hole check for the two multi-task SegFormer models.

Mirrors `run_lesion_induced_bone_island_matrix.py`, which covers the four bone-capable nnU-Net
models, and reuses its `find_fragments` and `find_holes` so the definitions cannot drift between
backends. Both are threshold-free: islands are non-largest connected components per bone label,
holes are background enclosed by nonzero bone labels.

Runs against `segformer_single` never; that run has no bone head. `resolve_bone_model` rejects it with a
named error rather than a missing-file error.

No view-slicing correction is needed here, unlike the Grad-CAM work in
`run_segformer_interpretability.py`. That script hooks an internal activation, which spans both
views because the model consumes the concatenated pair. This script only uses adapter outputs, and
the adapter already slices logits to the requested view, so the predicted bone map and predicted
lesion mask arrive at matching single-view resolution.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2_contingency, mannwhitneyu
from wbbs_lguq.paths import ANALYSES

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_lesion_induced_bone_island_check import NNUNET_RAW_ROOT, find_fragments, find_holes, test_case_ids
from run_lesion_induced_bone_island_matrix import safe_chi2_contingency
from wbbs_lguq.integrations.backend import resolve_bone_model, resolve_lesion_model
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"

MODELS = ("segformer_multihead", "segformer_multidecoder")
VIEWS = ("anterior", "posterior")
LESION_TARGETS = ("benign", "malignant")


def run_combo(model_name: str, view: str, lesion_target: str, device: torch.device) -> dict:
    lesion = resolve_lesion_model("segformer", model_name, view=view,
                                  lesion_target=lesion_target, device=device)
    bone = resolve_bone_model("segformer", model_name, view=view, bone_label=1, device=device)
    positive_class_index = lesion.adapter.positive_class_index

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    case_ids = test_case_ids(GROUND_TRUTH_DATASET)

    totals = dict(lesion_bone=0, island_in=0, non_lesion_bone=0, island_out=0,
                  plausible_in=0, hole_in=0, plausible_out=0, hole_out=0)
    cases_with_overlap = 0
    island_lesion, island_outside, hole_lesion, hole_outside = [], [], [], []

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 60 == 0:
                log.info(f"  {index}/{len(case_ids)}")
            anterior = dataset_root / "imagesTr" / f"{case_id}_0000.png"
            posterior = dataset_root / "imagesTr" / f"{case_id}_0001.png"

            lesion_logits = lesion.adapter.forward(lesion.prepare(anterior, posterior))
            predicted_mask = (lesion.adapter.probabilities(lesion_logits).argmax(dim=1)[0]
                              == positive_class_index).cpu().numpy()
            bone_logits = bone.adapter.forward(bone.prepare(anterior, posterior))
            bone_map = bone.adapter.probabilities(bone_logits).argmax(dim=1)[0].cpu().numpy()

            fragment_mask, fragments = find_fragments(bone_map)
            filled_mask, hole_mask, holes = find_holes(bone_map)

            lesion_bone_mask = predicted_mask & (bone_map != 0)
            non_lesion_bone_mask = (~predicted_mask) & (bone_map != 0)
            if not lesion_bone_mask.any():
                continue
            cases_with_overlap += 1

            totals["lesion_bone"] += int(lesion_bone_mask.sum())
            totals["island_in"] += int((fragment_mask & lesion_bone_mask).sum())
            totals["non_lesion_bone"] += int(non_lesion_bone_mask.sum())
            totals["island_out"] += int((fragment_mask & non_lesion_bone_mask).sum())
            totals["plausible_in"] += int((filled_mask & predicted_mask).sum())
            totals["hole_in"] += int((hole_mask & predicted_mask).sum())
            totals["plausible_out"] += int((filled_mask & ~predicted_mask).sum())
            totals["hole_out"] += int((hole_mask & ~predicted_mask).sum())

            for fragment in fragments:
                (island_lesion if (fragment["mask"] & predicted_mask).any() else island_outside).append(fragment["area"])
            for hole in holes:
                (hole_lesion if (hole["mask"] & predicted_mask).any() else hole_outside).append(hole["area"])

    del lesion, bone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    island_in_frac = totals["island_in"] / totals["lesion_bone"] if totals["lesion_bone"] else float("nan")
    island_out_frac = totals["island_out"] / totals["non_lesion_bone"] if totals["non_lesion_bone"] else float("nan")
    hole_in_frac = totals["hole_in"] / totals["plausible_in"] if totals["plausible_in"] else float("nan")
    hole_out_frac = totals["hole_out"] / totals["plausible_out"] if totals["plausible_out"] else float("nan")

    island_chi2, island_p = safe_chi2_contingency([
        [totals["island_in"], totals["lesion_bone"] - totals["island_in"]],
        [totals["island_out"], totals["non_lesion_bone"] - totals["island_out"]],
    ])
    hole_chi2, hole_p = safe_chi2_contingency([
        [totals["hole_in"], totals["plausible_in"] - totals["hole_in"]],
        [totals["hole_out"], totals["plausible_out"] - totals["hole_out"]],
    ])
    island_mw = mannwhitneyu(island_lesion, island_outside, alternative="two-sided") if island_lesion and island_outside else None
    hole_mw = mannwhitneyu(hole_lesion, hole_outside, alternative="two-sided") if hole_lesion and hole_outside else None

    return {
        "backend": "segformer", "model": model_name, "view": view, "lesion_target": lesion_target,
        "cases_with_overlap": cases_with_overlap,
        "island_in_fraction": island_in_frac, "island_out_fraction": island_out_frac,
        "island_rate_ratio": island_in_frac / island_out_frac if island_out_frac else float("nan"),
        "island_chi2_p": island_p,
        "island_lesion_n": len(island_lesion),
        "island_lesion_median": float(np.median(island_lesion)) if island_lesion else float("nan"),
        "island_outside_median": float(np.median(island_outside)) if island_outside else float("nan"),
        "island_mw_p": float(island_mw.pvalue) if island_mw else float("nan"),
        "hole_in_fraction": hole_in_frac, "hole_out_fraction": hole_out_frac,
        "hole_rate_ratio": hole_in_frac / hole_out_frac if hole_out_frac else float("nan"),
        "hole_chi2_p": hole_p,
        "hole_lesion_n": len(hole_lesion),
        "hole_mw_p": float(hole_mw.pvalue) if hole_mw else float("nan"),
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}")

    rows = []
    for model_name in MODELS:
        for view in VIEWS:
            for lesion_target in LESION_TARGETS:
                log.info(f"=== {model_name}/{view}/{lesion_target} ===")
                row = run_combo(model_name, view, lesion_target, device)
                log.info(f"  island {row['island_in_fraction']:.4f}/{row['island_out_fraction']:.4f} "
                      f"ratio {row['island_rate_ratio']:.2f} p={row['island_chi2_p']:.3g} | "
                      f"hole {row['hole_in_fraction']:.4f}/{row['hole_out_fraction']:.4f} "
                      f"ratio {row['hole_rate_ratio']:.2f} p={row['hole_chi2_p']:.3g}")
                rows.append(row)

    csv_path = OUTPUT_ROOT / "lesion_induced_bone_island_segformer.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Lesion-induced bone island/hole check, SegFormer",
        "",
        "Two multi-task SegFormer models x 2 views x 2 lesion classes, test split. `segformer_single` is "
        "excluded because it has no bone head. Same threshold-free definitions as the nnU-Net matrix "
        "in `lesion_induced_bone_island_matrix.md`, reusing the same functions.",
        "",
        "| Model | View | Class | Island ratio | Island p | Hole ratio | Hole p |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | {row['lesion_target']} | "
            f"{row['island_rate_ratio']:.4f} | {row['island_chi2_p']:.3g} | "
            f"{row['hole_rate_ratio']:.4f} | {row['hole_chi2_p']:.3g} |"
        )
    lines.append("")
    lines.append(
        "nnU-Net comparison in `exploratory-uq-analyses.md` section 8.2: benign lesions were "
        "hole-associated at 13x to 30x in every non-CBAM combination, while the malignant island "
        "effect was view and architecture dependent and reversed sign between dual-head and "
        "dual-decoder."
    )
    report = "\n".join(lines)
    log.info("\n" + report)
    (OUTPUT_ROOT / "lesion_induced_bone_island_segformer.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
