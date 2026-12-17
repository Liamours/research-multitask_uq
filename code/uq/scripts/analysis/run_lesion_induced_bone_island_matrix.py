"""Matrix version of run_lesion_induced_bone_island_check.py: same island/hole definitions and
tests, swept across every bone-capable model x view x lesion-target combination instead of just
nnunet_multihead/anterior/malignant. Imports the tested helper functions from that script rather than
duplicating them; only the combo loop and per-combo aggregation are new.

Bone-capable models only (WBBSBoneAdapter needs a bone decoder/head, which nnunet_single variants
don't have): nnunet_multihead, nnunetcbam_multihead, nnunet_multidecoder, a3_dual_decoder_cbam.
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

from run_lesion_induced_bone_island_check import (
    NNUNET_RAW_ROOT, TOP_N_OVERLAYS, find_fragments, find_holes, read_grayscale,
    save_bone_map_image, test_case_ids,
)
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSBoneAdapter, WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair,
)
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MODELS = ["nnunet_multihead", "nnunetcbam_multihead", "nnunet_multidecoder", "a3_dual_decoder_cbam"]
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]
FLAGSHIP = ("nnunet_multihead", "anterior", "malignant")


def safe_chi2_contingency(table: list[list[int]]) -> tuple[float, float]:
    """chi2_contingency raises if any expected-frequency cell is zero (degenerate margins, e.g. a
    class with zero holes anywhere). Treat that as undefined rather than crashing the whole sweep."""
    row_sums = [sum(row) for row in table]
    col_sums = [sum(col) for col in zip(*table)]
    if any(total == 0 for total in row_sums) or any(total == 0 for total in col_sums):
        return float("nan"), float("nan")
    chi2, p_value, _, _ = chi2_contingency(table)
    return chi2, p_value


def run_combo(model_name: str, view: str, lesion_target: str, device: torch.device, render_overlays: bool) -> dict:
    spec = get_wbbs_model_spec(model_name)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()

    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)

    lesion_adapter = WBBSLesionAdapter(model, view=view, lesion_target=lesion_target)
    bone_adapter = WBBSBoneAdapter(model, view=view, bone_label=1)
    positive_class_index = lesion_adapter.positive_class_index

    total_lesion_bone_px = total_island_in_lesion_px = 0
    total_non_lesion_bone_px = total_island_outside_lesion_px = 0
    total_plausible_in_lesion_px = total_hole_in_lesion_px = 0
    total_plausible_outside_lesion_px = total_hole_outside_lesion_px = 0
    cases_with_overlap = 0
    lesion_group_sizes, outside_group_sizes = [], []
    hole_lesion_group_sizes, hole_outside_group_sizes = [], []
    top_cases = []

    with torch.no_grad():
        for case_id in case_ids:
            anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
            posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
            prepared = prepare_wbbs_pair(anterior, posterior).to(device)
            height, width = prepared.original_hw
            lesion_adapter.crop_hw = (height, width)
            bone_adapter.crop_hw = (height, width)

            lesion_probabilities = lesion_adapter.probabilities(lesion_adapter.forward(prepared.image))
            predicted_lesion_class = lesion_probabilities.argmax(dim=1)[0].cpu().numpy()
            predicted_mask = predicted_lesion_class == positive_class_index

            bone_probabilities = bone_adapter.probabilities(bone_adapter.forward(prepared.image))
            predicted_bone_map = bone_probabilities.argmax(dim=1)[0].cpu().numpy()

            fragment_mask, fragments = find_fragments(predicted_bone_map)
            filled_mask, hole_mask, holes = find_holes(predicted_bone_map)

            lesion_bone_px_mask = predicted_mask & (predicted_bone_map != 0)
            non_lesion_bone_px_mask = (~predicted_mask) & (predicted_bone_map != 0)
            lesion_bone_px = int(lesion_bone_px_mask.sum())
            if lesion_bone_px == 0:
                continue
            cases_with_overlap += 1

            island_in_lesion = fragment_mask & lesion_bone_px_mask
            island_in_lesion_px = int(island_in_lesion.sum())
            non_lesion_bone_px = int(non_lesion_bone_px_mask.sum())
            island_outside_lesion_px = int((fragment_mask & non_lesion_bone_px_mask).sum())
            total_lesion_bone_px += lesion_bone_px
            total_island_in_lesion_px += island_in_lesion_px
            total_non_lesion_bone_px += non_lesion_bone_px
            total_island_outside_lesion_px += island_outside_lesion_px

            for fragment in fragments:
                (lesion_group_sizes if (fragment["mask"] & predicted_mask).any() else outside_group_sizes).append(
                    fragment["area"]
                )

            plausible_in_lesion_px = int((filled_mask & predicted_mask).sum())
            plausible_outside_lesion_px = int((filled_mask & ~predicted_mask).sum())
            hole_in_lesion_px = int((hole_mask & predicted_mask).sum())
            hole_outside_lesion_px = int((hole_mask & ~predicted_mask).sum())
            total_plausible_in_lesion_px += plausible_in_lesion_px
            total_hole_in_lesion_px += hole_in_lesion_px
            total_plausible_outside_lesion_px += plausible_outside_lesion_px
            total_hole_outside_lesion_px += hole_outside_lesion_px

            for hole in holes:
                (hole_lesion_group_sizes if (hole["mask"] & predicted_mask).any() else hole_outside_group_sizes).append(
                    hole["area"]
                )

            if render_overlays:
                top_cases.append((case_id, island_in_lesion_px, anterior.numpy(), predicted_bone_map))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    island_in_frac = total_island_in_lesion_px / total_lesion_bone_px if total_lesion_bone_px else float("nan")
    island_out_frac = (
        total_island_outside_lesion_px / total_non_lesion_bone_px if total_non_lesion_bone_px else float("nan")
    )
    island_chi2, island_p = safe_chi2_contingency([
        [total_island_in_lesion_px, total_lesion_bone_px - total_island_in_lesion_px],
        [total_island_outside_lesion_px, total_non_lesion_bone_px - total_island_outside_lesion_px],
    ])
    if lesion_group_sizes and outside_group_sizes:
        island_mw_u, island_mw_p = mannwhitneyu(lesion_group_sizes, outside_group_sizes, alternative="two-sided")
    else:
        island_mw_u, island_mw_p = float("nan"), float("nan")

    hole_in_frac = total_hole_in_lesion_px / total_plausible_in_lesion_px if total_plausible_in_lesion_px else float("nan")
    hole_out_frac = (
        total_hole_outside_lesion_px / total_plausible_outside_lesion_px if total_plausible_outside_lesion_px else float("nan")
    )
    hole_chi2, hole_p = safe_chi2_contingency([
        [total_hole_in_lesion_px, total_plausible_in_lesion_px - total_hole_in_lesion_px],
        [total_hole_outside_lesion_px, total_plausible_outside_lesion_px - total_hole_outside_lesion_px],
    ])
    if hole_lesion_group_sizes and hole_outside_group_sizes:
        hole_mw_u, hole_mw_p = mannwhitneyu(hole_lesion_group_sizes, hole_outside_group_sizes, alternative="two-sided")
    else:
        hole_mw_u, hole_mw_p = float("nan"), float("nan")

    if render_overlays and top_cases:
        top_cases.sort(key=lambda row: row[1], reverse=True)
        for case_id, _, anterior_np, bone_map in top_cases[:TOP_N_OVERLAYS]:
            save_bone_map_image(case_id, anterior_np, bone_map)

    return {
        "model": model_name, "view": view, "lesion_target": lesion_target,
        "n_test_cases": len(case_ids), "cases_with_overlap": cases_with_overlap,
        "lesion_bone_px": total_lesion_bone_px, "island_in_lesion_px": total_island_in_lesion_px,
        "island_in_lesion_fraction": island_in_frac,
        "non_lesion_bone_px": total_non_lesion_bone_px,
        "island_outside_lesion_px": total_island_outside_lesion_px,
        "island_outside_lesion_fraction": island_out_frac,
        "island_rate_ratio": island_in_frac / island_out_frac if island_out_frac else float("nan"),
        "island_chi2": island_chi2, "island_chi2_p": island_p,
        "island_lesion_n": len(lesion_group_sizes),
        "island_lesion_median_area": float(np.median(lesion_group_sizes)) if lesion_group_sizes else float("nan"),
        "island_outside_n": len(outside_group_sizes),
        "island_outside_median_area": float(np.median(outside_group_sizes)) if outside_group_sizes else float("nan"),
        "island_mw_u": island_mw_u, "island_mw_p": island_mw_p,
        "plausible_in_lesion_px": total_plausible_in_lesion_px, "hole_in_lesion_px": total_hole_in_lesion_px,
        "hole_in_lesion_fraction": hole_in_frac,
        "plausible_outside_lesion_px": total_plausible_outside_lesion_px,
        "hole_outside_lesion_px": total_hole_outside_lesion_px,
        "hole_outside_lesion_fraction": hole_out_frac,
        "hole_rate_ratio": hole_in_frac / hole_out_frac if hole_out_frac else float("nan"),
        "hole_chi2": hole_chi2, "hole_chi2_p": hole_p,
        "hole_lesion_n": len(hole_lesion_group_sizes),
        "hole_lesion_median_area": float(np.median(hole_lesion_group_sizes)) if hole_lesion_group_sizes else float("nan"),
        "hole_outside_n": len(hole_outside_group_sizes),
        "hole_outside_median_area": float(np.median(hole_outside_group_sizes)) if hole_outside_group_sizes else float("nan"),
        "hole_mw_u": hole_mw_u, "hole_mw_p": hole_mw_p,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = OUTPUT_ROOT / "lesion_induced_bone_island_matrix.csv"
    rows = []
    fieldnames = None
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = None
        for model_name in MODELS:
            for view in VIEWS:
                for lesion_target in LESION_TARGETS:
                    combo = (model_name, view, lesion_target)
                    log.info(f"=== {combo} ===")
                    row = run_combo(model_name, view, lesion_target, device, render_overlays=(combo == FLAGSHIP))
                    log.info(f"  island in/out: {row['island_in_lesion_fraction']:.4f} / "
                        f"{row['island_outside_lesion_fraction']:.4f} (ratio {row['island_rate_ratio']:.2f}, "
                        f"p={row['island_chi2_p']:.3g}); hole in/out: {row['hole_in_lesion_fraction']:.4f} / "
                        f"{row['hole_outside_lesion_fraction']:.4f} (ratio {row['hole_rate_ratio']:.2f}, "
                        f"p={row['hole_chi2_p']:.3g})")
                    rows.append(row)
                    if writer is None:
                        fieldnames = list(row.keys())
                        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
                        writer.writeheader()
                    writer.writerow(row)
                    csv_handle.flush()

    lines = [
        "# Lesion-induced bone-region island/hole check: matrix across models, views, lesion targets",
        "",
        f"{len(rows)} combinations: 4 bone-capable models (nnunet_multihead, nnunetcbam_multihead, "
        "nnunet_multidecoder, a3_dual_decoder_cbam) x 2 views x 2 lesion targets, test split. "
        "nnunet_single variants excluded, no bone head to predict a bone map with. "
        "Top-5 overlay images only rendered for the flagship nnunet_multihead/anterior/malignant combo, "
        "reused from run_lesion_induced_bone_island_check.py's existing output — see "
        "lesion_induced_bone_island_nnunet_multihead.{csv,md}.",
        "",
        "| Model | View | Target | Island ratio (in/out) | Island p | Hole ratio (in/out) | Hole p |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | {row['lesion_target']} | {row['island_rate_ratio']:.4f} | "
            f"{row['island_chi2_p']:.3g} | {row['hole_rate_ratio']:.4f} | {row['hole_chi2_p']:.3g} |"
        )

    flagship_row = next(
        (r for r in rows if (r["model"], r["view"], r["lesion_target"]) == FLAGSHIP), None
    )
    if flagship_row is not None:
        lines.append("")
        lines.append(
            f"Cross-check: flagship row island fraction inside/outside = "
            f"{flagship_row['island_in_lesion_fraction']:.4f} / {flagship_row['island_outside_lesion_fraction']:.4f} "
            "— must match the previously published 0.6008 / 0.2800. Hole fraction inside/outside = "
            f"{flagship_row['hole_in_lesion_fraction']:.4f} / {flagship_row['hole_outside_lesion_fraction']:.4f} "
            "— must match the previously published 0.0046 / 0.0385."
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lesion_induced_bone_island_matrix.md").write_text(report, encoding="utf-8")
    log.info(csv_path)


if __name__ == "__main__":
    main()
