"""Does a predicted malignant lesion destabilize the model's own predicted bone-region map
underneath it? nnunet_multihead, anterior view, malignant target, full test split. Both maps are the
model's own predictions at test time; no ground truth is used.

Two related, both threshold-free, phenomena are checked:

- Islands: true 2D connected-component labeling (scipy.ndimage.label, 8-connectivity) per bone
  class, the same mechanism nnU-Net's own postprocessing uses to find spurious components
  (github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/postprocessing/remove_connected_components.py):
  for each bone label, the largest connected component is that label's main body; every other
  same-label component is a fragment. No neighborhood window size or minimum-pixel-count threshold
  is involved, only real image connectivity and "largest wins".
- Holes: background (label 0) enclosed by nonzero bone labels, the standard mathematical-morphology
  hole definition (scipy.ndimage.binary_fill_holes: any background component not connected to the
  image border). Also threshold-free.

Both feed the same two comparisons: a pixel-level rate (inside vs outside the predicted-lesion
footprint, tested with chi-square) and a component-level size comparison (lesion-adjacent vs
elsewhere, tested with Mann-Whitney U, grouped by whether a component overlaps the footprint at
all, no size cutoff).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.stats import chi2_contingency, mannwhitneyu


from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSBoneAdapter,
    WBBSLesionAdapter,
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.paths import ANALYSES, NNUNET_RAW, VISUALIZATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = ANALYSES / "nnunetv2"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR = VISUALIZATIONS / "lesion_induced_bone_island_nnunet_multihead"
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
NUM_BONE_CLASSES = 13
TOP_N_OVERLAYS = 5
CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)

BONE_PALETTE = {
    0: (0, 0, 0), 1: (176, 230, 13), 2: (0, 151, 219), 3: (126, 230, 225), 4: (166, 55, 167),
    5: (230, 157, 180), 6: (167, 110, 77), 7: (121, 0, 24), 8: (56, 65, 184), 9: (230, 218, 0),
    10: (230, 114, 35), 11: (12, 187, 62), 12: (230, 182, 22),
}


def test_case_ids(dataset_name: str) -> list[str]:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    case_ids = []
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            case_ids.append(case_id)
    return case_ids


def read_grayscale(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())


def find_fragments(bone_map: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Per bone label, keep the largest connected component as the main body; every other
    same-label component's pixels count as a fragment. No size threshold anywhere."""
    fragment_mask = np.zeros_like(bone_map, dtype=bool)
    fragments = []
    for label in range(1, NUM_BONE_CLASSES):
        binary = bone_map == label
        if not binary.any():
            continue
        labeled, num_components = ndimage.label(binary, structure=CONNECTIVITY_8)
        if num_components <= 1:
            continue
        sizes = ndimage.sum(binary, labeled, index=range(1, num_components + 1))
        largest_component_id = int(np.argmax(sizes)) + 1
        for component_id in range(1, num_components + 1):
            if component_id == largest_component_id:
                continue
            component_mask = labeled == component_id
            fragment_mask |= component_mask
            fragments.append({"label": label, "area": int(component_mask.sum()), "mask": component_mask})
    return fragment_mask, fragments


def find_holes(bone_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """A hole is a background pixel enclosed by nonzero bone labels: the standard
    binary_fill_holes definition (any background component not connected to the image border).
    Returns (filled_mask, hole_mask, hole_components); filled_mask is the topologically-closed
    body region (foreground plus any holes), used as the denominator for hole rates since a hole
    pixel is not itself bone-labeled."""
    foreground_mask = bone_map != 0
    filled_mask = ndimage.binary_fill_holes(foreground_mask)
    hole_mask = filled_mask & ~foreground_mask
    holes = []
    if hole_mask.any():
        labeled, num_components = ndimage.label(hole_mask, structure=CONNECTIVITY_8)
        for component_id in range(1, num_components + 1):
            component_mask = labeled == component_id
            holes.append({"area": int(component_mask.sum()), "mask": component_mask})
    return filled_mask, hole_mask, holes


def bone_map_to_rgb(bone_map: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*bone_map.shape, 3), dtype=np.uint8)
    for label, color in BONE_PALETTE.items():
        rgb[bone_map == label] = color
    return rgb


UPSCALE_FACTOR = 4


def save_bone_map_image(case_id: str, anterior: np.ndarray, bone_map: np.ndarray) -> None:
    """Clean, high-resolution render of the predicted bone-region map alone: no lesion overlay,
    no outline, no chrome. Bone labels are upscaled with nearest-neighbor to keep label boundaries
    sharp (any smoothing would blur exactly the fragment edges this analysis cares about)."""
    height, width = bone_map.shape
    target_size = (width * UPSCALE_FACTOR, height * UPSCALE_FACTOR)

    bone_upsampled = np.asarray(
        Image.fromarray(bone_map.astype(np.uint8), mode="L").resize(target_size, Image.NEAREST)
    )
    bone_rgb = bone_map_to_rgb(bone_upsampled).astype(np.float32) / 255.0

    anterior_norm = (anterior - anterior.min()) / (anterior.max() - anterior.min() + 1e-8)
    anterior_upsampled = np.asarray(
        Image.fromarray((anterior_norm * 255).astype(np.uint8), mode="L").resize(target_size, Image.LANCZOS)
    )
    anterior_rgb = np.stack([anterior_upsampled] * 3, axis=-1).astype(np.float32) / 255.0

    blended = np.clip(0.5 * anterior_rgb + 0.5 * bone_rgb, 0, 1)
    Image.fromarray((blended * 255).astype(np.uint8)).save(OVERLAY_DIR / f"{case_id}_bone_map.png")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()

    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{len(case_ids)} test cases")

    lesion_adapter = WBBSLesionAdapter(model, view=VIEW, lesion_target="malignant")
    bone_adapter = WBBSBoneAdapter(model, view=VIEW, bone_label=1)

    total_lesion_bone_px = 0
    total_island_in_lesion_px = 0
    total_non_lesion_bone_px = 0
    total_island_outside_lesion_px = 0
    total_plausible_in_lesion_px = 0
    total_hole_in_lesion_px = 0
    total_plausible_outside_lesion_px = 0
    total_hole_outside_lesion_px = 0
    cases_with_lesion_bone_overlap = 0
    csv_rows = []
    top_cases = []
    top_hole_cases = []
    lesion_group_sizes = []
    outside_group_sizes = []
    hole_lesion_group_sizes = []
    hole_outside_group_sizes = []

    with torch.no_grad():
        for index, case_id in enumerate(case_ids):
            if index % 25 == 0:
                log.info(f"{index}/{len(case_ids)} cases processed")

            anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
            posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
            prepared = prepare_wbbs_pair(anterior, posterior).to(device)
            height, width = prepared.original_hw
            lesion_adapter.crop_hw = (height, width)
            bone_adapter.crop_hw = (height, width)

            lesion_probabilities = lesion_adapter.probabilities(lesion_adapter.forward(prepared.image))
            predicted_lesion_class = lesion_probabilities.argmax(dim=1)[0].cpu().numpy()
            predicted_malignant_mask = predicted_lesion_class == 2

            bone_probabilities = bone_adapter.probabilities(bone_adapter.forward(prepared.image))
            predicted_bone_map = bone_probabilities.argmax(dim=1)[0].cpu().numpy()

            fragment_mask, fragments = find_fragments(predicted_bone_map)
            filled_mask, hole_mask, holes = find_holes(predicted_bone_map)

            lesion_bone_px_mask = predicted_malignant_mask & (predicted_bone_map != 0)
            non_lesion_bone_px_mask = (~predicted_malignant_mask) & (predicted_bone_map != 0)

            lesion_bone_px = int(lesion_bone_px_mask.sum())
            if lesion_bone_px == 0:
                continue
            cases_with_lesion_bone_overlap += 1

            island_in_lesion = fragment_mask & lesion_bone_px_mask
            island_in_lesion_px = int(island_in_lesion.sum())
            non_lesion_bone_px = int(non_lesion_bone_px_mask.sum())
            island_outside_lesion_px = int((fragment_mask & non_lesion_bone_px_mask).sum())

            total_lesion_bone_px += lesion_bone_px
            total_island_in_lesion_px += island_in_lesion_px
            total_non_lesion_bone_px += non_lesion_bone_px
            total_island_outside_lesion_px += island_outside_lesion_px

            for fragment in fragments:
                if (fragment["mask"] & predicted_malignant_mask).any():
                    lesion_group_sizes.append(fragment["area"])
                else:
                    outside_group_sizes.append(fragment["area"])

            plausible_in_lesion_mask = filled_mask & predicted_malignant_mask
            plausible_outside_lesion_mask = filled_mask & ~predicted_malignant_mask
            plausible_in_lesion_px = int(plausible_in_lesion_mask.sum())
            plausible_outside_lesion_px = int(plausible_outside_lesion_mask.sum())
            hole_in_lesion = hole_mask & predicted_malignant_mask
            hole_in_lesion_px = int(hole_in_lesion.sum())
            hole_outside_lesion_px = int((hole_mask & ~predicted_malignant_mask).sum())

            total_plausible_in_lesion_px += plausible_in_lesion_px
            total_hole_in_lesion_px += hole_in_lesion_px
            total_plausible_outside_lesion_px += plausible_outside_lesion_px
            total_hole_outside_lesion_px += hole_outside_lesion_px

            for hole in holes:
                if (hole["mask"] & predicted_malignant_mask).any():
                    hole_lesion_group_sizes.append(hole["area"])
                else:
                    hole_outside_group_sizes.append(hole["area"])

            island_in_lesion_fraction = island_in_lesion_px / lesion_bone_px
            hole_in_lesion_fraction = hole_in_lesion_px / plausible_in_lesion_px if plausible_in_lesion_px else float("nan")
            csv_rows.append(
                {
                    "case_id": case_id,
                    "lesion_bone_px": lesion_bone_px,
                    "island_in_lesion_px": island_in_lesion_px,
                    "island_in_lesion_fraction": island_in_lesion_fraction,
                    "non_lesion_bone_px": non_lesion_bone_px,
                    "island_outside_lesion_px": island_outside_lesion_px,
                    "island_outside_lesion_fraction": (
                        island_outside_lesion_px / non_lesion_bone_px if non_lesion_bone_px else float("nan")
                    ),
                    "plausible_in_lesion_px": plausible_in_lesion_px,
                    "hole_in_lesion_px": hole_in_lesion_px,
                    "hole_in_lesion_fraction": hole_in_lesion_fraction,
                    "plausible_outside_lesion_px": plausible_outside_lesion_px,
                    "hole_outside_lesion_px": hole_outside_lesion_px,
                    "hole_outside_lesion_fraction": (
                        hole_outside_lesion_px / plausible_outside_lesion_px if plausible_outside_lesion_px else float("nan")
                    ),
                }
            )
            top_cases.append((case_id, island_in_lesion_px, island_in_lesion_fraction, anterior.numpy(), predicted_bone_map))
            top_hole_cases.append((case_id, hole_in_lesion_px, hole_in_lesion_fraction, anterior.numpy(), predicted_bone_map))

    log.info(f"Cases with >=1 predicted-malignant pixel over a nonzero predicted bone label: "
          f"{cases_with_lesion_bone_overlap}/{len(case_ids)}")

    island_in_lesion_fraction = total_island_in_lesion_px / total_lesion_bone_px if total_lesion_bone_px else float("nan")
    island_outside_lesion_fraction = (
        total_island_outside_lesion_px / total_non_lesion_bone_px if total_non_lesion_bone_px else float("nan")
    )
    contingency_table = [
        [total_island_in_lesion_px, total_lesion_bone_px - total_island_in_lesion_px],
        [total_island_outside_lesion_px, total_non_lesion_bone_px - total_island_outside_lesion_px],
    ]
    chi2, chi2_p_value, _, _ = chi2_contingency(contingency_table)

    if lesion_group_sizes and outside_group_sizes:
        mw_statistic, mw_p_value = mannwhitneyu(lesion_group_sizes, outside_group_sizes, alternative="two-sided")
    else:
        mw_statistic, mw_p_value = float("nan"), float("nan")

    hole_in_lesion_fraction = total_hole_in_lesion_px / total_plausible_in_lesion_px if total_plausible_in_lesion_px else float("nan")
    hole_outside_lesion_fraction = (
        total_hole_outside_lesion_px / total_plausible_outside_lesion_px if total_plausible_outside_lesion_px else float("nan")
    )
    hole_contingency_table = [
        [total_hole_in_lesion_px, total_plausible_in_lesion_px - total_hole_in_lesion_px],
        [total_hole_outside_lesion_px, total_plausible_outside_lesion_px - total_hole_outside_lesion_px],
    ]
    hole_chi2, hole_chi2_p_value, _, _ = chi2_contingency(hole_contingency_table)

    if hole_lesion_group_sizes and hole_outside_group_sizes:
        hole_mw_statistic, hole_mw_p_value = mannwhitneyu(
            hole_lesion_group_sizes, hole_outside_group_sizes, alternative="two-sided"
        )
    else:
        hole_mw_statistic, hole_mw_p_value = float("nan"), float("nan")

    lines = [
        "# Lesion-induced bone-region island check",
        "",
        f"{MODEL_NAME}, {VIEW}, malignant target, full test split (n={len(case_ids)} cases,",
        f"{cases_with_lesion_bone_overlap} with a predicted malignant pixel over a nonzero predicted bone label).",
        "Both maps are the model's own predictions at test time; no ground truth is used.",
        "",
        "## Method",
        "",
        "For each bone label, connected-component labeling (scipy.ndimage.label, 8-connectivity) finds every",
        "spatially separate blob predicted with that label. The largest blob per label is treated as that",
        "label's main body (the same principle nnU-Net's own postprocessing uses to identify spurious",
        "components); every other, smaller blob of the same label is a fragment. No neighborhood window size",
        "or minimum-pixel-count threshold is used anywhere in this definition.",
        "",
        "## Pixel-level rate (fragment pixels among bone-labeled pixels)",
        "",
        "| Region | Bone-labeled pixels | Fragment pixels | Fragment fraction |",
        "| --- | ---: | ---: | ---: |",
        f"| Inside predicted-lesion footprint | {total_lesion_bone_px} | {total_island_in_lesion_px} | {island_in_lesion_fraction:.4f} |",
        f"| Outside predicted-lesion footprint | {total_non_lesion_bone_px} | {total_island_outside_lesion_px} | {island_outside_lesion_fraction:.4f} |",
        "",
        f"Chi-square test of independence (fragment vs not, inside vs outside lesion footprint): "
        f"chi2={chi2:.4f}, p={chi2_p_value:.6g}.",
        f"Rate ratio (inside / outside): {island_in_lesion_fraction / island_outside_lesion_fraction:.4f}"
        if island_outside_lesion_fraction else "Rate ratio: undefined (zero outside-lesion rate)",
        "",
        "## Fragment-size comparison (component-level, no size cutoff)",
        "",
        f"Every fragment component (n={len(lesion_group_sizes) + len(outside_group_sizes)} total) is grouped by",
        "whether it overlaps a predicted-malignant footprint at all (any single shared pixel) or not, then",
        "compared with a Mann-Whitney U test on component area, a rank-based test that needs no size cutoff.",
        "",
        f"Lesion-adjacent fragments: n={len(lesion_group_sizes)}, median area="
        f"{float(np.median(lesion_group_sizes)) if lesion_group_sizes else float('nan'):.1f} px.",
        f"Elsewhere fragments: n={len(outside_group_sizes)}, median area="
        f"{float(np.median(outside_group_sizes)) if outside_group_sizes else float('nan'):.1f} px.",
        f"Mann-Whitney U: U={mw_statistic:.1f}, p={mw_p_value:.6g}.",
        "",
        "## Pixel-level rate (hole pixels among plausible bone-body pixels)",
        "",
        "A hole pixel is not itself bone-labeled, so the denominator here is the topologically-closed",
        "body region (foreground plus any enclosed holes), not the raw bone-labeled pixel count.",
        "",
        "| Region | Plausible bone-body pixels | Hole pixels | Hole fraction |",
        "| --- | ---: | ---: | ---: |",
        f"| Inside predicted-lesion footprint | {total_plausible_in_lesion_px} | {total_hole_in_lesion_px} | {hole_in_lesion_fraction:.4f} |",
        f"| Outside predicted-lesion footprint | {total_plausible_outside_lesion_px} | {total_hole_outside_lesion_px} | {hole_outside_lesion_fraction:.4f} |",
        "",
        f"Chi-square test of independence (hole vs not, inside vs outside lesion footprint): "
        f"chi2={hole_chi2:.4f}, p={hole_chi2_p_value:.6g}.",
        f"Rate ratio (inside / outside): {hole_in_lesion_fraction / hole_outside_lesion_fraction:.4f}"
        if hole_outside_lesion_fraction else "Rate ratio: undefined (zero outside-lesion rate)",
        "",
        "## Hole-size comparison (component-level, no size cutoff)",
        "",
        f"Every hole component (n={len(hole_lesion_group_sizes) + len(hole_outside_group_sizes)} total) is grouped",
        "the same way as fragments: overlaps a predicted-malignant footprint at all, or not, then compared with",
        "a Mann-Whitney U test on component area.",
        "",
        f"Lesion-adjacent holes: n={len(hole_lesion_group_sizes)}, median area="
        f"{float(np.median(hole_lesion_group_sizes)) if hole_lesion_group_sizes else float('nan'):.1f} px.",
        f"Elsewhere holes: n={len(hole_outside_group_sizes)}, median area="
        f"{float(np.median(hole_outside_group_sizes)) if hole_outside_group_sizes else float('nan'):.1f} px.",
        f"Mann-Whitney U: U={hole_mw_statistic:.1f}, p={hole_mw_p_value:.6g}.",
        "",
        "## Top cases by fragment pixel count inside the predicted-lesion footprint",
        "",
        "| Case | Lesion-covered bone px | Fragment px inside lesion | Fragment fraction inside lesion |",
        "| --- | ---: | ---: | ---: |",
    ]
    top_cases.sort(key=lambda row: row[1], reverse=True)
    for case_id, island_px, island_fraction, *_ in top_cases[:TOP_N_OVERLAYS]:
        lesion_bone_px = next(r["lesion_bone_px"] for r in csv_rows if r["case_id"] == case_id)
        lines.append(f"| {case_id} | {lesion_bone_px} | {island_px} | {island_fraction:.4f} |")

    lines.append("")
    lines.append("## Top cases by hole pixel count inside the predicted-lesion footprint")
    lines.append("")
    lines.append("| Case | Plausible bone-body px in footprint | Hole px inside lesion | Hole fraction inside lesion |")
    lines.append("| --- | ---: | ---: | ---: |")
    top_hole_cases.sort(key=lambda row: row[1], reverse=True)
    for case_id, hole_px, hole_fraction, *_ in top_hole_cases[:TOP_N_OVERLAYS]:
        plausible_px = next(r["plausible_in_lesion_px"] for r in csv_rows if r["case_id"] == case_id)
        lines.append(f"| {case_id} | {plausible_px} | {hole_px} | {hole_fraction:.4f} |")

    rendered_case_ids = set()
    for case_id, _, _, anterior_np, bone_map in top_cases[:TOP_N_OVERLAYS] + top_hole_cases[:TOP_N_OVERLAYS]:
        if case_id in rendered_case_ids:
            continue
        rendered_case_ids.add(case_id)
        save_bone_map_image(case_id, anterior_np, bone_map)
    lines.append("")
    lines.append(f"Bone-map PNGs for the top island and top hole cases saved to `{OVERLAY_DIR}`.")

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lesion_induced_bone_island_nnunet_multihead.md").write_text(report, encoding="utf-8")
    with (OUTPUT_ROOT / "lesion_induced_bone_island_nnunet_multihead.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info(OUTPUT_ROOT / "lesion_induced_bone_island_nnunet_multihead.csv")


if __name__ == "__main__":
    main()
