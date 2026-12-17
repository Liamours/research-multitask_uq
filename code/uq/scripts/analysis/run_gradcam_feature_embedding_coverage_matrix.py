"""Posterior + benign extension of run_gradcam_feature_embedding_coverage.py: Grad-CAM, feature
t-SNE/UMAP colored by LGUQ score, and a coverage curve, swept across view x lesion-target for
nnunet_multihead. Imports the tested helpers rather than duplicating them.

Each combo reads its own calibration.json reference_p95 instead of the flagship's hardcoded value
(confirmed to exist for all 4 combos under output/wbbs_filtering/nnunet_multihead/lguq/val/{view}/{target}/).
Per-case Grad-CAM overlay PNGs are only saved for the flagship anterior/malignant combo (117 images
already exist there); other combos get the t-SNE/UMAP plot, coverage curve, and summary only, to
keep this already GPU/CPU-heavy script (backward pass + t-SNE + UMAP per combo) bounded across 4 runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
import umap
from wbbs_lguq.paths import NNUNET_RAW, VISUALIZATIONS
from wbbs_lguq.viz.records import stored_reference_p95

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_gradcam_feature_embedding_coverage import MODEL_NAME, TARGET_NAME, overlay_heatmap, read_grayscale, test_case_ids
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter, get_wbbs_model_spec, load_wbbs_nnunet_model, prepare_wbbs_pair,
)
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.postprocess.regions import connected_components_2d
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = VISUALIZATIONS / "gradcam_nnunet_multihead_matrix"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
VIEWS = ["anterior", "posterior"]
LESION_TARGETS = ["benign", "malignant"]
CLASS_INDEX = {"benign": 1, "malignant": 2}
FLAGSHIP = ("anterior", "malignant")


def reference_p95(view: str, lesion_target: str) -> float:
    return stored_reference_p95(MODEL_NAME, view, lesion_target)


def run_combo(view: str, lesion_target: str, device: torch.device) -> dict:
    class_index = CLASS_INDEX[lesion_target]
    p95 = reference_p95(view, lesion_target)
    combo_dir = OUTPUT_ROOT / f"{view}_{lesion_target}"
    combo_dir.mkdir(parents=True, exist_ok=True)
    save_overlays = (view, lesion_target) == FLAGSHIP
    if save_overlays:
        (combo_dir / "overlays").mkdir(parents=True, exist_ok=True)

    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()
    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)

    adapter = WBBSLesionAdapter(model, view=view, lesion_target=lesion_target)
    target_module = adapter.target_modules()[TARGET_NAME]
    captured = {}

    def hook(_module, _input, output):
        captured["activation"] = output

    handle = target_module.register_forward_hook(hook)

    all_region_features, all_region_scores, coverage_records = [], [], []
    cases_with_region = cases_with_missed_lesion = 0
    ground_truth_suffix = "_0000" if view == "anterior" else "_0001"

    for case_id in case_ids:
        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

        with torch.no_grad():
            baseline_logits = adapter.forward(prepared.image)
            baseline_probabilities = adapter.probabilities(baseline_logits)
            predicted_mask = baseline_probabilities.argmax(dim=1)[0] == class_index

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).to(device)
        target_ground_truth = ground_truth == class_index
        if bool(target_ground_truth.any()) and not bool(predicted_mask.any()):
            cases_with_missed_lesion += 1

        regions = connected_components_2d(predicted_mask, connectivity=8)
        if not regions:
            continue
        cases_with_region += 1

        scorer = LocalGradientsUQ(adapter, positive_class_index=class_index)
        region_scores = scorer.score_regions(prepared.image, predicted_mask, TARGET_NAME, connectivity=8)

        captured.clear()
        logits = adapter.forward(prepared.image)
        probabilities = adapter.probabilities(logits)
        target_probability = probabilities[:, class_index]
        target_scalar = (target_probability * predicted_mask.float()).sum() / predicted_mask.float().sum().clamp_min(1.0)
        gradient, = torch.autograd.grad(target_scalar, captured["activation"], retain_graph=False)
        activation = captured["activation"].detach()

        channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        if save_overlays:
            cam_image = overlay_heatmap(anterior.numpy(), cam.detach().cpu().numpy())
            cam_image.save(combo_dir / "overlays" / f"{case_id}_gradcam.png")

        activation_upsampled = F.interpolate(activation, size=(height, width), mode="bilinear", align_corners=False)[0]

        for region in regions:
            region_mask = region.mask.to(device)
            pooled = activation_upsampled[:, region_mask].mean(dim=1).cpu().numpy()
            score = next((r.score for r in region_scores if r.region_id == region.region_id), None)
            if score is None:
                continue
            normalized_score = score / p95
            all_region_features.append(pooled)
            all_region_scores.append(normalized_score)
            coverage_records.append({
                "case_id": case_id, "normalized_score": normalized_score,
                "overlaps_ground_truth": bool((region_mask & target_ground_truth).any()),
            })

    handle.remove()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not all_region_features:
        return {"view": view, "lesion_target": lesion_target, "n_cases": len(case_ids),
                "cases_with_region": 0, "cases_with_missed_lesion": cases_with_missed_lesion, "n_regions": 0}

    features = np.stack(all_region_features)
    scores = np.array(all_region_scores)
    n_regions = features.shape[0]
    true_positive_mask = np.array([record["overlaps_ground_truth"] for record in coverage_records])

    tsne = TSNE(n_components=2, perplexity=min(30, max(5, n_regions - 1)), random_state=42, init="pca")
    tsne_coords = tsne.fit_transform(features)
    reducer = umap.UMAP(n_components=2, n_neighbors=min(15, max(2, n_regions - 1)), random_state=42)
    umap_coords = reducer.fit_transform(features)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, coords, title in ((axes[0], tsne_coords, "t-SNE"), (axes[1], umap_coords, "UMAP")):
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=scores, cmap="coolwarm", s=18, alpha=0.75, edgecolors="none")
        ax.scatter(coords[~true_positive_mask, 0], coords[~true_positive_mask, 1], facecolors="none",
                   edgecolors="black", s=40, linewidths=0.6, label="false positive region")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"decoder.block_6 region features, colored by LGUQ score / P95, n={n_regions} regions, "
                 f"{MODEL_NAME} {view} {lesion_target} test split")
    fig.colorbar(scatter, ax=axes, label="raw_score / reference_p95", shrink=0.8)
    fig.savefig(combo_dir / "feature_embedding_tsne_umap.png", dpi=150)
    plt.close(fig)

    thresholds = np.linspace(0.0, 2.0, 41)
    retained_fractions, tp_fractions = [], []
    for threshold in thresholds:
        kept = [record for record in coverage_records if record["normalized_score"] <= threshold]
        retained_fractions.append(len(kept) / len(coverage_records))
        true_positive_kept = sum(1 for record in kept if record["overlaps_ground_truth"])
        tp_fractions.append(true_positive_kept / len(kept) if kept else float("nan"))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(thresholds, retained_fractions, marker=".", label="fraction of regions retained")
    ax.plot(thresholds, tp_fractions, marker=".", label="fraction of retained regions that are true positive")
    ax.axvline(1.0, color="gray", linestyle="--", label="established threshold = 1.0")
    ax.set_xlabel("LGUQ threshold (raw_score / reference_p95)")
    ax.set_ylabel("fraction")
    ax.set_title(f"Coverage curve, {MODEL_NAME}, {view}, {lesion_target}, full test split, n={n_regions} regions")
    ax.legend()
    fig.savefig(combo_dir / "coverage_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "view": view, "lesion_target": lesion_target, "n_cases": len(case_ids),
        "cases_with_region": cases_with_region, "cases_with_missed_lesion": cases_with_missed_lesion,
        "n_regions": n_regions, "true_positive_regions": int(true_positive_mask.sum()),
        "false_positive_regions": int((~true_positive_mask).sum()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for view in VIEWS:
        for lesion_target in LESION_TARGETS:
            log.info(f"=== {view}/{lesion_target} ===")
            row = run_combo(view, lesion_target, device)
            log.info(f"  regions={row['n_regions']}, cases_with_region={row['cases_with_region']}, "
                  f"missed={row['cases_with_missed_lesion']}")
            rows.append(row)

    lines = [
        "# Grad-CAM feature embedding + coverage: matrix across views and lesion targets",
        "",
        f"{MODEL_NAME}, test split. Extends the anterior/malignant-only "
        "run_gradcam_feature_embedding_coverage.py. Per-case Grad-CAM overlay PNGs only saved for the "
        "flagship anterior/malignant combo (already exist); other combos get t-SNE/UMAP + coverage curve only.",
        "",
        "| View | Target | Cases w/ region | Missed lesions | Total regions | TP regions | FP regions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['view']} | {row['lesion_target']} | {row['cases_with_region']} | "
            f"{row['cases_with_missed_lesion']} | {row['n_regions']} | "
            f"{row.get('true_positive_regions', 'n/a')} | {row.get('false_positive_regions', 'n/a')} |"
        )

    flagship = next((r for r in rows if r["view"] == "anterior" and r["lesion_target"] == "malignant"), None)
    if flagship is not None:
        lines.append("")
        lines.append(
            f"Cross-check: anterior/malignant row: {flagship['cases_with_region']} cases with region "
            f"(published 117), {flagship['cases_with_missed_lesion']} missed (published 30), "
            f"{flagship['n_regions']} total regions (published 282)."
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "matrix_summary.md").write_text(report, encoding="utf-8")
    log.info(OUTPUT_ROOT / "matrix_summary.md")


if __name__ == "__main__":
    main()
