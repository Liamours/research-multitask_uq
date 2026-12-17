"""Grad-CAM, feature t-SNE/UMAP colored by LGUQ score, and a coverage curve.
Full held-out test split (293 cases), nnunet_multihead, anterior view, malignant target.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
import umap


from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.postprocess.regions import connected_components_2d
from wbbs_lguq.paths import NNUNET_RAW, VISUALIZATIONS
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = VISUALIZATIONS / "gradcam_nnunet_multihead_anterior_malignant"
GRADCAM_DIR = OUTPUT_ROOT / "overlays"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
TARGET_NAME = "decoder.block_6"
REFERENCE_P95 = 506.55187683105424  # output/wbbs_filtering/nnunet_multihead/lguq/val/anterior/malignant/calibration.json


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


def overlay_heatmap(image_hw: np.ndarray, heatmap_hw: np.ndarray) -> Image.Image:
    base = (image_hw - image_hw.min()) / (image_hw.max() - image_hw.min() + 1e-8)
    base_rgb = np.stack([base, base, base], axis=-1)
    colored = plt.get_cmap("jet")(heatmap_hw)[..., :3]
    blended = 0.55 * base_rgb + 0.45 * colored
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_wbbs_model_spec(MODEL_NAME)
    model = load_wbbs_nnunet_model(spec, device=device)
    model.eval()

    dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
    case_ids = test_case_ids(spec.dataset_name)
    log.info(f"{len(case_ids)} test cases")

    adapter = WBBSLesionAdapter(model, view=VIEW, lesion_target="malignant")
    target_module = adapter.target_modules()[TARGET_NAME]

    captured = {}

    def hook(_module, _input, output):
        captured["activation"] = output

    handle = target_module.register_forward_hook(hook)

    all_region_features = []
    all_region_scores = []
    coverage_records = []
    cases_with_region = 0
    cases_with_missed_lesion = 0
    ground_truth_suffix = "_0000" if VIEW == "anterior" else "_0001"

    for index, case_id in enumerate(case_ids):
        if index % 25 == 0:
            log.info(f"{index}/{len(case_ids)} cases processed")

        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

        with torch.no_grad():
            baseline_logits = adapter.forward(prepared.image)
            baseline_probabilities = adapter.probabilities(baseline_logits)
            predicted_mask = baseline_probabilities.argmax(dim=1)[0] == 2

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).to(device)
        malignant_ground_truth = ground_truth == 2
        if bool(malignant_ground_truth.any()) and not bool(predicted_mask.any()):
            cases_with_missed_lesion += 1

        regions = connected_components_2d(predicted_mask, connectivity=8)
        if not regions:
            continue
        cases_with_region += 1

        scorer = LocalGradientsUQ(adapter, positive_class_index=2)
        region_scores = scorer.score_regions(prepared.image, predicted_mask, TARGET_NAME, connectivity=8)

        captured.clear()
        logits = adapter.forward(prepared.image)
        probabilities = adapter.probabilities(logits)
        malignant_probability = probabilities[:, 2]
        target_scalar = (malignant_probability * predicted_mask.float()).sum() / predicted_mask.float().sum().clamp_min(1.0)
        gradient, = torch.autograd.grad(target_scalar, captured["activation"], retain_graph=False)
        activation = captured["activation"].detach()

        channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_image = overlay_heatmap(anterior.numpy(), cam.detach().cpu().numpy())
        cam_image.save(GRADCAM_DIR / f"{case_id}_gradcam.png")

        activation_upsampled = F.interpolate(activation, size=(height, width), mode="bilinear", align_corners=False)[0]

        for region in regions:
            region_mask = region.mask.to(device)
            pooled = activation_upsampled[:, region_mask].mean(dim=1).cpu().numpy()
            score = next((r.score for r in region_scores if r.region_id == region.region_id), None)
            if score is None:
                continue
            normalized_score = score / REFERENCE_P95
            all_region_features.append(pooled)
            all_region_scores.append(normalized_score)
            coverage_records.append(
                {
                    "case_id": case_id,
                    "normalized_score": normalized_score,
                    "overlaps_ground_truth": bool((region_mask & malignant_ground_truth).any()),
                }
            )

    handle.remove()

    features = np.stack(all_region_features)
    scores = np.array(all_region_scores)
    n_regions = features.shape[0]
    log.info(f"Cases with >=1 predicted malignant region: {cases_with_region}/{len(case_ids)}")
    log.info(f"Cases with a real malignant lesion but zero predicted region (missed): {cases_with_missed_lesion}")
    log.info(f"Total predicted regions: {n_regions}")

    true_positive_mask = np.array([record["overlaps_ground_truth"] for record in coverage_records])

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
    tsne_coords = tsne.fit_transform(features)

    reducer = umap.UMAP(n_components=2, n_neighbors=15, random_state=42)
    umap_coords = reducer.fit_transform(features)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, coords, title in ((axes[0], tsne_coords, "t-SNE"), (axes[1], umap_coords, "UMAP")):
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=scores, cmap="coolwarm", s=18, alpha=0.75,
                              edgecolors="none")
        ax.scatter(coords[~true_positive_mask, 0], coords[~true_positive_mask, 1], facecolors="none",
                   edgecolors="black", s=40, linewidths=0.6, label="false positive region")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"decoder.block_6 region features, colored by LGUQ score / P95, n={n_regions} regions, {MODEL_NAME} {VIEW} malignant test split")
    fig.colorbar(scatter, ax=axes, label="raw_score / reference_p95", shrink=0.8)
    fig.savefig(OUTPUT_ROOT / "feature_embedding_tsne_umap.png", dpi=150)
    plt.close(fig)

    thresholds = np.linspace(0.0, 2.0, 41)
    retained_fractions = []
    tp_fractions = []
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
    ax.set_title(f"Coverage curve, {MODEL_NAME}, {VIEW}, malignant, full test split, n={n_regions} regions")
    ax.legend()
    fig.savefig(OUTPUT_ROOT / "coverage_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_path = OUTPUT_ROOT / "summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"test cases: {len(case_ids)}",
                f"cases with >=1 predicted malignant region: {cases_with_region}",
                f"cases with a real malignant lesion but zero predicted region (missed): {cases_with_missed_lesion}",
                f"total predicted regions: {n_regions}",
                f"true positive regions: {int(true_positive_mask.sum())}",
                f"false positive regions: {int((~true_positive_mask).sum())}",
            ]
        ),
        encoding="utf-8",
    )
    log.info(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
