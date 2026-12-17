"""Per-pixel correlation between Grad-CAM heatmaps and lesion masks, split by class
(benign vs malignant) and by mask source (predicted vs ground truth).
Full held-out test split, nnunet_multihead, anterior view.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "gradcam_mask_correlation_nnunet_multihead_anterior"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
TARGET_NAME = "decoder.block_6"
CLASS_INDEX = {"benign": 1, "malignant": 2}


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


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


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

    ground_truth_suffix = "_0000" if VIEW == "anterior" else "_0001"
    records = {label: {"pred": [], "gt": []} for label in CLASS_INDEX}
    skipped = {label: {"pred": 0, "gt": 0} for label in CLASS_INDEX}

    for index, case_id in enumerate(case_ids):
        if index % 25 == 0:
            log.info(f"{index}/{len(case_ids)} cases processed")

        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).to(device)

        for label, class_index in CLASS_INDEX.items():
            captured.clear()
            logits = adapter.forward(prepared.image)
            probabilities = adapter.probabilities(logits)
            target_scalar = probabilities[:, class_index].sum()
            gradient, = torch.autograd.grad(target_scalar, captured["activation"], retain_graph=False)
            activation = captured["activation"].detach()

            channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_flat = cam.detach().cpu().numpy().ravel()

            with torch.no_grad():
                predicted_class = probabilities.argmax(dim=1)[0]
            predicted_mask = (predicted_class == class_index).cpu().numpy().ravel().astype(np.float64)
            ground_truth_mask = (ground_truth == class_index).cpu().numpy().ravel().astype(np.float64)

            if predicted_mask.sum() == 0:
                skipped[label]["pred"] += 1
            else:
                records[label]["pred"].append(pearson_r(cam_flat, predicted_mask))

            if ground_truth_mask.sum() == 0:
                skipped[label]["gt"] += 1
            else:
                records[label]["gt"].append(pearson_r(cam_flat, ground_truth_mask))

    handle.remove()

    lines = ["# Grad-CAM to lesion mask correlation (Pearson r, per-pixel)", ""]
    lines.append(f"Model: {MODEL_NAME}, view: {VIEW}, full test split, n={len(case_ids)} cases.")
    lines.append("Grad-CAM target: sum of the class probability map over the whole image, decoder.block_6.")
    lines.append("")
    lines.append("| Class | Mask source | Cases with a non-empty mask | Mean r | Median r | Std r |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for label in CLASS_INDEX:
        for source in ("pred", "gt"):
            values = np.array([v for v in records[label][source] if not np.isnan(v)])
            source_name = "predicted mask" if source == "pred" else "ground truth mask"
            lines.append(
                f"| {label} | {source_name} | {len(values)} | {values.mean():.4f} | "
                f"{np.median(values):.4f} | {values.std():.4f} |"
            )
    lines.append("")
    lines.append("Cases skipped for lacking a non-empty mask of that type:")
    for label in CLASS_INDEX:
        lines.append(
            f"- {label}: predicted mask empty in {skipped[label]['pred']}/{len(case_ids)}, "
            f"ground truth mask empty in {skipped[label]['gt']}/{len(case_ids)}"
        )

    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "gradcam_mask_correlation.md").write_text(report, encoding="utf-8")
    log.info(OUTPUT_ROOT / "gradcam_mask_correlation.md")


if __name__ == "__main__":
    main()
