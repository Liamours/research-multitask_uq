"""Task 3: does LGUQ uncertainty agree with Grad-CAM-to-ground-truth alignment, per case?
nnunet_multihead, anterior, malignant, full test split.
"""
from __future__ import annotations

import json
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
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

OUTPUT_ROOT = EVALUATIONS / "lguq_gradcam_agreement_nnunet_multihead_anterior_malignant"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NNUNET_RAW_ROOT = NNUNET_RAW
MODEL_NAME = "nnunet_multihead"
VIEW = "anterior"
TARGET_NAME = "decoder.block_6"
RECORDS_PATH = WBBS_FILTERING / MODEL_NAME / "lguq" / "test" / VIEW / "malignant" / "filtered_records.jsonl"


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

    lguq_mean_score_by_case = {}
    for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["regions"]:
            lguq_mean_score_by_case[record["case_id"]] = float(
                np.mean([r["raw_score"] for r in record["regions"]])
            )

    adapter = WBBSLesionAdapter(model, view=VIEW, lesion_target="malignant")
    target_module = adapter.target_modules()[TARGET_NAME]
    captured = {}

    def hook(_module, _input, output):
        captured["activation"] = output

    handle = target_module.register_forward_hook(hook)

    ground_truth_suffix = "_0000" if VIEW == "anterior" else "_0001"
    per_case_gradcam_r = {}

    case_ids = list(lguq_mean_score_by_case.keys())
    log.info(f"{len(case_ids)} cases have at least one predicted malignant region")

    for index, case_id in enumerate(case_ids):
        if index % 25 == 0:
            log.info(f"{index}/{len(case_ids)} processed")
        anterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0000.png")
        posterior = read_grayscale(dataset_root / "imagesTr" / f"{case_id}_0001.png")
        prepared = prepare_wbbs_pair(anterior, posterior).to(device)
        height, width = prepared.original_hw
        adapter.crop_hw = (height, width)

        captured.clear()
        logits = adapter.forward(prepared.image)
        probabilities = adapter.probabilities(logits)
        target_scalar = probabilities[:, 2].sum()
        gradient, = torch.autograd.grad(target_scalar, captured["activation"], retain_graph=False)
        activation = captured["activation"].detach()

        channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_flat = cam.detach().cpu().numpy().ravel()

        ground_truth = read_grayscale(
            dataset_root / "labelsTr" / "lesion" / f"{case_id}{ground_truth_suffix}.png"
        ).numpy()
        malignant_ground_truth = (ground_truth == 2).ravel().astype(np.float64)
        if malignant_ground_truth.sum() == 0:
            continue
        per_case_gradcam_r[case_id] = pearson_r(cam_flat, malignant_ground_truth)

    handle.remove()

    common_cases = [c for c in per_case_gradcam_r if not np.isnan(per_case_gradcam_r[c])]
    lguq_values = np.array([lguq_mean_score_by_case[c] for c in common_cases])
    gradcam_values = np.array([per_case_gradcam_r[c] for c in common_cases])
    overall_r = pearson_r(lguq_values, gradcam_values)
    overall_r_log_lguq = pearson_r(np.log1p(lguq_values), gradcam_values)

    lines = [
        "# Task 3: LGUQ uncertainty vs Grad-CAM-to-ground-truth agreement, per case",
        "",
        f"{MODEL_NAME}, {VIEW}, malignant, test split. n={len(common_cases)} cases with both a predicted",
        "malignant region (for LGUQ) and a real malignant lesion (for a defined Grad-CAM-vs-ground-truth r).",
        "",
        f"Pearson r(mean LGUQ raw_score, Grad-CAM-to-ground-truth r) = {overall_r:.4f}",
        f"Pearson r(log1p(mean LGUQ raw_score), Grad-CAM-to-ground-truth r) = {overall_r_log_lguq:.4f}",
        "",
        "Interpretation: a negative value means high LGUQ uncertainty co-occurs with poor Grad-CAM/ground-truth",
        "alignment (the two independently-built signals agree on which cases are unreliable); a value near zero",
        "means they capture different information; positive would mean high uncertainty co-occurs with better",
        "saliency alignment, which would be a surprising direction.",
    ]
    report = "\n".join(lines)
    log.info(report)
    (OUTPUT_ROOT / "lguq_gradcam_agreement.md").write_text(report, encoding="utf-8")

    with (OUTPUT_ROOT / "per_case_values.csv").open("w", encoding="utf-8") as handle:
        handle.write("case_id,mean_lguq_raw_score,gradcam_ground_truth_r\n")
        for case_id in common_cases:
            handle.write(f"{case_id},{lguq_mean_score_by_case[case_id]},{per_case_gradcam_r[case_id]}\n")


if __name__ == "__main__":
    main()
