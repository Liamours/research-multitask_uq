"""Grad-CAM to mask correlation and LGUQ-vs-Grad-CAM agreement for the three SegFormer models.

No interpretability analysis had been run against any SegFormer model before this. Every Grad-CAM,
embedding, and LGUQ-agreement result in `exploratory-uq-analyses.md` came from nnU-Net, so a third of
the trained models had no interpretability evidence at all.

Two things differ from the nnU-Net versions and are worth stating rather than burying:

**Gradient target layer.** nnU-Net uses `decoder.block_6`, the last decoder stage. SegFormer has no
layer of that name. The closest analogue is the decoder's fusion layer, which is where the four
pyramid stages are combined before the classifier, so it is the last point carrying full spatial
context. This script selects it by name from the adapter's own scoped target list rather than
hardcoding, so it stays correct if the adapter changes: `decoder.fuse` for single-task and
multi-task-head, `decoder_a.fuse` for multi-task-decoder. The choice is a necessary backend
difference, not a tuned parameter.

**Target scalar.** Uses the whole-image sum of the class probability, matching
`run_gradcam_mask_correlation.py` so the two backends are directly comparable. Note that
`run_gradcam_feature_embedding_coverage.py` uses a mask-restricted mean instead; that difference is
documented in `exploratory-uq-analyses.md` section 1 and is not reintroduced here.

LGUQ scores come from the uq lane's sweep at
`output/wbbs_filtering/<model>/methods/test/<view>/<target>/records.jsonl`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.paths import EVALUATIONS, NNUNET_RAW, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

NNUNET_RAW_ROOT = NNUNET_RAW
GROUND_TRUTH_DATASET = "Dataset260_BS80KLesionBoneMT"
FILTERING_ROOT = WBBS_FILTERING
OUTPUT_ROOT = EVALUATIONS / "segformer_interpretability"

BACKEND_MODELS = {
    "segformer": ("segformer_single", "segformer_multihead", "segformer_multidecoder"),
    "nnunet": (
        "nnunet_single", "nnunetcbam_single", "nnunet_multihead", "nnunetcbam_multihead",
        "nnunet_multidecoder",
        # Original, collapsed CBAM-multidecoder checkpoint - kept under its own old technical
        # name (not renamed), matching the frozen integrations/nnunet_wbbs.py registration. The
        # retrained checkpoint (nnunetcbam_multidecoder) is a different registry entry, already
        # included above.
        "a3_dual_decoder_cbam",
    ),
}
VIEWS = ("anterior", "posterior")
LESION_CLASSES = {"benign": 1, "malignant": 2}


def read_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.int64)


def test_case_ids() -> list[str]:
    split_path = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET / "split_seed42.csv"
    return [
        line.strip().split(",")[1]
        for line in split_path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip().split(",")[2] == "test"
    ]


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def select_gradient_target(backend: str, adapter) -> str:
    """The deepest decoder stage carrying full spatial context, per backend.

    nnU-Net exposes numbered decoder blocks, and the batch's existing Grad-CAM work uses the last
    one, `decoder.block_6`. SegFormer has no layer of that name; its decoder fuses the four pyramid
    stages in a single `fuse` layer, which is the equivalent point. Both are selected from the
    adapter's own scoped target list rather than hardcoded, so they stay correct if the adapters
    change.
    """
    names = adapter.target_names()
    if backend == "segformer":
        candidates = [n for n in names if n.endswith(".fuse")]
        label = ".fuse"
    else:
        blocks = [n for n in names if ".block_" in n]
        if not blocks:
            raise SystemExit(f"No decoder block among {names}; the adapter layout changed.")
        highest = max(int(n.rsplit("_", 1)[1]) for n in blocks)
        candidates = [n for n in blocks if n.endswith(f"_{highest}")]
        label = f"deepest decoder block (_{highest})"
    if not candidates:
        raise SystemExit(f"No {label} target among {names}; the adapter layout changed.")
    if len(candidates) > 1:
        raise SystemExit(f"Ambiguous {label} targets {candidates}; scoping should leave exactly one.")
    return candidates[0]


def mean_lguq_by_case(model_name: str, view: str, lesion_class: str) -> dict[str, float]:
    path = FILTERING_ROOT / model_name / "methods" / "test" / view / lesion_class / "records.jsonl"
    if not path.is_file():
        return {}
    scores: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        regions = record.get("regions") or []
        values = [r["lguq"] for r in regions if "lguq" in r]
        if values:
            scores[record["case_id"]] = float(np.mean(values))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--backend", default="segformer", choices=("segformer", "nnunet"))
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device={device}, cuda_available={torch.cuda.is_available()}")

    dataset_root = NNUNET_RAW_ROOT / GROUND_TRUTH_DATASET
    case_ids = test_case_ids()
    if args.max_cases:
        case_ids = case_ids[: args.max_cases]

    rows = []
    for model_name in BACKEND_MODELS[args.backend]:
        for view in VIEWS:
            suffix = "_0000" if view == "anterior" else "_0001"
            log.info(f"=== {model_name} / {view} ===")
            try:
                resolved = resolve_lesion_model(args.backend, model_name, view=view,
                                                lesion_target="malignant", device=device)
            except Exception as error:  # noqa: BLE001
                log.info(f"  load failed: {type(error).__name__}: {error}")
                continue

            target_name = select_gradient_target(args.backend, resolved.adapter)
            module = resolved.adapter.target_modules()[target_name]
            captured: dict[str, torch.Tensor] = {}
            handle = module.register_forward_hook(lambda _m, _i, out: captured.__setitem__("activation", out))
            log.info(f"  gradient target: {target_name}")

            records = {c: {"pred": [], "gt": []} for c in LESION_CLASSES}
            gradcam_gt_r: dict[str, dict[str, float]] = {c: {} for c in LESION_CLASSES}

            for index, case_id in enumerate(case_ids):
                if index % 60 == 0:
                    log.info(f"  {index}/{len(case_ids)}")
                image = resolved.prepare(
                    dataset_root / "imagesTr" / f"{case_id}_0000.png",
                    dataset_root / "imagesTr" / f"{case_id}_0001.png",
                )
                ground_truth = read_label(dataset_root / "labelsTr" / "lesion" / f"{case_id}{suffix}.png")

                for class_name, class_index in LESION_CLASSES.items():
                    captured.clear()
                    logits = resolved.adapter.forward(image)
                    probabilities = resolved.adapter.probabilities(logits)
                    target_scalar = probabilities[:, class_index].sum()
                    gradient, = torch.autograd.grad(target_scalar, captured["activation"])
                    activation = captured["activation"].detach()

                    # The hooked activation spans BOTH views along width, because the model is fed
                    # the concatenated pair, while the adapter's logits cover one view. Measured:
                    # activation (1, 256, 256, 128) against logits (1, 3, 1024, 256). Interpolating
                    # the full-width activation onto one view squashes both views into that view's
                    # width and destroys alignment, which shows up as a Grad-CAM to predicted-mask
                    # correlation near zero where nnU-Net reaches 0.84. Slice to the matching half
                    # first. nnU-Net needs no equivalent step because it stacks views as channels.
                    # nnU-Net stacks views as channels, so its activation already covers one view.
                    half = activation.shape[-1] // 2
                    if args.backend == "nnunet":
                        activation_view, gradient_view = activation, gradient
                    elif view == "anterior":
                        activation_view = activation[..., :half]
                        gradient_view = gradient[..., :half]
                    else:
                        activation_view = activation[..., half:]
                        gradient_view = gradient[..., half:]

                    weights = gradient_view.mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((weights * activation_view).sum(dim=1, keepdim=True))
                    cam = F.interpolate(cam, size=probabilities.shape[-2:], mode="bilinear",
                                        align_corners=False)[0, 0]
                    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                    cam_flat = cam.detach().cpu().numpy().ravel()

                    with torch.no_grad():
                        predicted = probabilities.argmax(dim=1)[0]
                    predicted_mask = (predicted == class_index).cpu().numpy().ravel().astype(np.float64)
                    gt_mask = (ground_truth == class_index).ravel().astype(np.float64)

                    if predicted_mask.sum() > 0:
                        records[class_name]["pred"].append(pearson_r(cam_flat, predicted_mask))
                    if gt_mask.sum() > 0:
                        value = pearson_r(cam_flat, gt_mask)
                        records[class_name]["gt"].append(value)
                        gradcam_gt_r[class_name][case_id] = value

            handle.remove()
            del resolved
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for class_name in LESION_CLASSES:
                lguq = mean_lguq_by_case(model_name, view, class_name)
                shared = [c for c, v in gradcam_gt_r[class_name].items()
                          if c in lguq and np.isfinite(v)]
                agreement = (
                    pearson_r(np.array([lguq[c] for c in shared]),
                              np.array([gradcam_gt_r[class_name][c] for c in shared]))
                    if len(shared) > 2 else float("nan")
                )
                row = {"model": model_name, "view": view, "lesion_class": class_name,
                       "gradcam_target": target_name}
                for source in ("pred", "gt"):
                    values = np.array([v for v in records[class_name][source] if np.isfinite(v)])
                    row[f"n_{source}"] = len(values)
                    row[f"mean_r_{source}"] = float(values.mean()) if values.size else float("nan")
                    row[f"median_r_{source}"] = float(np.median(values)) if values.size else float("nan")
                row["n_agreement_cases"] = len(shared)
                row["lguq_gradcam_agreement_r"] = agreement
                rows.append(row)
                log.info(f"  {class_name}: pred r={row['mean_r_pred']:.4f}, gt r={row['mean_r_gt']:.4f}, "
                      f"LGUQ agreement r={agreement:.4f} (n={len(shared)})")

    csv_path = OUTPUT_ROOT / f"{args.backend}_interpretability_test.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# SegFormer interpretability: Grad-CAM to mask correlation and LGUQ agreement",
        "",
        f"Test split, {len(case_ids)} cases, three SegFormer models x 2 views x 2 lesion classes. "
        "First interpretability result for any SegFormer model in this project.",
        "",
        "Gradient target is the decoder fusion layer, selected from the adapter's scoped target list. "
        "nnU-Net's `decoder.block_6` has no SegFormer equivalent by name; the fusion layer is the last "
        "point carrying full spatial context before the classifier. This is a necessary backend "
        "difference, not a tuned parameter.",
        "",
        "| Model | View | Class | Target | Mean r, predicted mask | Mean r, ground truth | LGUQ agreement r | n |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['view']} | {row['lesion_class']} | `{row['gradcam_target']}` | "
            f"{row['mean_r_pred']:.4f} | {row['mean_r_gt']:.4f} | "
            f"{row['lguq_gradcam_agreement_r']:.4f} | {row['n_agreement_cases']} |"
        )
    lines.append("")
    lines.append(
        "The nnU-Net comparison values, for reference, are in `exploratory-uq-analyses.md` sections 3 "
        "and 8.4 (multi-task-head, anterior: 0.838 predicted, 0.479 ground truth) and section 8.5 "
        "(LGUQ agreement -0.34 to -0.47 across four combinations)."
    )

    report = "\n".join(lines)
    log.info("\n" + report)
    (OUTPUT_ROOT / f"{args.backend}_interpretability_test.md").write_text(report, encoding="utf-8")
    log.info(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
