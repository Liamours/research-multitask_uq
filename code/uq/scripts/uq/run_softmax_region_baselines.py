"""Score predicted lesion regions with single-pass softmax baselines and a size control.

Produces the region-level comparators the gradient methods are measured against:
mean max-softmax confidence, normalized predictive entropy, and inverse region
area. One model forward per case covers both views and all three lesion targets,
so this costs one forward pass per case rather than one per configuration.

Also records the ground-truth-component overlap matrix per case, which lets
lesion-level detection metrics be recomputed later for any filtering subset
without repeating connected-component extraction.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from tqdm import tqdm


from wbbs_lguq.evaluation.discrimination import normalized_shannon_entropy  # noqa: E402
from wbbs_lguq.evaluation.wbbs_filtering import (  # noqa: E402
    _read_selected_ground_truth,
    load_wbbs_split_cases,
)
from wbbs_lguq.integrations import get_wbbs_model_spec  # noqa: E402
from wbbs_lguq.integrations.nnunet_wbbs import (  # noqa: E402
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.postprocess.regions import connected_components_2d  # noqa: E402
from wbbs_lguq.paths import NNUNET_RAW, WBBS_FILTERING
from wbbs_lguq import runlog

log = runlog.configure(__file__)

RAW_ROOT = NNUNET_RAW
FILTERING_ROOT = WBBS_FILTERING
MODEL_NAMES = (
    "nnunet_single",
    "nnunetcbam_single",
    "nnunet_multihead",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    "a3_dual_decoder_cbam",
)
VIEWS = ("anterior", "posterior")
TARGETS = ("any", "benign", "malignant")
CONNECTIVITY_STRUCTURE = np.ones((3, 3), dtype=bool)


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected labelling in raster order of first pixel, matching the package BFS."""
    from scipy.ndimage import label

    labels, count = label(mask, structure=CONNECTIVITY_STRUCTURE)
    return labels, int(count)


def verify_labeller_matches_package(mask: torch.Tensor) -> None:
    """Fail loudly if the fast labeller disagrees with `connected_components_2d`."""
    reference = connected_components_2d(mask, connectivity=8)
    labels, count = _label(mask.cpu().numpy())
    if count != len(reference):
        raise RuntimeError(f"Region count differs: scipy {count}, package {len(reference)}.")
    for region in reference:
        region_labels = np.unique(labels[region.mask.cpu().numpy()])
        if region_labels.size != 1 or int(region_labels[0]) != region.region_id:
            raise RuntimeError(
                f"Region {region.region_id} maps to labels {region_labels.tolist()}; "
                "raster ordering does not match."
            )


def _view_probabilities(lesion_logits: torch.Tensor, view: str, target: str) -> torch.Tensor:
    """Replicate `WBBSLesionAdapter.forward` softmax for one view and target."""
    start = 0 if view == "anterior" else 3
    selected = lesion_logits[:, start : start + 3]
    if target == "any":
        foreground = torch.logsumexp(selected[:, 1:], dim=1, keepdim=True)
        selected = torch.cat((selected[:, 0:1], foreground), dim=1)
    return torch.softmax(selected, dim=1)


def _positive_mask(probabilities: torch.Tensor, target: str) -> torch.Tensor:
    prediction = probabilities.argmax(dim=1)[0]
    if target == "any":
        return prediction == 1
    return prediction == (1 if target == "benign" else 2)


def _region_records(
    probabilities: torch.Tensor,
    prediction_mask: torch.Tensor,
    ground_truth_mask: torch.Tensor,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, int]]]:
    probability_map = probabilities[0].detach().cpu().numpy().astype(np.float64)
    confidence = probability_map.max(axis=0)
    entropy = normalized_shannon_entropy(probability_map, axis=0)
    prediction = prediction_mask.detach().cpu().numpy()
    target = ground_truth_mask.detach().cpu().numpy()

    prediction_labels, prediction_count = _label(prediction)
    target_labels, target_count = _label(target)

    regions: list[dict[str, object]] = []
    overlaps: list[dict[str, int]] = []
    for region_id in range(1, prediction_count + 1):
        selector = prediction_labels == region_id
        area = int(selector.sum())
        overlapping = target_labels[selector & target]
        regions.append(
            {
                "region_id": region_id,
                "area": area,
                "ground_truth_overlap_pixels": int(overlapping.size),
                "one_minus_mean_max_softmax": float(1.0 - confidence[selector].mean()),
                "mean_normalized_entropy": float(entropy[selector].mean()),
                "inverse_area": 1.0 / float(area),
            }
        )
        for target_id, count in zip(*np.unique(overlapping, return_counts=True)):
            overlaps.append(
                {
                    "region_id": region_id,
                    "ground_truth_id": int(target_id),
                    "overlap_pixels": int(count),
                }
            )
    ground_truth_regions = [
        {"ground_truth_id": target_id, "area": int((target_labels == target_id).sum())}
        for target_id in range(1, target_count + 1)
    ]
    return regions, ground_truth_regions, overlaps


def _stored_areas(model: str, split: str, view: str, target: str) -> list[int] | None:
    path = FILTERING_ROOT / model / "lguq" / split / view / target / "records.jsonl"
    if not path.is_file():
        return None
    areas: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            areas.extend(int(region["area"]) for region in json.loads(line)["regions"])
    return areas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-cases", type=int, default=3, help="Cases checked against the package labeller.")
    runlog.add_logging_arguments(parser)
    args = parser.parse_args()
    runlog.configure(__file__, args=args)

    for model_name in args.models:
        spec = get_wbbs_model_spec(model_name)
        raw_dataset = RAW_ROOT / spec.dataset_name
        model = load_wbbs_nnunet_model(spec, device=args.device)
        stride = stride_multiple_from_plans(spec.plans_path)

        for split in args.splits:
            cases = load_wbbs_split_cases(raw_dataset, split)
            written: dict[tuple[str, str], list[str]] = {
                (view, target): [] for view in VIEWS for target in TARGETS
            }
            checked = 0
            for case in tqdm(cases, desc=f"{model_name}:{split}", unit="case"):
                prepared = prepare_wbbs_png_pair(
                    case.anterior_image, case.posterior_image, stride_multiple=stride
                ).to(args.device)
                with torch.no_grad():
                    output = model(prepared.image)
                logits = output["lesion"] if isinstance(output, dict) else output
                height, width = prepared.original_hw
                logits = logits[..., :height, :width]

                for view in VIEWS:
                    label_path = case.anterior_label if view == "anterior" else case.posterior_label
                    for target in TARGETS:
                        probabilities = _view_probabilities(logits, view, target)
                        prediction = _positive_mask(probabilities, target)
                        ground_truth = _read_selected_ground_truth(label_path, target).to(prediction.device)
                        if checked < args.verify_cases:
                            verify_labeller_matches_package(prediction)
                        regions, ground_truth_regions, overlaps = _region_records(
                            probabilities, prediction, ground_truth
                        )
                        written[(view, target)].append(
                            json.dumps(
                                {
                                    "case_id": case.case_id,
                                    "height": int(height),
                                    "width": int(width),
                                    "ground_truth_pixels": int(ground_truth.sum().item()),
                                    "regions": regions,
                                    "ground_truth_regions": ground_truth_regions,
                                    "overlaps": overlaps,
                                },
                                sort_keys=True,
                            )
                        )
                checked += 1

            for (view, target), lines in written.items():
                directory = FILTERING_ROOT / model_name / "baselines" / split / view / target
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
                (directory / "metadata.json").write_text(
                    json.dumps(
                        {
                            "method": "softmax_region_baselines",
                            "scores": [
                                "one_minus_mean_max_softmax",
                                "mean_normalized_entropy",
                                "inverse_area",
                            ],
                            "model_name": model_name,
                            "checkpoint_path": str(spec.checkpoint_path),
                            "plans_path": str(spec.plans_path),
                            "raw_dataset": str(raw_dataset),
                            "split": split,
                            "view": view,
                            "lesion_target": target,
                            "connectivity": 8,
                            "preprocessing_policy": "native_size_direct_forward",
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                stored = _stored_areas(model_name, split, view, target)
                if stored is not None:
                    produced = [
                        int(region["area"])
                        for line in lines
                        for region in json.loads(line)["regions"]
                    ]
                    status = "MATCH" if produced == stored else "MISMATCH"
                    log.info(f"{status} {model_name}:{split}:{view}:{target} "
                        f"regions={len(produced)} stored={len(stored)}")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
