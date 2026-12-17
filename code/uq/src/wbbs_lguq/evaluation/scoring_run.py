"""Score every predicted lesion region of one split with every comparison method.

Run as a module so it stays inside the UQ lane's owned paths:

    python -m wbbs_lguq.evaluation.scoring_run --backend segformer --models segformer_single

One forward per case supplies the single-pass scores, the MetaSeg features, the
decoder features behind the Mahalanobis score, and the max-logit behind
standardized max logits. Local gradient UQ adds one backward per predicted region on top.
Test-time augmentation is the only method needing extra forwards and is opt-in.

Both backends load through ``integrations.backend.resolve_lesion_model``. Cases,
splits, and labels come from the nnU-Net raw dataset in both cases, because the
two backends were trained on the same WBBS images and the same seed-42 split;
SegFormer's own preprocessing closure consumes the same PNG paths.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from tqdm import tqdm

from wbbs_lguq.evaluation.labeling import label_components
from wbbs_lguq.evaluation.region_features import describe_regions
from wbbs_lguq.integrations.backend import resolve_lesion_model
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.paths import NNUNET_LESION_BONE_DATASET, WBBS_FILTERING
from wbbs_lguq.postprocess.regions import Region2D

RAW_DATASET = NNUNET_LESION_BONE_DATASET
FILTERING_ROOT = WBBS_FILTERING

NNUNET_MODELS = (
    "nnunet_single",
    "nnunetcbam_single",
    "nnunet_multihead",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    # The original, collapsed CBAM-multidecoder checkpoint, natively resolvable without importing
    # scripts/_retrained_a3_cbam.py. The retrained checkpoint (nnunetcbam_multidecoder) is scored
    # separately by scripts/uq/run_scoring_run_nnunetcbam_multidecoder_retrain.py, which does import
    # that shim.
    "a3_dual_decoder_cbam",
)
SEGFORMER_MODELS = ("segformer_single", "segformer_multihead", "segformer_multidecoder")

# nnU-Net's flagship gradient target is the last decoder block before the
# segmentation head. SegFormer's decoder is a set of per-scale projections
# followed by one fusion layer, so the structural analogue by position is
# ``fuse``: the final feature-transforming layer of the decoder, the only one
# that sees all scales jointly, and the immediate predecessor of the classifier.
# For the dual-decoder run the lesion branch is ``decoder_a`` (lesion is
# ``task_a``), matching the nnU-Net dual-decoder choice of the lesion decoder.
GRADIENT_TARGETS = {
    ("nnunet", "nnunet_multidecoder"): "lesion_decoder.block_6",
    # Alias for nnunet_multidecoder's own checkpoint (same dual-decoder topology), added when
    # nnunet_early's training finished 2026-09-01.
    ("nnunet", "nnunet_early"): "lesion_decoder.block_6",
    # Original (pre-retrain) a3_dual_decoder_cbam checkpoint, same dual-decoder topology, same
    # lesion branch name, so the same target. Registered outside the nine-model registry under its
    # old technical name; see scripts/_retrained_a3_cbam.py. Not renamed - it isn't a registry entry.
    ("nnunet", "a3_dual_decoder_cbam"): "lesion_decoder.block_6",
    ("nnunet", "nnunetcbam_multidecoder"): "lesion_decoder.block_6",
    # Early-Mid Fission's per-task tail is only 6 stages (indices 0-5, not 0-6): the shared trunk
    # takes the first of 7 decoder stages, leaving 6 for the tail. See nnunet_wbbs.py's
    # `_decoder_and_prefix()` `tails` branch and MultiTaskEarlyMidUNet's own `_trunk_stage_count`.
    ("nnunet", "nnunet_earlymid"): "lesion_decoder.block_5",
    # Same trunk_tail topology and trunk_stages=1 as nnunet_earlymid, so the same target.
    ("nnunet", "nnunetcbam_earlymid"): "lesion_decoder.block_5",
    # Mid Fission's trunk covers 6 of 7 stages, leaving the tail just 1 stage - index 0 is both the
    # first and only (and therefore "last") block.
    ("nnunet", "nnunet_mid"): "lesion_decoder.block_0",
    # Same trunk_tail topology and trunk_stages=6 as nnunet_mid, so the same target.
    ("nnunet", "nnunetcbam_mid"): "lesion_decoder.block_0",
    ("segformer", "segformer_multidecoder"): "decoder_a.fuse",
    # Alias for segformer_multidecoder's own checkpoint, added when segformer_early's training
    # finished 2026-09-02.
    ("segformer", "segformer_early"): "decoder_a.fuse",
    # dual_fuse (Middle Fission): the shared trunk has no per-task fuse, so the lesion-specific
    # target is fuse_a's own inner conv+BN+ReLU block, not a decoder-nested one. See
    # segformer_wbbs.py's `_task_scoped_target_modules()` dual_fuse branch.
    ("segformer", "segformer_mid"): "fuse_a.fuse",
}
DEFAULT_NNUNET_TARGET = "decoder.block_6"
DEFAULT_SEGFORMER_TARGET = "decoder.fuse"


def gradient_target(backend: str, model_name: str) -> str:
    if (backend, model_name) in GRADIENT_TARGETS:
        return GRADIENT_TARGETS[(backend, model_name)]
    return DEFAULT_NNUNET_TARGET if backend == "nnunet" else DEFAULT_SEGFORMER_TARGET


def load_split_cases(split: str) -> list[tuple[str, Path, Path, Path, Path]]:
    """Case identifier plus the four PNG paths, from the frozen seed-42 split."""
    with (RAW_DATASET / "split_seed42.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    if not rows:
        raise ValueError(f"No cases for split {split!r}.")
    return [
        (
            row["case_id"],
            RAW_DATASET / "imagesTr" / f"{row['case_id']}_0000.png",
            RAW_DATASET / "imagesTr" / f"{row['case_id']}_0001.png",
            RAW_DATASET / "labelsTr" / "lesion" / f"{row['case_id']}_0000.png",
            RAW_DATASET / "labelsTr" / "lesion" / f"{row['case_id']}_0001.png",
        )
        for row in rows
    ]


def read_ground_truth(path: Path, lesion_target: str) -> np.ndarray:
    with Image.open(path) as image:
        labels = np.asarray(image.convert("L"), dtype=np.int64)
    if lesion_target == "any":
        return labels > 0
    return labels == (1 if lesion_target == "benign" else 2)


def _regions_from_labels(labels: np.ndarray, count: int, device: torch.device) -> list[Region2D]:
    """Build the region objects local gradient UQ expects without the slow reference scan."""
    regions: list[Region2D] = []
    for region_id in range(1, count + 1):
        selector = labels == region_id
        coordinates = np.argwhere(selector)
        regions.append(
            Region2D(
                region_id=region_id,
                mask=torch.from_numpy(selector).to(device),
                area=int(selector.sum()),
                bbox=(
                    int(coordinates[:, 0].min()),
                    int(coordinates[:, 1].min()),
                    int(coordinates[:, 0].max()),
                    int(coordinates[:, 1].max()),
                ),
            )
        )
    return regions


def mirror_paired_views(image: Tensor, views_along_width: bool) -> Tensor:
    """Mirror each anatomical view left-to-right, whatever the pairing layout.

    The two backends pair the views differently and a naive width flip means
    different things to each. nnU-Net stacks anterior and posterior in the
    channel axis, so flipping width mirrors both views in place. This project's
    SegFormer models concatenate the views along width, so the same flip moves
    the mirrored posterior into the anterior half; the adapter then slices that
    half as "anterior" and scores the wrong anatomy. Measured on a real pair,
    the flipped SegFormer "anterior" was 5.6 times closer to the clean posterior
    than to the clean anterior.

    Splitting the width and mirroring each half independently keeps every view
    in its own half for both backends.
    """
    if not views_along_width:
        return torch.flip(image, dims=[-1])
    width = image.shape[-1]
    if width % 2 != 0:
        raise ValueError(f"Paired-view width must be even to split by view, got {width}.")
    half = width // 2
    return torch.cat(
        (torch.flip(image[..., :half], dims=[-1]), torch.flip(image[..., half:], dims=[-1])),
        dim=-1,
    )


def _augmentations(
    image: Tensor,
    count: int,
    generator: torch.Generator,
    views_along_width: bool = False,
) -> list[tuple[Tensor, bool]]:
    """Test-time augmentations, paired with whether the output needs unmirroring.

    Wang et al. (Neurocomputing 338:34-45) frame test-time augmentation as Monte
    Carlo over an image-acquisition model. Left-right mirroring and additive
    Gaussian noise are used here. Vertical flips are excluded: a whole-body scan
    has a fixed head-to-foot orientation, so a vertical flip produces an image
    the model could never see, which would inflate disagreement without
    reflecting acquisition variability.
    """
    samples: list[tuple[Tensor, bool]] = [(image, False)]
    scale = float(image.std().item()) or 1.0
    for index in range(1, count):
        mirrored = index % 2 == 1
        candidate = mirror_paired_views(image, views_along_width) if mirrored else image
        if index >= 2:
            noise = torch.randn(candidate.shape, generator=generator, device=candidate.device)
            candidate = candidate + 0.05 * scale * noise
        samples.append((candidate, mirrored))
    return samples


def score_split(
    *,
    backend: str,
    model_name: str,
    split: str,
    views: Sequence[str],
    lesion_targets: Sequence[str],
    device: torch.device,
    with_lguq: bool,
    tta_samples: int,
    limit: int | None = None,
    cases: list[tuple[str, Path, Path, Path, Path]] | None = None,
    resolve=None,
) -> dict[tuple[str, str], list[dict[str, object]]]:
    """Score every view and lesion target of one split from one pass over the cases.

    Preprocessing dominates the per-case cost on the SegFormer backend, about
    0.9 s of 2.3 s, and it does not depend on the view or the lesion target, so
    it runs once per case rather than once per configuration.

    The forward is shared between benign and malignant. For those targets the
    lesion adapter returns the same three-class logits and only
    ``positive_class_index`` differs, which is asserted on the first case rather
    than assumed. Anterior and posterior need separate forwards because the
    adapter selects a view inside the model call.

    Local gradient UQ is not shared. It backpropagates a regional target once per predicted
    region, and both the region set and the positive class differ per
    configuration, so it stays proportional to the number of configurations.
    """
    target_name = gradient_target(backend, model_name)
    # ``resolve`` and ``cases`` let the cross-validation runs score a model that is not in the registry
    # on the cases of one fold; left as None, the registry and the seed-42 split apply as before.
    resolve = resolve or resolve_lesion_model
    # One resolved model per view. Benign and malignant reuse the same adapter,
    # with the positive class supplied per configuration.
    resolved_by_view = {
        view: resolve(backend, model_name, view, "malignant", device)
        for view in views
    }
    positive_class = {"any": 1, "benign": 1, "malignant": 2}

    captured: dict[str, Tensor] = {}
    handles = []
    for view, resolved in resolved_by_view.items():
        modules = resolved.adapter.target_modules()
        module = modules.get(target_name)
        if module is None:
            raise RuntimeError(
                f"{backend}/{model_name} does not expose {target_name!r}; "
                f"available: {sorted(modules)}"
            )

        def hook(_module, _inputs, output, view=view):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, Tensor):
                captured[view] = tensor.detach()

        handles.append(module.register_forward_hook(hook))

    if cases is None:
        cases = load_split_cases(split)
    if limit is not None:
        cases = cases[:limit]
    # One generator per configuration, each seeded identically and advanced only
    # by its own cases. Sharing a single generator across the interleaved
    # configurations would make the test-time-augmentation noise depend on loop
    # order, so the restructure would silently change those scores.
    generators = {
        (view, target): torch.Generator(device=device).manual_seed(42)
        for view in views
        for target in lesion_targets
    }
    records: dict[tuple[str, str], list[dict[str, object]]] = {
        (view, target): [] for view in views for target in lesion_targets
    }
    verified_shared_forward = False
    try:
        for case_index, (case_id, anterior, posterior, anterior_label, posterior_label) in enumerate(
            tqdm(
                cases,
                desc=f"{backend}:{model_name}:{split}",
                unit="case",
                leave=False,
            )
        ):
            image = next(iter(resolved_by_view.values())).prepare(anterior, posterior)
            for view in views:
                resolved = resolved_by_view[view]
                adapter = resolved.adapter
                with torch.enable_grad() if with_lguq else torch.no_grad():
                    logits = adapter.forward(image)
                if not verified_shared_forward and case_index == 0:
                    _assert_shared_forward(
                        backend, model_name, view, image, logits, device, lesion_targets, resolve
                    )
                # Snapshot the hook output now. Scoring the first lesion target
                # runs further forwards for local gradient UQ and test-time augmentation,
                # which fire the same hook and would otherwise leave the second
                # target reading features from an augmented sample.
                clean_features = captured.get(view)
                for lesion_target in lesion_targets:
                    record = _score_one(
                        case_id=case_id,
                        adapter=adapter,
                        image=image,
                        logits=logits,
                        features=clean_features,
                        view=view,
                        lesion_target=lesion_target,
                        positive_class_index=positive_class[lesion_target],
                        label_path=anterior_label if view == "anterior" else posterior_label,
                        target_name=target_name,
                        with_lguq=with_lguq,
                        tta_samples=tta_samples,
                        generator=generators[(view, lesion_target)],
                        views_along_width=(backend == "segformer"),
                    )
                    records[(view, lesion_target)].append(record)
            verified_shared_forward = True
    finally:
        for handle in handles:
            handle.remove()
        resolved_by_view.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return records


def _assert_shared_forward(
    backend: str,
    model_name: str,
    view: str,
    image: Tensor,
    logits: Tensor,
    device: torch.device,
    lesion_targets: Sequence[str],
    resolve=None,
) -> None:
    """Confirm the reused forward equals each target's own adapter output."""
    resolve = resolve or resolve_lesion_model
    for lesion_target in lesion_targets:
        if lesion_target == "malignant":
            continue
        if lesion_target == "any":
            raise ValueError(
                "The shared forward covers benign and malignant only; 'any' folds the "
                "logits differently and needs its own pass."
            )
        other = resolve(backend, model_name, view, lesion_target, device)
        with torch.no_grad():
            expected = other.adapter.forward(image)
        if expected.shape != logits.shape or not torch.allclose(
            expected, logits.detach(), atol=0.0, rtol=0.0
        ):
            raise RuntimeError(
                f"{backend}/{model_name}/{view}: the {lesion_target} adapter does not reproduce "
                "the shared forward, so the forward cannot be reused across lesion targets."
            )
        del other


def _score_one(
    *,
    case_id: str,
    adapter: object,
    image: Tensor,
    logits: Tensor,
    features: Tensor | None,
    view: str,
    lesion_target: str,
    positive_class_index: int,
    label_path: Path,
    target_name: str,
    with_lguq: bool,
    tta_samples: int,
    generator: torch.Generator,
    views_along_width: bool = False,
) -> dict[str, object]:
    scorer = LocalGradientsUQ(adapter, positive_class_index) if with_lguq else None
    ground_truth = read_ground_truth(label_path, lesion_target)
    probabilities = torch.softmax(logits, dim=1)
    prediction = probabilities.argmax(dim=1)[0]
    positive = prediction == positive_class_index
    positive_array = positive.detach().cpu().numpy()
    if positive_array.shape != ground_truth.shape:
        raise RuntimeError(
            f"prediction {positive_array.shape} and label {ground_truth.shape} disagree "
            f"for {case_id}/{view}/{lesion_target}"
        )

    feature_array = None
    if features is not None and features.ndim == 4:
        feature_array = features[0].float().cpu().numpy()

    observations, truth_ids, overlaps = describe_regions(
        probabilities=probabilities[0].detach().float().cpu().numpy(),
        logits=logits[0].detach().float().cpu().numpy(),
        prediction=positive_array,
        ground_truth=ground_truth,
        positive_class_index=positive_class_index,
        features=feature_array,
    )

    if with_lguq and observations:
        labels, count = label_components(positive_array, connectivity=8)
        regions = _regions_from_labels(labels, count, positive.device)
        raw = scorer.score_regions_from_regions(
            image=image, regions=regions, target_name=target_name
        )
        by_id = {score.region_id: float(score.score) for score in raw}
        for observation in observations:
            observation.scores["lguq"] = by_id[observation.region_id]

    if tta_samples > 1 and observations:
        stack = []
        with torch.no_grad():
            for candidate, flipped in _augmentations(

                image, tta_samples, generator, views_along_width

            ):
                sample = torch.softmax(adapter.forward(candidate), dim=1)
                if flipped:
                    sample = torch.flip(sample, dims=[-1])
                stack.append(sample[0].float().cpu().numpy())
        samples = np.stack(stack, axis=0)
        variance = samples.var(axis=0).mean(axis=0)
        mean_probabilities = samples.mean(axis=0)
        clipped = np.clip(mean_probabilities, 1e-12, None)
        predictive_entropy = -(clipped * np.log(clipped)).sum(axis=0) / float(
            np.log(mean_probabilities.shape[0])
        )
        region_labels, _ = label_components(positive_array, connectivity=8)
        for observation in observations:
            selector = region_labels == observation.region_id
            observation.scores["tta_variance"] = float(variance[selector].mean())
            observation.scores["tta_predictive_entropy"] = float(
                predictive_entropy[selector].mean()
            )

    return {
        "case_id": case_id,
        "height": int(positive_array.shape[0]),
        "width": int(positive_array.shape[1]),
        "ground_truth_pixels": int(ground_truth.sum()),
        "regions": [
            {
                "region_id": observation.region_id,
                "area": observation.area,
                "ground_truth_overlap_pixels": observation.ground_truth_overlap_pixels,
                "mean_max_logit": observation.mean_max_logit,
                "predicted_class": observation.predicted_class,
                "metaseg_features": observation.metaseg_features,
                "mean_feature": observation.mean_feature,
                **observation.scores,
            }
            for observation in observations
        ],
        "ground_truth_regions": [{"ground_truth_id": truth_id} for truth_id in truth_ids],
        "overlaps": [
            {"region_id": a, "ground_truth_id": b, "overlap_pixels": c} for a, b, c in overlaps
        ],
    }
    return records


def output_directory(
    model_name: str, split: str, view: str, lesion_target: str, root: Path | None = None
) -> Path:
    return (root or FILTERING_ROOT) / model_name / "methods" / split / view / lesion_target


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("nnunet", "segformer"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--views", nargs="+", default=["anterior", "posterior"])
    parser.add_argument("--targets", nargs="+", default=["benign", "malignant"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-lguq", action="store_true", help="Skip the gradient scores.")
    parser.add_argument("--tta-samples", type=int, default=0, help="0 or 1 disables TTA.")
    parser.add_argument("--limit", type=int, default=None, help="Cases per configuration, for smoke runs.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Write elsewhere than output/wbbs_filtering, for verification runs.",
    )
    args = parser.parse_args(argv)

    models = args.models or (NNUNET_MODELS if args.backend == "nnunet" else SEGFORMER_MODELS)
    device = torch.device(args.device)
    for model_name in models:
        for split in args.splits:
            grouped = score_split(
                backend=args.backend,
                model_name=model_name,
                split=split,
                views=args.views,
                lesion_targets=args.targets,
                device=device,
                with_lguq=not args.no_lguq,
                tta_samples=args.tta_samples,
                limit=args.limit,
            )
            for (view, lesion_target), records in grouped.items():
                    directory = output_directory(
                        model_name, split, view, lesion_target, args.output_root
                    )
                    directory.mkdir(parents=True, exist_ok=True)
                    with (directory / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                        for record in records:
                            handle.write(json.dumps(record, sort_keys=True))
                            handle.write("\n")
                    (directory / "metadata.json").write_text(
                        json.dumps(
                            {
                                "backend": args.backend,
                                "model_name": model_name,
                                "split": split,
                                "view": view,
                                "lesion_target": lesion_target,
                                "gradient_target": gradient_target(args.backend, model_name),
                                "connectivity": 8,
                                "tta_samples": args.tta_samples,
                                "with_lguq": not args.no_lguq,
                                "shared_forward_across_lesion_targets": True,
                                "raw_dataset": str(RAW_DATASET),
                            },
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"WROTE {model_name}/{split}/{view}/{lesion_target} cases={len(records)} "
                        f"regions={sum(len(record['regions']) for record in records)}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
