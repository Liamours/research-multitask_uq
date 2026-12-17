"""Recompute only the test-time-augmentation scores of existing method records.

The SegFormer test-time-augmentation scores were produced with a width flip that
swapped anterior with posterior rather than mirroring each view, so those rows
measured anterior-versus-posterior difference and scored below chance. The fix
is in ``scoring_run.mirror_paired_views``; this module applies it without
repeating the expensive parts of the sweep.

Everything else in the records stays as produced: local gradient UQ, the single-pass softmax
scores, the area control, the MetaSeg feature vector, and the decoder feature
vector are unaffected by augmentation and are not recomputed. Region identity is
re-derived from a fresh forward and checked against the stored region areas
before any score is written, so a silent misalignment cannot pass.

Run as a module:

    python -m wbbs_lguq.evaluation.tta_recompute --backend segformer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm import tqdm

from wbbs_lguq.evaluation.labeling import label_components
from wbbs_lguq.evaluation.scoring_run import (
    FILTERING_ROOT,
    NNUNET_MODELS,
    SEGFORMER_MODELS,
    _augmentations,
    load_split_cases,
    output_directory,
)
from wbbs_lguq.integrations.backend import resolve_lesion_model

TTA_KEYS = ("tta_variance", "tta_predictive_entropy")


def _read_records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def recompute_split(
    *,
    backend: str,
    model_name: str,
    split: str,
    views: Sequence[str],
    lesion_targets: Sequence[str],
    device: torch.device,
    tta_samples: int,
    limit: int | None = None,
) -> dict[tuple[str, str], int]:
    """Rewrite the test-time-augmentation scores for one model and split."""
    stored: dict[tuple[str, str], dict[str, dict]] = {}
    for view in views:
        for target in lesion_targets:
            path = output_directory(model_name, split, view, target) / "records.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"No records to update at {path}")
            stored[(view, target)] = {
                str(record["case_id"]): record for record in _read_records(path)
            }

    resolved_by_view = {
        view: resolve_lesion_model(backend, model_name, view, "malignant", device)
        for view in views
    }
    positive_class = {"any": 1, "benign": 1, "malignant": 2}
    views_along_width = backend == "segformer"
    generators = {
        (view, target): torch.Generator(device=device).manual_seed(42)
        for view in views
        for target in lesion_targets
    }
    updated: dict[tuple[str, str], int] = {key: 0 for key in stored}

    cases = load_split_cases(split)
    if limit is not None:
        cases = cases[:limit]
    try:
        for case_id, anterior, posterior, _, _ in tqdm(
            cases, desc=f"tta {backend}:{model_name}:{split}", unit="case", leave=False
        ):
            image = next(iter(resolved_by_view.values())).prepare(anterior, posterior)
            for view in views:
                adapter = resolved_by_view[view].adapter
                samples = []
                with torch.no_grad():
                    for candidate, mirrored in _augmentations(
                        image, tta_samples, generators[(view, lesion_targets[0])], views_along_width
                    ):
                        probabilities = torch.softmax(adapter.forward(candidate), dim=1)
                        if mirrored:
                            probabilities = torch.flip(probabilities, dims=[-1])
                        samples.append(probabilities[0].float().cpu().numpy())
                stack = np.stack(samples, axis=0)
                variance = stack.var(axis=0).mean(axis=0)
                mean_probabilities = stack.mean(axis=0)
                clipped = np.clip(mean_probabilities, 1e-12, None)
                predictive_entropy = -(clipped * np.log(clipped)).sum(axis=0) / float(
                    np.log(mean_probabilities.shape[0])
                )
                with torch.no_grad():
                    clean = torch.softmax(adapter.forward(image), dim=1)
                prediction = clean.argmax(dim=1)[0].cpu().numpy()

                for target in lesion_targets:
                    record = stored[(view, target)].get(case_id)
                    if record is None:
                        raise RuntimeError(f"{model_name}/{split}/{view}/{target}: {case_id} missing")
                    positive = prediction == positive_class[target]
                    labels, count = label_components(positive, connectivity=8)
                    regions = record["regions"]
                    if count != len(regions):
                        raise RuntimeError(
                            f"{model_name}/{split}/{view}/{target}/{case_id}: recomputed "
                            f"{count} regions against {len(regions)} stored"
                        )
                    for index, region in enumerate(regions, start=1):
                        selector = labels == index
                        area = int(selector.sum())
                        if area != int(region["area"]):
                            raise RuntimeError(
                                f"{model_name}/{split}/{view}/{target}/{case_id}: region {index} "
                                f"area {area} against stored {region['area']}"
                            )
                        region["tta_variance"] = float(variance[selector].mean())
                        region["tta_predictive_entropy"] = float(
                            predictive_entropy[selector].mean()
                        )
                    updated[(view, target)] += len(regions)
    finally:
        resolved_by_view.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for (view, target), by_case in stored.items():
        directory = output_directory(model_name, split, view, target)
        with (directory / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for record in by_case.values():
                handle.write(json.dumps(record, sort_keys=True))
                handle.write("\n")
        metadata_path = directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["tta_samples"] = tta_samples
        metadata["tta_mirror"] = "per-view" if views_along_width else "full-width"
        metadata["tta_recomputed"] = True
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
    return updated


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("nnunet", "segformer"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--views", nargs="+", default=["anterior", "posterior"])
    parser.add_argument("--targets", nargs="+", default=["benign", "malignant"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tta-samples", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.tta_samples < 2:
        parser.error("--tta-samples must be at least 2 for augmentation to mean anything.")

    models = args.models or (NNUNET_MODELS if args.backend == "nnunet" else SEGFORMER_MODELS)
    device = torch.device(args.device)
    for model_name in models:
        for split in args.splits:
            updated = recompute_split(
                backend=args.backend,
                model_name=model_name,
                split=split,
                views=args.views,
                lesion_targets=args.targets,
                device=device,
                tta_samples=args.tta_samples,
                limit=args.limit,
            )
            for (view, target), count in updated.items():
                print(
                    f"UPDATED {model_name}/{split}/{view}/{target} regions={count}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
