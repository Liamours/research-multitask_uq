"""Class-wise local gradient UQ evaluation for paired-view WBBS bone segmentation."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn

from wbbs_lguq.evaluation.final_metrics import (
    BinaryPixelMetrics,
    external_style_binary_pixel_metrics,
    mean_binary_pixel_metrics,
)
from wbbs_lguq.evaluation.wbbs_filtering import (
    Calibration,
    CaseFilteringResult,
    CaseRecordStore,
    WBBSCaseRecord,
    calibrate_from_validation,
    evaluate_records,
    load_wbbs_split_cases,
    make_case_record,
)
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSBoneAdapter,
    WBBSModelSpec,
    WBBSPreparedCase,
    WBBSUQRunner,
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.postprocess.regions import fast_connected_components_2d


BoneSplit = str
BoneView = str
BONE_LABELS = tuple(range(1, 13))


@dataclass(frozen=True)
class BoneRunMetadata:
    """Metadata lock for one model/view/bone-label local gradient UQ run."""

    method: str
    split: BoneSplit
    model_name: str
    checkpoint_path: str
    plans_path: str
    raw_dataset: str
    view: BoneView
    bone_label: int
    target_name: str
    connectivity: int = 8
    preprocessing_policy: str = "native_size_direct_forward"
    task: str = "bone"

    def __post_init__(self) -> None:
        if self.method != "lguq":
            raise ValueError("Bone filtering currently supports local gradient UQ only.")
        if self.split not in {"val", "test"}:
            raise ValueError("split must be 'val' or 'test'.")
        if self.view not in {"anterior", "posterior"}:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if self.bone_label not in BONE_LABELS:
            raise ValueError("bone_label must be from 1 through 12.")
        if self.connectivity not in {4, 8}:
            raise ValueError("connectivity must be 4 or 8.")
        if not self.target_name:
            raise ValueError("target_name is required.")
        if self.task != "bone":
            raise ValueError("task must be 'bone'.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BoneSegmentationSummary:
    """Macro per-case metrics for reassembled multi-class bone maps."""

    case_count: int
    overall_before: BinaryPixelMetrics
    overall_after: BinaryPixelMetrics
    per_label_before: dict[int, BinaryPixelMetrics]
    per_label_after: dict[int, BinaryPixelMetrics]

    def to_dict(self) -> dict[str, object]:
        return {
            "case_count": self.case_count,
            "overall_before": self.overall_before.to_dict(),
            "overall_after": self.overall_after.to_dict(),
            "per_label_before": {
                str(label): value.to_dict() for label, value in self.per_label_before.items()
            },
            "per_label_after": {
                str(label): value.to_dict() for label, value in self.per_label_after.items()
            },
        }


def read_bone_label_map(path: Path | str) -> Tensor:
    """Read one native-size 13-class bone label PNG without remapping labels."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("WBBS PNG evaluation requires numpy and Pillow.") from error
    with Image.open(path) as image:
        labels = torch.from_numpy(np.asarray(image.convert("L"), dtype=np.int64).copy())
    if labels.ndim != 2 or int(labels.min()) < 0 or int(labels.max()) >= len(BONE_LABELS) + 1:
        raise ValueError(f"Bone label map {path} must contain only labels 0 through 12.")
    return labels


def read_bone_class_ground_truth(path: Path | str, bone_label: int) -> Tensor:
    if bone_label not in BONE_LABELS:
        raise ValueError("bone_label must be from 1 through 12.")
    return read_bone_label_map(path) == bone_label


def _bone_label_path(raw_dataset: Path | str, case_id: str, view: BoneView) -> Path:
    if view not in {"anterior", "posterior"}:
        raise ValueError("view must be 'anterior' or 'posterior'.")
    channel = "0000" if view == "anterior" else "0001"
    path = Path(raw_dataset) / "labelsTr" / "bone" / f"{case_id}_{channel}.png"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def score_wbbs_bone_prepared_case(
    *,
    case_id: str,
    model: nn.Module,
    prepared_case: WBBSPreparedCase,
    ground_truth_mask: Tensor,
    view: BoneView,
    bone_label: int,
    target_name: str,
    connectivity: int = 8,
) -> WBBSCaseRecord:
    """Score one predicted bone class with local gradient UQ and retain auditable regions."""
    if model.training:
        raise ValueError("WBBS UQ scoring requires model.eval() mode.")
    adapter = WBBSBoneAdapter(
        model,
        view=view,  # type: ignore[arg-type]
        bone_label=bone_label,
        crop_hw=prepared_case.original_hw,
    )
    prediction = WBBSUQRunner(adapter).predict(prepared_case.image)
    target = ground_truth_mask.to(device=prediction.mask.device, dtype=torch.bool)
    if tuple(target.shape) != tuple(prediction.mask.shape):
        raise ValueError("Ground truth does not align with the cropped bone prediction mask.")
    regions = fast_connected_components_2d(prediction.mask, connectivity=connectivity)
    if not regions:
        return make_case_record(case_id, prediction.mask, target, (), connectivity, regions=regions)
    scorer = LocalGradientsUQ(adapter, adapter.positive_class_index)
    scores = scorer.score_regions_from_regions(prepared_case.image, regions, target_name)
    return make_case_record(case_id, prediction.mask, target, scores, connectivity, regions=regions)


def run_wbbs_bone_split(
    *,
    spec: WBBSModelSpec,
    raw_dataset: Path | str,
    store: CaseRecordStore,
    device: str | torch.device = "cuda",
    model: nn.Module | None = None,
    on_case_start: Callable[[str, int, int], None] | None = None,
    on_case_complete: Callable[[str, int, int], None] | None = None,
) -> tuple[WBBSCaseRecord, ...]:
    """Score every missing case for one bone label and return all records."""
    metadata = store.metadata
    if not isinstance(metadata, BoneRunMetadata):
        raise TypeError("Bone evaluation requires a CaseRecordStore with BoneRunMetadata.")
    if spec.topology == "single_decoder":
        raise ValueError(f"{spec.name} is lesion-only and has no bone segmentation head.")
    if metadata.model_name != spec.name or metadata.raw_dataset != str(Path(raw_dataset)):
        raise ValueError("Store metadata does not match the requested model or raw dataset.")
    active_model = load_wbbs_nnunet_model(spec, device=device) if model is None else model
    if active_model.training:
        raise ValueError("Provided model must be in eval mode.")
    stride_multiple = stride_multiple_from_plans(spec.plans_path)
    completed = set(store.completed_case_ids())
    cases = load_wbbs_split_cases(raw_dataset, metadata.split)  # type: ignore[arg-type]
    for case in cases:
        if case.case_id in completed:
            continue
        if on_case_start is not None:
            on_case_start(case.case_id, len(completed), len(cases))
        prepared = prepare_wbbs_png_pair(
            case.anterior_image,
            case.posterior_image,
            stride_multiple=stride_multiple,
        ).to(device)
        label_path = _bone_label_path(raw_dataset, case.case_id, metadata.view)
        ground_truth = read_bone_class_ground_truth(label_path, metadata.bone_label).to(device)
        store.append(
            score_wbbs_bone_prepared_case(
                case_id=case.case_id,
                model=active_model,
                prepared_case=prepared,
                ground_truth_mask=ground_truth,
                view=metadata.view,
                bone_label=metadata.bone_label,
                target_name=metadata.target_name,
                connectivity=metadata.connectivity,
            )
        )
        completed.add(case.case_id)
        if on_case_complete is not None:
            on_case_complete(case.case_id, len(completed), len(cases))
    return store.load()


def calibrate_bone_label(records: Sequence[WBBSCaseRecord]) -> Calibration:
    """Calibrate one class/view local gradient UQ run from validation true-positive regions."""
    return calibrate_from_validation(records)


def filtered_mask_for_bone_label(
    raw_class_map: Tensor,
    bone_label: int,
    filtering_result: CaseFilteringResult,
    *,
    connectivity: int = 8,
) -> Tensor:
    """Reapply stored local gradient UQ region decisions to one raw predicted class mask."""
    if raw_class_map.ndim != 2:
        raise ValueError("raw_class_map must be two-dimensional.")
    if bone_label not in BONE_LABELS:
        raise ValueError("bone_label must be from 1 through 12.")
    raw_mask = raw_class_map == bone_label
    regions = fast_connected_components_2d(raw_mask, connectivity=connectivity)
    expected = {entry.region.region_id: entry for entry in filtering_result.regions}
    if filtering_result.record.case_id == "":
        raise ValueError("Filtering result must have a case ID.")
    if {region.region_id for region in regions} != set(expected):
        raise ValueError("Stored filtering decisions do not match re-predicted bone regions.")
    filtered = torch.zeros_like(raw_mask, dtype=torch.bool)
    for region in regions:
        stored = expected[region.region_id]
        if stored.region.area != region.area:
            raise ValueError("Stored filtering decision has a different region area.")
        if stored.kept:
            filtered |= region.mask
    return filtered


def summarize_bone_maps(
    ground_truth_maps: Sequence[Tensor],
    baseline_maps: Sequence[Tensor],
    filtered_maps: Sequence[Tensor],
) -> BoneSegmentationSummary:
    """Summarize overall and per-label macro metrics for class maps before/after local gradient UQ."""
    if not ground_truth_maps or not (
        len(ground_truth_maps) == len(baseline_maps) == len(filtered_maps)
    ):
        raise ValueError("Ground truth, baseline, and filtered map sequences must be non-empty and aligned.")
    overall_before: list[BinaryPixelMetrics] = []
    overall_after: list[BinaryPixelMetrics] = []
    label_before = {label: [] for label in BONE_LABELS}
    label_after = {label: [] for label in BONE_LABELS}
    for ground_truth, baseline, filtered in zip(ground_truth_maps, baseline_maps, filtered_maps, strict=True):
        if ground_truth.ndim != 2 or tuple(ground_truth.shape) != tuple(baseline.shape) or tuple(
            ground_truth.shape
        ) != tuple(filtered.shape):
            raise ValueError("Bone class maps must be aligned two-dimensional tensors.")
        overall_before.append(external_style_binary_pixel_metrics(ground_truth > 0, baseline > 0))
        overall_after.append(external_style_binary_pixel_metrics(ground_truth > 0, filtered > 0))
        for label in BONE_LABELS:
            label_before[label].append(
                external_style_binary_pixel_metrics(ground_truth == label, baseline == label)
            )
            label_after[label].append(
                external_style_binary_pixel_metrics(ground_truth == label, filtered == label)
            )
    return BoneSegmentationSummary(
        case_count=len(ground_truth_maps),
        overall_before=mean_binary_pixel_metrics(overall_before),
        overall_after=mean_binary_pixel_metrics(overall_after),
        per_label_before={label: mean_binary_pixel_metrics(metrics) for label, metrics in label_before.items()},
        per_label_after={label: mean_binary_pixel_metrics(metrics) for label, metrics in label_after.items()},
    )


def evaluate_bone_lguq_split(
    *,
    spec: WBBSModelSpec,
    raw_dataset: Path | str,
    split: BoneSplit,
    view: BoneView,
    filtering_by_label: Mapping[int, Mapping[str, CaseFilteringResult]],
    device: str | torch.device = "cuda",
) -> BoneSegmentationSummary:
    """Reassemble class-wise local gradient UQ decisions and score native multi-class bone maps."""
    if split not in {"val", "test"} or view not in {"anterior", "posterior"}:
        raise ValueError("split and view are invalid.")
    if spec.topology == "single_decoder":
        raise ValueError(f"{spec.name} is lesion-only and has no bone segmentation head.")
    if set(filtering_by_label) != set(BONE_LABELS):
        raise ValueError("Filtering decisions are required for every bone label 1 through 12.")
    model = load_wbbs_nnunet_model(spec, device=device)
    stride_multiple = stride_multiple_from_plans(spec.plans_path)
    ground_truth_maps: list[Tensor] = []
    baseline_maps: list[Tensor] = []
    filtered_maps: list[Tensor] = []
    for case in load_wbbs_split_cases(raw_dataset, split):  # type: ignore[arg-type]
        prepared = prepare_wbbs_png_pair(
            case.anterior_image,
            case.posterior_image,
            stride_multiple=stride_multiple,
        ).to(device)
        adapter = WBBSBoneAdapter(model, view=view, bone_label=1, crop_hw=prepared.original_hw)  # type: ignore[arg-type]
        baseline = WBBSUQRunner(adapter).predict(prepared.image).class_map
        filtered = baseline.clone()
        for label in BONE_LABELS:
            try:
                result = filtering_by_label[label][case.case_id]
            except KeyError as error:
                raise ValueError(f"Missing label-{label} filtering result for {case.case_id}.") from error
            retained = filtered_mask_for_bone_label(
                baseline,
                label,
                result,
                connectivity=8,
            )
            filtered[(baseline == label) & ~retained] = 0
        label_path = _bone_label_path(raw_dataset, case.case_id, view)
        target = read_bone_label_map(label_path)
        if tuple(target.shape) != tuple(baseline.shape):
            raise ValueError(f"Ground truth does not align with the cropped bone prediction for {case.case_id}.")
        ground_truth_maps.append(target.cpu())
        baseline_maps.append(baseline.cpu())
        filtered_maps.append(filtered.cpu())
    return summarize_bone_maps(ground_truth_maps, baseline_maps, filtered_maps)


def write_bone_segmentation_summary(path: Path | str, summary: BoneSegmentationSummary) -> None:
    Path(path).write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def write_bone_segmentation_csv(path: Path | str, summary: BoneSegmentationSummary) -> None:
    rows = []
    for label, before, after in (
        ("overall", summary.overall_before, summary.overall_after),
        *(
            (f"label_{label}", summary.per_label_before[label], summary.per_label_after[label])
            for label in BONE_LABELS
        ),
    ):
        rows.append(
            {
                "label": label,
                "case_count": summary.case_count,
                "dice_before": before.dice,
                "dice_after": after.dice,
                "sensitivity_before": before.sensitivity,
                "sensitivity_after": after.sensitivity,
                "specificity_before": before.specificity,
                "specificity_after": after.specificity,
            }
        )
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
