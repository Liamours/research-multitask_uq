"""Resumable complete-map pixel-wise gradient UQ evaluation for the frozen WBBS protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import Tensor, nn

from wbbs_lguq.evaluation.wbbs_filtering import (
    AggregateMetrics,
    Calibration,
    RunMetadata,
    Split,
    _read_selected_ground_truth,
    load_wbbs_split_cases,
)
from wbbs_lguq.integrations.nnunet_wbbs import (
    LesionTarget,
    View,
    WBBSLesionAdapter,
    WBBSModelSpec,
    WBBSPreparedCase,
    WBBSUQRunner,
    load_wbbs_nnunet_model,
    prepare_wbbs_png_pair,
    stride_multiple_from_plans,
)
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.lguq.workflow import evaluate_lguq_filtering_with_reference_p95
from wbbs_lguq.metrics.segmentation import BinarySegmentationMetrics, binary_segmentation_metrics
from wbbs_lguq.pguq.scorer import PixelGradientsUQ, PixelScoreMap
from wbbs_lguq.pguq.workflow import (
    PGUQPixelCalibration,
    PixelFilteringResult,
    filter_complete_pguq_pixels_with_calibration,
)


@dataclass(frozen=True)
class PixelMapCaseRecord:
    """One CPU-resident, complete pixel-wise gradient UQ map and its exact candidate coverage."""

    case_id: str
    baseline_prediction_mask: Tensor
    scored_mask: Tensor
    ground_truth_mask: Tensor
    pixel_scores: PixelScoreMap

    def __post_init__(self) -> None:
        if not self.case_id or Path(self.case_id).name != self.case_id:
            raise ValueError("case_id must be a non-empty filename-safe identifier.")
        tensors = (self.baseline_prediction_mask, self.scored_mask, self.ground_truth_mask)
        if any(tensor.ndim != 2 or tensor.dtype != torch.bool for tensor in tensors):
            raise ValueError("Prediction, scored, and ground-truth masks must be 2D bool tensors.")
        shape = tuple(self.baseline_prediction_mask.shape)
        if any(tuple(tensor.shape) != shape for tensor in tensors[1:]):
            raise ValueError("Prediction, scored, and ground-truth masks must share one shape.")
        if self.pixel_scores.scores.ndim != 2 or tuple(self.pixel_scores.scores.shape) != shape:
            raise ValueError("PixelScoreMap shape must match the stored masks.")
        if any(tensor.device.type != "cpu" for tensor in tensors) or self.pixel_scores.scores.device.type != "cpu":
            raise ValueError("Pixel map records must be moved to CPU before persistence.")
        if any(tensor.requires_grad for tensor in tensors) or self.pixel_scores.scores.requires_grad:
            raise ValueError("Pixel map records must be detached before persistence.")
        self.pixel_scores.require_complete("pixel-map persistence")
        selected = int(self.scored_mask.sum().item())
        if self.pixel_scores.selected_pixel_count != selected:
            raise ValueError("PixelScoreMap coverage does not match scored_mask.")
        if bool((self.scored_mask & ~self.baseline_prediction_mask).any().item()):
            raise ValueError("scored_mask must be a subset of the baseline prediction mask.")

    def to_payload(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "baseline_prediction_mask": self.baseline_prediction_mask,
            "scored_mask": self.scored_mask,
            "ground_truth_mask": self.ground_truth_mask,
            "scores": self.pixel_scores.scores,
            "selected_pixel_count": self.pixel_scores.selected_pixel_count,
            "scored_pixel_count": self.pixel_scores.scored_pixel_count,
            "is_complete": self.pixel_scores.is_complete,
        }

    @classmethod
    def from_payload(cls, payload: object) -> "PixelMapCaseRecord":
        if not isinstance(payload, dict):
            raise ValueError("Invalid pixel-map record payload.")
        try:
            score_map = PixelScoreMap(
                scores=payload["scores"],  # type: ignore[arg-type]
                selected_pixel_count=int(payload["selected_pixel_count"]),
                scored_pixel_count=int(payload["scored_pixel_count"]),
                is_complete=bool(payload["is_complete"]),
            )
            return cls(
                case_id=str(payload["case_id"]),
                baseline_prediction_mask=payload["baseline_prediction_mask"],  # type: ignore[arg-type]
                scored_mask=payload["scored_mask"],  # type: ignore[arg-type]
                ground_truth_mask=payload["ground_truth_mask"],  # type: ignore[arg-type]
                pixel_scores=score_map,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid pixel-map record payload.") from error


class PixelMapRecordStore:
    """Metadata-locked per-case map files that support safe interrupted runs."""

    def __init__(self, run_directory: Path | str, metadata: RunMetadata) -> None:
        if metadata.method != "pguq" or metadata.pguq_region_reduction != "pixel":
            raise ValueError("Pixel-map storage requires pixel-wise gradient UQ metadata with pguq_region_reduction='pixel'.")
        self.run_directory = Path(run_directory)
        self.metadata = metadata
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.run_directory / "metadata.json"
        self.case_directory = self.run_directory / "cases"
        self.case_directory.mkdir(parents=True, exist_ok=True)
        expected = metadata.to_dict()
        if self.metadata_path.exists():
            try:
                existing = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid run metadata: {self.metadata_path}") from error
            if existing != expected:
                raise ValueError("Run directory metadata does not match this evaluation configuration.")
        else:
            self.metadata_path.write_text(json.dumps(expected, indent=2, sort_keys=True), encoding="utf-8")

    def _case_path(self, case_id: str) -> Path:
        if not case_id or Path(case_id).name != case_id:
            raise ValueError("case_id must be a non-empty filename-safe identifier.")
        return self.case_directory / f"{case_id}.pt"

    @staticmethod
    def _load_payload(path: Path) -> object:
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - compatibility with older PyTorch releases
            return torch.load(path, map_location="cpu")

    def load(self) -> tuple[PixelMapCaseRecord, ...]:
        records: list[PixelMapCaseRecord] = []
        seen_ids: set[str] = set()
        for path in sorted(self.case_directory.glob("*.pt")):
            try:
                record = PixelMapCaseRecord.from_payload(self._load_payload(path))
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f"Invalid pixel-map case record: {path}") from error
            if record.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id in pixel-map record store: {record.case_id}")
            seen_ids.add(record.case_id)
            records.append(record)
        return tuple(records)

    def completed_case_ids(self) -> frozenset[str]:
        return frozenset(record.case_id for record in self.load())

    def append(self, record: PixelMapCaseRecord) -> None:
        destination = self._case_path(record.case_id)
        if destination.exists():
            raise ValueError(f"Case {record.case_id} is already recorded in {self.case_directory}.")
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(record.to_payload(), temporary)
        temporary.replace(destination)


@dataclass(frozen=True)
class PixelCaseFilteringResult:
    case_id: str
    candidate_pixel_count: int
    kept_pixel_count: int
    removed_pixel_count: int
    before_metrics: BinarySegmentationMetrics
    after_metrics: BinarySegmentationMetrics

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "candidate_pixel_count": self.candidate_pixel_count,
            "kept_pixel_count": self.kept_pixel_count,
            "removed_pixel_count": self.removed_pixel_count,
            "before": asdict(self.before_metrics),
            "after": asdict(self.after_metrics),
        }


@dataclass(frozen=True)
class PixelFilteringSummary:
    case_count: int
    before: AggregateMetrics
    after: AggregateMetrics
    false_positive_regions_before: int
    false_positive_regions_after: int
    false_positives_per_case_before: float
    false_positives_per_case_after: float
    baseline_prediction_pixels: int
    candidate_pixels: int
    kept_pixels: int
    removed_pixels: int

    def to_dict(self) -> dict[str, object]:
        return {
            "case_count": self.case_count,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "false_positive_regions_before": self.false_positive_regions_before,
            "false_positive_regions_after": self.false_positive_regions_after,
            "false_positives_per_case_before": self.false_positives_per_case_before,
            "false_positives_per_case_after": self.false_positives_per_case_after,
            "baseline_prediction_pixels": self.baseline_prediction_pixels,
            "candidate_pixels": self.candidate_pixels,
            "kept_pixels": self.kept_pixels,
            "removed_pixels": self.removed_pixels,
        }


def _empty_complete_map(mask: Tensor) -> PixelScoreMap:
    return PixelScoreMap(
        scores=torch.zeros_like(mask, dtype=torch.float32),
        selected_pixel_count=0,
        scored_pixel_count=0,
        is_complete=True,
    )


def make_pixel_map_case_record(
    *,
    case_id: str,
    baseline_prediction_mask: Tensor,
    scored_mask: Tensor,
    ground_truth_mask: Tensor,
    pixel_scores: PixelScoreMap,
) -> PixelMapCaseRecord:
    """Detach and move a complete score map plus its exact masks to CPU."""
    return PixelMapCaseRecord(
        case_id=case_id,
        baseline_prediction_mask=baseline_prediction_mask.detach().to(device="cpu", dtype=torch.bool),
        scored_mask=scored_mask.detach().to(device="cpu", dtype=torch.bool),
        ground_truth_mask=ground_truth_mask.detach().to(device="cpu", dtype=torch.bool),
        pixel_scores=pixel_scores.detach().cpu(),
    )


def calibrate_pixel_maps_from_validation(
    records: Sequence[PixelMapCaseRecord],
    threshold: float = 1.0,
) -> PGUQPixelCalibration:
    """Freeze P95 from all validation true-positive *candidate* pixels."""
    reference_chunks = [
        record.pixel_scores.scores[record.scored_mask & record.ground_truth_mask].to(dtype=torch.float64)
        for record in records
        if bool((record.scored_mask & record.ground_truth_mask).any().item())
    ]
    if not reference_chunks:
        raise ValueError("Cannot calibrate: validation has no true-positive scored pixels.")
    values = torch.cat(reference_chunks)
    if not bool(torch.isfinite(values).all().item()) or bool((values < 0).any().item()):
        raise ValueError("Validation pixel-wise gradient UQ reference scores must be finite and non-negative.")
    reference_p95 = float(torch.quantile(values, 0.95).item())
    if not isfinite(reference_p95) or reference_p95 <= 0:
        raise ValueError("Validation pixel-wise gradient UQ P95 must be finite and positive.")
    return PGUQPixelCalibration(
        reference_score_count=int(values.numel()),
        reference_p95=reference_p95,
        threshold=threshold,
    )


def _aggregate(metrics: Sequence[BinarySegmentationMetrics]) -> AggregateMetrics:
    if not metrics:
        raise ValueError("At least one case is required for aggregation.")
    count = len(metrics)
    return AggregateMetrics(
        dice=sum(metric.dice for metric in metrics) / count,
        sensitivity=sum(metric.sensitivity for metric in metrics) / count,
        specificity=sum(metric.specificity for metric in metrics) / count,
    )


def evaluate_pixel_map_records(
    records: Sequence[PixelMapCaseRecord],
    calibration: PGUQPixelCalibration,
    connectivity: int = 8,
) -> tuple[tuple[PixelCaseFilteringResult, ...], PixelFilteringSummary]:
    """Apply a frozen pixel-wise gradient UQ calibration and calculate macro before/after metrics."""
    if not records:
        raise ValueError("At least one pixel-map case record is required for evaluation.")
    case_ids = [record.case_id for record in records]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Records must have unique case IDs.")

    results: list[PixelCaseFilteringResult] = []
    before_metrics: list[BinarySegmentationMetrics] = []
    after_metrics: list[BinarySegmentationMetrics] = []
    for record in records:
        filtering: PixelFilteringResult = filter_complete_pguq_pixels_with_calibration(
            record.pixel_scores,
            record.scored_mask,
            calibration,
        )
        before = binary_segmentation_metrics(
            record.baseline_prediction_mask,
            record.ground_truth_mask,
            connectivity,
        )
        after = binary_segmentation_metrics(
            filtering.filtered_mask,
            record.ground_truth_mask,
            connectivity,
        )
        before_metrics.append(before)
        after_metrics.append(after)
        results.append(
            PixelCaseFilteringResult(
                case_id=record.case_id,
                candidate_pixel_count=filtering.kept_pixel_count + filtering.removed_pixel_count,
                kept_pixel_count=filtering.kept_pixel_count,
                removed_pixel_count=filtering.removed_pixel_count,
                before_metrics=before,
                after_metrics=after,
            )
        )
    before_fp = sum(metric.false_positive_regions for metric in before_metrics)
    after_fp = sum(metric.false_positive_regions for metric in after_metrics)
    return tuple(results), PixelFilteringSummary(
        case_count=len(results),
        before=_aggregate(before_metrics),
        after=_aggregate(after_metrics),
        false_positive_regions_before=before_fp,
        false_positive_regions_after=after_fp,
        false_positives_per_case_before=before_fp / len(results),
        false_positives_per_case_after=after_fp / len(results),
        baseline_prediction_pixels=sum(int(record.baseline_prediction_mask.sum().item()) for record in records),
        candidate_pixels=sum(result.candidate_pixel_count for result in results),
        kept_pixels=sum(result.kept_pixel_count for result in results),
        removed_pixels=sum(result.removed_pixel_count for result in results),
    )


def score_wbbs_prepared_pixel_map_case(
    *,
    case_id: str,
    model: nn.Module,
    prepared_case: WBBSPreparedCase,
    ground_truth_mask: Tensor,
    view: View,
    lesion_target: LesionTarget,
    target_name: str,
    connectivity: int = 8,
    lguq_calibration: Calibration | None = None,
    vjp_batch_size: int = 1,
) -> PixelMapCaseRecord:
    """Score pixel-wise gradient UQ-only, or local gradient UQ-gated pixel-wise gradient UQ, for one prepared WBBS case."""
    if model.training:
        raise ValueError("WBBS UQ scoring requires model.eval() mode.")
    adapter = WBBSLesionAdapter(
        model,
        view=view,
        lesion_target=lesion_target,
        crop_hw=prepared_case.original_hw,
    )
    baseline_prediction = WBBSUQRunner(adapter).predict(prepared_case.image).mask
    target = ground_truth_mask.to(device=baseline_prediction.device, dtype=torch.bool)
    if tuple(target.shape) != tuple(baseline_prediction.shape):
        raise ValueError("Ground truth does not align with the cropped prediction mask.")
    candidate = baseline_prediction
    if lguq_calibration is not None:
        lguq = evaluate_lguq_filtering_with_reference_p95(
            scorer=LocalGradientsUQ(adapter, adapter.positive_class_index),
            image=prepared_case.image,
            prediction_mask=baseline_prediction,
            ground_truth=target,
            target_name=target_name,
            reference_p95=lguq_calibration.reference_p95,
            reference_score_count=lguq_calibration.reference_score_count,
            threshold=lguq_calibration.threshold,
            connectivity=connectivity,
        )
        candidate = lguq.filtering.filtered_mask
    if bool(candidate.any().item()):
        scores = PixelGradientsUQ(
            adapter,
            adapter.positive_class_index,
            auxiliary_target="predicted",
        ).score_full_map(
            prepared_case.image,
            candidate,
            target_name,
            vjp_batch_size=vjp_batch_size,
        )
    else:
        scores = _empty_complete_map(candidate)
    return make_pixel_map_case_record(
        case_id=case_id,
        baseline_prediction_mask=baseline_prediction,
        scored_mask=candidate,
        ground_truth_mask=target,
        pixel_scores=scores,
    )


def run_wbbs_pixel_split(
    *,
    spec: WBBSModelSpec,
    raw_dataset: Path | str,
    store: PixelMapRecordStore,
    device: str | torch.device = "cuda",
    lguq_calibration: Calibration | None = None,
    vjp_batch_size: int = 1,
    on_case_start: Callable[[str, int, int], None] | None = None,
    on_case_complete: Callable[[str, int, int], None] | None = None,
) -> tuple[PixelMapCaseRecord, ...]:
    """Score every missing complete pixel-wise gradient UQ map for a metadata-locked split."""
    metadata = store.metadata
    expected_dataset = str(Path(raw_dataset))
    if metadata.model_name != spec.name or metadata.raw_dataset != expected_dataset:
        raise ValueError("Store metadata does not match the requested model or raw dataset.")
    model = load_wbbs_nnunet_model(spec, device=device)
    stride_multiple = stride_multiple_from_plans(spec.plans_path)
    completed = set(store.completed_case_ids())
    cases = load_wbbs_split_cases(raw_dataset, metadata.split)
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
        label_path = case.anterior_label if metadata.view == "anterior" else case.posterior_label
        target = _read_selected_ground_truth(label_path, metadata.lesion_target).to(device)
        store.append(
            score_wbbs_prepared_pixel_map_case(
                case_id=case.case_id,
                model=model,
                prepared_case=prepared,
                ground_truth_mask=target,
                view=metadata.view,
                lesion_target=metadata.lesion_target,
                target_name=metadata.target_name,
                connectivity=metadata.connectivity,
                lguq_calibration=lguq_calibration,
                vjp_batch_size=vjp_batch_size,
            )
        )
        completed.add(case.case_id)
        if on_case_complete is not None:
            on_case_complete(case.case_id, len(completed), len(cases))
    return store.load()


def write_pixel_calibration(path: Path | str, calibration: PGUQPixelCalibration) -> None:
    Path(path).write_text(json.dumps(calibration.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def write_pixel_summary(path: Path | str, summary: PixelFilteringSummary) -> None:
    Path(path).write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def write_pixel_filtering_records(path: Path | str, results: Sequence[PixelCaseFilteringResult]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), sort_keys=True))
            handle.write("\n")
