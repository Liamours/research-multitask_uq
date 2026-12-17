"""Small, resumable evaluation path for the frozen WBBS filtering protocol."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Callable, Literal, Sequence

import torch
from torch import Tensor, nn

from wbbs_lguq.common import RegionScore, normalize_scores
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
from wbbs_lguq.pguq.scorer import PixelGradientsUQ
from wbbs_lguq.postprocess.regions import Region2D, fast_connected_components_2d


UQMethod = Literal["lguq", "pguq"]
Split = Literal["val", "test"]
_VIEW_INDEX = {"anterior": 0, "posterior": 1}


@dataclass(frozen=True)
class RunMetadata:
    """Identity of one resumable method/model/view/target run."""

    method: UQMethod
    split: Split
    model_name: str
    checkpoint_path: str
    plans_path: str
    raw_dataset: str
    view: View
    lesion_target: LesionTarget
    target_name: str
    connectivity: int = 8
    preprocessing_policy: str = "native_size_direct_forward"
    pguq_region_reduction: str | None = None

    def __post_init__(self) -> None:
        if self.method not in {"lguq", "pguq"}:
            raise ValueError("method must be 'lguq' or 'pguq'.")
        if self.split not in {"val", "test"}:
            raise ValueError("split must be 'val' or 'test'.")
        if self.view not in _VIEW_INDEX:
            raise ValueError("view must be 'anterior' or 'posterior'.")
        if self.lesion_target not in {"any", "benign", "malignant"}:
            raise ValueError("Invalid lesion target.")
        if self.connectivity not in {4, 8}:
            raise ValueError("connectivity must be 4 or 8.")
        if not self.target_name:
            raise ValueError("target_name is required.")
        if self.method == "pguq" and self.pguq_region_reduction not in {"mean", "pixel"}:
            raise ValueError(
                "Pixel-wise gradient UQ metadata must declare either mean region aggregation or complete pixel filtering."
            )
        if self.method == "lguq" and self.pguq_region_reduction is not None:
            raise ValueError("Local gradient UQ metadata must not declare a pixel-wise gradient UQ reduction.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class WBBSCasePaths:
    case_id: str
    anterior_image: Path
    posterior_image: Path
    anterior_label: Path
    posterior_label: Path


@dataclass(frozen=True)
class WBBSRegionRecord:
    """Only information needed to recalculate filtering metrics for one region."""

    region_id: int
    area: int
    ground_truth_overlap_pixels: int
    raw_score: float

    def __post_init__(self) -> None:
        if self.region_id <= 0 or self.area <= 0:
            raise ValueError("Region IDs and areas must be positive.")
        if not 0 <= self.ground_truth_overlap_pixels <= self.area:
            raise ValueError("ground_truth_overlap_pixels must be within the region area.")
        if not isfinite(self.raw_score) or self.raw_score < 0:
            raise ValueError("raw_score must be finite and non-negative.")


@dataclass(frozen=True)
class WBBSCaseRecord:
    """Uncalibrated region scores and baseline overlap counts for one case/view."""

    case_id: str
    height: int
    width: int
    ground_truth_pixels: int
    regions: tuple[WBBSRegionRecord, ...]

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("case_id is required.")
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive.")
        total_pixels = self.height * self.width
        if not 0 <= self.ground_truth_pixels <= total_pixels:
            raise ValueError("ground_truth_pixels is outside the image bounds.")
        ids = [region.region_id for region in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("Region IDs must be unique per case record.")
        if sum(region.area for region in self.regions) > total_pixels:
            raise ValueError("Predicted region areas exceed the image size.")
        if sum(region.ground_truth_overlap_pixels for region in self.regions) > self.ground_truth_pixels:
            raise ValueError("Region overlaps exceed the ground-truth pixel count.")

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "height": self.height,
            "width": self.width,
            "ground_truth_pixels": self.ground_truth_pixels,
            "regions": [asdict(region) for region in self.regions],
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "WBBSCaseRecord":
        try:
            regions = tuple(
                WBBSRegionRecord(**region)  # type: ignore[arg-type]
                for region in value["regions"]  # type: ignore[index]
            )
            return cls(
                case_id=str(value["case_id"]),
                height=int(value["height"]),
                width=int(value["width"]),
                ground_truth_pixels=int(value["ground_truth_pixels"]),
                regions=regions,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid WBBS case record payload.") from error


@dataclass(frozen=True)
class Calibration:
    """P95 normalization constant and frozen normalized filtering threshold."""

    reference_score_count: int
    reference_p95: float
    threshold: float = 1.0
    reference_percentile: float = 0.95

    def __post_init__(self) -> None:
        if self.reference_score_count <= 0:
            raise ValueError("reference_score_count must be positive.")
        if not isfinite(self.reference_p95) or self.reference_p95 <= 0:
            raise ValueError("reference_p95 must be finite and positive.")
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and non-negative.")
        if self.reference_percentile != 0.95:
            raise ValueError("The frozen protocol uses the validation true-positive P95.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RegionFilteringResult:
    region: WBBSRegionRecord
    normalized_score: float
    kept: bool


@dataclass(frozen=True)
class CaseFilteringResult:
    record: WBBSCaseRecord
    regions: tuple[RegionFilteringResult, ...]

    def __post_init__(self) -> None:
        if len(self.record.regions) != len(self.regions):
            raise ValueError("Every recorded region needs one filtering result.")
        if {region.region.region_id for region in self.regions} != {
            region.region_id for region in self.record.regions
        }:
            raise ValueError("Filtering results do not match the case-record regions.")

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.record.case_id,
            "height": self.record.height,
            "width": self.record.width,
            "ground_truth_pixels": self.record.ground_truth_pixels,
            "regions": [
                {
                    **asdict(result.region),
                    "normalized_score": result.normalized_score,
                    "kept": result.kept,
                }
                for result in self.regions
            ],
        }


@dataclass(frozen=True)
class AggregateMetrics:
    dice: float
    sensitivity: float
    specificity: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class FilteringSummary:
    case_count: int
    before: AggregateMetrics
    after: AggregateMetrics
    false_positive_regions_before: int
    false_positive_regions_after: int
    false_positives_per_case_before: float
    false_positives_per_case_after: float
    predicted_regions_before: int
    kept_regions: int
    removed_regions: int

    def to_dict(self) -> dict[str, object]:
        return {
            "case_count": self.case_count,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "false_positive_regions_before": self.false_positive_regions_before,
            "false_positive_regions_after": self.false_positive_regions_after,
            "false_positives_per_case_before": self.false_positives_per_case_before,
            "false_positives_per_case_after": self.false_positives_per_case_after,
            "predicted_regions_before": self.predicted_regions_before,
            "kept_regions": self.kept_regions,
            "removed_regions": self.removed_regions,
        }


class CaseRecordStore:
    """JSONL persistence with metadata locking and safe per-case resumption."""

    def __init__(self, run_directory: Path | str, metadata: RunMetadata) -> None:
        self.run_directory = Path(run_directory)
        self.metadata = metadata
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.run_directory / "metadata.json"
        self.records_path = self.run_directory / "records.jsonl"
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
        self._completed_ids: set[str] | None = None

    def load(self) -> tuple[WBBSCaseRecord, ...]:
        if not self.records_path.exists():
            return ()
        records: list[WBBSCaseRecord] = []
        seen_ids: set[str] = set()
        for line_number, line in enumerate(self.records_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = WBBSCaseRecord.from_dict(json.loads(line))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"Invalid case record at {self.records_path}:{line_number}") from error
            if record.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id in record store: {record.case_id}")
            seen_ids.add(record.case_id)
            records.append(record)
        return tuple(records)

    def completed_case_ids(self) -> frozenset[str]:
        # Cached after the first call: a full split re-reads and re-parses records.jsonl on every
        # append otherwise, which is O(n^2) in split size over one run's lifetime. append() below
        # keeps the cache in sync, so this only ever reflects records written through this instance.
        if self._completed_ids is None:
            self._completed_ids = {record.case_id for record in self.load()}
        return frozenset(self._completed_ids)

    def append(self, record: WBBSCaseRecord) -> None:
        if record.case_id in self.completed_case_ids():
            raise ValueError(f"Case {record.case_id} is already recorded in {self.records_path}.")
        with self.records_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True))
            handle.write("\n")
        self._completed_ids.add(record.case_id)


def load_wbbs_split_cases(raw_dataset: Path | str, split: Split) -> tuple[WBBSCasePaths, ...]:
    """Resolve labelled paired-view cases from the fixed external split CSV."""
    if split not in {"val", "test"}:
        raise ValueError("Only validation and held-out test splits are valid for this protocol.")
    root = Path(raw_dataset)
    split_path = root / "split_seed42.csv"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    with split_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    case_ids = [row.get("case_id", "") for row in rows if row.get("split") == split]
    if not case_ids or any(not case_id for case_id in case_ids):
        raise ValueError(f"No valid {split!r} case IDs in {split_path}.")
    cases = tuple(
        WBBSCasePaths(
            case_id=case_id,
            anterior_image=root / "imagesTr" / f"{case_id}_0000.png",
            posterior_image=root / "imagesTr" / f"{case_id}_0001.png",
            anterior_label=root / "labelsTr" / "lesion" / f"{case_id}_0000.png",
            posterior_label=root / "labelsTr" / "lesion" / f"{case_id}_0001.png",
        )
        for case_id in case_ids
    )
    missing = [
        path
        for case in cases
        for path in (case.anterior_image, case.posterior_image, case.anterior_label, case.posterior_label)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing paired WBBS asset: {missing[0]}")
    return cases


def _read_selected_ground_truth(path: Path, lesion_target: LesionTarget) -> Tensor:
    try:
        import numpy as np
        from PIL import Image
    except ImportError as error:  # pragma: no cover - dependency failure path
        raise ImportError("WBBS PNG evaluation requires numpy and Pillow.") from error
    with Image.open(path) as image:
        labels = torch.from_numpy(np.asarray(image.convert("L"), dtype=np.int64).copy())
    if lesion_target == "any":
        return labels > 0
    return labels == (1 if lesion_target == "benign" else 2)


def make_case_record(
    case_id: str,
    prediction_mask: Tensor,
    ground_truth_mask: Tensor,
    region_scores: Sequence[RegionScore],
    connectivity: int = 8,
    regions: Sequence[Region2D] | None = None,
) -> WBBSCaseRecord:
    """Create an auditable record from a prediction, label, and raw region scores.

    Pass ``regions`` when the caller already ran connected-component labelling on
    ``prediction_mask`` (every scoring caller in this module does, to build ``region_scores``), so
    this does not repeat that pass. ``regions`` must be exactly the connected components of
    ``prediction_mask`` at the given ``connectivity``; that is on the caller, this does not re-verify
    it against the mask.
    """
    prediction = prediction_mask.detach().to(dtype=torch.bool, device="cpu")
    target = ground_truth_mask.detach().to(dtype=torch.bool, device="cpu")
    if prediction.ndim != 2 or target.ndim != 2 or tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction_mask and ground_truth_mask must be matching 2D masks.")
    if regions is None:
        regions = fast_connected_components_2d(prediction, connectivity=connectivity)
    score_by_id = {score.region_id: score for score in region_scores}
    if len(score_by_id) != len(region_scores):
        raise ValueError("region_scores must have unique region IDs.")
    expected_ids = {region.region_id for region in regions}
    if set(score_by_id) != expected_ids:
        raise ValueError("region_scores must exactly match predicted connected regions.")
    records = tuple(
        WBBSRegionRecord(
            region_id=region.region_id,
            area=region.area,
            # region.mask may still be on the caller's device (e.g. cuda) when regions was passed
            # in rather than computed above, target is always cpu, so the mask is moved to match.
            ground_truth_overlap_pixels=int(target[region.mask.to(device="cpu")].sum().item()),
            raw_score=float(score_by_id[region.region_id].score),
        )
        for region in regions
    )
    height, width = (int(value) for value in prediction.shape)
    return WBBSCaseRecord(
        case_id=case_id,
        height=height,
        width=width,
        ground_truth_pixels=int(target.sum().item()),
        regions=records,
    )


def calibrate_from_validation(records: Sequence[WBBSCaseRecord]) -> Calibration:
    """Use validation true-positive predicted regions as the low-UQ P95 pool."""
    reference_scores = [
        region.raw_score
        for record in records
        for region in record.regions
        if region.ground_truth_overlap_pixels > 0
    ]
    if not reference_scores:
        raise ValueError("Cannot calibrate: validation has no true-positive predicted regions.")
    # Reuse the package's exact P95 implementation rather than duplicating its
    # interpolation and validation behaviour.
    p95 = 1.0 / normalize_scores([1.0], reference_scores)[0]
    return Calibration(reference_score_count=len(reference_scores), reference_p95=p95)


def _apply_calibration(record: WBBSCaseRecord, calibration: Calibration) -> CaseFilteringResult:
    results = tuple(
        RegionFilteringResult(
            region=region,
            normalized_score=region.raw_score / calibration.reference_p95,
            kept=(region.raw_score / calibration.reference_p95) <= calibration.threshold,
        )
        for region in record.regions
    )
    return CaseFilteringResult(record=record, regions=results)


def _metrics_for_regions(record: WBBSCaseRecord, regions: Sequence[WBBSRegionRecord]) -> tuple[AggregateMetrics, int]:
    total_pixels = record.height * record.width
    prediction_pixels = sum(region.area for region in regions)
    intersection_pixels = sum(region.ground_truth_overlap_pixels for region in regions)
    denominator = prediction_pixels + record.ground_truth_pixels
    dice = 1.0 if denominator == 0 else (2.0 * intersection_pixels) / denominator
    sensitivity = 1.0 if record.ground_truth_pixels == 0 else intersection_pixels / record.ground_truth_pixels
    negatives = total_pixels - record.ground_truth_pixels
    false_positive_pixels = prediction_pixels - intersection_pixels
    specificity = 1.0 if negatives == 0 else (negatives - false_positive_pixels) / negatives
    false_positive_regions = sum(region.ground_truth_overlap_pixels == 0 for region in regions)
    return AggregateMetrics(dice=dice, sensitivity=sensitivity, specificity=specificity), false_positive_regions


def evaluate_records(
    records: Sequence[WBBSCaseRecord], calibration: Calibration
) -> tuple[tuple[CaseFilteringResult, ...], FilteringSummary]:
    """Apply a frozen calibration and summarize macro before/after metrics."""
    if not records:
        raise ValueError("At least one case record is required for evaluation.")
    case_ids = [record.case_id for record in records]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Records must contain unique case IDs for one fixed view/target run.")
    results = tuple(_apply_calibration(record, calibration) for record in records)
    before_units = [_metrics_for_regions(result.record, result.record.regions) for result in results]
    after_units = [
        _metrics_for_regions(
            result.record,
            [region.region for region in result.regions if region.kept],
        )
        for result in results
    ]

    def mean_metrics(units: Sequence[tuple[AggregateMetrics, int]]) -> AggregateMetrics:
        count = len(units)
        return AggregateMetrics(
            dice=sum(unit[0].dice for unit in units) / count,
            sensitivity=sum(unit[0].sensitivity for unit in units) / count,
            specificity=sum(unit[0].specificity for unit in units) / count,
        )

    before_fp = sum(unit[1] for unit in before_units)
    after_fp = sum(unit[1] for unit in after_units)
    predicted_regions = sum(len(result.record.regions) for result in results)
    kept_regions = sum(sum(region.kept for region in result.regions) for result in results)
    return results, FilteringSummary(
        case_count=len(results),
        before=mean_metrics(before_units),
        after=mean_metrics(after_units),
        false_positive_regions_before=before_fp,
        false_positive_regions_after=after_fp,
        false_positives_per_case_before=before_fp / len(results),
        false_positives_per_case_after=after_fp / len(results),
        predicted_regions_before=predicted_regions,
        kept_regions=kept_regions,
        removed_regions=predicted_regions - kept_regions,
    )


def score_wbbs_prepared_case(
    *,
    method: UQMethod,
    case_id: str,
    model: nn.Module,
    prepared_case: WBBSPreparedCase,
    ground_truth_mask: Tensor,
    view: View,
    lesion_target: LesionTarget,
    target_name: str,
    connectivity: int = 8,
) -> WBBSCaseRecord:
    """Score one already prepared and aligned WBBS case with local gradient UQ or full pixel-wise gradient UQ."""
    if method not in {"lguq", "pguq"}:
        raise ValueError("method must be 'lguq' or 'pguq'.")
    if model.training:
        raise ValueError("WBBS UQ scoring requires model.eval() mode.")
    adapter = WBBSLesionAdapter(
        model,
        view=view,
        lesion_target=lesion_target,
        crop_hw=prepared_case.original_hw,
    )
    prediction = WBBSUQRunner(adapter).predict(prepared_case.image)
    target = ground_truth_mask.to(device=prediction.mask.device, dtype=torch.bool)
    if tuple(target.shape) != tuple(prediction.mask.shape):
        raise ValueError("Ground truth does not align with the cropped prediction mask.")
    regions = fast_connected_components_2d(prediction.mask, connectivity=connectivity)
    if not regions:
        return make_case_record(case_id, prediction.mask, target, (), connectivity, regions=regions)
    if method == "lguq":
        scorer = LocalGradientsUQ(adapter, adapter.positive_class_index)
        scores = scorer.score_regions_from_regions(prepared_case.image, regions, target_name)
    else:
        scorer = PixelGradientsUQ(adapter, adapter.positive_class_index, auxiliary_target="predicted")
        pixel_scores = scorer.score_full_map(
            prepared_case.image,
            prediction.mask,
            target_name,
        )
        scores = scorer.aggregate_regions_from_pixel_scores(
            pixel_scores,
            prediction.mask,
            target_name,
            connectivity=connectivity,
            reduction="mean",
        )
    return make_case_record(case_id, prediction.mask, target, scores, connectivity, regions=regions)


def run_wbbs_split(
    *,
    spec: WBBSModelSpec,
    raw_dataset: Path | str,
    store: CaseRecordStore,
    device: str | torch.device = "cuda",
    on_case_start: Callable[[str, int, int], None] | None = None,
    on_case_complete: Callable[[str, int, int], None] | None = None,
) -> tuple[WBBSCaseRecord, ...]:
    """Score every missing case for one metadata-locked run, then return all records."""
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
        ground_truth = _read_selected_ground_truth(label_path, metadata.lesion_target).to(device)
        store.append(
            score_wbbs_prepared_case(
                method=metadata.method,
                case_id=case.case_id,
                model=model,
                prepared_case=prepared,
                ground_truth_mask=ground_truth,
                view=metadata.view,
                lesion_target=metadata.lesion_target,
                target_name=metadata.target_name,
                connectivity=metadata.connectivity,
            )
        )
        completed.add(case.case_id)
        if on_case_complete is not None:
            on_case_complete(case.case_id, len(completed), len(cases))
    return store.load()


def write_calibration(path: Path | str, calibration: Calibration) -> None:
    Path(path).write_text(json.dumps(calibration.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def write_summary(path: Path | str, summary: FilteringSummary) -> None:
    Path(path).write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def write_filtering_records(
    path: Path | str, results: Sequence[CaseFilteringResult]
) -> None:
    """Write final normalized scores and kept/removed decisions for audit."""
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), sort_keys=True))
            handle.write("\n")
