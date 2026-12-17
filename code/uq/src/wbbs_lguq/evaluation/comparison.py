"""Shared loading and scoring for region-score method comparison.

Region records produced by different pipelines are aligned here so several
analysis scripts can share one tested implementation. Two reporting rules
matter for correctness of the conclusions drawn from these records:

1. Dice is defined as 1.0 when a prediction and its ground truth are both
   empty. On a split where a third of case-units carry no lesion of the
   selected class, removing the last predicted region flips such a case from
   0.0 to 1.0, which moves a macro-averaged Dice far more than any change on a
   lesion-bearing case. Overall Dice change therefore mixes two different
   effects, and callers must separate them.
2. Calibrating each score at the P95 of its own validation true-positive pool
   equalizes validation true-positive retention, not the number of regions
   removed. Scores with heavy tie mass, such as reciprocal area, land on a
   different removal budget, so a budget-matched view is needed alongside it.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from wbbs_lguq.evaluation.discrimination import percentile_95

MODEL_NAMES = (
    "nnunet_single",
    "nnunetcbam_single",
    "nnunet_multihead",
    "nnunetcbam_multihead",
    "nnunet_multidecoder",
    # multi-task-decoder + CBAM: sourced from the retrained checkpoint
    # (nnunetcbam_multidecoder), not the original failed run, per the project owner's full-
    # replacement decision (context/general/retrain-default-swap-status.md). Same pattern as the
    # MODEL_ORDER swap in nine_model_comparison.py: the identifier used to build the
    # output/wbbs_filtering/<name>/... read path points at the retrain, MODEL_LABELS below keeps the
    # architecture's prose label.
    "nnunetcbam_multidecoder",
)
MODEL_LABELS = {
    "nnunet_single": "single-task",
    "nnunetcbam_single": "single-task + CBAM",
    "nnunet_multihead": "multi-task-head",
    "nnunetcbam_multihead": "multi-task-head + CBAM",
    "nnunet_multidecoder": "multi-task-decoder",
    # Original (pre-retrain) checkpoint, kept under its old technical name; see the note in
    # scoring_run.py's GRADIENT_TARGETS. Not a registry entry, so not renamed.
    "a3_dual_decoder_cbam": "multi-task-decoder + CBAM",
    "nnunetcbam_multidecoder": "multi-task-decoder + CBAM",
}
VIEWS = ("anterior", "posterior")
TARGETS = ("any", "benign", "malignant")
BASELINE_SCORES = ("one_minus_mean_max_softmax", "mean_normalized_entropy", "inverse_area")
METHODS = ("lguq", *BASELINE_SCORES)
METHOD_LABELS = {
    "lguq": "local gradient UQ",
    "one_minus_mean_max_softmax": "1 - mean max softmax",
    "mean_normalized_entropy": "mean normalized entropy",
    "inverse_area": "inverse region area",
}


@dataclass(frozen=True)
class CaseRegions:
    """Predicted regions for one case, view, and lesion target."""

    case_id: str
    height: int
    width: int
    ground_truth_pixels: int
    areas: list[int]
    overlap_totals: list[int]
    scores: dict[str, list[float]]
    ground_truth_ids: list[int]
    overlaps: list[tuple[int, int, int]]

    @property
    def is_lesion_bearing(self) -> bool:
        return self.ground_truth_pixels > 0


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_configuration(
    filtering_root: Path,
    model: str,
    split: str,
    view: str,
    target: str,
) -> list[CaseRegions] | None:
    """Join baseline region records with local gradient UQ raw scores for one configuration.

    Region identity is positional, so per-region areas are compared rather than
    only the region count. A silent misalignment would attach one method's
    scores to another method's regions.
    """
    baseline_path = filtering_root / model / "baselines" / split / view / target / "records.jsonl"
    lguq_path = filtering_root / model / "lguq" / split / view / target / "records.jsonl"
    if not baseline_path.is_file():
        return None
    lguq_by_case: dict[str, tuple[list[float], list[int]]] = {}
    if lguq_path.is_file():
        for record in read_jsonl(lguq_path):
            lguq_by_case[str(record["case_id"])] = (
                [float(region["raw_score"]) for region in record["regions"]],
                [int(region["area"]) for region in record["regions"]],
            )

    cases: list[CaseRegions] = []
    for record in read_jsonl(baseline_path):
        regions = record["regions"]
        case_id = str(record["case_id"])
        areas = [int(region["area"]) for region in regions]
        scores = {name: [float(region[name]) for region in regions] for name in BASELINE_SCORES}
        stored = lguq_by_case.get(case_id)
        if stored is not None:
            lguq_scores, lguq_areas = stored
            if lguq_areas != areas:
                raise RuntimeError(
                    f"Local gradient UQ and baseline regions disagree for {model}/{split}/{view}/{target}/{case_id}: "
                    f"areas {lguq_areas} != {areas}"
                )
            scores["lguq"] = lguq_scores
        cases.append(
            CaseRegions(
                case_id=case_id,
                height=int(record["height"]),
                width=int(record["width"]),
                ground_truth_pixels=int(record["ground_truth_pixels"]),
                areas=areas,
                overlap_totals=[int(region["ground_truth_overlap_pixels"]) for region in regions],
                scores=scores,
                ground_truth_ids=[
                    int(item["ground_truth_id"]) for item in record["ground_truth_regions"]
                ],
                overlaps=[
                    (int(item["region_id"]), int(item["ground_truth_id"]), int(item["overlap_pixels"]))
                    for item in record["overlaps"]
                ],
            )
        )
    return cases


def greedy_lesion_counts(case: CaseRegions, kept: Sequence[bool]) -> tuple[int, int, int]:
    """Greedy one-to-one lesion matching from the stored overlap matrix.

    Equivalent to ``final_metrics.class_matched_lesion_counts`` on the mask
    formed by the kept regions; see ``tests/test_method_comparison.py``.
    """
    retained = {index + 1 for index, keep in enumerate(kept) if keep}
    by_ground_truth: dict[int, list[tuple[int, int]]] = {}
    for region_id, ground_truth_id, overlap in case.overlaps:
        if region_id in retained:
            by_ground_truth.setdefault(ground_truth_id, []).append((region_id, overlap))
    matched: set[int] = set()
    true_positive = 0
    for ground_truth_id in case.ground_truth_ids:
        best_id = None
        best_overlap = 0
        for region_id, overlap in by_ground_truth.get(ground_truth_id, []):
            if region_id in matched:
                continue
            if overlap > best_overlap:
                best_overlap = overlap
                best_id = region_id
        if best_id is not None and best_overlap >= 1:
            true_positive += 1
            matched.add(best_id)
    return true_positive, len(retained) - len(matched), len(case.ground_truth_ids) - true_positive


def pixel_metrics(case: CaseRegions, kept: Sequence[bool]) -> tuple[float, float, float, int]:
    """Dice, sensitivity, specificity, and false-positive region count.

    Dice and sensitivity return 1.0 for an empty ground truth, matching
    ``metrics.segmentation`` and the external evaluator. Callers reporting Dice
    change must separate lesion-bearing from lesion-free cases; see the module
    docstring.
    """
    prediction_pixels = sum(area for area, keep in zip(case.areas, kept) if keep)
    intersection = sum(value for value, keep in zip(case.overlap_totals, kept) if keep)
    false_positive_regions = sum(
        1 for value, keep in zip(case.overlap_totals, kept) if keep and value == 0
    )
    denominator = prediction_pixels + case.ground_truth_pixels
    dice = 1.0 if denominator == 0 else 2.0 * intersection / denominator
    sensitivity = 1.0 if case.ground_truth_pixels == 0 else intersection / case.ground_truth_pixels
    negatives = case.height * case.width - case.ground_truth_pixels
    specificity = (
        1.0 if negatives == 0 else (negatives - (prediction_pixels - intersection)) / negatives
    )
    return dice, sensitivity, specificity, false_positive_regions


def flatten_scores(cases: Iterable[CaseRegions], method: str) -> tuple[list[float], list[bool]]:
    """Pool every region score with its true-positive label, or return empties."""
    scores: list[float] = []
    labels: list[bool] = []
    for case in cases:
        values = case.scores.get(method)
        if values is None:
            return [], []
        scores.extend(values)
        labels.extend(value > 0 for value in case.overlap_totals)
    return scores, labels


def validation_reference_p95(cases: Sequence[CaseRegions], method: str) -> float | None:
    """P95 of the validation true-positive region scores, or None if that pool is empty."""
    scores, labels = flatten_scores(cases, method)
    reference = [score for score, is_true_positive in zip(scores, labels) if is_true_positive]
    if not reference:
        return None
    return percentile_95(reference)


def threshold_keep(cases: Sequence[CaseRegions], method: str, reference_p95: float) -> list[list[bool]]:
    """Frozen-protocol decision: keep a region when its normalized score is at most 1.0."""
    return [[value / reference_p95 <= 1.0 for value in case.scores[method]] for case in cases]


def validation_reference_quantile(
    cases: Sequence[CaseRegions], method: str, quantile: float = 0.95
) -> float | None:
    """The raw score at ``quantile`` of the validation true-positive regions.

    The frozen rule divides by the P95 and keeps a region scoring at most 1.0.
    For a positive P95 that is identical to keeping a region whose raw score is
    at most the P95 itself, so this is the same operating point expressed
    without the division. Stating it this way is necessary because not every
    score is non-negative: standardized max logits are centred on their own
    class mean and are negative for a confident region, which makes a ratio
    against the P95 meaningless while the quantile threshold stays well defined.
    """
    scores, labels = flatten_scores(cases, method)
    reference = [score for score, is_true_positive in zip(scores, labels) if is_true_positive]
    if not reference:
        return None
    values = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Validation reference scores for {method!r} must be finite.")
    return float(np.quantile(values, quantile))


def quantile_keep(
    cases: Sequence[CaseRegions], method: str, threshold: float
) -> list[list[bool]]:
    """Keep a region when its raw score is at or below ``threshold``."""
    return [[value <= threshold for value in case.scores[method]] for case in cases]


def matched_budget_keep(
    cases: Sequence[CaseRegions],
    method: str,
    budget: int,
    generator: np.random.Generator | None = None,
) -> list[list[bool]]:
    """Remove exactly ``budget`` regions, the highest scoring ones first.

    Equalizes the size of the intervention across methods, which the frozen P95
    rule does not do when a score has heavy tie mass.

    Ties matter here. ``inverse_area`` is ``1/area`` over small integer areas,
    so the budget boundary usually falls inside a group of equal scores and the
    split within that group is arbitrary. Pass ``generator`` to break ties at
    random; averaging over several draws measures how much the result depends
    on that arbitrary choice. Without a generator, ties are broken by case and
    region order, which is deterministic but is one arbitrary choice among many.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative.")
    values: list[float] = []
    index: list[tuple[int, int]] = []
    for case_index, case in enumerate(cases):
        for region_index, value in enumerate(case.scores[method]):
            values.append(value)
            index.append((case_index, region_index))
    keep = [[True] * len(case.scores[method]) for case in cases]
    if budget == 0 or not values:
        return keep
    array = np.asarray(values, dtype=np.float64)
    if generator is None:
        order = np.lexsort((np.arange(array.size), -array))
    else:
        order = np.lexsort((generator.random(array.size), -array))
    for position in order[: min(budget, array.size)]:
        case_index, region_index = index[position]
        keep[case_index][region_index] = False
    return keep


def count_boundary_ties(cases: Sequence[CaseRegions], method: str, budget: int) -> tuple[int, int]:
    """Size of the tied score group straddling the budget cut, and how many of it are removed.

    A large tied group means the matched-budget result for this score depends on
    an arbitrary choice and should be reported with its spread.
    """
    values = np.asarray(
        [value for case in cases for value in case.scores[method]], dtype=np.float64
    )
    if values.size == 0 or budget <= 0 or budget >= values.size:
        return 0, 0
    ordered = np.sort(values)[::-1]
    boundary = ordered[budget - 1]
    group = int((values == boundary).sum())
    removed_from_group = int((ordered[:budget] == boundary).sum())
    return group, removed_from_group


@dataclass(frozen=True)
class FilteringOutcome:
    """Per-case metrics for one method under one keep decision."""

    dice_before: np.ndarray
    dice_after: np.ndarray
    lesion_bearing: np.ndarray
    regions_removed: int
    lesion_counts_before: tuple[int, int, int]
    lesion_counts_after: tuple[int, int, int]
    sensitivity_before: np.ndarray
    sensitivity_after: np.ndarray
    specificity_before: np.ndarray
    specificity_after: np.ndarray
    false_positive_regions_before: np.ndarray
    false_positive_regions_after: np.ndarray

    @property
    def negative_cases(self) -> int:
        return int((~self.lesion_bearing).sum())

    @property
    def cleared_negatives_before(self) -> int:
        return int((self.dice_before[~self.lesion_bearing] == 1.0).sum())

    @property
    def cleared_negatives_after(self) -> int:
        return int((self.dice_after[~self.lesion_bearing] == 1.0).sum())


def evaluate_keep(cases: Sequence[CaseRegions], keep: Sequence[Sequence[bool]]) -> FilteringOutcome:
    """Compute before and after metrics for one keep decision per region."""
    before: list[tuple[float, float, float, int]] = []
    after: list[tuple[float, float, float, int]] = []
    counts_before = np.zeros(3, dtype=np.int64)
    counts_after = np.zeros(3, dtype=np.int64)
    removed = 0
    for case, case_keep in zip(cases, keep):
        keep_all = [True] * len(case.areas)
        removed += sum(1 for value in case_keep if not value)
        before.append(pixel_metrics(case, keep_all))
        after.append(pixel_metrics(case, case_keep))
        counts_before += np.asarray(greedy_lesion_counts(case, keep_all), dtype=np.int64)
        counts_after += np.asarray(greedy_lesion_counts(case, case_keep), dtype=np.int64)
    return FilteringOutcome(
        dice_before=np.asarray([value[0] for value in before]),
        dice_after=np.asarray([value[0] for value in after]),
        lesion_bearing=np.asarray([case.is_lesion_bearing for case in cases], dtype=bool),
        regions_removed=removed,
        lesion_counts_before=tuple(int(value) for value in counts_before),  # type: ignore[arg-type]
        lesion_counts_after=tuple(int(value) for value in counts_after),  # type: ignore[arg-type]
        sensitivity_before=np.asarray([value[1] for value in before]),
        sensitivity_after=np.asarray([value[1] for value in after]),
        specificity_before=np.asarray([value[2] for value in before]),
        specificity_after=np.asarray([value[2] for value in after]),
        false_positive_regions_before=np.asarray([float(value[3]) for value in before]),
        false_positive_regions_after=np.asarray([float(value[3]) for value in after]),
    )


def lesion_precision_recall_f1(counts: tuple[int, int, int]) -> tuple[float, float, float]:
    true_positive, false_positive, false_negative = counts
    precision = (
        0.0 if true_positive + false_positive == 0 else true_positive / (true_positive + false_positive)
    )
    recall = (
        0.0 if true_positive + false_negative == 0 else true_positive / (true_positive + false_negative)
    )
    f1 = (
        0.0
        if 2 * true_positive + false_positive + false_negative == 0
        else 2 * true_positive / (2 * true_positive + false_positive + false_negative)
    )
    return precision, recall, f1


def iter_configurations(models: Sequence[str]) -> list[tuple[str, str, str]]:
    return [(model, view, target) for model in models for view in VIEWS for target in TARGETS]
