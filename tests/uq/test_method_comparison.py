"""Equivalence tests for the comparison script's recomputation shortcuts.

`run_uq_method_comparison.py` derives lesion counts from a stored overlap matrix
instead of re-extracting connected components, and derives pixel metrics from
stored region areas instead of masks. Both shortcuts must agree exactly with the
package implementations they stand in for.
"""

import unittest
from pathlib import Path
import sys

import numpy as np
import torch

# The source tree and every script group are put on the path by tests/__init__.py.

from wbbs_lguq.evaluation.comparison import (
    CaseRegions,
    count_boundary_ties,
    greedy_lesion_counts as _greedy_lesion_counts,
    matched_budget_keep,
    pixel_metrics as _pixel_metrics,
)
from wbbs_lguq.evaluation.final_metrics import (
    class_matched_lesion_counts,
    external_style_binary_pixel_metrics,
)
from wbbs_lguq.postprocess.regions import connected_components_2d


def build_case(prediction: torch.Tensor, truth: torch.Tensor) -> CaseRegions:
    """Build the comparison script's input the same way the baseline pass does."""
    predicted_regions = connected_components_2d(prediction, connectivity=8)
    truth_regions = connected_components_2d(truth, connectivity=8)
    overlaps: list[tuple[int, int, int]] = []
    overlap_totals: list[int] = []
    for region in predicted_regions:
        total = 0
        for truth_region in truth_regions:
            count = int((region.mask & truth_region.mask).sum().item())
            if count:
                overlaps.append((region.region_id, truth_region.region_id, count))
                total += count
        overlap_totals.append(total)
    height, width = prediction.shape
    return CaseRegions(
        case_id="synthetic",
        height=int(height),
        width=int(width),
        ground_truth_pixels=int(truth.sum().item()),
        areas=[region.area for region in predicted_regions],
        overlap_totals=overlap_totals,
        scores={},
        ground_truth_ids=[region.region_id for region in truth_regions],
        overlaps=overlaps,
    )


def mask_of_kept(prediction: torch.Tensor, kept: list[bool]) -> torch.Tensor:
    regions = connected_components_2d(prediction, connectivity=8)
    result = torch.zeros_like(prediction, dtype=torch.bool)
    for region, keep in zip(regions, kept):
        if keep:
            result |= region.mask
    return result


class GreedyLesionMatchingTests(unittest.TestCase):
    def assert_matches_package(self, prediction: torch.Tensor, truth: torch.Tensor, kept: list[bool]) -> None:
        case = build_case(prediction, truth)
        mine = _greedy_lesion_counts(case, kept)
        expected = class_matched_lesion_counts(truth, mask_of_kept(prediction, kept))
        self.assertEqual(
            mine,
            (expected.true_positive, expected.false_positive, expected.false_negative),
        )

    def test_matches_package_on_random_masks(self):
        generator = torch.Generator().manual_seed(42)
        for trial in range(30):
            prediction = torch.rand((12, 12), generator=generator) > 0.72
            truth = torch.rand((12, 12), generator=generator) > 0.72
            if not prediction.any() or not truth.any():
                continue
            region_count = len(connected_components_2d(prediction, connectivity=8))
            with self.subTest(trial=trial, kept="all"):
                self.assert_matches_package(prediction, truth, [True] * region_count)
            keep_alternate = [index % 2 == 0 for index in range(region_count)]
            with self.subTest(trial=trial, kept="alternate"):
                self.assert_matches_package(prediction, truth, keep_alternate)

    def test_one_prediction_spanning_two_truth_components_matches_once(self):
        prediction = torch.zeros((3, 7), dtype=torch.bool)
        prediction[1, 0:7] = True
        truth = torch.zeros((3, 7), dtype=torch.bool)
        truth[1, 0:2] = True
        truth[1, 5:7] = True
        case = build_case(prediction, truth)
        true_positive, false_positive, false_negative = _greedy_lesion_counts(case, [True])
        self.assertEqual((true_positive, false_positive, false_negative), (1, 0, 1))
        self.assert_matches_package(prediction, truth, [True])

    def test_removing_every_region_leaves_only_false_negatives(self):
        prediction = torch.zeros((3, 7), dtype=torch.bool)
        prediction[1, 1:3] = True
        truth = torch.zeros((3, 7), dtype=torch.bool)
        truth[1, 1:3] = True
        self.assert_matches_package(prediction, truth, [False])

    def test_empty_ground_truth_makes_every_region_a_false_positive(self):
        prediction = torch.zeros((3, 7), dtype=torch.bool)
        prediction[1, 1:3] = True
        prediction[1, 5:6] = True
        truth = torch.zeros((3, 7), dtype=torch.bool)
        self.assert_matches_package(prediction, truth, [True, True])


class PixelMetricTests(unittest.TestCase):
    def test_dice_matches_package_on_random_masks(self):
        generator = torch.Generator().manual_seed(7)
        for trial in range(20):
            prediction = torch.rand((10, 10), generator=generator) > 0.7
            truth = torch.rand((10, 10), generator=generator) > 0.7
            if not prediction.any():
                continue
            case = build_case(prediction, truth)
            kept = [True] * len(case.areas)
            dice, sensitivity, specificity, _ = _pixel_metrics(case, kept)
            expected = external_style_binary_pixel_metrics(truth, prediction)
            with self.subTest(trial=trial):
                self.assertAlmostEqual(dice, expected.dice, places=12)
                self.assertAlmostEqual(sensitivity, expected.sensitivity, places=12)
                self.assertAlmostEqual(specificity, expected.specificity, places=12)

    def test_filtered_subset_dice_matches_package(self):
        generator = torch.Generator().manual_seed(11)
        for trial in range(20):
            prediction = torch.rand((10, 10), generator=generator) > 0.7
            truth = torch.rand((10, 10), generator=generator) > 0.7
            if not prediction.any() or not truth.any():
                continue
            case = build_case(prediction, truth)
            kept = [index % 2 == 0 for index in range(len(case.areas))]
            dice, _, _, _ = _pixel_metrics(case, kept)
            expected = external_style_binary_pixel_metrics(truth, mask_of_kept(prediction, kept))
            with self.subTest(trial=trial):
                if expected.dice is not None:
                    self.assertAlmostEqual(dice, expected.dice, places=12)

    def test_false_positive_region_count_matches_zero_overlap_regions(self):
        # Asymmetric on purpose: one overlapping region and two without, so
        # inverting the zero-overlap test gives a different answer.
        prediction = torch.zeros((3, 12), dtype=torch.bool)
        prediction[1, 0:2] = True
        prediction[1, 4:6] = True
        prediction[1, 8:10] = True
        truth = torch.zeros((3, 12), dtype=torch.bool)
        truth[1, 0:2] = True
        case = build_case(prediction, truth)
        _, _, _, false_positives = _pixel_metrics(case, [True, True, True])
        self.assertEqual(false_positives, 2)
        _, _, _, filtered = _pixel_metrics(case, [True, False, False])
        self.assertEqual(filtered, 0)


class MatchedBudgetTests(unittest.TestCase):
    def _case(self, scores: list[float]) -> CaseRegions:
        prediction = torch.zeros((3, 3 * len(scores)), dtype=torch.bool)
        for index in range(len(scores)):
            prediction[1, 3 * index] = True
        truth = torch.zeros_like(prediction)
        case = build_case(prediction, truth)
        return CaseRegions(
            case_id=case.case_id,
            height=case.height,
            width=case.width,
            ground_truth_pixels=case.ground_truth_pixels,
            areas=case.areas,
            overlap_totals=case.overlap_totals,
            scores={"m": scores},
            ground_truth_ids=case.ground_truth_ids,
            overlaps=case.overlaps,
        )

    def test_removes_exactly_the_requested_number_of_regions(self):
        case = self._case([0.1, 0.9, 0.5, 0.7])
        for budget in range(0, 5):
            keep = matched_budget_keep([case], "m", budget)
            with self.subTest(budget=budget):
                self.assertEqual(sum(1 for value in keep[0] if not value), budget)

    def test_removes_the_highest_scoring_regions_first(self):
        case = self._case([0.1, 0.9, 0.5, 0.7])
        keep = matched_budget_keep([case], "m", 2)
        self.assertEqual(keep[0], [True, False, True, False])

    def test_counts_the_tied_group_straddling_the_budget(self):
        case = self._case([0.5, 0.5, 0.5, 0.5, 0.1])
        group, removed = count_boundary_ties([case], "m", 2)
        self.assertEqual(group, 4)
        self.assertEqual(removed, 2)
        no_tie = self._case([0.4, 0.3, 0.2, 0.1])
        self.assertEqual(count_boundary_ties([no_tie], "m", 2)[0], 1)

    def test_random_tie_breaks_vary_within_the_tied_group_only(self):
        case = self._case([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
        removed_sets = set()
        for seed in range(20):
            keep = matched_budget_keep([case], "m", 3, np.random.default_rng(seed))
            removed = frozenset(i for i, value in enumerate(keep[0]) if not value)
            self.assertEqual(len(removed), 3)
            self.assertIn(0, removed)  # the clear top scorer is always removed
            self.assertNotIn(5, removed)  # the clear lowest scorer never is
            removed_sets.add(removed)
        self.assertGreater(len(removed_sets), 1)


if __name__ == "__main__":
    unittest.main()
