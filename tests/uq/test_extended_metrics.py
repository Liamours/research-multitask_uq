import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.discrimination import region_roc_auc
from wbbs_lguq.evaluation.significance import delong_roc_test, friedman_nemenyi
from wbbs_lguq.metrics.boundary import boundary_metrics
from wbbs_lguq.metrics.segmentation import (
    balanced_accuracy,
    iou_score,
    lesion_detection_counts,
    negative_predictive_value,
    precision_score,
)


def _square(size: int, top: int, left: int, extent: int) -> torch.Tensor:
    mask = torch.zeros((size, size), dtype=torch.bool)
    mask[top : top + extent, left : left + extent] = True
    return mask


class OverlapMetricTests(unittest.TestCase):
    def test_iou_matches_hand_computed_value(self) -> None:
        prediction = _square(10, 2, 2, 4)  # 16 px
        target = _square(10, 4, 4, 4)  # 16 px, overlap is the 2x2 corner = 4 px
        self.assertAlmostEqual(iou_score(prediction, target), 4 / (16 + 16 - 4), places=6)

    def test_iou_and_dice_agree_that_two_empty_masks_are_perfect(self) -> None:
        empty = torch.zeros((5, 5), dtype=torch.bool)
        self.assertEqual(iou_score(empty, empty), 1.0)

    def test_precision_and_npv_on_a_known_split(self) -> None:
        prediction = _square(10, 0, 0, 2)  # 4 predicted px
        target = torch.zeros((10, 10), dtype=torch.bool)
        target[0, 0] = True  # 1 of the 4 predicted px is correct
        self.assertAlmostEqual(precision_score(prediction, target), 0.25, places=6)
        # 96 predicted-negative px, all of them truly negative
        self.assertAlmostEqual(negative_predictive_value(prediction, target), 1.0, places=6)

    def test_balanced_accuracy_is_the_mean_of_sensitivity_and_specificity(self) -> None:
        prediction = _square(10, 0, 0, 4)
        target = _square(10, 0, 0, 2)
        # sensitivity 1.0 (all 4 target px predicted), specificity < 1 (12 false positives)
        expected = 0.5 * (1.0 + (96 - 12) / 96)
        self.assertAlmostEqual(balanced_accuracy(prediction, target), expected, places=6)


class LesionDetectionTests(unittest.TestCase):
    def test_counts_one_hit_one_miss_and_one_false_alarm(self) -> None:
        target = torch.zeros((20, 20), dtype=torch.bool)
        target[2:5, 2:5] = True  # lesion A, will be detected
        target[15:18, 15:18] = True  # lesion B, will be missed

        prediction = torch.zeros((20, 20), dtype=torch.bool)
        prediction[3:6, 3:6] = True  # overlaps lesion A
        prediction[10:12, 2:4] = True  # overlaps nothing

        counts = lesion_detection_counts(prediction, target)
        self.assertEqual(counts.predicted_regions, 2)
        self.assertEqual(counts.target_regions, 2)
        self.assertEqual(counts.true_positive_regions, 1)
        self.assertEqual(counts.false_positive_regions, 1)
        self.assertEqual(counts.false_negative_regions, 1)
        self.assertAlmostEqual(counts.precision, 0.5, places=6)
        self.assertAlmostEqual(counts.recall, 0.5, places=6)
        self.assertAlmostEqual(counts.f1, 0.5, places=6)

    def test_min_overlap_pixels_can_reject_a_marginal_touch(self) -> None:
        target = torch.zeros((10, 10), dtype=torch.bool)
        target[4:8, 4:8] = True
        prediction = torch.zeros((10, 10), dtype=torch.bool)
        prediction[2:5, 2:5] = True  # shares exactly one pixel, (4, 4)

        permissive = lesion_detection_counts(prediction, target, min_overlap_pixels=1)
        self.assertEqual(permissive.true_positive_regions, 1)

        strict = lesion_detection_counts(prediction, target, min_overlap_pixels=2)
        self.assertEqual(strict.true_positive_regions, 0)
        self.assertEqual(strict.false_negative_regions, 1)


class BoundaryMetricTests(unittest.TestCase):
    def test_identical_masks_have_zero_distance_and_perfect_surface_dice(self) -> None:
        mask = _square(20, 5, 5, 8)
        metrics = boundary_metrics(mask, mask)
        self.assertAlmostEqual(metrics.hausdorff_95, 0.0, places=6)
        self.assertAlmostEqual(metrics.average_symmetric_surface_distance, 0.0, places=6)
        self.assertAlmostEqual(metrics.normalized_surface_dice, 1.0, places=6)

    def test_empty_mask_gives_nan_rather_than_a_fabricated_zero(self) -> None:
        empty = torch.zeros((10, 10), dtype=torch.bool)
        populated = _square(10, 3, 3, 3)
        metrics = boundary_metrics(empty, populated)
        self.assertTrue(math.isnan(metrics.hausdorff_95))
        self.assertTrue(math.isnan(metrics.average_symmetric_surface_distance))
        self.assertTrue(math.isnan(metrics.normalized_surface_dice))

        both_empty = boundary_metrics(empty, empty)
        self.assertTrue(math.isnan(both_empty.hausdorff_95))

    def test_shifted_square_distance_is_bounded_by_the_shift(self) -> None:
        target = _square(30, 10, 10, 10)
        prediction = _square(30, 12, 10, 10)  # shifted 2 px down
        metrics = boundary_metrics(prediction, target, tolerance_px=2.0)
        # No surface point can be further than the shift plus the diagonal of one step.
        self.assertGreater(metrics.hausdorff_95, 0.0)
        self.assertLessEqual(metrics.hausdorff_95, 3.0)
        self.assertLess(metrics.average_symmetric_surface_distance, metrics.hausdorff_95 + 1e-9)
        # Every surface point sits within the 2 px tolerance of the other surface here.
        self.assertAlmostEqual(metrics.normalized_surface_dice, 1.0, places=6)

    def test_tolerance_is_recorded_so_a_reported_nsd_carries_its_parameter(self) -> None:
        mask = _square(20, 5, 5, 8)
        self.assertEqual(boundary_metrics(mask, mask, tolerance_px=1.5).tolerance_px, 1.5)


class FriedmanNemenyiTests(unittest.TestCase):
    def test_detects_a_consistently_dominant_model(self) -> None:
        rng = np.random.default_rng(0)
        case_count = 60
        weak = rng.uniform(0.10, 0.30, size=case_count)
        middle = rng.uniform(0.40, 0.60, size=case_count)
        strong = rng.uniform(0.70, 0.90, size=case_count)
        scores = np.column_stack((weak, middle, strong))

        result = friedman_nemenyi(scores)
        self.assertEqual(result.case_count, case_count)
        self.assertEqual(result.model_count, 3)
        self.assertLess(result.p_value, 1e-10)
        # Rank 1 is best, so the strongest model must hold the lowest average rank.
        self.assertAlmostEqual(result.average_ranks[2], 1.0, places=6)
        self.assertAlmostEqual(result.average_ranks[0], 3.0, places=6)
        rank_gap = result.average_ranks[0] - result.average_ranks[2]
        self.assertGreater(rank_gap, result.critical_difference)

    def test_finds_no_difference_between_exchangeable_models(self) -> None:
        rng = np.random.default_rng(1)
        # Three independent draws from one distribution: no model is systematically better.
        scores = rng.uniform(0.0, 1.0, size=(80, 3))
        result = friedman_nemenyi(scores)
        rank_spread = result.average_ranks.max() - result.average_ranks.min()
        self.assertLess(rank_spread, result.critical_difference)
        self.assertGreater(result.p_value, 0.05)

    def test_a_tiny_but_perfectly_consistent_margin_still_ranks_as_a_difference(self) -> None:
        """Guards the documented caveat: this is a rank test, so it is sensitive to the
        consistency of an ordering and blind to its magnitude."""
        rng = np.random.default_rng(2)
        column = rng.uniform(0.0, 1.0, size=40)
        scores = np.column_stack((column, column + 1e-9, column + 2e-9))
        result = friedman_nemenyi(scores)
        self.assertAlmostEqual(result.average_ranks[2], 1.0, places=6)
        rank_gap = result.average_ranks[0] - result.average_ranks[2]
        self.assertGreater(rank_gap, result.critical_difference)

    def test_rejects_two_model_input_and_non_finite_scores(self) -> None:
        with self.assertRaises(ValueError):
            friedman_nemenyi(np.zeros((10, 2)))
        with self.assertRaises(ValueError):
            friedman_nemenyi(np.array([[1.0, 2.0, np.nan]] * 5))


class DeLongTests(unittest.TestCase):
    def test_auc_matches_region_roc_auc_once_the_label_convention_is_bridged(self) -> None:
        """Cross-check against `discrimination.region_roc_auc`, written separately and computing AUC
        from average ranks rather than DeLong's structural components.

        The two use opposite label conventions and this test pins the bridge between them.
        `region_roc_auc(scores, is_true_positive)` is documented as the probability that a
        false-positive region outscores a true-positive one, so its positive class is "is a false
        positive". `delong_roc_test` takes the class the score is high for. Passing the same label
        vector to both therefore returns complementary values, and silently reporting one where the
        other was meant would invert every conclusion.
        """
        rng = np.random.default_rng(0)
        is_true_positive = np.array([True] * 40 + [False] * 60)
        # Uncertainty scores: higher on false positives, which is what the filtering rule assumes.
        scores = np.concatenate((rng.normal(0.0, 1.0, 40), rng.normal(1.0, 1.0, 60)))

        expected = region_roc_auc(scores.tolist(), is_true_positive.tolist())
        bridged = delong_roc_test(scores, scores, ~is_true_positive)
        self.assertAlmostEqual(bridged.auc_a, expected, places=9)

        # Passing the labels unbridged gives the complement, not the same number.
        unbridged = delong_roc_test(scores, scores, is_true_positive)
        self.assertAlmostEqual(unbridged.auc_a, 1.0 - expected, places=9)

    def test_identical_scores_give_zero_difference_and_no_significance(self) -> None:
        rng = np.random.default_rng(1)
        labels = np.array([True] * 30 + [False] * 30)
        scores = np.concatenate((rng.normal(1.0, 1.0, 30), rng.normal(0.0, 1.0, 30)))
        result = delong_roc_test(scores, scores, labels)
        self.assertAlmostEqual(result.difference, 0.0, places=12)
        self.assertEqual(result.p_value, 1.0)

    def test_detects_a_clearly_better_scorer(self) -> None:
        rng = np.random.default_rng(2)
        labels = np.array([True] * 100 + [False] * 100)
        # Method A separates the classes; method B is noise on the same samples.
        strong = np.concatenate((rng.normal(2.0, 1.0, 100), rng.normal(0.0, 1.0, 100)))
        weak = rng.normal(0.0, 1.0, 200)
        result = delong_roc_test(strong, weak, labels)
        self.assertGreater(result.auc_a, 0.85)
        self.assertLess(abs(result.auc_b - 0.5), 0.12)
        self.assertGreater(result.difference, 0.0)
        self.assertLess(result.p_value, 1e-6)

    def test_argument_order_only_flips_the_sign_of_the_difference(self) -> None:
        rng = np.random.default_rng(3)
        labels = np.array([True] * 50 + [False] * 50)
        first = np.concatenate((rng.normal(1.5, 1.0, 50), rng.normal(0.0, 1.0, 50)))
        second = np.concatenate((rng.normal(0.5, 1.0, 50), rng.normal(0.0, 1.0, 50)))
        forward = delong_roc_test(first, second, labels)
        reverse = delong_roc_test(second, first, labels)
        self.assertAlmostEqual(forward.difference, -reverse.difference, places=12)
        self.assertAlmostEqual(forward.p_value, reverse.p_value, places=12)
        self.assertAlmostEqual(forward.standard_error, reverse.standard_error, places=12)

    def test_rejects_degenerate_label_vectors_and_mismatched_lengths(self) -> None:
        scores = np.arange(10, dtype=np.float64)
        with self.assertRaises(ValueError):  # only one positive
            delong_roc_test(scores, scores, np.array([True] + [False] * 9))
        with self.assertRaises(ValueError):  # length mismatch
            delong_roc_test(scores, scores[:9], np.array([True] * 5 + [False] * 5))


if __name__ == "__main__":
    unittest.main()
