import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.discrimination import (
    inverse_area_score,
    normalized_shannon_entropy,
    percentile_95,
    region_discrimination,
    region_fpr_at_tpr,
    region_roc_auc,
)


class RegionDiscriminationTests(unittest.TestCase):
    def test_perfect_separation_scores_one(self):
        scores = [0.1, 0.2, 0.3, 0.9, 1.0, 1.1]
        labels = [True, True, True, False, False, False]
        self.assertAlmostEqual(region_roc_auc(scores, labels), 1.0)

    def test_reversed_separation_scores_zero(self):
        scores = [0.9, 1.0, 1.1, 0.1, 0.2, 0.3]
        labels = [True, True, True, False, False, False]
        self.assertAlmostEqual(region_roc_auc(scores, labels), 0.0)

    def test_all_ties_score_one_half(self):
        self.assertAlmostEqual(region_roc_auc([1.0] * 6, [True] * 3 + [False] * 3), 0.5)

    def test_auc_matches_brute_force_pair_counting(self):
        generator = np.random.default_rng(42)
        scores = generator.integers(0, 5, size=40).astype(float)
        labels = generator.integers(0, 2, size=40).astype(bool)
        true_positive = scores[labels]
        false_positive = scores[~labels]
        wins = sum(
            1.0 if fp > tp else 0.5 if fp == tp else 0.0
            for fp in false_positive
            for tp in true_positive
        )
        expected = wins / (false_positive.size * true_positive.size)
        self.assertAlmostEqual(region_roc_auc(scores, labels), expected)

    def test_fpr95_retains_the_stated_true_positive_fraction(self):
        # 20 true positives at 0..19, so the P95 boundary is the 19th value.
        scores = list(range(20)) + [5.0, 25.0]
        labels = [True] * 20 + [False, False]
        rate, threshold = region_fpr_at_tpr(scores, labels, 0.95)
        self.assertEqual(threshold, 18.0)
        self.assertAlmostEqual(rate, 0.5)

    def test_fpr95_index_rounds_up_when_ceil_and_floor_differ(self):
        # n=21 gives 0.95*21 = 19.95, so ceil picks index 19 and floor picks 18.
        # Only the ceil choice retains at least 95% of true positives.
        scores = list(range(21)) + [100.0]
        labels = [True] * 21 + [False]
        _, threshold = region_fpr_at_tpr(scores, labels, 0.95)
        self.assertEqual(threshold, 19.0)
        retained = sum(1 for value in range(21) if value <= threshold) / 21
        self.assertGreaterEqual(retained, 0.95)

    def test_fpr95_retention_never_falls_below_target_across_pool_sizes(self):
        generator = np.random.default_rng(42)
        for size in range(3, 60):
            values = np.sort(generator.random(size))
            scores = list(values) + [2.0]
            labels = [True] * size + [False]
            _, threshold = region_fpr_at_tpr(scores, labels, 0.95)
            retained = float(np.mean(values <= threshold))
            with self.subTest(size=size):
                self.assertGreaterEqual(retained, 0.95 - 1e-12)

    def test_a_false_positive_exactly_on_the_threshold_is_retained(self):
        # The filtering rule keeps a region when its score is at most the
        # threshold, so an FP sitting exactly on it must count as retained.
        scores = list(range(20)) + [18.0, 25.0]
        labels = [True] * 20 + [False, False]
        rate, threshold = region_fpr_at_tpr(scores, labels, 0.95)
        self.assertEqual(threshold, 18.0)
        self.assertAlmostEqual(rate, 0.5)

    def test_discrimination_reports_pool_sizes(self):
        result = region_discrimination([0.1, 0.2, 0.9], [True, True, False])
        self.assertEqual(result.true_positive_regions, 2)
        self.assertEqual(result.false_positive_regions, 1)
        self.assertAlmostEqual(result.roc_auc, 1.0)

    def test_single_class_pools_are_rejected(self):
        with self.assertRaises(ValueError):
            region_roc_auc([0.1, 0.2], [True, True])
        with self.assertRaises(ValueError):
            region_fpr_at_tpr([0.1, 0.2], [False, False])

    def test_non_finite_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            region_roc_auc([0.1, float("nan")], [True, False])


class ScoreHelperTests(unittest.TestCase):
    def test_uniform_probabilities_have_unit_normalized_entropy(self):
        uniform = np.full((3, 4), 1.0 / 3.0)
        self.assertTrue(np.allclose(normalized_shannon_entropy(uniform, axis=0), 1.0))

    def test_confident_probabilities_have_zero_normalized_entropy(self):
        confident = np.zeros((3, 4))
        confident[0] = 1.0
        self.assertTrue(np.allclose(normalized_shannon_entropy(confident, axis=0), 0.0, atol=1e-9))

    def test_inverse_area_ranks_small_regions_as_uncertain(self):
        self.assertEqual(inverse_area_score([1, 2, 4]), [1.0, 0.5, 0.25])
        with self.assertRaises(ValueError):
            inverse_area_score([0])

    def test_percentile_95_rejects_degenerate_pools(self):
        self.assertGreater(percentile_95([1.0, 2.0, 3.0]), 0.0)
        with self.assertRaises(ValueError):
            percentile_95([])
        with self.assertRaises(ValueError):
            percentile_95([0.0, 0.0])

    def test_percentile_95_is_the_95th_percentile_and_matches_the_package(self):
        from wbbs_lguq.common import normalize_scores

        pool = [float(value) for value in range(1, 22)]
        self.assertAlmostEqual(percentile_95(pool), float(np.quantile(pool, 0.95)), places=12)
        self.assertAlmostEqual(percentile_95(pool), 20.0, places=12)
        self.assertAlmostEqual(
            percentile_95(pool), 1.0 / normalize_scores([1.0], pool)[0], places=12
        )
        # A different percentile would give a different answer on this pool.
        self.assertNotAlmostEqual(percentile_95(pool), float(np.quantile(pool, 0.90)), places=6)


if __name__ == "__main__":
    unittest.main()
