from __future__ import annotations

import unittest

import numpy as np

from wbbs_lguq.evaluation.significance import (
    benjamini_hochberg,
    cochrans_q_test,
    mcnemar_exact_test,
    paired_bootstrap_mean_ci,
    paired_mean_inference,
    paired_sign_flip_p_value,
    wilcoxon_signed_rank_p_value,
)


class PairedInferenceTests(unittest.TestCase):
    def test_positive_paired_change_has_small_two_sided_p_value(self) -> None:
        before = np.zeros(12)
        after = np.ones(12)
        p_value = paired_sign_flip_p_value(before, after, permutations=10_000, seed=4)
        self.assertLess(p_value, 0.01)

    def test_no_change_has_unit_p_value_and_zero_ci(self) -> None:
        before = np.array((0.2, 0.5, 0.7))
        result = paired_mean_inference(before, before, permutations=1_000, bootstrap_resamples=1_000)
        self.assertEqual(result.permutation_p_value_two_sided, 1.0)
        self.assertEqual((result.bootstrap_ci_low, result.bootstrap_ci_high), (0.0, 0.0))

    def test_bootstrap_ci_contains_positive_mean_change(self) -> None:
        before = np.zeros(8)
        after = np.array((0.1, 0.2, 0.1, 0.3, 0.2, 0.2, 0.1, 0.2))
        low, high = paired_bootstrap_mean_ci(before, after, resamples=2_000, seed=7)
        self.assertLess(low, float(np.mean(after)))
        self.assertGreater(high, float(np.mean(after)))

    def test_benjamini_hochberg_preserves_original_order(self) -> None:
        adjusted = benjamini_hochberg(np.array((0.04, 0.001, 0.02, 0.8)))
        np.testing.assert_allclose(adjusted, np.array((0.0533333333, 0.004, 0.04, 0.8)))

    def test_wilcoxon_signed_rank_detects_consistent_paired_increase(self) -> None:
        before = np.array((0.2, 0.3, 0.25, 0.4, 0.35, 0.28, 0.31, 0.22))
        after = before + 0.15
        p_value = wilcoxon_signed_rank_p_value(before, after)
        self.assertLess(p_value, 0.05)

    def test_wilcoxon_signed_rank_no_change_is_not_significant(self) -> None:
        before = np.array((0.2, 0.3, 0.25, 0.4, 0.35, 0.28, 0.31, 0.22))
        noise = np.array((0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.0, 0.0))
        p_value = wilcoxon_signed_rank_p_value(before, before + noise)
        self.assertGreater(p_value, 0.05)

    def test_cochrans_q_matches_reference_implementation(self) -> None:
        # Regression value cross-checked once against
        # statsmodels.stats.contingency_tables.cochrans_q on the same data
        # (numpy.random.default_rng(42).integers(0, 2, size=(30, 3))).
        rng = np.random.default_rng(42)
        outcomes = rng.integers(0, 2, size=(30, 3))
        statistic, p_value, degrees_of_freedom = cochrans_q_test(outcomes)
        self.assertAlmostEqual(statistic, 0.08333333333333333)
        self.assertAlmostEqual(p_value, 0.9591894571091382)
        self.assertEqual(degrees_of_freedom, 2)

    def test_cochrans_q_detects_one_treatment_always_succeeding(self) -> None:
        outcomes = np.array(
            [
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 0, 0],
                [1, 1, 0],
                [1, 0, 1],
                [1, 0, 0],
                [1, 1, 0],
                [1, 0, 1],
                [1, 0, 0],
                [1, 1, 0],
                [1, 0, 1],
            ]
        )
        statistic, p_value, degrees_of_freedom = cochrans_q_test(outcomes)
        self.assertEqual(degrees_of_freedom, 2)
        self.assertLess(p_value, 0.05)

    def test_cochrans_q_rejects_non_binary_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            cochrans_q_test(np.array([[0, 1, 2], [1, 0, 1]]))

    def test_cochrans_q_rejects_fewer_than_three_treatments(self) -> None:
        with self.assertRaises(ValueError):
            cochrans_q_test(np.array([[0, 1], [1, 0]]))

    def test_mcnemar_counts_discordant_pairs_correctly(self) -> None:
        outcomes = np.array([
            [1, 1],  # concordant, ignored
            [0, 0],  # concordant, ignored
            [1, 0],  # a_only
            [1, 0],  # a_only
            [1, 0],  # a_only
            [0, 1],  # b_only
        ])
        a_only, b_only, p_value = mcnemar_exact_test(outcomes)
        self.assertEqual(a_only, 3)
        self.assertEqual(b_only, 1)
        self.assertAlmostEqual(p_value, 0.625)

    def test_mcnemar_no_discordant_pairs_gives_p_one(self) -> None:
        outcomes = np.array([[1, 1], [0, 0], [1, 1]])
        a_only, b_only, p_value = mcnemar_exact_test(outcomes)
        self.assertEqual((a_only, b_only), (0, 0))
        self.assertEqual(p_value, 1.0)

    def test_mcnemar_rejects_non_binary_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            mcnemar_exact_test(np.array([[0, 2], [1, 0]]))

    def test_mcnemar_rejects_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            mcnemar_exact_test(np.array([[0, 1, 1], [1, 0, 0]]))


if __name__ == "__main__":
    unittest.main()
