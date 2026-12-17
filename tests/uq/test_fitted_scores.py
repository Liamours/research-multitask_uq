"""Fitted region scores: direction, invariances, and degenerate inputs.

Each score must be larger for the more uncertain region, because they all go
through one P95 normalization and a ``<= 1.0`` keep rule downstream. A sign slip
would silently invert a method's ranking while leaving every value finite.
"""

import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.fitted_scores import (
    MahalanobisScore,
    MetaSegClassifier,
    StandardizedMaxLogit,
)


class StandardizedMaxLogitTests(unittest.TestCase):
    def test_higher_logit_is_less_uncertain(self):
        model = StandardizedMaxLogit.fit([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1])
        scores = model.score([1.0, 4.0], [1, 1])
        self.assertGreater(scores[0], scores[1])

    def test_standardizes_each_class_separately(self):
        # Class 2 sits an order of magnitude higher; without per-class
        # standardization its regions would all look confident.
        model = StandardizedMaxLogit.fit(
            [1.0, 2.0, 3.0] + [101.0, 102.0, 103.0], [1, 1, 1, 2, 2, 2]
        )
        self.assertAlmostEqual(model.score([2.0], [1])[0], model.score([102.0], [2])[0], places=9)

    def test_unseen_class_falls_back_to_pooled_statistics(self):
        model = StandardizedMaxLogit.fit([1.0, 2.0, 3.0], [1, 1, 1])
        self.assertTrue(np.isfinite(model.score([2.0], [7])[0]))

    def test_single_member_class_does_not_divide_by_zero(self):
        model = StandardizedMaxLogit.fit([1.0, 2.0, 3.0, 50.0], [1, 1, 1, 2])
        self.assertTrue(np.isfinite(model.score([50.0], [2])[0]))

    def test_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            StandardizedMaxLogit.fit([1.0, 2.0], [1])
        with self.assertRaises(ValueError):
            StandardizedMaxLogit.fit([], [])


class MahalanobisScoreTests(unittest.TestCase):
    def test_distant_features_score_higher(self):
        generator = np.random.default_rng(0)
        features = generator.normal(size=(200, 4))
        model = MahalanobisScore.fit(features, [1] * 200)
        near, far = model.score([[0.0, 0.0, 0.0, 0.0], [12.0, 12.0, 12.0, 12.0]])
        self.assertGreater(far, near)

    def test_uses_the_nearest_class_centroid(self):
        generator = np.random.default_rng(1)
        first = generator.normal(size=(100, 3))
        second = generator.normal(size=(100, 3)) + 20.0
        model = MahalanobisScore.fit(
            np.vstack([first, second]), [1] * 100 + [2] * 100
        )
        # A point sitting on the second centroid must be scored against it, not
        # against the first, so its distance stays small.
        self.assertLess(model.score([[20.0, 20.0, 20.0]])[0], model.score([[10.0, 10.0, 10.0]])[0])

    def test_handles_more_features_than_regions(self):
        generator = np.random.default_rng(2)
        model = MahalanobisScore.fit(generator.normal(size=(5, 40)), [1] * 5)
        self.assertTrue(np.isfinite(model.score([[0.0] * 40])[0]))

    def test_empty_score_input_returns_empty(self):
        model = MahalanobisScore.fit(np.zeros((3, 2)), [1, 1, 1])
        self.assertEqual(model.score([]), [])

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            MahalanobisScore.fit(np.zeros((3, 2)), [1, 1])


class MetaSegClassifierTests(unittest.TestCase):
    def _separable(self):
        generator = np.random.default_rng(3)
        true_positive = np.hstack(
            [generator.normal(5.0, 0.5, size=(120, 1)), generator.normal(0.0, 1.0, size=(120, 2))]
        )
        false_positive = np.hstack(
            [generator.normal(0.0, 0.5, size=(120, 1)), generator.normal(0.0, 1.0, size=(120, 2))]
        )
        features = np.vstack([true_positive, false_positive])
        labels = [False] * 120 + [True] * 120
        return features, labels

    def test_scores_false_positives_higher(self):
        features, labels = self._separable()
        model = MetaSegClassifier.fit(features, labels)
        scores = np.asarray(model.score(features))
        self.assertGreater(scores[np.asarray(labels)].mean(), scores[~np.asarray(labels)].mean())

    def test_scores_are_probabilities(self):
        features, labels = self._separable()
        scores = np.asarray(MetaSegClassifier.fit(features, labels).score(features))
        self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))

    def test_separable_data_is_ranked_almost_perfectly(self):
        features, labels = self._separable()
        model = MetaSegClassifier.fit(features, labels)
        scores = np.asarray(model.score(features))
        flags = np.asarray(labels)
        pairs = scores[flags][:, None] > scores[~flags][None, :]
        self.assertGreater(pairs.mean(), 0.95)

    def test_is_invariant_to_feature_rescaling(self):
        features, labels = self._separable()
        base = MetaSegClassifier.fit(features, labels).score(features)
        rescaled_features = features * np.asarray([1000.0, 0.001, 1.0])
        rescaled = MetaSegClassifier.fit(rescaled_features, labels).score(rescaled_features)
        self.assertTrue(np.allclose(base, rescaled, atol=1e-4))

    def test_requires_both_classes(self):
        with self.assertRaises(ValueError):
            MetaSegClassifier.fit(np.zeros((4, 2)), [True, True, True, True])

    def test_constant_feature_column_does_not_break_standardization(self):
        features, labels = self._separable()
        with_constant = np.hstack([features, np.ones((features.shape[0], 1))])
        scores = MetaSegClassifier.fit(with_constant, labels).score(with_constant)
        self.assertTrue(np.all(np.isfinite(scores)))


if __name__ == "__main__":
    unittest.main()
