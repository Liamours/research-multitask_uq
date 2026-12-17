"""Per-region descriptors feeding every non-gradient method in the comparison.

`describe_regions` produces the stored inputs for the single-pass scores, the
MetaSeg feature vector, the Mahalanobis feature vector, and the overlap matrix.
An error here corrupts every downstream method silently, because the values stay
finite and in range, so the checks below pin hand-computed numbers rather than
only shapes.
"""

import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.region_features import (
    METASEG_FEATURE_NAMES,
    describe_regions,
    normalized_entropy,
    probability_margin,
)


def two_class_probabilities(shape, positive):
    probabilities = np.zeros((2, *shape))
    probabilities[1] = positive
    probabilities[0] = 1.0 - positive
    return probabilities


class PixelMeasureTests(unittest.TestCase):
    def test_uniform_probabilities_have_unit_entropy(self):
        uniform = np.full((3, 2, 2), 1.0 / 3.0)
        self.assertTrue(np.allclose(normalized_entropy(uniform), 1.0))

    def test_confident_probabilities_have_zero_entropy(self):
        confident = np.zeros((3, 2, 2))
        confident[0] = 1.0
        self.assertTrue(np.allclose(normalized_entropy(confident), 0.0, atol=1e-9))

    def test_margin_is_the_gap_between_the_top_two_classes(self):
        probabilities = np.zeros((3, 1, 1))
        probabilities[:, 0, 0] = [0.6, 0.3, 0.1]
        self.assertAlmostEqual(float(probability_margin(probabilities)[0, 0]), 0.3, places=9)

    def test_measures_reject_single_class_input(self):
        with self.assertRaises(ValueError):
            normalized_entropy(np.ones((1, 2, 2)))
        with self.assertRaises(ValueError):
            probability_margin(np.ones((1, 2, 2)))


class DescribeRegionsTests(unittest.TestCase):
    def setUp(self):
        # Two disjoint predicted regions on one row; the first overlaps ground
        # truth, the second does not.
        self.prediction = np.zeros((3, 11), dtype=bool)
        self.prediction[1, 1:4] = True
        self.prediction[1, 7:9] = True
        self.ground_truth = np.zeros((3, 11), dtype=bool)
        self.ground_truth[1, 2:4] = True
        positive = np.full((3, 11), 0.25)
        positive[1, 1:4] = [0.9, 0.8, 0.7]
        self.probabilities = two_class_probabilities((3, 11), positive)
        self.logits = np.log(np.clip(self.probabilities, 1e-9, None))

    def describe(self, **overrides):
        arguments = dict(
            probabilities=self.probabilities,
            logits=self.logits,
            prediction=self.prediction,
            ground_truth=self.ground_truth,
            positive_class_index=1,
        )
        arguments.update(overrides)
        return describe_regions(**arguments)

    def test_areas_overlaps_and_truth_components(self):
        observations, truth_ids, overlaps = self.describe()
        self.assertEqual([o.region_id for o in observations], [1, 2])
        self.assertEqual([o.area for o in observations], [3, 2])
        self.assertEqual([o.ground_truth_overlap_pixels for o in observations], [2, 0])
        self.assertEqual(truth_ids, [1])
        self.assertEqual(overlaps, [(1, 1, 2)])

    def test_confidence_score_uses_the_maximum_class_probability(self):
        observations, _, _ = self.describe()
        # Region 1 holds max probabilities 0.9, 0.8, 0.7 -> mean 0.8.
        self.assertAlmostEqual(
            observations[0].scores["one_minus_mean_max_softmax"], 1.0 - 0.8, places=6
        )
        # Taking the minimum instead would give 1 - mean(0.1, 0.2, 0.3) = 0.8.
        self.assertNotAlmostEqual(
            observations[0].scores["one_minus_mean_max_softmax"], 0.8, places=3
        )
        # Region 2 is the less confident region and must score as more uncertain.
        self.assertGreater(
            observations[1].scores["one_minus_mean_max_softmax"],
            observations[0].scores["one_minus_mean_max_softmax"],
        )

    def test_inverse_area_matches_the_reciprocal(self):
        observations, _, _ = self.describe()
        self.assertAlmostEqual(observations[0].scores["inverse_area"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(observations[1].scores["inverse_area"], 0.5, places=12)

    def test_entropy_score_matches_a_hand_computation(self):
        observations, _, _ = self.describe()
        entropies = []
        for confidence in (0.9, 0.8, 0.7):
            complement = 1.0 - confidence
            entropies.append(
                -(confidence * np.log(confidence) + complement * np.log(complement)) / np.log(2)
            )
        self.assertAlmostEqual(
            observations[0].scores["mean_normalized_entropy"], float(np.mean(entropies)), places=6
        )

    def test_metaseg_vector_length_and_geometry_entries(self):
        observations, _, _ = self.describe()
        self.assertEqual(len(observations[0].metaseg_features), len(METASEG_FEATURE_NAMES))
        values = dict(zip(METASEG_FEATURE_NAMES, observations[0].metaseg_features))
        self.assertEqual(values["area"], 3.0)
        self.assertAlmostEqual(values["log_area"], float(np.log(3)), places=9)
        # A one-pixel-tall run has no interior under 4-connectivity, so every
        # pixel is boundary.
        self.assertAlmostEqual(values["boundary_fraction"], 1.0, places=9)
        self.assertAlmostEqual(values["bbox_fill_fraction"], 1.0, places=9)

    def test_interior_and_boundary_split_on_a_thick_region(self):
        prediction = np.zeros((5, 5), dtype=bool)
        prediction[1:4, 1:4] = True
        probabilities = two_class_probabilities((5, 5), np.full((5, 5), 0.6))
        observations, _, _ = self.describe(
            prediction=prediction,
            ground_truth=np.zeros((5, 5), dtype=bool),
            probabilities=probabilities,
            logits=np.log(probabilities),
        )
        values = dict(zip(METASEG_FEATURE_NAMES, observations[0].metaseg_features))
        # A 3x3 block has one interior pixel and eight boundary pixels.
        self.assertAlmostEqual(values["boundary_fraction"], 8.0 / 9.0, places=9)

    def test_mean_feature_is_pooled_per_region_when_features_are_supplied(self):
        features = np.zeros((4, 3, 11))
        features[:, 1, 1:4] = 2.0
        features[:, 1, 7:9] = 5.0
        observations, _, _ = self.describe(features=features)
        self.assertEqual(len(observations[0].mean_feature), 4)
        self.assertTrue(np.allclose(observations[0].mean_feature, 2.0))
        self.assertTrue(np.allclose(observations[1].mean_feature, 5.0))

    def test_features_at_lower_resolution_are_upsampled(self):
        features = np.zeros((2, 3, 11))
        features[:, 1, :] = 3.0
        coarse = features[:, :, ::2]
        observations, _, _ = self.describe(features=coarse)
        self.assertEqual(len(observations[0].mean_feature), 2)
        self.assertTrue(all(np.isfinite(observations[0].mean_feature)))

    def test_mean_feature_is_empty_without_features(self):
        observations, _, _ = self.describe()
        self.assertEqual(observations[0].mean_feature, [])

    def test_region_touching_two_truth_components_emits_two_rows(self):
        ground_truth = np.zeros((3, 11), dtype=bool)
        ground_truth[1, 1:2] = True
        ground_truth[1, 3:4] = True
        observations, truth_ids, overlaps = self.describe(ground_truth=ground_truth)
        self.assertEqual(truth_ids, [1, 2])
        self.assertEqual(overlaps, [(1, 1, 1), (1, 2, 1)])
        self.assertEqual(observations[0].ground_truth_overlap_pixels, 2)

    def test_empty_prediction_yields_no_regions(self):
        observations, truth_ids, overlaps = self.describe(
            prediction=np.zeros((3, 11), dtype=bool)
        )
        self.assertEqual(observations, [])
        self.assertEqual(overlaps, [])
        self.assertEqual(truth_ids, [1])

    def test_shape_mismatches_are_rejected(self):
        with self.assertRaises(ValueError):
            self.describe(ground_truth=np.zeros((4, 11), dtype=bool))
        with self.assertRaises(ValueError):
            self.describe(probabilities=self.probabilities[0])


if __name__ == "__main__":
    unittest.main()
