"""The baseline pass must reproduce the adapter's probabilities, not just its mask.

`run_softmax_region_baselines.py` reimplements the view slice and the `any`-target
logsumexp fold so one model forward can serve both views and all three lesion
targets. Region areas matching the stored records only proves the argmax agrees;
entropy and max-softmax depend on the probability values themselves.
"""

import unittest
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

# The source tree and every script group are put on the path by tests/__init__.py.

from wbbs_lguq.evaluation.discrimination import normalized_shannon_entropy
from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter
from run_softmax_region_baselines import _positive_mask, _view_probabilities


class TinyLesionModel(nn.Module):
    """Minimal stand-in returning the A2-style task dictionary."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.stages = nn.ModuleList([nn.Conv2d(2, 4, kernel_size=3, padding=1)])
        self.head = nn.Conv2d(4, 6, kernel_size=1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"lesion": self.head(self.decoder.stages[0](image))}


class ViewProbabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = TinyLesionModel().eval()
        self.image = torch.randn(1, 2, 16, 8)
        with torch.no_grad():
            self.logits = self.model(self.image)["lesion"]

    def test_probabilities_match_the_adapter_for_every_view_and_target(self):
        for view in ("anterior", "posterior"):
            for target in ("any", "benign", "malignant"):
                adapter = WBBSLesionAdapter(self.model, view=view, lesion_target=target)
                with torch.no_grad():
                    expected = torch.softmax(adapter.forward(self.image), dim=1)
                mine = _view_probabilities(self.logits, view, target)
                with self.subTest(view=view, target=target):
                    self.assertEqual(tuple(mine.shape), tuple(expected.shape))
                    self.assertTrue(torch.allclose(mine, expected, atol=1e-12, rtol=0.0))

    def test_masks_match_the_adapter_for_every_view_and_target(self):
        for view in ("anterior", "posterior"):
            for target in ("any", "benign", "malignant"):
                adapter = WBBSLesionAdapter(self.model, view=view, lesion_target=target)
                with torch.no_grad():
                    logits = adapter.forward(self.image)
                prediction = logits.argmax(dim=1)[0]
                expected = (
                    prediction == 1
                    if target in {"any", "benign"}
                    else prediction == 2
                )
                mine = _positive_mask(_view_probabilities(self.logits, view, target), target)
                with self.subTest(view=view, target=target):
                    self.assertTrue(torch.equal(mine, expected))

    def test_anterior_and_posterior_use_disjoint_logit_channels(self):
        anterior = _view_probabilities(self.logits, "anterior", "benign")
        posterior = _view_probabilities(self.logits, "posterior", "benign")
        self.assertFalse(torch.allclose(anterior, posterior))
        shifted = self.logits.clone()
        shifted[:, 3:6] += 10.0
        self.assertTrue(
            torch.allclose(
                _view_probabilities(shifted, "anterior", "benign"),
                anterior,
                atol=1e-12,
                rtol=0.0,
            )
        )

    def test_any_target_probability_equals_benign_plus_malignant(self):
        three_class = _view_probabilities(self.logits, "anterior", "benign")
        two_class = _view_probabilities(self.logits, "anterior", "any")
        self.assertTrue(
            torch.allclose(two_class[:, 1], three_class[:, 1] + three_class[:, 2], atol=1e-6)
        )

    def test_any_target_entropy_uses_two_classes(self):
        probabilities = _view_probabilities(self.logits, "anterior", "any")[0].numpy().astype(np.float64)
        entropy = normalized_shannon_entropy(probabilities, axis=0)
        self.assertEqual(probabilities.shape[0], 2)
        self.assertTrue(np.all((entropy >= 0.0) & (entropy <= 1.0)))

    def test_probabilities_sum_to_one(self):
        for target in ("any", "benign", "malignant"):
            probabilities = _view_probabilities(self.logits, "anterior", target)
            with self.subTest(target=target):
                self.assertTrue(
                    torch.allclose(probabilities.sum(dim=1), torch.ones(1, 16, 8), atol=1e-6)
                )


class RegionRecordTests(unittest.TestCase):
    """Cover the function that actually emits every stored baseline score."""

    def setUp(self) -> None:
        from run_softmax_region_baselines import _region_records

        self.region_records = _region_records
        # Two disjoint predicted regions on a 3x9 canvas. Region 1 overlaps one
        # ground-truth component; region 2 overlaps nothing.
        self.prediction = torch.zeros((3, 9), dtype=torch.bool)
        self.prediction[1, 1:4] = True
        self.prediction[1, 6:8] = True
        self.truth = torch.zeros((3, 9), dtype=torch.bool)
        self.truth[1, 2:4] = True
        probabilities = torch.zeros((1, 2, 3, 9))
        probabilities[0, 0] = 0.75
        probabilities[0, 1] = 0.25
        # Give region 1 a distinct, hand-checkable confidence profile.
        probabilities[0, 0, 1, 1:4] = torch.tensor([0.9, 0.8, 0.7])
        probabilities[0, 1, 1, 1:4] = torch.tensor([0.1, 0.2, 0.3])
        self.probabilities = probabilities

    def test_scores_and_overlaps_match_hand_computed_values(self):
        regions, truth_regions, overlaps = self.region_records(
            self.probabilities, self.prediction, self.truth
        )
        self.assertEqual([region["region_id"] for region in regions], [1, 2])
        self.assertEqual([region["area"] for region in regions], [3, 2])
        self.assertEqual([region["ground_truth_overlap_pixels"] for region in regions], [2, 0])
        self.assertEqual(truth_regions, [{"ground_truth_id": 1, "area": 2}])
        self.assertEqual(overlaps, [{"region_id": 1, "ground_truth_id": 1, "overlap_pixels": 2}])

        expected_confidence = (0.9 + 0.8 + 0.7) / 3.0
        self.assertAlmostEqual(
            regions[0]["one_minus_mean_max_softmax"], 1.0 - expected_confidence, places=6
        )
        self.assertAlmostEqual(regions[1]["one_minus_mean_max_softmax"], 1.0 - 0.75, places=6)
        self.assertAlmostEqual(regions[0]["inverse_area"], 1.0 / 3.0, places=12)

        entropies = []
        for confidence in (0.9, 0.8, 0.7):
            complement = 1.0 - confidence
            entropies.append(
                -(confidence * np.log(confidence) + complement * np.log(complement)) / np.log(2)
            )
        self.assertAlmostEqual(
            regions[0]["mean_normalized_entropy"], float(np.mean(entropies)), places=6
        )

    def test_uses_maximum_not_minimum_probability(self):
        """A min/max swap keeps scores inside [0, 1] and would otherwise pass unnoticed."""
        regions, _, _ = self.region_records(self.probabilities, self.prediction, self.truth)
        # Region 1 is the more confident region, so it must be the LESS uncertain one.
        self.assertLess(
            regions[0]["one_minus_mean_max_softmax"], regions[1]["one_minus_mean_max_softmax"]
        )
        # Taking the minimum would give 1 - mean(0.1, 0.2, 0.3) = 0.8 for region 1.
        self.assertNotAlmostEqual(regions[0]["one_minus_mean_max_softmax"], 0.8, places=3)
        self.assertAlmostEqual(regions[0]["one_minus_mean_max_softmax"], 0.2, places=6)

    def test_overlap_counts_only_ground_truth_pixels_inside_the_region(self):
        """Dropping the ground-truth mask from the index would mark every region a true positive."""
        regions, _, _ = self.region_records(self.probabilities, self.prediction, self.truth)
        self.assertNotEqual(
            [region["ground_truth_overlap_pixels"] for region in regions],
            [region["area"] for region in regions],
        )
        self.assertEqual(regions[1]["ground_truth_overlap_pixels"], 0)

    def test_region_spanning_two_truth_components_emits_two_overlap_rows(self):
        truth = torch.zeros((3, 9), dtype=torch.bool)
        truth[1, 1:2] = True
        truth[1, 3:4] = True
        regions, truth_regions, overlaps = self.region_records(
            self.probabilities, self.prediction, truth
        )
        self.assertEqual(len(truth_regions), 2)
        self.assertEqual(
            overlaps,
            [
                {"region_id": 1, "ground_truth_id": 1, "overlap_pixels": 1},
                {"region_id": 1, "ground_truth_id": 2, "overlap_pixels": 1},
            ],
        )
        self.assertEqual(regions[0]["ground_truth_overlap_pixels"], 2)


if __name__ == "__main__":
    unittest.main()
