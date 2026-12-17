import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation import evaluate_lguq_then_pguq_filtering
from wbbs_lguq.lguq import LocalGradientsUQ
from wbbs_lguq.models.adapters import UNetAdapter
from wbbs_lguq.pguq import (
    IncompletePixelScoreMapError,
    PixelGradientsUQ,
    PixelScoreMap,
    filter_complete_pguq_pixels,
)

from tests.test_support import TinyUNet


class PGUQPixelFilteringTests(unittest.TestCase):
    def test_complete_map_filters_only_high_uncertainty_scored_pixels(self) -> None:
        scored_mask = torch.tensor([[True, True], [True, False]])
        score_map = PixelScoreMap(
            scores=torch.tensor([[1.0, 3.0], [2.0, 0.0]]),
            selected_pixel_count=3,
            scored_pixel_count=3,
            is_complete=True,
        )
        result = filter_complete_pguq_pixels(
            score_map,
            scored_mask,
            low_uncertainty_scores=[2.0, 2.0],
            threshold=1.0,
        )
        self.assertTrue(torch.equal(result.filtered_mask, torch.tensor([[True, False], [True, False]])))
        self.assertEqual(result.kept_pixel_count, 2)
        self.assertEqual(result.removed_pixel_count, 1)
        self.assertAlmostEqual(float(result.normalized_scores[0, 1]), 1.5)

    def test_pixel_filtering_rejects_partial_or_mismatched_map_coverage(self) -> None:
        mask = torch.tensor([[True, True], [False, False]])
        partial = PixelScoreMap(
            scores=torch.zeros(2, 2),
            selected_pixel_count=2,
            scored_pixel_count=1,
            is_complete=False,
        )
        with self.assertRaises(IncompletePixelScoreMapError):
            filter_complete_pguq_pixels(partial, mask, [1.0], 1.0)

        complete = PixelScoreMap(
            scores=torch.zeros(2, 2),
            selected_pixel_count=2,
            scored_pixel_count=2,
            is_complete=True,
        )
        with self.assertRaisesRegex(ValueError, "coverage metadata"):
            filter_complete_pguq_pixels(complete, torch.ones(2, 2, dtype=torch.bool), [1.0], 1.0)

    def test_combined_workflow_passes_only_lguq_retained_pixels_to_pguq(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            image = torch.randn(1, 1, 16, 16)
            prediction = torch.zeros(16, 16, dtype=torch.bool)
            prediction[2:4, 2:4] = True
            prediction[10:12, 10:12] = True
            target = prediction.clone()
            model = TinyUNet().eval()
            adapter = UNetAdapter(model)
            result = evaluate_lguq_then_pguq_filtering(
                lguq_scorer=LocalGradientsUQ(adapter),
                pguq_scorer=PixelGradientsUQ(adapter),
                image=image,
                prediction_mask=prediction,
                ground_truth=target,
                lguq_target_name="decoder.block_0",
                pguq_target_name="decoder.block_0",
                lguq_low_uncertainty_scores=[1e20],
                pguq_low_uncertainty_scores=[1e20],
                lguq_threshold=1.0,
                pguq_threshold=1.0,
            )
        self.assertTrue(torch.equal(result.lguq.filtering.filtered_mask, prediction))
        self.assertTrue(torch.equal(result.pguq.filtering.scored_mask, result.lguq.filtering.filtered_mask))
        self.assertTrue(torch.equal(result.pguq.filtering.filtered_mask, prediction))
        self.assertEqual(result.pguq.pixel_scores.selected_pixel_count, int(prediction.sum().item()))


if __name__ == "__main__":
    unittest.main()
