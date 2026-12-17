import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.metrics.segmentation import compare_filtering_dice
from wbbs_lguq.models.adapters import UNetAdapter
from wbbs_lguq.pguq.scorer import PixelGradientsUQ
from wbbs_lguq.postprocess.filtering import filter_regions_by_uncertainty
from wbbs_lguq.postprocess.regions import connected_components_2d
from wbbs_lguq.viz.overlays import render_segmentation_panel

from tests.test_support import TinyUNet, synthetic_case


class SmokeTests(unittest.TestCase):
    def test_end_to_end_pipeline_runs(self) -> None:
        image, prediction, target = synthetic_case(height=128, width=64)
        model = TinyUNet()
        adapter = UNetAdapter(model)
        lguq = LocalGradientsUQ(adapter)
        pguq = PixelGradientsUQ(adapter)
        regions = connected_components_2d(prediction)
        raw_scores = lguq.score_regions_from_regions(image=image, regions=regions, target_name="decoder.block_0")
        low_uncertainty_reference = [score.score for score in raw_scores]
        normalized_scores = lguq.with_normalized_scores(raw_scores, low_uncertainty_reference)
        filtering = filter_regions_by_uncertainty(regions, normalized_scores, threshold=1.0)
        pixel_scores = pguq.score_pixels(
            image=image,
            prediction_mask=prediction,
            target_name="decoder.block_0",
            max_pixels=20,
        )
        dice = compare_filtering_dice(prediction, filtering.filtered_mask, target)
        panels = render_segmentation_panel(
            image=image,
            prediction=prediction,
            ground_truth=target,
            filtered_prediction=filtering.filtered_mask,
            regions=regions,
            region_scores=normalized_scores,
        )
        self.assertIn("prediction_overlay", panels)
        self.assertFalse(pixel_scores.is_complete)
        self.assertLessEqual(filtering.filtered_mask.sum().item(), prediction.sum().item())
        self.assertGreaterEqual(dice.before, 0.0)
        self.assertGreaterEqual(dice.after, 0.0)


if __name__ == "__main__":
    unittest.main()
