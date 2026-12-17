import unittest
from pathlib import Path
import sys

import torch
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.lguq.scorer import RegionScore
from wbbs_lguq.postprocess.regions import connected_components_2d
from wbbs_lguq.viz.overlays import render_segmentation_panel

from tests.test_support import synthetic_case


class VisualizationTests(unittest.TestCase):
    def test_overlay_shapes_match_input(self) -> None:
        image, prediction, target = synthetic_case()
        regions = connected_components_2d(prediction)
        scores = [
            RegionScore(
                region_id=region.region_id,
                area=region.area,
                bbox=region.bbox,
                target_name="decoder.block_0",
                score=0.5,
                normalized_score=0.5,
            )
            for region in regions
        ]
        panels = render_segmentation_panel(
            image=image,
            prediction=prediction,
            ground_truth=target,
            filtered_prediction=target,
            regions=regions,
            region_scores=scores,
        )
        self.assertEqual(tuple(panels["image"].shape), (1024, 256, 3))
        self.assertEqual(tuple(panels["prediction_overlay"].shape), (1024, 256, 3))
        self.assertEqual(tuple(panels["region_annotations"].shape), (1024, 256, 3))

    def test_paired_image_channel_can_be_selected(self) -> None:
        image = torch.zeros(1, 2, 8, 8)
        image[0, 1] = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        prediction = torch.zeros(8, 8, dtype=torch.bool)
        panels = render_segmentation_panel(image, prediction, image_channel=1)
        self.assertEqual(int(panels["image"].max()), 255)
        with self.assertRaises(ValueError):
            render_segmentation_panel(image, prediction, image_channel=2)


if __name__ == "__main__":
    unittest.main()
