import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.lguq.scorer import RegionScore
from wbbs_lguq.postprocess.filtering import filter_regions_by_uncertainty
from wbbs_lguq.postprocess.regions import connected_components_2d


class PostprocessTests(unittest.TestCase):
    def test_connected_components_finds_regions(self) -> None:
        mask = torch.zeros(16, 16, dtype=torch.bool)
        mask[1:3, 1:4] = True
        mask[10:14, 10:14] = True
        regions = connected_components_2d(mask)
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0].area, 6)
        self.assertEqual(regions[1].area, 16)

    def test_filtering_removes_high_uncertainty_regions(self) -> None:
        mask = torch.zeros(16, 16, dtype=torch.bool)
        mask[1:3, 1:4] = True
        mask[10:14, 10:14] = True
        regions = connected_components_2d(mask)
        scores = [
            RegionScore(region_id=1, area=regions[0].area, bbox=regions[0].bbox, target_name="x", score=0.5, normalized_score=0.5),
            RegionScore(region_id=2, area=regions[1].area, bbox=regions[1].bbox, target_name="x", score=1.5, normalized_score=1.5),
        ]
        result = filter_regions_by_uncertainty(regions, scores, threshold=1.0)
        self.assertEqual(result.kept_region_ids, [1])
        self.assertEqual(result.removed_region_ids, [2])
        self.assertEqual(int(result.filtered_mask.sum().item()), regions[0].area)

    def test_filtering_matches_scores_by_region_id(self) -> None:
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[1:3, 1:3] = True
        mask[5:7, 5:7] = True
        regions = connected_components_2d(mask)
        scores = [
            RegionScore(region_id=2, area=4, bbox=regions[1].bbox, target_name="x", score=2.0),
            RegionScore(region_id=1, area=4, bbox=regions[0].bbox, target_name="x", score=0.0),
        ]
        result = filter_regions_by_uncertainty(
            regions, scores, threshold=1.0, use_normalized_scores=False
        )
        self.assertEqual(result.kept_region_ids, [1])
        self.assertEqual(result.removed_region_ids, [2])

    def test_filtering_rejects_missing_region_scores(self) -> None:
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[1:3, 1:3] = True
        regions = connected_components_2d(mask)
        score = RegionScore(region_id=99, area=4, bbox=(1, 1, 2, 2), target_name="x", score=0.0)
        with self.assertRaises(ValueError):
            filter_regions_by_uncertainty(regions, [score], threshold=1.0, use_normalized_scores=False)

    def test_empty_predictions_filter_to_an_empty_mask(self) -> None:
        prediction = torch.zeros(8, 8, dtype=torch.bool)
        result = filter_regions_by_uncertainty(
            [], [], threshold=1.0, prediction_mask=prediction
        )
        self.assertFalse(result.filtered_mask.any())
        self.assertEqual(result.kept_region_ids, [])


if __name__ == "__main__":
    unittest.main()


class FastLabellerEquivalenceTests(unittest.TestCase):
    """The fast labeller must number components exactly as the reference BFS does."""

    def test_matches_reference_labelling_on_random_masks(self):
        from wbbs_lguq.postprocess.regions import label_components_2d

        generator = torch.Generator().manual_seed(1234)
        for trial in range(25):
            for connectivity in (4, 8):
                mask = torch.rand((14, 14), generator=generator) > 0.7
                reference = connected_components_2d(mask, connectivity=connectivity)
                labels, count = label_components_2d(mask, connectivity=connectivity)
                with self.subTest(trial=trial, connectivity=connectivity):
                    self.assertEqual(count, len(reference))
                    for region in reference:
                        values = torch.unique(labels[region.mask])
                        self.assertEqual(values.numel(), 1)
                        self.assertEqual(int(values[0]), region.region_id)
                    self.assertEqual(int((labels > 0).sum()), int(mask.sum()))

    def test_rejects_bad_connectivity_and_rank(self):
        from wbbs_lguq.postprocess.regions import label_components_2d

        with self.assertRaises(ValueError):
            label_components_2d(torch.zeros((3, 3), dtype=torch.bool), connectivity=6)
        with self.assertRaises(ValueError):
            label_components_2d(torch.zeros((3, 3, 3), dtype=torch.bool))


class FastConnectedComponentsEquivalenceTests(unittest.TestCase):
    """fast_connected_components_2d must return the same Region2D list as the reference BFS."""

    def test_matches_reference_on_random_masks(self):
        from wbbs_lguq.postprocess.regions import fast_connected_components_2d

        generator = torch.Generator().manual_seed(4242)
        for trial in range(25):
            for connectivity in (4, 8):
                mask = torch.rand((18, 14), generator=generator) > 0.7
                reference = connected_components_2d(mask, connectivity=connectivity)
                fast = fast_connected_components_2d(mask, connectivity=connectivity)
                with self.subTest(trial=trial, connectivity=connectivity):
                    self.assertEqual(len(fast), len(reference))
                    for expected, actual in zip(reference, fast):
                        self.assertEqual(actual.region_id, expected.region_id)
                        self.assertEqual(actual.area, expected.area)
                        self.assertEqual(actual.bbox, expected.bbox)
                        self.assertTrue(torch.equal(actual.mask, expected.mask))

    def test_empty_mask_yields_no_regions(self):
        from wbbs_lguq.postprocess.regions import fast_connected_components_2d

        self.assertEqual(fast_connected_components_2d(torch.zeros((8, 8), dtype=torch.bool)), [])

    def test_preserves_input_device_on_output_masks(self):
        from wbbs_lguq.postprocess.regions import fast_connected_components_2d

        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[1:3, 1:3] = True
        regions = fast_connected_components_2d(mask)
        self.assertEqual(regions[0].mask.device, mask.device)
