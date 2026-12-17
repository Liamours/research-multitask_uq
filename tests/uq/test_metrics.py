import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.metrics.segmentation import (
    binary_segmentation_metrics,
    compare_filtering_dice,
    dice_score,
)


class MetricsTests(unittest.TestCase):
    def test_dice_score_edge_cases(self) -> None:
        empty = torch.zeros(8, 8, dtype=torch.bool)
        full = torch.ones(8, 8, dtype=torch.bool)
        self.assertEqual(dice_score(empty, empty), 1.0)
        self.assertAlmostEqual(dice_score(full, full), 1.0, places=6)
        self.assertAlmostEqual(dice_score(full, empty), 0.0, places=6)

    def test_compare_filtering_tracks_delta(self) -> None:
        target = torch.zeros(8, 8, dtype=torch.bool)
        target[1:4, 1:4] = True
        before = target.clone()
        before[5:7, 5:7] = True
        after = target.clone()
        comparison = compare_filtering_dice(before, after, target)
        self.assertGreater(comparison.after, comparison.before)
        self.assertGreater(comparison.delta, 0.0)

    def test_binary_metrics_include_lesion_false_positives(self) -> None:
        target = torch.zeros(8, 8, dtype=torch.bool)
        target[1:3, 1:3] = True
        prediction = target.clone()
        prediction[5:7, 5:7] = True
        metrics = binary_segmentation_metrics(prediction, target)
        self.assertAlmostEqual(metrics.sensitivity, 1.0)
        self.assertLess(metrics.specificity, 1.0)
        self.assertEqual(metrics.false_positive_regions, 1)

    def test_dice_rejects_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            dice_score(torch.zeros(8, 8), torch.zeros(8, 7))


if __name__ == "__main__":
    unittest.main()
