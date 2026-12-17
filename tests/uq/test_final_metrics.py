import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.final_metrics import (
    LesionwiseCounts,
    class_matched_lesion_counts,
    external_style_binary_pixel_metrics,
    mean_binary_pixel_metrics,
    summarize_class_matched_lesions,
)


class FinalMetricsTests(unittest.TestCase):
    def test_pixel_metrics_match_external_empty_case_policy(self) -> None:
        empty = torch.zeros(2, 2, dtype=torch.bool)
        metrics = external_style_binary_pixel_metrics(empty, empty)
        self.assertIsNone(metrics.dice)
        self.assertIsNone(metrics.sensitivity)
        self.assertEqual(metrics.specificity, 1.0)

        target = torch.tensor([[True, False], [False, False]])
        prediction = torch.tensor([[True, True], [False, False]])
        non_empty = external_style_binary_pixel_metrics(target, prediction)
        self.assertAlmostEqual(non_empty.dice, 2.0 / 3.0)
        self.assertEqual(non_empty.sensitivity, 1.0)
        self.assertAlmostEqual(non_empty.specificity, 2.0 / 3.0)
        self.assertAlmostEqual(mean_binary_pixel_metrics([metrics, non_empty]).dice, 2.0 / 3.0)

    def test_class_matched_counts_are_one_to_one(self) -> None:
        target = torch.zeros(5, 5, dtype=torch.bool)
        target[0, 0] = True
        target[4, 4] = True
        prediction = torch.zeros_like(target)
        prediction[0, 0] = True
        prediction[0, 1] = True
        prediction[2, 2] = True
        counts = class_matched_lesion_counts(target, prediction)
        self.assertEqual(counts, LesionwiseCounts(true_positive=1, false_positive=1, false_negative=1))

    def test_summary_uses_case_count_for_froc_false_positives(self) -> None:
        summary = summarize_class_matched_lesions(
            [LesionwiseCounts(2, 3, 1), LesionwiseCounts(1, 1, 0)],
            case_count=2,
        )
        self.assertAlmostEqual(summary["lesionwise_f1"], 6.0 / 11.0)
        self.assertAlmostEqual(summary["froc"]["lesion_localization_fraction"], 3.0 / 4.0)
        self.assertEqual(summary["froc"]["false_positives_per_case"], 2.0)


if __name__ == "__main__":
    unittest.main()
