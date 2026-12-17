import tempfile
import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation import (
    PixelMapRecordStore,
    RunMetadata,
    calibrate_pixel_maps_from_validation,
    evaluate_pixel_map_records,
    make_pixel_map_case_record,
)
from wbbs_lguq.pguq import PixelScoreMap


class PGUQPixelEvaluationTests(unittest.TestCase):
    @staticmethod
    def _metadata() -> RunMetadata:
        return RunMetadata(
            method="pguq",
            split="val",
            model_name="nnunet_multihead",
            checkpoint_path="checkpoint_best.pth",
            plans_path="plans.json",
            raw_dataset="raw",
            view="anterior",
            lesion_target="any",
            target_name="decoder.block_6",
            pguq_region_reduction="pixel",
        )

    @staticmethod
    def _record(case_id: str = "case_001"):
        baseline = torch.zeros(3, 3, dtype=torch.bool)
        baseline[0, 0] = True
        baseline[2, 2] = True
        target = torch.zeros_like(baseline)
        target[0, 0] = True
        scores = torch.zeros(3, 3)
        scores[0, 0] = 1.0
        scores[2, 2] = 3.0
        return make_pixel_map_case_record(
            case_id=case_id,
            baseline_prediction_mask=baseline,
            scored_mask=baseline,
            ground_truth_mask=target,
            pixel_scores=PixelScoreMap(
                scores=scores,
                selected_pixel_count=2,
                scored_pixel_count=2,
                is_complete=True,
            ),
        )

    def test_store_round_trip_locks_metadata_and_preserves_complete_coverage(self) -> None:
        record = self._record()
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = PixelMapRecordStore(temporary_directory, self._metadata())
            store.append(record)
            loaded = store.load()
            self.assertEqual(store.completed_case_ids(), frozenset({"case_001"}))
            self.assertEqual(len(loaded), 1)
            self.assertTrue(loaded[0].pixel_scores.is_complete)
            self.assertTrue(torch.equal(loaded[0].scored_mask, record.scored_mask))
            with self.assertRaisesRegex(ValueError, "already recorded"):
                store.append(record)

    def test_calibration_and_evaluation_use_true_positive_scored_pixels_only(self) -> None:
        record = self._record()
        calibration = calibrate_pixel_maps_from_validation([record])
        self.assertEqual(calibration.reference_score_count, 1)
        self.assertEqual(calibration.reference_p95, 1.0)
        results, summary = evaluate_pixel_map_records([record], calibration)
        self.assertEqual(results[0].candidate_pixel_count, 2)
        self.assertEqual(results[0].kept_pixel_count, 1)
        self.assertEqual(results[0].removed_pixel_count, 1)
        self.assertEqual(summary.false_positive_regions_before, 1)
        self.assertEqual(summary.false_positive_regions_after, 0)
        self.assertEqual(summary.baseline_prediction_pixels, 2)
        self.assertEqual(summary.kept_pixels, 1)


if __name__ == "__main__":
    unittest.main()
