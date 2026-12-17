import tempfile
import unittest
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.common import RegionScore
from wbbs_lguq.evaluation.wbbs_filtering import (
    CaseRecordStore,
    RunMetadata,
    calibrate_from_validation,
    evaluate_records,
    make_case_record,
    score_wbbs_prepared_case,
    write_filtering_records,
)
from wbbs_lguq.integrations.nnunet_wbbs import WBBSPreparedCase
from wbbs_lguq.postprocess.regions import connected_components_2d


class _TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.ModuleList([nn.Conv2d(2, 4, kernel_size=1)])
        self.attention_blocks = nn.ModuleList([nn.Identity()])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.stages[0](image))


class _TinyWBBSModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder = _TinyDecoder()
        self.heads = nn.ModuleDict({"lesion": nn.Conv2d(4, 6, kernel_size=1)})
        with torch.no_grad():
            self.heads["lesion"].weight.zero_()
            self.heads["lesion"].weight[2].fill_(0.1)
            self.heads["lesion"].weight[5].fill_(0.1)
            self.heads["lesion"].bias.copy_(torch.tensor([0.0, 1.0, 4.0, 0.0, 1.0, 4.0]))

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"lesion": self.heads["lesion"](self.decoder(image))}


def _record(case_id: str, prediction: torch.Tensor, target: torch.Tensor, scores: list[float]):
    regions = connected_components_2d(prediction, connectivity=8)
    return make_case_record(
        case_id,
        prediction,
        target,
        [
            RegionScore(
                region_id=region.region_id,
                area=region.area,
                bbox=region.bbox,
                target_name="decoder.block_0",
                score=score,
            )
            for region, score in zip(regions, scores)
        ],
    )


class WBBSFilteringEvaluationTests(unittest.TestCase):
    def test_validation_calibration_filters_false_positive_and_reports_metrics(self) -> None:
        prediction = torch.zeros(3, 4, dtype=torch.bool)
        prediction[0, 0] = True
        prediction[2, 3] = True
        target = torch.zeros_like(prediction)
        target[0, 0] = True
        record_one = _record("case_1", prediction, target, [2.0, 10.0])

        prediction_two = torch.zeros_like(prediction)
        prediction_two[1, 1] = True
        target_two = prediction_two.clone()
        record_two = _record("case_2", prediction_two, target_two, [4.0])

        calibration = calibrate_from_validation([record_one, record_two])
        self.assertEqual(calibration.reference_score_count, 2)
        self.assertAlmostEqual(calibration.reference_p95, 3.9)
        self.assertEqual(calibration.threshold, 1.0)

        results, summary = evaluate_records([record_one, record_two], calibration)
        self.assertEqual([region.kept for region in results[0].regions], [True, False])
        self.assertEqual(summary.false_positive_regions_before, 1)
        self.assertEqual(summary.false_positive_regions_after, 0)
        self.assertEqual(summary.predicted_regions_before, 3)
        self.assertEqual(summary.kept_regions, 1)
        self.assertEqual(summary.removed_regions, 2)
        self.assertAlmostEqual(summary.before.dice, (2.0 / 3.0 + 1.0) / 2.0)
        self.assertEqual(summary.after.dice, 0.5)

    def test_calibration_requires_validation_true_positive_regions(self) -> None:
        prediction = torch.zeros(2, 2, dtype=torch.bool)
        prediction[0, 0] = True
        target = torch.zeros_like(prediction)
        record = _record("case", prediction, target, [5.0])
        with self.assertRaisesRegex(ValueError, "no true-positive"):
            calibrate_from_validation([record])

    def test_record_store_locks_metadata_and_resumes_without_duplicates(self) -> None:
        metadata = RunMetadata(
            method="lguq",
            split="val",
            model_name="nnunet_multihead",
            checkpoint_path="checkpoint_best.pth",
            plans_path="plans.json",
            raw_dataset="Dataset260",
            view="anterior",
            lesion_target="malignant",
            target_name="decoder.block_6",
        )
        prediction = torch.ones(2, 2, dtype=torch.bool)
        record = _record("case", prediction, prediction, [2.0])
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = CaseRecordStore(temporary_directory, metadata)
            store.append(record)
            self.assertEqual(store.completed_case_ids(), frozenset({"case"}))
            resumed = CaseRecordStore(temporary_directory, metadata)
            self.assertEqual(resumed.load(), (record,))
            with self.assertRaisesRegex(ValueError, "already recorded"):
                resumed.append(record)
            with self.assertRaisesRegex(ValueError, "does not match"):
                CaseRecordStore(
                    temporary_directory,
                    RunMetadata(
                        **{**metadata.to_dict(), "target_name": "decoder.block_0"}
                    ),
                )

    def test_filtering_record_export_keeps_normalized_decisions(self) -> None:
        prediction = torch.zeros(2, 2, dtype=torch.bool)
        prediction[0, 0] = True
        target = prediction.clone()
        record = _record("case", prediction, target, [2.0])
        results, _ = evaluate_records([record], calibrate_from_validation([record]))
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "filtered.jsonl"
            write_filtering_records(path, results)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["case_id"], "case")
        self.assertEqual(payload["regions"][0]["normalized_score"], 1.0)
        self.assertTrue(payload["regions"][0]["kept"])

    def test_prepared_case_scoring_supports_complete_lguq_and_pguq(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = _TinyWBBSModel().eval()
            prepared = WBBSPreparedCase(
                image=torch.randn(1, 2, 3, 3),
                original_hw=(3, 3),
                padding_hw=(0, 0),
            )
            ground_truth = torch.ones(3, 3, dtype=torch.bool)
            for method in ("lguq", "pguq"):
                with self.subTest(method=method):
                    record = score_wbbs_prepared_case(
                        method=method,
                        case_id="case",
                        model=model,
                        prepared_case=prepared,
                        ground_truth_mask=ground_truth,
                        view="anterior",
                        lesion_target="malignant",
                        target_name="decoder.block_0",
                    )
                    self.assertEqual(len(record.regions), 1)
                    self.assertGreater(record.regions[0].raw_score, 0.0)


if __name__ == "__main__":
    unittest.main()
