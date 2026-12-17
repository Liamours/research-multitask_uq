from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.common import RegionScore
from wbbs_lguq.evaluation.wbbs_bone_filtering import (
    BoneRunMetadata,
    filtered_mask_for_bone_label,
    score_wbbs_bone_prepared_case,
    summarize_bone_maps,
)
from wbbs_lguq.evaluation.wbbs_filtering import CaseRecordStore, calibrate_from_validation, evaluate_records, make_case_record
from wbbs_lguq.integrations.nnunet_wbbs import WBBSBoneAdapter, WBBSPreparedCase, WBBSUQRunner
from wbbs_lguq.postprocess.regions import connected_components_2d


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.ModuleList([nn.Conv2d(2, 4, kernel_size=1)])
        self.attention_blocks = nn.ModuleList([nn.Identity()])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.stages[0](image))


class _BoneModel(nn.Module):
    def __init__(self, topology: str) -> None:
        super().__init__()
        self.topology = topology
        if topology == "dual_decoder":
            self.decoders = nn.ModuleDict({"lesion": _Decoder(), "bone": _Decoder()})
        else:
            self.decoder = _Decoder()
        self.heads = nn.ModuleDict(
            {"lesion": nn.Conv2d(4, 6, kernel_size=1), "bone": nn.Conv2d(4, 26, kernel_size=1)}
        )
        with torch.no_grad():
            self.heads["lesion"].weight.zero_()
            self.heads["lesion"].bias.zero_()
            self.heads["bone"].weight.zero_()
            self.heads["bone"].weight[1].fill_(0.1)
            self.heads["bone"].weight[15].fill_(0.1)
            self.heads["bone"].bias.zero_()
            self.heads["bone"].bias[1] = 4.0
            self.heads["bone"].bias[15] = 4.0

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.topology == "dual_decoder":
            lesion_features = self.decoders["lesion"](image)
            bone_features = self.decoders["bone"](image)
        else:
            lesion_features = bone_features = self.decoder(image)
        return {
            "lesion": self.heads["lesion"](lesion_features),
            "bone": self.heads["bone"](bone_features),
        }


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


class WBBSBoneLGUQTests(unittest.TestCase):
    def test_bone_adapter_selects_view_and_class_and_routes_targets(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            image = torch.randn(1, 2, 5, 4)
            shared = _BoneModel("dual_head").eval()
            anterior = WBBSBoneAdapter(shared, "anterior", bone_label=1, crop_hw=(4, 3))
            posterior = WBBSBoneAdapter(shared, "posterior", bone_label=2, crop_hw=(4, 3))
            self.assertEqual(tuple(anterior.forward(image).shape), (1, 13, 4, 3))
            self.assertEqual(WBBSUQRunner(anterior).predict(image).class_map.unique().tolist(), [1])
            self.assertEqual(WBBSUQRunner(posterior).predict(image).class_map.unique().tolist(), [2])
            self.assertIn("decoder.block_0", anterior.target_names())
            self.assertIn("bone_head", anterior.target_names())

            dual = WBBSBoneAdapter(_BoneModel("dual_decoder").eval(), "anterior", bone_label=1)
            self.assertIn("bone_decoder.block_0", dual.target_names())
            self.assertNotIn("lesion_decoder.block_0", dual.target_names())

    def test_invalid_bone_label_is_rejected(self) -> None:
        model = _BoneModel("dual_head").eval()
        for label in (0, 13):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "1 through 12"):
                    WBBSBoneAdapter(model, "anterior", bone_label=label)

    def test_bone_lguq_scores_without_parameter_grad_mutation(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            model = _BoneModel("dual_head").eval()
            prepared = WBBSPreparedCase(
                image=torch.randn(1, 2, 4, 4), original_hw=(4, 4), padding_hw=(0, 0)
            )
            record = score_wbbs_bone_prepared_case(
                case_id="case",
                model=model,
                prepared_case=prepared,
                ground_truth_mask=torch.ones(4, 4, dtype=torch.bool),
                view="anterior",
                bone_label=1,
                target_name="decoder.block_0",
            )
            self.assertEqual(len(record.regions), 1)
            self.assertGreater(record.regions[0].raw_score, 0.0)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_classwise_filtering_removes_only_the_selected_bone_component(self) -> None:
        prediction = torch.zeros(3, 4, dtype=torch.long)
        prediction[0, 0] = 1
        prediction[2, 3] = 1
        target = torch.zeros_like(prediction, dtype=torch.bool)
        target[0, 0] = True
        record_one = _record("case", prediction == 1, target, [2.0, 10.0])
        record_two = _record("other", torch.tensor([[True]]), torch.tensor([[True]]), [4.0])
        results, _ = evaluate_records([record_one, record_two], calibrate_from_validation([record_one, record_two]))
        filtered = filtered_mask_for_bone_label(prediction, 1, results[0])
        self.assertTrue(filtered[0, 0])
        self.assertFalse(filtered[2, 3])

    def test_reassembled_bone_metrics_include_overall_and_per_label_results(self) -> None:
        target = torch.tensor([[1, 2], [0, 0]])
        baseline = torch.tensor([[1, 2], [2, 0]])
        filtered = torch.tensor([[1, 2], [0, 0]])
        summary = summarize_bone_maps([target], [baseline], [filtered])
        self.assertGreater(summary.overall_after.dice, summary.overall_before.dice)
        self.assertEqual(summary.per_label_after[2].dice, 1.0)

    def test_bone_metadata_locks_a_record_store(self) -> None:
        metadata = BoneRunMetadata(
            method="lguq",
            split="val",
            model_name="nnunet_multihead",
            checkpoint_path="checkpoint_best.pth",
            plans_path="plans.json",
            raw_dataset="Dataset260",
            view="anterior",
            bone_label=1,
            target_name="decoder.block_6",
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CaseRecordStore(directory, metadata)
            self.assertEqual(store.metadata.to_dict(), metadata.to_dict())


if __name__ == "__main__":
    unittest.main()
