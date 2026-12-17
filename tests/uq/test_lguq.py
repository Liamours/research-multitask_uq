import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.common import NormalizationError
from wbbs_lguq.lguq.scorer import LocalGradientsUQ
from wbbs_lguq.models.adapters import SegFormerAdapter, UNetAdapter, parameter_names_for_target
from wbbs_lguq.postprocess.regions import connected_components_2d

from tests.test_support import TinySegFormer, TinyUNet, synthetic_case


class LocalGradientsTests(unittest.TestCase):
    def test_region_scores_are_positive_and_finite(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        scorer = LocalGradientsUQ(adapter)
        image, prediction, _ = synthetic_case()
        scores = scorer.score_regions(image=image, prediction_mask=prediction, target_name="decoder.block_0")
        self.assertGreaterEqual(len(scores), 1)
        for score in scores:
            self.assertGreater(score.score, 0.0)
            self.assertTrue(torch.isfinite(torch.tensor(score.score)))

    def test_empty_reference_normalization_fails(self) -> None:
        with self.assertRaises(NormalizationError):
            LocalGradientsUQ.normalize_scores([1.0], [])

    def test_normalization_rejects_invalid_scores(self) -> None:
        with self.assertRaises(NormalizationError):
            LocalGradientsUQ.normalize_scores([float("nan")], [1.0])
        with self.assertRaises(NormalizationError):
            LocalGradientsUQ.normalize_scores([1.0], [-1.0])

    def test_normalization_uses_reference_percentile(self) -> None:
        normalized = LocalGradientsUQ.normalize_scores([1.9], [1.0, 2.0])
        self.assertGreater(normalized[0], 0.9)
        self.assertLess(normalized[0], 2.0)

    def test_region_target_matches_schott_selected_class_formula(self) -> None:
        scorer = LocalGradientsUQ(UNetAdapter(TinyUNet()))
        probabilities = torch.tensor([[[[0.9, 0.8]], [[0.1, 0.2]]]])
        region_mask = torch.ones(1, 2, dtype=torch.bool)
        expected = (
            0.1 * torch.log(torch.tensor(0.2))
            + 0.2 * torch.log(torch.tensor(0.4))
        ) / 2.0
        self.assertTrue(torch.allclose(scorer.region_target(probabilities, region_mask), expected))

    def test_gradient_scoring_does_not_overwrite_parameter_gradients(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        scorer = LocalGradientsUQ(adapter)
        parameter = adapter.target_parameters("decoder.block_0")[0]
        parameter.grad = torch.ones_like(parameter)
        before = parameter.grad.clone()
        image, prediction, _ = synthetic_case(height=64, width=32)
        scorer.score_regions(image, prediction, "decoder.block_0")
        self.assertTrue(torch.equal(parameter.grad, before))

    def test_region_scoring_uses_one_forward_pass(self) -> None:
        class CountingUNet(TinyUNet):
            def __init__(self) -> None:
                super().__init__()
                self.forward_calls = 0

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                self.forward_calls += 1
                return super().forward(image)

        model = CountingUNet()
        scorer = LocalGradientsUQ(UNetAdapter(model))
        image, prediction, _ = synthetic_case(height=128, width=64)
        scorer.score_regions(image, prediction, "decoder.block_0")
        self.assertEqual(model.forward_calls, 1)

    def test_region_scoring_works_inside_inference_mode(self) -> None:
        scorer = LocalGradientsUQ(UNetAdapter(TinyUNet()))
        image, prediction, _ = synthetic_case(height=128, width=64)
        with torch.inference_mode():
            scores = scorer.score_regions(image, prediction, "decoder.block_0")
        self.assertGreaterEqual(len(scores), 1)

    def test_region_scoring_preserves_eval_mode_with_gradients(self) -> None:
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)
        torch.manual_seed(0)
        model = TinyUNet().eval()
        scorer = LocalGradientsUQ(UNetAdapter(model))
        image, prediction, _ = synthetic_case(height=128, width=64)
        scores = scorer.score_regions(image, prediction, "decoder.block_0")
        self.assertFalse(model.training)
        self.assertTrue(all(torch.isfinite(torch.tensor(score.score)) for score in scores))

    def test_invalid_region_mask_shape_is_rejected(self) -> None:
        scorer = LocalGradientsUQ(UNetAdapter(TinyUNet()))
        with self.assertRaises(ValueError):
            scorer.score_regions(
                image=torch.zeros(1, 1, 32, 32),
                prediction_mask=torch.zeros(1, 32, 32, dtype=torch.bool),
                target_name="decoder.block_0",
            )

    def test_different_targets_change_parameter_sets(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        names_a = parameter_names_for_target(model, adapter.target_parameters("decoder.block_0"))
        names_b = parameter_names_for_target(model, adapter.target_parameters("decoder.block_1"))
        self.assertNotEqual(names_a, names_b)

    def test_segformer_target_produces_scores(self) -> None:
        model = TinySegFormer()
        adapter = SegFormerAdapter(model)
        scorer = LocalGradientsUQ(adapter)
        image, prediction, _ = synthetic_case(height=128, width=64)
        scores = scorer.score_regions(image=image, prediction_mask=prediction, target_name="decode_head.classifier")
        self.assertGreaterEqual(len(scores), 1)

if __name__ == "__main__":
    unittest.main()
