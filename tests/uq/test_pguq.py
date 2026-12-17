import unittest
from io import BytesIO
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.models.adapters import AdapterResolutionError, BaseSegmentationAdapter, SegFormerAdapter, UNetAdapter
from wbbs_lguq.pguq.scorer import (
    IncompletePixelScoreMapError,
    PixelGradientsUQ,
    PixelScoreMap,
)

from tests.test_support import TinySegFormer, TinyUNet, synthetic_case


class PixelGradientsTests(unittest.TestCase):
    @staticmethod
    def small_case() -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.randn(1, 1, 16, 16)
        prediction = torch.zeros(16, 16, dtype=torch.bool)
        prediction[2:4, 2:4] = True
        prediction[10:12, 10:12] = True
        return image, prediction

    def test_pixel_target_is_auxiliary_cross_entropy(self) -> None:
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        probabilities = torch.tensor([[[[0.2]], [[0.8]]]])
        mask = torch.ones(1, 1, dtype=torch.bool)
        self.assertAlmostEqual(
            float(scorer.pixel_target(probabilities, mask).item()),
            float(-torch.log(torch.tensor(0.8)).item()),
            places=6,
        )
        self.assertAlmostEqual(
            float(scorer.pixel_target(probabilities, mask, "uniform").item()),
            float((-(torch.log(torch.tensor(0.2)) + torch.log(torch.tensor(0.8))) / 2.0).item()),
            places=6,
        )

    def test_pixel_map_is_finite(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        scorer = PixelGradientsUQ(adapter)
        image, prediction, _ = synthetic_case(height=128, width=64)
        pixel_scores = scorer.score_pixels(
            image=image,
            prediction_mask=prediction,
            target_name="decoder.block_0",
            max_pixels=20,
        )
        self.assertIsInstance(pixel_scores, PixelScoreMap)
        self.assertEqual(tuple(pixel_scores.scores.shape), (128, 64))
        self.assertTrue(torch.isfinite(pixel_scores.scores).all())

    def test_pixel_map_uses_one_forward_pass(self) -> None:
        class CountingUNet(TinyUNet):
            def __init__(self) -> None:
                super().__init__()
                self.forward_calls = 0

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                self.forward_calls += 1
                return super().forward(image)

        model = CountingUNet()
        scorer = PixelGradientsUQ(UNetAdapter(model))
        image, prediction, _ = synthetic_case(height=128, width=64)
        scorer.score_pixels(
            image=image,
            prediction_mask=prediction,
            target_name="decoder.block_0",
            max_pixels=4,
        )
        self.assertEqual(model.forward_calls, 1)

    def test_scoring_does_not_overwrite_parameter_grads(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        scorer = PixelGradientsUQ(adapter)
        parameter = adapter.target_parameters("decoder.block_0")[0]
        parameter.grad = torch.ones_like(parameter)
        before = parameter.grad.clone()
        image, prediction, _ = synthetic_case(height=128, width=64)
        pixel_mask = torch.zeros_like(prediction)
        pixel_mask[100, 30] = True
        scorer.gradient_l1_norm(image, pixel_mask, "decoder.block_0")
        self.assertTrue(torch.equal(parameter.grad, before))

    def test_complete_map_can_be_aggregated(self) -> None:
        model = TinyUNet()
        adapter = UNetAdapter(model)
        scorer = PixelGradientsUQ(adapter)
        image, prediction = self.small_case()
        pixel_scores = scorer.score_full_map(
            image=image,
            prediction_mask=prediction,
            target_name="decoder.block_0",
        )
        self.assertTrue(pixel_scores.is_complete)
        region_scores = scorer.aggregate_regions_from_pixel_scores(
            pixel_scores=pixel_scores,
            prediction_mask=prediction,
            target_name="decoder.block_0",
            reduction="mean",
        )
        self.assertGreaterEqual(len(region_scores), 1)
        self.assertTrue(all(score.score >= 0.0 for score in region_scores))
        normalized = scorer.with_normalized_scores(pixel_scores, region_scores, [1.0])
        self.assertTrue(all(score.normalized_score is not None for score in normalized))

    def test_batched_vjps_match_unbatched_complete_scores(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
            image, prediction = self.small_case()
            unbatched = scorer.score_full_map(image, prediction, "decoder.block_0", vjp_batch_size=1)
            batched = scorer.score_full_map(image, prediction, "decoder.block_0", vjp_batch_size=3)
        self.assertTrue(unbatched.is_complete and batched.is_complete)
        self.assertTrue(torch.allclose(unbatched.scores, batched.scores, rtol=1e-5, atol=1e-6))

    def test_partial_map_cannot_be_used_for_downstream_decisions(self) -> None:
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        image, prediction = self.small_case()
        pixel_scores = scorer.score_pixels(
            image=image,
            prediction_mask=prediction,
            target_name="decoder.block_0",
            max_pixels=2,
        )
        self.assertFalse(pixel_scores.is_complete)
        with self.assertRaisesRegex(IncompletePixelScoreMapError, "partial pixel-wise gradient UQ map"):
            scorer.aggregate_regions_from_pixel_scores(pixel_scores, prediction, "decoder.block_0")
        with self.assertRaisesRegex(IncompletePixelScoreMapError, "reporting"):
            pixel_scores.for_reporting()
        with self.assertRaisesRegex(IncompletePixelScoreMapError, "normalization"):
            scorer.with_normalized_scores(pixel_scores, [], [])
        with self.assertRaisesRegex(IncompletePixelScoreMapError, "filtering"):
            pixel_scores.require_complete("filtering")

    def test_partial_map_fails_closed_after_tensor_transformations_and_serialization(self) -> None:
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        image, prediction = self.small_case()
        partial = scorer.score_pixels(image, prediction, "decoder.block_0", max_pixels=2)
        self.assertFalse(partial.is_complete)

        result_buffer = BytesIO()
        torch.save(partial, result_buffer)
        result_buffer.seek(0)
        restored_result = torch.load(result_buffer, weights_only=False)
        result_variants = [partial.clone(), partial.detach(), partial.to("cpu"), restored_result]
        for result in result_variants:
            with self.subTest(result_type=type(result).__name__):
                self.assertIsInstance(result, PixelScoreMap)
                self.assertFalse(result.is_complete)
                self.assertEqual(result.scored_pixel_count, partial.scored_pixel_count)
                self.assertEqual(result.selected_pixel_count, partial.selected_pixel_count)
                with self.assertRaises(IncompletePixelScoreMapError):
                    scorer.aggregate_regions_from_pixel_scores(result, prediction, "decoder.block_0")

        payload_buffer = BytesIO()
        torch.save(partial.scores, payload_buffer)
        payload_buffer.seek(0)
        restored_payload = torch.load(payload_buffer, weights_only=False)
        raw_payloads = [
            partial.scores,
            partial.scores.clone(),
            partial.scores.detach(),
            partial.scores.to("cpu"),
            restored_payload,
        ]
        for payload in raw_payloads:
            with self.subTest(payload_type=type(payload).__name__):
                with self.assertRaisesRegex(TypeError, "PixelScoreMap"):
                    scorer.aggregate_regions_from_pixel_scores(payload, prediction, "decoder.block_0")

    def test_segformer_pixel_scoring_runs(self) -> None:
        model = TinySegFormer()
        adapter = SegFormerAdapter(model)
        scorer = PixelGradientsUQ(adapter)
        image, prediction, _ = synthetic_case(height=128, width=64)
        pixel_scores = scorer.score_pixels(
            image=image,
            prediction_mask=prediction,
            target_name="decode_head.classifier",
            max_pixels=10,
        )
        self.assertEqual(tuple(pixel_scores.scores.shape), (128, 64))

    def test_invalid_mask_shape_is_rejected(self) -> None:
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        with self.assertRaises(ValueError):
            scorer.score_pixels(
                image=torch.zeros(1, 1, 32, 32),
                prediction_mask=torch.zeros(1, 32, 32, dtype=torch.bool),
                target_name="decoder.block_0",
            )

    def test_empty_mask_and_invalid_scoring_inputs_are_rejected(self) -> None:
        image, prediction = self.small_case()
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        with self.assertRaisesRegex(ValueError, "no selected pixels"):
            scorer.score_pixels(image, torch.zeros_like(prediction), "decoder.block_0")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            scorer.score_pixels(image, prediction, "decoder.block_0", max_pixels=-1)
        with self.assertRaisesRegex(ValueError, "vjp_batch_size"):
            scorer.score_pixels(image, prediction, "decoder.block_0", vjp_batch_size=0)
        with self.assertRaisesRegex(ValueError, "auxiliary_target"):
            PixelGradientsUQ(UNetAdapter(TinyUNet()), auxiliary_target="invalid")
        with self.assertRaisesRegex(ValueError, "positive_class_index"):
            PixelGradientsUQ(UNetAdapter(TinyUNet()), positive_class_index=2).score_pixels(
                image, prediction, "decoder.block_0"
            )
        with self.assertRaises(AdapterResolutionError):
            scorer.score_pixels(image, prediction, "not_a_target")

    def test_unreachable_target_is_rejected(self) -> None:
        class UnreachableAdapter(BaseSegmentationAdapter):
            def target_names(self) -> list[str]:
                return ["unreachable"]

            def target_parameters(self, target_name: str) -> list[nn.Parameter]:
                self.validate_target(target_name)
                return [self.model.unreachable_parameter]

        model = TinyUNet()
        model.unreachable_parameter = nn.Parameter(torch.ones(1))
        image, prediction = self.small_case()
        with self.assertRaisesRegex(RuntimeError, "do not affect"):
            PixelGradientsUQ(UnreachableAdapter(model)).score_pixels(
                image, prediction, "unreachable", max_pixels=1
            )

    def test_pixel_scoring_works_inside_inference_mode(self) -> None:
        scorer = PixelGradientsUQ(UNetAdapter(TinyUNet()))
        image, prediction = self.small_case()
        with torch.inference_mode():
            scores = scorer.score_pixels(image, prediction, "decoder.block_0", max_pixels=1)
        self.assertTrue(torch.isfinite(scores.scores).all())


if __name__ == "__main__":
    unittest.main()
