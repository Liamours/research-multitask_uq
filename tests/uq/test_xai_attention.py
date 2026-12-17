import unittest
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.xai.attention import (
    STAGE_OF_BLOCK,
    attention_entropy,
    enable_eager_attention,
    query_entropy_map,
    verify_kernel_swap,
)


class QueryEntropyMapTests(unittest.TestCase):
    def test_uniform_attention_has_entropy_one(self):
        attention = torch.full((1, 2, 4, 8), 1.0 / 8)  # every key equally likely
        result = query_entropy_map(attention, grid_hw=(2, 2))
        self.assertTrue(torch.allclose(result, torch.ones(2, 2), atol=1e-5))

    def test_one_hot_attention_has_entropy_near_zero(self):
        attention = torch.zeros(1, 2, 4, 8)
        attention[..., 0] = 1.0  # every query attends to exactly one key
        result = query_entropy_map(attention, grid_hw=(2, 2))
        self.assertTrue(torch.allclose(result, torch.zeros(2, 2), atol=1e-5))

    def test_reshapes_onto_the_requested_grid(self):
        attention = torch.softmax(torch.randn(1, 3, 6, 5), dim=-1)
        result = query_entropy_map(attention, grid_hw=(2, 3))
        self.assertEqual((2, 3), tuple(result.shape))


class _StubEncoderOutput:
    def __init__(self, attentions):
        self.attentions = attentions


class _StubBackbone:
    """Duck-typed stand-in for the real HF MiT backbone.

    attention_entropy/verify_kernel_swap only call set_attn_implementation, read
    .config._attn_implementation, and call the model with output_attentions=True to read
    .attentions - none of that needs a real transformer, so this fakes the shape without the
    `transformers` package installed (this module has no such import, and neither does the test).
    """

    def __init__(self, image_hw):
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        self._image_hw = image_hw

    def set_attn_implementation(self, name):
        self.config._attn_implementation = name

    def __call__(self, image, output_attentions=True, return_dict=True):
        height, width = self._image_hw
        attentions = []
        for block_index in range(len(STAGE_OF_BLOCK)):
            stage = STAGE_OF_BLOCK[block_index]
            stride = 4 * (2 ** stage)
            n_queries = (height // stride) * (width // stride)
            n_keys = max(n_queries // 4, 1)
            if block_index == 0:
                # Block 0 of stage 0: uniform (entropy 1). Every other block: one-hot (entropy 0).
                # Lets a test tell "stage 0's first block" apart from "any block in stage 0".
                attention = torch.full((1, 2, n_queries, n_keys), 1.0 / n_keys)
            else:
                attention = torch.zeros(1, 2, n_queries, n_keys)
                attention[..., 0] = 1.0
            attentions.append(attention)
        return _StubEncoderOutput(tuple(attentions))


def _stub_resolved(backend="segformer", image_hw=(16, 32)):
    backbone = _StubBackbone(image_hw)
    model = SimpleNamespace(backbone=SimpleNamespace(model=backbone))
    adapter = SimpleNamespace(
        # Deterministic in the image alone, so a kernel switch cannot move this stub's output -
        # verify_kernel_swap should then report exactly zero shift.
        forward=lambda image: torch.stack([-image.mean(dim=1), image.mean(dim=1)], dim=1),
        probabilities=lambda logits: torch.softmax(logits, dim=1),
    )
    return SimpleNamespace(backend=backend, model=model, adapter=adapter), backbone


class EnableEagerAttentionTests(unittest.TestCase):
    def test_switches_via_the_setter_when_present(self):
        backbone = _StubBackbone((16, 32))
        enable_eager_attention(backbone)
        self.assertEqual("eager", backbone.config._attn_implementation)

    def test_falls_back_to_the_config_field_when_the_setter_is_missing(self):
        backbone = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        enable_eager_attention(backbone)
        self.assertEqual("eager", backbone.config._attn_implementation)


class VerifyKernelSwapTests(unittest.TestCase):
    def test_rejects_a_non_segformer_backend(self):
        resolved, _ = _stub_resolved(backend="nnunet")
        with self.assertRaises(ValueError):
            verify_kernel_swap(resolved, torch.randn(1, 2, 16, 32))

    def test_leaves_the_backbone_in_eager_mode(self):
        resolved, backbone = _stub_resolved()
        verify_kernel_swap(resolved, torch.randn(1, 2, 16, 32))
        self.assertEqual("eager", backbone.config._attn_implementation)

    def test_reports_zero_shift_when_the_kernel_does_not_affect_the_stubbed_prediction(self):
        resolved, _ = _stub_resolved()
        probability_shift, label_shift = verify_kernel_swap(resolved, torch.randn(1, 2, 16, 32))
        self.assertEqual(0.0, probability_shift)
        self.assertEqual(0.0, label_shift)


class AttentionEntropyTests(unittest.TestCase):
    def test_rejects_a_non_segformer_backend(self):
        resolved, _ = _stub_resolved(backend="nnunet")
        with self.assertRaises(ValueError):
            attention_entropy(resolved, torch.randn(1, 2, 16, 32), "anterior")

    def test_every_stage_present_when_every_blocks_grid_matches(self):
        resolved, _ = _stub_resolved()
        stage_maps, stage_block_means = attention_entropy(
            resolved, torch.randn(1, 2, 16, 32), "anterior")
        self.assertEqual({0, 1, 2, 3}, set(stage_maps))
        self.assertEqual({0, 1, 2, 3}, set(stage_block_means))

    def test_stage_map_is_the_first_blocks_map_not_an_average_of_the_stage(self):
        resolved, _ = _stub_resolved()
        stage_maps, stage_block_means = attention_entropy(
            resolved, torch.randn(1, 2, 16, 32), "anterior")
        self.assertTrue(torch.allclose(stage_maps[0], torch.ones_like(stage_maps[0]), atol=1e-5))
        self.assertEqual(3, len(stage_block_means[0]))  # stage 0 spans 3 blocks (MiT-B2)
        self.assertAlmostEqual(1.0, stage_block_means[0][0], places=5)
        self.assertAlmostEqual(0.0, stage_block_means[0][1], places=5)

    def test_view_slicing_halves_the_width(self):
        resolved, _ = _stub_resolved(image_hw=(16, 32))
        stage_maps, _ = attention_entropy(resolved, torch.randn(1, 2, 16, 32), "anterior")
        # stage 0 stride 4 -> full grid (4, 8), sliced to one view -> width 4.
        self.assertEqual(4, stage_maps[0].shape[1])

    def test_does_not_switch_attention_kernels_itself(self):
        """A one-time per-model setup (verify_kernel_swap/enable_eager_attention), not a cost this
        pays on every image."""
        resolved, backbone = _stub_resolved()
        backbone.config._attn_implementation = "sdpa"
        attention_entropy(resolved, torch.randn(1, 2, 16, 32), "anterior")
        self.assertEqual("sdpa", backbone.config._attn_implementation)


if __name__ == "__main__":
    unittest.main()
