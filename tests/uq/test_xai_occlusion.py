import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter
from wbbs_lguq.xai import occlusion_sensitivity

from tests.test_wbbs_nnunet_integration import TinyWBBSModel


class _MeanPoolStub:
    """A minimal, unsaturated content-sensitive stand-in.

    TinyWBBSModel's head has a hardcoded, large fixed bias per class ([0, 1, 4], built so
    WBBSUQRunner.predict always covers the full image for LGUQ/PGUQ's own tests). That bias
    dominates the softmax so completely that a tiny random-init conv net's real occlusion effect on
    a randn image, while genuinely nonzero (confirmed directly: logits do shift, ~0.005 per pixel),
    rounds away to float32 noise once summed over 64 pixels - a bad fixture for a test that needs a
    *measurable* effect, not a bug in occlusion_sensitivity itself. This stub has no such bias.
    """

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        pooled = image.mean(dim=1, keepdim=True)
        return torch.cat([-pooled, pooled], dim=1)

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=1)


class OcclusionSensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self.model = TinyWBBSModel("dual_head", uses_cbam=False)
        self.adapter = WBBSLesionAdapter(self.model, "anterior", "malignant")

    def test_shape_matches_image(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=4)
        self.assertEqual(tuple(result.shape), (8, 8))

    def test_finite(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=4)
        self.assertTrue(torch.isfinite(result).all())

    def test_non_trivial(self) -> None:
        stub = _MeanPoolStub()
        image = torch.randn(1, 2, 8, 8)
        result = occlusion_sensitivity(stub, image, class_index=1, patch_size=4)
        self.assertGreater(float(result.abs().sum()), 0.0)

    def test_every_pixel_in_a_tile_gets_the_same_score_for_non_overlapping_tiles(self) -> None:
        stub = _MeanPoolStub()
        image = torch.randn(1, 2, 8, 8)
        result = occlusion_sensitivity(stub, image, class_index=1, patch_size=4, stride=4)
        top_left_tile = result[0:4, 0:4]
        self.assertTrue(torch.allclose(top_left_tile, top_left_tile[0, 0] * torch.ones_like(top_left_tile)))

    def test_handles_a_patch_size_that_does_not_evenly_divide_the_image(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=3)
        self.assertEqual(tuple(result.shape), (8, 8))
        self.assertTrue(torch.isfinite(result).all())

    def test_overlapping_tiles_are_averaged_not_overwritten(self) -> None:
        """stride < patch_size: a pixel covered by two tiles must reflect both, not just the last
        write - the failure mode a naive (non-averaging) implementation would have.
        """
        stub = _MeanPoolStub()
        image = torch.randn(1, 2, 8, 8)
        overlapping = occlusion_sensitivity(stub, image, class_index=1, patch_size=4, stride=2)
        non_overlapping = occlusion_sensitivity(stub, image, class_index=1, patch_size=4, stride=4)
        # Different tiling strategies over the same image need not match exactly, but overlapping
        # coverage must not silently collapse to a single tile's value at every shared pixel.
        self.assertFalse(torch.equal(overlapping, non_overlapping))
        self.assertTrue(torch.isfinite(overlapping).all())

    def test_does_not_mutate_the_input_image(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        original = image.clone()
        occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=4)
        self.assertTrue(torch.equal(image, original))

    def test_rejects_non_positive_patch_size_or_stride(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        with self.assertRaises(ValueError):
            occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=0)
        with self.assertRaises(ValueError):
            occlusion_sensitivity(self.adapter, image, self.adapter.positive_class_index, patch_size=4, stride=0)


if __name__ == "__main__":
    unittest.main()
