import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter
from wbbs_lguq.xai import grad_cam, grad_cam_plusplus
from wbbs_lguq.xai.gradcam import _slice_to_one_view

from tests.test_wbbs_nnunet_integration import TinyWBBSModel


class _StubAdapter:
    """Minimal stand-in carrying only the `.view` attribute `_slice_to_one_view` reads."""

    def __init__(self, view: str) -> None:
        self.view = view


class SliceToOneViewTests(unittest.TestCase):
    """The one piece of genuinely new logic in the Grad-CAM consolidation, not just ported code:
    deriving which half of a double-width activation to keep from shape, not from a backend name.
    """

    def test_picks_the_matching_half_when_double_width(self) -> None:
        activation = torch.arange(8.0).reshape(1, 1, 1, 8)
        probabilities = torch.zeros(1, 3, 1, 4)  # half the activation's width
        anterior = _slice_to_one_view(activation, _StubAdapter("anterior"), probabilities)
        posterior = _slice_to_one_view(activation, _StubAdapter("posterior"), probabilities)
        self.assertTrue(torch.equal(anterior, torch.arange(0.0, 4.0).reshape(1, 1, 1, 4)))
        self.assertTrue(torch.equal(posterior, torch.arange(4.0, 8.0).reshape(1, 1, 1, 4)))

    def test_is_a_noop_when_widths_already_match(self) -> None:
        """nnU-Net stacks views as channels, so its hooked activation is never double-width."""
        activation = torch.arange(4.0).reshape(1, 1, 1, 4)
        probabilities = torch.zeros(1, 3, 1, 4)
        result = _slice_to_one_view(activation, _StubAdapter("anterior"), probabilities)
        self.assertTrue(torch.equal(result, activation))

    def test_raises_without_a_resolvable_view_when_slicing_is_needed(self) -> None:
        activation = torch.arange(8.0).reshape(1, 1, 1, 8)
        probabilities = torch.zeros(1, 3, 1, 4)
        with self.assertRaises(AttributeError):
            _slice_to_one_view(activation, _StubAdapter(view=None), probabilities)


class GradCamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self.model = TinyWBBSModel("dual_head", uses_cbam=False)
        self.adapter = WBBSLesionAdapter(self.model, "anterior", "malignant")

    def test_shape_and_range(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        cam = grad_cam(self.adapter, image, self.adapter.positive_class_index, "decoder.block_1")
        self.assertEqual(tuple(cam.shape), (8, 8))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertGreaterEqual(float(cam.min()), 0.0)
        self.assertLessEqual(float(cam.max()), 1.0)

    def test_grad_cam_plusplus_shape_and_range(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        cam = grad_cam_plusplus(self.adapter, image, self.adapter.positive_class_index, "decoder.block_1")
        self.assertEqual(tuple(cam.shape), (8, 8))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertGreaterEqual(float(cam.min()), 0.0)
        self.assertLessEqual(float(cam.max()), 1.0)

    def test_masked_mean_target_requires_a_mask(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        with self.assertRaises(ValueError):
            grad_cam(
                self.adapter, image, self.adapter.positive_class_index, "decoder.block_1",
                target="masked_mean",
            )

    def test_masked_mean_target_runs_with_a_mask(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[2:5, 2:5] = True
        cam = grad_cam(
            self.adapter, image, self.adapter.positive_class_index, "decoder.block_1",
            target="masked_mean", mask=mask,
        )
        self.assertEqual(tuple(cam.shape), (8, 8))

    def test_unknown_target_raises(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        with self.assertRaises(ValueError):
            grad_cam(
                self.adapter, image, self.adapter.positive_class_index, "decoder.block_1",
                target="unsupported",
            )


if __name__ == "__main__":
    unittest.main()
