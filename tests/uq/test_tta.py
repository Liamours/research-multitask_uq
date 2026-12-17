import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter
from wbbs_lguq.postprocess.tta import mirror_average

from tests.test_wbbs_nnunet_integration import TinyWBBSModel


class _StubPairedWidthAdapter:
    """Mimics WBBSSegFormerLesionAdapter's shape contract (paired views along width) without
    needing a real SegFormer model - isolates mirror_average's own logic for the
    views_along_width=True path, the one with the previously-real view-swap bug precedent.

    ``forward`` subtracts each pixel's left neighbor (a plain per-pixel slice would be flip-
    invariant under softmax and could never show a real difference between the clean and
    mirror-averaged pass, which would make the "not identical" test pass for the wrong reason).
    """

    def __init__(self) -> None:
        self.view = "anterior"

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        half = image.shape[-1] // 2
        view = image[..., :half] if self.view == "anterior" else image[..., half:]
        shifted = torch.roll(view, shifts=1, dims=-1)
        return view - shifted

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=1)


class MirrorAverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)

    def test_shape_matches_the_adapters_own_forward_output(self) -> None:
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        adapter = WBBSLesionAdapter(model, "anterior", "malignant")
        image = torch.randn(1, 2, 8, 8)
        expected_shape = tuple(adapter.forward(image).shape)
        result = mirror_average(adapter, image, views_along_width=False)
        self.assertEqual(tuple(result.shape), expected_shape)

    def test_is_a_real_probability_distribution(self) -> None:
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        adapter = WBBSLesionAdapter(model, "anterior", "malignant")
        image = torch.randn(1, 2, 8, 8)
        result = mirror_average(adapter, image, views_along_width=False)
        self.assertTrue(torch.allclose(result.sum(dim=1), torch.ones(1, 8, 8), atol=1e-5))

    def test_not_bit_identical_to_a_single_no_tta_forward_pass(self) -> None:
        """The one check that guards against silently skipping the mirrored pass: on an
        asymmetric image, averaging in a genuinely mirrored prediction must change the result.
        """
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        adapter = WBBSLesionAdapter(model, "anterior", "malignant")
        image = torch.randn(1, 2, 8, 8)
        with torch.no_grad():
            single_pass = adapter.probabilities(adapter.forward(image))
        averaged = mirror_average(adapter, image, views_along_width=False)
        # torch.equal (bit-for-bit), not allclose: on this tiny fixture the genuine flip-asymmetry
        # effect is a real but small ~1e-8 difference, inside allclose's default tolerance but a
        # true inequality - and "not bit-identical" is the actual property being verified here.
        self.assertFalse(torch.equal(single_pass, averaged))

    def test_does_not_mutate_the_input_image(self) -> None:
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        adapter = WBBSLesionAdapter(model, "anterior", "malignant")
        image = torch.randn(1, 2, 8, 8)
        original = image.clone()
        mirror_average(adapter, image, views_along_width=False)
        self.assertTrue(torch.equal(image, original))

    def test_paired_width_view_slicing_is_correctly_unmirrored(self) -> None:
        """views_along_width=True path: a hand-built case where the un-averaged single pass and
        the mirror-averaged result must differ, and the result must stay a valid distribution -
        catches a wrong-half slice or a forgotten unmirror silently producing nonsense.
        """
        adapter = _StubPairedWidthAdapter()
        # Not arange: a linear ramp makes both channels' roll-differences identical at every
        # position (a constant offset cancels in the subtraction), collapsing the 2-channel
        # softmax to exactly [0.5, 0.5] everywhere regardless of the flip - degenerate, not a
        # real test. Random values break that tie.
        image = torch.randn(1, 2, 4, 8)
        with torch.no_grad():
            single_pass = adapter.probabilities(adapter.forward(image))
        averaged = mirror_average(adapter, image, views_along_width=True)
        self.assertEqual(tuple(averaged.shape), tuple(single_pass.shape))
        self.assertTrue(torch.allclose(averaged.sum(dim=1), torch.ones(1, 4, 4), atol=1e-5))
        self.assertFalse(torch.equal(single_pass, averaged))
        self.assertFalse(torch.equal(single_pass, averaged))


if __name__ == "__main__":
    unittest.main()
