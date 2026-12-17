import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import WBBSLesionAdapter
from wbbs_lguq.xai import input_gradient, integrated_gradients, smoothgrad
from wbbs_lguq.xai.gradients import _class_probability_sum

from tests.test_wbbs_nnunet_integration import TinyWBBSModel


class InputGradientTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self.model = TinyWBBSModel("dual_head", uses_cbam=False)
        self.adapter = WBBSLesionAdapter(self.model, "anterior", "malignant")

    def test_shape_matches_image(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        gradient = input_gradient(self.adapter, image, self.adapter.positive_class_index)
        self.assertEqual(tuple(gradient.shape), (8, 8))

    def test_finite_and_non_negative(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        gradient = input_gradient(self.adapter, image, self.adapter.positive_class_index)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient >= 0).all())

    def test_non_trivial(self) -> None:
        """Guards against a silent `.detach()` anywhere in the chain zeroing the map."""
        image = torch.randn(1, 2, 8, 8)
        gradient = input_gradient(self.adapter, image, self.adapter.positive_class_index)
        self.assertGreater(float(gradient.sum()), 0.0)

    def test_matches_finite_difference(self) -> None:
        """The one check that verifies correctness, not just that it ran without error.

        `input_gradient` reduces the two paired-view channels via `abs().amax(dim=1)`, so the
        expected value at one pixel is the LARGER of the two channels' finite differences there,
        not either channel alone.
        """
        image = torch.randn(1, 2, 4, 4)
        class_index = self.adapter.positive_class_index
        gradient = input_gradient(self.adapter, image, class_index)

        epsilon = 1e-3
        probe_row, probe_col = 1, 2
        finite_differences = []
        for channel in (0, 1):
            plus = image.clone()
            plus[0, channel, probe_row, probe_col] += epsilon
            minus = image.clone()
            minus[0, channel, probe_row, probe_col] -= epsilon
            with torch.no_grad():
                score_plus = float(_class_probability_sum(self.adapter, plus, class_index))
                score_minus = float(_class_probability_sum(self.adapter, minus, class_index))
            finite_differences.append(abs(score_plus - score_minus) / (2 * epsilon))

        self.assertAlmostEqual(
            float(gradient[probe_row, probe_col]), max(finite_differences), delta=1e-2
        )

    def test_does_not_mutate_the_input_image(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        original = image.clone()
        input_gradient(self.adapter, image, self.adapter.positive_class_index)
        self.assertTrue(torch.equal(image, original))
        self.assertFalse(image.requires_grad)


class SmoothGradTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self.model = TinyWBBSModel("dual_head", uses_cbam=False)
        self.adapter = WBBSLesionAdapter(self.model, "anterior", "malignant")

    def test_shape_and_range(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = smoothgrad(self.adapter, image, self.adapter.positive_class_index, n_samples=4)
        self.assertEqual(tuple(result.shape), (8, 8))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue((result >= 0).all())

    def test_non_trivial(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = smoothgrad(self.adapter, image, self.adapter.positive_class_index, n_samples=4)
        self.assertGreater(float(result.sum()), 0.0)

    def test_rejects_non_positive_sample_count(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        with self.assertRaises(ValueError):
            smoothgrad(self.adapter, image, self.adapter.positive_class_index, n_samples=0)


class IntegratedGradientsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self.model = TinyWBBSModel("dual_head", uses_cbam=False)
        self.adapter = WBBSLesionAdapter(self.model, "anterior", "malignant")

    def test_shape(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        result = integrated_gradients(self.adapter, image, self.adapter.positive_class_index, n_steps=20)
        self.assertEqual(tuple(result.shape), (8, 8))
        self.assertTrue(torch.isfinite(result).all())

    def test_completeness_axiom(self) -> None:
        """IG's own textbook self-test: attributions sum to the class-probability delta.

        Only holds under the *signed* sum(dim=1) reduction integrated_gradients actually uses -
        this is exactly the check that would catch an accidental copy-paste of input_gradient's
        abs().amax(dim=1) reduction instead.
        """
        image = torch.randn(1, 2, 6, 6)
        baseline = torch.zeros_like(image)
        class_index = self.adapter.positive_class_index
        result = integrated_gradients(self.adapter, image, class_index, baseline=baseline, n_steps=64)

        with torch.no_grad():
            image_score = float(_class_probability_sum(self.adapter, image, class_index))
            baseline_score = float(_class_probability_sum(self.adapter, baseline, class_index))

        self.assertAlmostEqual(float(result.sum()), image_score - baseline_score, delta=0.1)

    def test_rejects_mismatched_baseline_shape(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        baseline = torch.zeros(1, 2, 4, 4)
        with self.assertRaises(ValueError):
            integrated_gradients(self.adapter, image, self.adapter.positive_class_index, baseline=baseline)


if __name__ == "__main__":
    unittest.main()
