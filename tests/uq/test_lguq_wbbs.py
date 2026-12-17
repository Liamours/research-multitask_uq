import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.common import NormalizationError
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    WBBSUQRunner,
    default_wbbs_model_specs,
)
from wbbs_lguq.lguq import LocalGradientsUQ, evaluate_lguq_filtering
from wbbs_lguq.models.adapters import UNetAdapter, parameter_names_for_target
from wbbs_lguq.postprocess.filtering import filter_regions_by_uncertainty
from wbbs_lguq.postprocess.regions import connected_components_2d

from tests.test_support import TinyUNet
from tests.test_wbbs_nnunet_integration import TinyWBBSModel


class WBBSLGUQTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)

    def test_all_registered_layouts_score_their_lguq_targets(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        for spec in default_wbbs_model_specs():
            with self.subTest(model=spec.name):
                model = TinyWBBSModel(spec.topology, spec.uses_cbam)
                adapter = WBBSLesionAdapter(model, "anterior", "malignant", crop_hw=(6, 7))
                prediction = WBBSUQRunner(adapter).predict(image)
                prefix = "lesion_decoder" if spec.topology in ("dual_decoder", "trunk_tail") else "decoder"
                targets = [f"{prefix}.block_0", "lesion_head"]
                if spec.uses_cbam:
                    targets.append(f"{prefix}.cbam_0")
                for target_name in targets:
                    result = evaluate_lguq_filtering(
                        LocalGradientsUQ(adapter, adapter.positive_class_index),
                        image,
                        prediction.mask,
                        prediction.mask,
                        target_name,
                        low_uncertainty_scores=[1.0],
                        threshold=1_000_000.0,
                    )
                    self.assertEqual(result.target_name, target_name)
                    self.assertEqual([score.region_id for score in result.raw_scores], [1])
                    self.assertTrue(torch.isfinite(torch.tensor(result.raw_scores[0].score)))
                    self.assertEqual(result.filtering.filtered_mask.shape, prediction.mask.shape)
                    self.assertEqual(result.dice.before, result.dice.after)

    def test_view_target_semantics_and_a3_routing_are_isolated(self) -> None:
        image = torch.zeros(1, 2, 8, 8)
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        anterior = WBBSLesionAdapter(model, "anterior", "malignant")
        posterior = WBBSLesionAdapter(model, "posterior", "malignant")
        anterior_logits = anterior.forward(image).detach().clone()
        posterior_logits = posterior.forward(image).detach().clone()
        with torch.no_grad():
            model.heads["lesion"].bias[3:].add_(10.0)
        self.assertTrue(torch.equal(anterior.forward(image), anterior_logits))
        self.assertFalse(torch.equal(posterior.forward(image), posterior_logits))

        selected = anterior.forward(image)
        expected_foreground = torch.softmax(selected, dim=1)[:, 1:].sum(dim=1)
        for lesion_target, class_index in (("benign", 1), ("malignant", 2), ("any", 1)):
            adapter = WBBSLesionAdapter(model, "anterior", lesion_target)
            prediction = WBBSUQRunner(adapter).predict(image)
            self.assertEqual(adapter.positive_class_index, class_index)
            self.assertTrue(torch.equal(prediction.mask, prediction.class_map == class_index))
            if lesion_target == "any":
                self.assertTrue(
                    torch.allclose(adapter.probabilities(adapter.forward(image))[:, 1], expected_foreground)
                )

        a3_model = TinyWBBSModel("dual_decoder", uses_cbam=True)
        a3_adapter = WBBSLesionAdapter(a3_model, "anterior", "malignant")
        names = parameter_names_for_target(
            a3_model, a3_adapter.target_parameters("lesion_decoder.block_0")
        )
        self.assertTrue(names and all(name.startswith("decoders.lesion") for name in names))
        self.assertNotIn("decoder.block_0", a3_adapter.target_names())

    def test_workflow_preserves_region_ids_and_handles_errors(self) -> None:
        image = torch.randn(1, 1, 32, 32)
        prediction = torch.zeros(32, 32, dtype=torch.bool)
        prediction[2:5, 2:5] = True
        prediction[20:23, 20:23] = True
        target = torch.zeros_like(prediction)
        target[2:5, 2:5] = True
        scorer = LocalGradientsUQ(UNetAdapter(TinyUNet()))
        regions = connected_components_2d(prediction)
        raw = scorer.score_regions_from_regions(image, regions, "decoder.block_0")
        result = evaluate_lguq_filtering(
            scorer,
            image,
            prediction,
            target,
            "decoder.block_0",
            [score.score for score in raw],
            threshold=0.0,
        )
        ids = [region.region_id for region in result.regions]
        self.assertEqual(ids, [score.region_id for score in result.raw_scores])
        self.assertEqual(ids, [score.region_id for score in result.normalized_scores])
        self.assertEqual(ids, result.filtering.removed_region_ids)
        self.assertGreater(result.dice.before, result.dice.after)
        self.assertEqual(result.before_metrics.false_positive_regions, 1)
        self.assertEqual(result.after_metrics.false_positive_regions, 0)
        with self.assertRaises(NormalizationError):
            evaluate_lguq_filtering(scorer, image, prediction, target, "decoder.block_0", [], 1.0)
        with self.assertRaises(ValueError):
            filter_regions_by_uncertainty(regions, raw, threshold=1.0)

        empty = torch.zeros_like(prediction)
        empty_result = evaluate_lguq_filtering(scorer, image, empty, empty, "decoder.block_0", [1.0], 1.0)
        self.assertEqual(empty_result.regions, ())
        self.assertFalse(empty_result.filtering.filtered_mask.any())


if __name__ == "__main__":
    unittest.main()
