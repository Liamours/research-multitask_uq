import unittest
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    WBBSUQRunner,
    default_wbbs_model_specs,
    prepare_wbbs_pair,
)
from wbbs_lguq.pguq.scorer import IncompletePixelScoreMapError, PixelGradientsUQ


class TinyPairedDecoder(nn.Module):
    def __init__(self, uses_cbam: bool, in_channels: int = 2) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            [nn.Conv2d(in_channels, 4, kernel_size=3, padding=1), nn.Conv2d(4, 4, kernel_size=3, padding=1)]
        )
        self.attention_blocks = nn.ModuleList(
            [nn.Conv2d(4, 4, kernel_size=1) if uses_cbam else nn.Identity() for _ in self.stages]
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        output = image
        for stage, attention in zip(self.stages, self.attention_blocks):
            output = attention(torch.relu(stage(output)))
        return output


class TinyWBBSModel(nn.Module):
    def __init__(self, topology: str, uses_cbam: bool) -> None:
        super().__init__()
        self.topology = topology
        if topology == "dual_decoder":
            self.decoders = nn.ModuleDict(
                {"lesion": TinyPairedDecoder(uses_cbam), "bone": TinyPairedDecoder(uses_cbam)}
            )
        elif topology == "trunk_tail":
            # Mirrors MultiTaskEarlyMidUNet/MultiTaskMidUNet's shape: one shared trunk run once,
            # then a per-task tail continuing from the trunk's (4-channel) output.
            self.trunk = TinyPairedDecoder(uses_cbam)
            self.tails = nn.ModuleDict(
                {"lesion": TinyPairedDecoder(uses_cbam, in_channels=4),
                 "bone": TinyPairedDecoder(uses_cbam, in_channels=4)}
            )
        else:
            self.decoder = TinyPairedDecoder(uses_cbam)
        self.heads = nn.ModuleDict({"lesion": nn.Conv2d(4, 6, kernel_size=1), "bone": nn.Conv2d(4, 26, kernel_size=1)})
        with torch.no_grad():
            self.heads["lesion"].weight.fill_(0.05)
            self.heads["lesion"].bias.copy_(torch.tensor([0.0, 1.0, 4.0, 0.0, 1.0, 4.0]))

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.topology == "dual_decoder":
            lesion_features = self.decoders["lesion"](image)
            bone_features = self.decoders["bone"](image)
        elif self.topology == "trunk_tail":
            trunk_out = self.trunk(image)
            lesion_features = self.tails["lesion"](trunk_out)
            bone_features = self.tails["bone"](trunk_out)
        else:
            lesion_features = self.decoder(image)
            bone_features = lesion_features
        return {"lesion": self.heads["lesion"](lesion_features), "bone": self.heads["bone"](bone_features)}


class WBBSNNUnetIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)

    def test_registry_has_all_six_requested_model_families(self) -> None:
        # 8 resolvable names, 6 distinct checkpoints: nnunet_late/nnunet_early are aliases for
        # nnunet_multihead's/nnunet_multidecoder's checkpoints, added for the
        # late/early/earlymid/mid fission-point naming (2026-08-29, extended 2026-09-01).
        specs = default_wbbs_model_specs()
        self.assertEqual(
            [spec.name for spec in specs],
            [
                "nnunet_single",
                "nnunetcbam_single",
                "nnunet_multihead",
                "nnunet_late",
                "nnunetcbam_multihead",
                "nnunet_multidecoder",
                "nnunet_early",
                "a3_dual_decoder_cbam",
                "nnunetcbam_multidecoder",
                "nnunet_earlymid",
                "nnunetcbam_earlymid",
                "nnunet_mid",
                "nnunetcbam_mid",
            ],
        )
        self.assertEqual([spec.topology for spec in specs], ["single_decoder", "single_decoder", "dual_head", "dual_head", "dual_head", "dual_decoder", "dual_decoder", "dual_decoder", "dual_decoder", "trunk_tail", "trunk_tail", "trunk_tail", "trunk_tail"])
        self.assertEqual([spec.uses_cbam for spec in specs], [False, True, False, False, True, False, False, True, True, False, True, False, True])

    def test_all_six_layouts_run_lguq_and_pguq(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        for spec in default_wbbs_model_specs():
            with self.subTest(model=spec.name):
                # Reseed per spec, not just once in setUp: TinyWBBSModel's default layer init draws
                # from the global RNG stream, so each spec's weights otherwise depend on how many
                # specs were constructed before it in this loop - a registry list insertion earlier
                # in default_wbbs_model_specs() would silently shift every later spec's random init
                # and could land one on a degenerate all-zero gradient by chance alone, as it once did
                # for nnunet_mid here. Reseeding makes each iteration reproducible on its own.
                torch.manual_seed(0)
                model = TinyWBBSModel(spec.topology, spec.uses_cbam)
                adapter = WBBSLesionAdapter(model, view="anterior", lesion_target="malignant", crop_hw=(6, 7))
                per_task_prefixed = spec.topology in ("dual_decoder", "trunk_tail")
                target_prefix = "lesion_decoder" if per_task_prefixed else "decoder"
                self.assertIn(f"{target_prefix}.block_0", adapter.target_names())
                self.assertIn("lesion_head", adapter.target_names())
                cbam_target = f"{target_prefix}.cbam_0"
                self.assertEqual(cbam_target in adapter.target_names(), spec.uses_cbam)
                if per_task_prefixed:
                    self.assertNotIn("decoder.block_0", adapter.target_names())
                    self.assertTrue(all("bone" not in name for name in adapter.target_names()))

                runner = WBBSUQRunner(adapter)
                prediction = runner.predict(image)
                self.assertEqual(tuple(prediction.logits.shape), (1, 3, 6, 7))
                self.assertTrue(prediction.mask.all())

                target = f"{target_prefix}.block_0"
                local_scores = runner.score_lguq(image, target)
                self.assertEqual(len(local_scores), 1)
                self.assertGreater(local_scores[0].score, 0.0)

                pixel_scores = runner.score_pguq(image, target, max_pixels=2)
                self.assertEqual(tuple(pixel_scores.scores.shape), (6, 7))
                self.assertTrue(torch.isfinite(pixel_scores.scores).all())
                self.assertGreater(int(torch.count_nonzero(pixel_scores.scores)), 0)
                self.assertFalse(pixel_scores.is_complete)

    def test_adapter_slices_views_and_supports_binary_all_lesion_target(self) -> None:
        model = TinyWBBSModel("dual_head", uses_cbam=False)
        anterior = WBBSLesionAdapter(model, view="anterior", lesion_target="malignant")
        posterior = WBBSLesionAdapter(model, view="posterior", lesion_target="malignant")
        image = torch.zeros(1, 2, 5, 5)
        anterior_logits = anterior.forward(image)
        self.assertEqual(tuple(anterior_logits.shape), (1, 3, 5, 5))
        self.assertEqual(tuple(posterior.forward(image).shape), (1, 3, 5, 5))
        with torch.no_grad():
            model.heads["lesion"].bias[3:].add_(100.0)
        self.assertTrue(torch.allclose(anterior.forward(image), anterior_logits))
        self.assertFalse(torch.allclose(posterior.forward(image), anterior_logits))

        any_lesion = WBBSLesionAdapter(model, view="anterior", lesion_target="any")
        probabilities = any_lesion.probabilities(any_lesion.forward(image))
        self.assertEqual(tuple(probabilities.shape), (1, 2, 5, 5))
        self.assertTrue(torch.allclose(probabilities.sum(dim=1), torch.ones(1, 5, 5)))
        self.assertEqual(any_lesion.positive_class_index, 1)

    def test_pguq_supports_each_lesion_target_and_rejects_partial_region_scores(self) -> None:
        image = torch.randn(1, 2, 8, 8)
        biases = {
            "any": [0.0, 4.0, 1.0, 0.0, 4.0, 1.0],
            "benign": [0.0, 4.0, 1.0, 0.0, 4.0, 1.0],
            "malignant": [0.0, 1.0, 4.0, 0.0, 1.0, 4.0],
        }
        for lesion_target, bias in biases.items():
            with self.subTest(lesion_target=lesion_target):
                model = TinyWBBSModel("dual_head", uses_cbam=False)
                with torch.no_grad():
                    model.heads["lesion"].bias.copy_(torch.tensor(bias))
                runner = WBBSUQRunner(
                    WBBSLesionAdapter(
                        model,
                        view="posterior",
                        lesion_target=lesion_target,
                        crop_hw=(4, 5),
                    )
                )
                pixel_scores = runner.score_pguq(image, "decoder.block_0", max_pixels=1)
                self.assertEqual(tuple(pixel_scores.scores.shape), (4, 5))
                self.assertTrue(torch.isfinite(pixel_scores.scores).all())

        runner = WBBSUQRunner(
            WBBSLesionAdapter(TinyWBBSModel("dual_head", uses_cbam=False), view="anterior", crop_hw=(4, 5))
        )
        with self.assertRaises(IncompletePixelScoreMapError):
            runner.score_pguq_regions(image, "decoder.block_0", max_pixels=1)

    def test_pair_preparation_normalizes_and_pads_without_resize(self) -> None:
        anterior = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        posterior = anterior + 10.0
        prepared = prepare_wbbs_pair(anterior, posterior, stride_multiple=(4, 3))
        self.assertEqual(prepared.original_hw, (3, 5))
        self.assertEqual(prepared.padding_hw, (1, 1))
        self.assertEqual(tuple(prepared.image.shape), (1, 2, 4, 6))
        self.assertAlmostEqual(float(prepared.image[0, 0, :3, :5].mean()), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
