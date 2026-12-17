import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.nnunet_wbbs import WBBSUQRunner
from wbbs_lguq.integrations.segformer_wbbs import (
    BONE_CLASS_COUNT,
    SegFormerModelSpec,
    WBBSSegFormerBoneAdapter,
    WBBSSegFormerLesionAdapter,
    default_segformer_model_specs,
    get_segformer_model_spec,
    load_wbbs_segformer_model,
)

SEGFORMER_REPO = Path(r"repositories/experiments/code/segformer_multitask")

# Every trained checkpoint uses an ImageNet-pretrained HuggingFacePretrainedMiT backbone, so
# restoring one needs `transformers`. Only repositories/segformer_multitask/.venv has it; skip rather than
# error in repositories/nnunetv2_multitask/.venv so both environments produce a green run.
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

TRAINED_MODEL_NAMES = ("segformer_single", "segformer_multihead", "segformer_late", "segformer_multidecoder", "segformer_early", "segformer_mid")


def _trained_specs_available() -> bool:
    return all(
        get_segformer_model_spec(name).config_path.is_file()
        and get_segformer_model_spec(name).checkpoint_path.is_file()
        for name in TRAINED_MODEL_NAMES
    )


def _build_config_and_model(task_mode: str):
    """Build a small, untrained SegFormer via the real segformer_multitask code.

    This is the fast path that covers all four task modes. Real trained checkpoints are covered
    separately by :class:`TrainedSegFormerCheckpointTests`.
    """

    repository_text = str(SEGFORMER_REPO)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    from src.configs import ConfigHandler
    from src.train import build_model_from_config

    from dataclasses import replace

    config = ConfigHandler.default()
    config = replace(
        config,
        model=replace(
            config.model,
            variant="mit_b0",
            task_mode=task_mode,
            num_classes=3,
            task_a_classes=3,
            task_b_classes=13,
        ),
    )
    model = build_model_from_config(config.model)
    return config, model


@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
class WBBSSegFormerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="segformer_wbbs_test_"))
        self.addCleanup(shutil.rmtree, self._tmp_dir, ignore_errors=True)

    def _save_spec(self, task_mode: str, run_name: str) -> tuple[SegFormerModelSpec, torch.nn.Module]:
        from src.configs import ConfigHandler

        config, model = _build_config_and_model(task_mode)
        output_dir = self._tmp_dir / run_name
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        ConfigHandler.to_json(config, output_dir / f"{run_name}_config.json")
        torch.save({"model_state_dict": model.state_dict()}, checkpoint_dir / "best.pt")
        spec = SegFormerModelSpec(name=run_name, task_mode=task_mode, output_dir=output_dir, run_name=run_name)
        return spec, model

    def test_load_wbbs_segformer_model_restores_identical_weights(self) -> None:
        for task_mode in ("single_task", "dual_head", "dual_decoder", "dual_fuse"):
            with self.subTest(task_mode=task_mode):
                spec, original_model = self._save_spec(task_mode, f"{task_mode}_smoke")
                restored_model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")

                paired_image = torch.randn(1, 3, 32, 32)
                original_model.eval()
                with torch.no_grad():
                    expected = original_model(paired_image)
                    actual = restored_model(paired_image)
                for key in expected:
                    self.assertTrue(torch.allclose(expected[key], actual[key]), f"{task_mode}: mismatch in '{key}'")

    def test_load_wbbs_segformer_model_rejects_task_mode_mismatch(self) -> None:
        spec, _ = self._save_spec("dual_head", "mismatch_smoke")
        bad_spec = SegFormerModelSpec(
            name=spec.name, task_mode="single_task", output_dir=spec.output_dir, run_name=spec.run_name
        )
        with self.assertRaises(ValueError):
            load_wbbs_segformer_model(bad_spec, repository_root=SEGFORMER_REPO, device="cpu")

    def test_lesion_adapter_splits_paired_view_by_width_for_all_task_modes(self) -> None:
        for task_mode in ("single_task", "dual_head", "dual_decoder", "dual_fuse"):
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                model.eval()
                adapter = WBBSSegFormerLesionAdapter(model, task_mode=task_mode, view="anterior", lesion_target="malignant")

                paired_image = torch.randn(1, 3, 32, 32)
                logits = adapter.forward(paired_image)
                self.assertEqual(tuple(logits.shape), (1, 3, 32, 16))

                any_adapter = WBBSSegFormerLesionAdapter(model, task_mode=task_mode, view="posterior", lesion_target="any")
                any_logits = any_adapter.forward(paired_image)
                self.assertEqual(tuple(any_logits.shape), (1, 2, 32, 16))

    def test_lesion_target_modules_are_scoped_to_the_lesion_path(self) -> None:
        """Bone-only modules must not appear: a lesion logit has no gradient through them."""

        expected = {
            "single_task": (["decoder.projection_0", "decoder.fuse", "head.classifier"], []),
            "dual_head": (["decoder.projection_0", "head_a.classifier"], ["head_b.classifier"]),
            "dual_decoder": (
                ["decoder_a.projection_0", "decoder_a.fuse", "head_a.classifier"],
                ["decoder_b.projection_0", "decoder_b.fuse", "head_b.classifier"],
            ),
            # dual_fuse's shared trunk is deliberately excluded (see _task_scoped_target_modules'
            # dual_fuse branch) - only the per-task fuse_a/fuse_b + head_a/head_b appear.
            "dual_fuse": (
                ["fuse_a.fuse", "head_a.classifier"],
                ["fuse_b.fuse", "head_b.classifier", "trunk.projection_0"],
            ),
        }
        for task_mode, (present, absent) in expected.items():
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                adapter = WBBSSegFormerLesionAdapter(model, task_mode=task_mode, view="anterior", lesion_target="benign")
                names = adapter.target_names()
                for name in present:
                    self.assertIn(name, names)
                for name in absent:
                    self.assertNotIn(name, names)
                for name in names:
                    self.assertTrue(len(adapter.target_parameters(name)) > 0)

    def test_every_lesion_target_yields_a_real_gradient(self) -> None:
        """Guards the failure mode the scoping fixes: an unused-in-graph autograd error."""

        for task_mode in ("single_task", "dual_head", "dual_decoder", "dual_fuse"):
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                model.eval()
                adapter = WBBSSegFormerLesionAdapter(
                    model, task_mode=task_mode, view="anterior", lesion_target="malignant"
                )
                for name in adapter.target_names():
                    logits = adapter.forward(torch.randn(1, 3, 32, 32))
                    gradients = torch.autograd.grad(
                        logits[:, adapter.positive_class_index].mean(), adapter.target_parameters(name)
                    )
                    self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients), name)

    def test_uq_runner_predicts_through_lesion_adapter(self) -> None:
        _, model = _build_config_and_model("dual_head")
        model.eval()
        adapter = WBBSSegFormerLesionAdapter(model, task_mode="dual_head", view="anterior", lesion_target="malignant")
        runner = WBBSUQRunner(adapter)
        prediction = runner.predict(torch.randn(1, 3, 32, 32))
        self.assertEqual(tuple(prediction.logits.shape), (1, 3, 32, 16))
        self.assertEqual(tuple(prediction.mask.shape), (32, 16))


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not importable in this environment")
@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
@unittest.skipUnless(_trained_specs_available(), "trained SegFormer checkpoints are unavailable")
class TrainedSegFormerCheckpointTests(unittest.TestCase):
    """Exercise all three real trained checkpoints, not the synthetic fixture above.

    Every run was trained with an ImageNet-pretrained ``HuggingFacePretrainedMiT`` backbone, so
    these tests also fail loudly if ``repositories/segformer_multitask/src`` drifts back to the old
    ``pretrained_hf_name``-is-single-task-only build path, which would construct a plain
    ``MixVisionTransformer`` and reject the checkpoint's state dict.
    """

    EXPECTED_OUTPUT_KEYS = {
        "segformer_single": {"logits"},
        "segformer_multihead": {"task_a_logits", "task_b_logits"},
        "segformer_late": {"task_a_logits", "task_b_logits"},
        "segformer_multidecoder": {"task_a_logits", "task_b_logits"},
        "segformer_early": {"task_a_logits", "task_b_logits"},
        "segformer_mid": {"task_a_logits", "task_b_logits"},
    }

    def test_real_checkpoints_load_and_forward(self) -> None:
        for name in TRAINED_MODEL_NAMES:
            with self.subTest(model=name):
                spec = get_segformer_model_spec(name)
                model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
                self.assertEqual(type(model.backbone).__name__, "HuggingFacePretrainedMiT")

                with torch.no_grad():
                    output = model(torch.randn(1, 3, 128, 64))
                self.assertEqual(set(output), self.EXPECTED_OUTPUT_KEYS[name])
                lesion_key = "logits" if name == "segformer_single" else "task_a_logits"
                self.assertEqual(tuple(output[lesion_key].shape), (1, 3, 128, 64))
                if name != "segformer_single":
                    self.assertEqual(tuple(output["task_b_logits"].shape), (1, 13, 128, 64))

    def test_real_checkpoint_load_is_strict(self) -> None:
        """A silently partial restore would leave the model at its pretrained-init values."""

        for name in TRAINED_MODEL_NAMES:
            with self.subTest(model=name):
                spec = get_segformer_model_spec(name)
                model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
                checkpoint = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=True)
                saved = checkpoint["model_state_dict"]
                restored = model.state_dict()
                self.assertEqual(set(saved), set(restored))
                for key, value in saved.items():
                    self.assertTrue(torch.equal(value, restored[key]), f"{name}: '{key}' was not restored")

    def test_real_checkpoint_adapter_splits_views_and_yields_gradients(self) -> None:
        for name in TRAINED_MODEL_NAMES:
            with self.subTest(model=name):
                spec = get_segformer_model_spec(name)
                model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
                image = torch.randn(1, 3, 128, 64)

                view_logits = {}
                for view in ("anterior", "posterior"):
                    adapter = WBBSSegFormerLesionAdapter(
                        model, task_mode=spec.task_mode, view=view, lesion_target="malignant"
                    )
                    logits = adapter.forward(image)
                    self.assertEqual(tuple(logits.shape), (1, 3, 128, 32))
                    view_logits[view] = logits
                self.assertFalse(torch.allclose(view_logits["anterior"], view_logits["posterior"]))

                adapter = WBBSSegFormerLesionAdapter(
                    model, task_mode=spec.task_mode, view="anterior", lesion_target="malignant"
                )
                target_name = adapter.target_names()[0]
                gradients = torch.autograd.grad(
                    adapter.forward(image)[:, adapter.positive_class_index].mean(),
                    adapter.target_parameters(target_name),
                )
                self.assertTrue(gradients)
                for gradient in gradients:
                    self.assertTrue(torch.isfinite(gradient).all())

    def test_every_registered_model_is_trained_and_distinct(self) -> None:
        """Every registered run has weights, and distinct checkpoints produce distinct output.

        segformer_late aliases segformer_multihead's exact checkpoint (2026-08-29 fission-point
        naming), so pairs sharing a checkpoint path are expected to match rather than differ.
        """

        self.assertEqual({spec.name for spec in default_segformer_model_specs()}, set(TRAINED_MODEL_NAMES))

        image = torch.randn(1, 3, 128, 64)
        lesion_logits = {}
        checkpoint_paths = {}
        for name in TRAINED_MODEL_NAMES:
            spec = get_segformer_model_spec(name)
            checkpoint_paths[name] = spec.checkpoint_path
            model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
            adapter = WBBSSegFormerLesionAdapter(
                model, task_mode=spec.task_mode, view="anterior", lesion_target="malignant"
            )
            with torch.no_grad():
                lesion_logits[name] = adapter.forward(image)

        names = list(TRAINED_MODEL_NAMES)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                if checkpoint_paths[left] == checkpoint_paths[right]:
                    continue
                self.assertFalse(
                    torch.allclose(lesion_logits[left], lesion_logits[right]),
                    f"{left} and {right} produced identical lesion logits",
                )

    def test_dual_decoder_routes_each_task_to_its_own_decoder(self) -> None:
        """segformer_multidecoder is the only run with two decoders; each adapter must see only its own."""

        spec = get_segformer_model_spec("segformer_multidecoder")
        model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")

        lesion_names = WBBSSegFormerLesionAdapter(
            model, task_mode=spec.task_mode, view="anterior", lesion_target="malignant"
        ).target_names()
        bone_names = WBBSSegFormerBoneAdapter(
            model, task_mode=spec.task_mode, view="anterior", bone_label=1
        ).target_names()

        self.assertIn("decoder_a.fuse", lesion_names)
        self.assertIn("head_a.classifier", lesion_names)
        self.assertNotIn("decoder_b.fuse", lesion_names)
        self.assertNotIn("head_b.classifier", lesion_names)

        self.assertIn("decoder_b.fuse", bone_names)
        self.assertIn("head_b.classifier", bone_names)
        self.assertNotIn("decoder_a.fuse", bone_names)
        self.assertNotIn("head_a.classifier", bone_names)

        self.assertNotIn("decoder.fuse", lesion_names + bone_names)


@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
class WBBSSegFormerBoneAdapterTests(unittest.TestCase):
    """Bone adapter behaviour on cheap untrained models, covering both bone-capable task modes."""

    BONE_TASK_MODES = ("dual_head", "dual_decoder", "dual_fuse")

    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)

    def test_splits_by_width_and_preserves_every_bone_class(self) -> None:
        paired_image = torch.randn(1, 3, 32, 32)
        for task_mode in self.BONE_TASK_MODES:
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                model.eval()
                view_logits = {}
                for view in ("anterior", "posterior"):
                    adapter = WBBSSegFormerBoneAdapter(model, task_mode=task_mode, view=view, bone_label=7)
                    logits = adapter.forward(paired_image)
                    # Half the width, all 13 classes: per-class connected components must stay scorable.
                    self.assertEqual(tuple(logits.shape), (1, BONE_CLASS_COUNT, 32, 16))
                    self.assertEqual(adapter.positive_class_index, 7)
                    view_logits[view] = logits
                self.assertFalse(torch.allclose(view_logits["anterior"], view_logits["posterior"]))

    def test_width_slice_matches_the_raw_task_b_halves(self) -> None:
        """The adapter must return exactly the model's own left and right halves, in that order."""

        paired_image = torch.randn(1, 3, 32, 32)
        _, model = _build_config_and_model("dual_head")
        model.eval()
        with torch.no_grad():
            raw = model(paired_image)["task_b_logits"]
            half = raw.shape[-1] // 2
            for view, expected in (("anterior", raw[..., :half]), ("posterior", raw[..., half:])):
                adapter = WBBSSegFormerBoneAdapter(model, task_mode="dual_head", view=view, bone_label=1)
                self.assertTrue(torch.equal(adapter.forward(paired_image), expected), view)

    def test_rejects_single_task_and_out_of_range_labels(self) -> None:
        _, model = _build_config_and_model("dual_head")
        with self.assertRaises(ValueError):
            WBBSSegFormerBoneAdapter(model, task_mode="single_task", view="anterior", bone_label=1)
        for bone_label in (0, BONE_CLASS_COUNT, -1, True, "4"):
            with self.subTest(bone_label=bone_label):
                with self.assertRaises(ValueError):
                    WBBSSegFormerBoneAdapter(model, task_mode="dual_head", view="anterior", bone_label=bone_label)
        with self.assertRaises(ValueError):
            WBBSSegFormerBoneAdapter(model, task_mode="dual_head", view="lateral", bone_label=1)

    def test_rejects_malformed_bone_output(self) -> None:
        """A bone-capable task_mode whose model does not deliver 13-class task_b_logits must fail loudly."""

        _, real_model = _build_config_and_model("dual_head")

        class _Stub(torch.nn.Module):
            def __init__(self, output) -> None:
                super().__init__()
                self.decoder = real_model.decoder
                self.head_a = real_model.head_a
                self.head_b = real_model.head_b
                self._output = output

            def forward(self, image):  # noqa: ANN001 - test stub
                return self._output

        image = torch.randn(1, 3, 32, 32)
        cases = {
            "missing key": ({"task_a_logits": torch.randn(1, 3, 32, 32)}, TypeError),
            "not a mapping": (torch.randn(1, BONE_CLASS_COUNT, 32, 32), TypeError),
            "wrong class count": ({"task_b_logits": torch.randn(1, 5, 32, 32)}, ValueError),
            "odd width": ({"task_b_logits": torch.randn(1, BONE_CLASS_COUNT, 32, 31)}, ValueError),
        }
        for label, (output, expected) in cases.items():
            with self.subTest(case=label):
                adapter = WBBSSegFormerBoneAdapter(
                    _Stub(output), task_mode="dual_head", view="anterior", bone_label=1
                )
                with self.assertRaises(expected):
                    adapter.forward(image)

    def test_target_modules_are_scoped_to_the_bone_path(self) -> None:
        expected = {
            "dual_head": (["decoder.projection_0", "head_b.classifier"], ["head_a.classifier"]),
            "dual_decoder": (
                ["decoder_b.projection_0", "decoder_b.fuse", "head_b.classifier"],
                ["decoder_a.projection_0", "decoder_a.fuse", "head_a.classifier"],
            ),
        }
        for task_mode, (present, absent) in expected.items():
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                adapter = WBBSSegFormerBoneAdapter(model, task_mode=task_mode, view="anterior", bone_label=2)
                resolved = adapter.target_names()
                for name in present:
                    self.assertIn(name, resolved)
                for name in absent:
                    self.assertNotIn(name, resolved)
                for name in resolved:
                    self.assertTrue(len(adapter.target_parameters(name)) > 0)

    def test_every_bone_target_yields_a_real_gradient(self) -> None:
        for task_mode in self.BONE_TASK_MODES:
            with self.subTest(task_mode=task_mode):
                _, model = _build_config_and_model(task_mode)
                model.eval()
                adapter = WBBSSegFormerBoneAdapter(model, task_mode=task_mode, view="anterior", bone_label=6)
                for name in adapter.target_names():
                    logits = adapter.forward(torch.randn(1, 3, 32, 32))
                    gradients = torch.autograd.grad(
                        logits[:, adapter.positive_class_index].mean(), adapter.target_parameters(name)
                    )
                    self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients), name)


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not importable in this environment")
@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
@unittest.skipUnless(_trained_specs_available(), "trained SegFormer checkpoints are unavailable")
class TrainedSegFormerBoneCheckpointTests(unittest.TestCase):
    BONE_CAPABLE = ("segformer_multihead", "segformer_late", "segformer_multidecoder", "segformer_early", "segformer_mid")

    def test_real_checkpoints_produce_finite_bone_gradients(self) -> None:
        image = torch.randn(1, 3, 128, 64)
        for name in self.BONE_CAPABLE:
            with self.subTest(model=name):
                spec = get_segformer_model_spec(name)
                model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
                adapter = WBBSSegFormerBoneAdapter(
                    model, task_mode=spec.task_mode, view="anterior", bone_label=11
                )
                logits = adapter.forward(image)
                self.assertEqual(tuple(logits.shape), (1, BONE_CLASS_COUNT, 128, 32))
                target_name = adapter.target_names()[0]
                gradients = torch.autograd.grad(
                    logits[:, adapter.positive_class_index].mean(), adapter.target_parameters(target_name)
                )
                self.assertTrue(gradients)
                for gradient in gradients:
                    self.assertTrue(torch.isfinite(gradient).all())

    def test_single_task_checkpoint_has_no_bone_head(self) -> None:
        spec = get_segformer_model_spec("segformer_single")
        model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device="cpu")
        with self.assertRaises(ValueError):
            WBBSSegFormerBoneAdapter(model, task_mode=spec.task_mode, view="anterior", bone_label=1)


if __name__ == "__main__":
    unittest.main()
