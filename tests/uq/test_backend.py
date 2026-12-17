"""Backend-dispatcher tests spanning both model families.

This file needs dependencies that no single virtual environment here has: the nnU-Net cases need
``nnunetv2`` (``repositories/nnunetv2_multitask/.venv``) and the SegFormer cases need ``transformers``
(``repositories/segformer_multitask/.venv``). The guards below skip whichever half the running interpreter
cannot import, so both environments produce a green run and neither silently reports a failure that
is really a missing dependency. Run it in both to get full coverage.
"""

import importlib.util
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.integrations.backend import resolve_bone_model, resolve_lesion_model
from wbbs_lguq.integrations.nnunet_wbbs import (
    WBBSLesionAdapter,
    get_wbbs_model_spec,
    load_wbbs_nnunet_model,
    prepare_wbbs_pair,
)
from wbbs_lguq.paths import NNUNET_RAW

NNUNET_RAW_ROOT = NNUNET_RAW
SEGFORMER_REPO = Path(r"repositories/experiments/code/segformer_multitask")

TRAINED_SEGFORMER_NAMES = ("segformer_single", "segformer_multihead", "segformer_multidecoder")
BONE_CAPABLE_SEGFORMER_NAMES = ("segformer_multihead", "segformer_multidecoder")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_NNUNET = _module_available("nnunetv2")
HAS_TRANSFORMERS = _module_available("transformers")


def _trained_segformer_available() -> bool:
    from wbbs_lguq.integrations.segformer_wbbs import get_segformer_model_spec

    return all(
        get_segformer_model_spec(name).config_path.is_file()
        and get_segformer_model_spec(name).checkpoint_path.is_file()
        for name in TRAINED_SEGFORMER_NAMES
    )


def _first_test_case(dataset_name: str) -> str:
    split_path = NNUNET_RAW_ROOT / dataset_name / "split_seed42.csv"
    for line in split_path.read_text(encoding="utf-8").splitlines()[1:]:
        _, case_id, split = line.strip().split(",")
        if split == "test":
            return case_id
    raise AssertionError("No test-split case found.")


class BackendDispatchGuardTests(unittest.TestCase):
    """Argument validation that reaches no model file, so it runs in every environment."""

    def test_unknown_backend_raises(self) -> None:
        for resolve, kwargs in (
            (resolve_lesion_model, {"lesion_target": "malignant"}),
            (resolve_bone_model, {"bone_label": 1}),
        ):
            with self.subTest(resolve=resolve.__name__):
                with self.assertRaises(ValueError):
                    resolve("not_a_backend", "nnunet_multihead", view="anterior", device=torch.device("cpu"), **kwargs)

    def test_bone_request_for_lesion_only_model_raises_before_loading(self) -> None:
        for backend, model_name in (
            ("nnunet", "nnunet_single"),
            ("nnunet", "nnunetcbam_single"),
            ("segformer", "segformer_single"),
        ):
            with self.subTest(backend=backend, model=model_name):
                with self.assertRaises(ValueError) as caught:
                    resolve_bone_model(backend, model_name, view="anterior", bone_label=1, device=torch.device("cpu"))
                message = str(caught.exception)
                self.assertIn("no bone head", message)
                self.assertIn(model_name, message)


@unittest.skipUnless(HAS_NNUNET, "nnunetv2 is not importable in this environment")
@unittest.skipUnless(NNUNET_RAW_ROOT.is_dir(), "nnU-Net raw dataset root is unavailable")
class ResolveNnunetLesionModelTests(unittest.TestCase):
    def test_matches_direct_construction_on_one_real_case(self) -> None:
        device = torch.device("cpu")
        spec = get_wbbs_model_spec("nnunet_multihead")
        case_id = _first_test_case(spec.dataset_name)
        dataset_root = NNUNET_RAW_ROOT / spec.dataset_name
        anterior_path = dataset_root / "imagesTr" / f"{case_id}_0000.png"
        posterior_path = dataset_root / "imagesTr" / f"{case_id}_0001.png"

        resolved = resolve_lesion_model("nnunet", "nnunet_multihead", view="anterior", lesion_target="malignant", device=device)
        with torch.no_grad():
            image_via_backend = resolved.prepare(anterior_path, posterior_path)
            logits_via_backend = resolved.adapter.forward(image_via_backend)

        direct_model = load_wbbs_nnunet_model(spec, device=device)
        direct_model.eval()
        direct_adapter = WBBSLesionAdapter(direct_model, view="anterior", lesion_target="malignant")
        from PIL import Image
        import numpy as np

        def read_grayscale(path: Path) -> torch.Tensor:
            with Image.open(path) as image:
                return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())

        with torch.no_grad():
            prepared = prepare_wbbs_pair(read_grayscale(anterior_path), read_grayscale(posterior_path)).to(device)
            direct_adapter.crop_hw = prepared.original_hw
            logits_direct = direct_adapter.forward(prepared.image)

        self.assertTrue(torch.allclose(logits_via_backend, logits_direct))
        self.assertEqual(resolved.adapter.crop_hw, direct_adapter.crop_hw)


def _build_segformer_config_and_model(task_mode: str):
    repository_text = str(SEGFORMER_REPO)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    from src.configs import ConfigHandler
    from src.train import build_model_from_config

    config = ConfigHandler.default()
    config = replace(
        config,
        model=replace(config.model, variant="mit_b0", task_mode=task_mode, num_classes=3, task_a_classes=3, task_b_classes=13),
        data=replace(config.data, image_size=(32, 32), paired_views=True, normalize_mean=(0.5, 0.5, 0.5), normalize_std=(0.5, 0.5, 0.5)),
    )
    model = build_model_from_config(config.model)
    return config, model


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not importable in this environment")
@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
@unittest.skipUnless(NNUNET_RAW_ROOT.is_dir(), "a real image pair is needed to exercise the prepare() closure")
class ResolveSegformerLesionModelTests(unittest.TestCase):
    """Exercise resolve_lesion_model's SegFormer path against a freshly constructed, untrained
    model saved through the exact same code path load_wbbs_segformer_model uses, at a small image
    size, with prepare() fed a real anterior/posterior image pair so the whole pipeline
    (config-driven resize/normalize, width concatenation, adapter split) runs end to end. The real
    trained checkpoints are covered by ResolveTrainedSegformerLesionModelTests below."""

    def setUp(self) -> None:
        self._rng_state = torch.random.get_rng_state()
        torch.manual_seed(0)
        self.addCleanup(torch.random.set_rng_state, self._rng_state)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="backend_segformer_test_"))
        self.addCleanup(shutil.rmtree, self._tmp_dir, ignore_errors=True)

    def test_prepare_and_forward_run_end_to_end_on_real_images(self) -> None:
        config, model = _build_segformer_config_and_model("dual_head")
        from src.configs import ConfigHandler

        output_dir = self._tmp_dir / "dual_head_smoke"
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        ConfigHandler.to_json(config, output_dir / "dual_head_smoke_config.json")
        torch.save({"model_state_dict": model.state_dict()}, checkpoint_dir / "best.pt")

        from wbbs_lguq.integrations.segformer_wbbs import SegFormerModelSpec

        spec = SegFormerModelSpec(name="dual_head_smoke", task_mode="dual_head", output_dir=output_dir, run_name="dual_head_smoke")

        def fake_get_spec(model_name, weights_root=None):
            return spec

        import wbbs_lguq.integrations.segformer_wbbs as segformer_module

        real_get_spec = segformer_module.get_segformer_model_spec
        segformer_module.get_segformer_model_spec = fake_get_spec
        self.addCleanup(setattr, segformer_module, "get_segformer_model_spec", real_get_spec)

        dataset_root = NNUNET_RAW_ROOT / "Dataset260_BS80KLesionBoneMT"
        case_id = _first_test_case("Dataset260_BS80KLesionBoneMT")
        anterior_path = dataset_root / "imagesTr" / f"{case_id}_0000.png"
        posterior_path = dataset_root / "imagesTr" / f"{case_id}_0001.png"

        resolved = resolve_lesion_model(
            "segformer", "dual_head_smoke", view="anterior", lesion_target="malignant", device=torch.device("cpu")
        )
        with torch.no_grad():
            image = resolved.prepare(anterior_path, posterior_path)
            # prepare() returns the full concatenated pair, matching config.data.image_size;
            # the adapter is what slices to one view's half-width, on its output logits.
            self.assertEqual(tuple(image.shape), (1, 3, 32, 32))
            logits = resolved.adapter.forward(image)
            self.assertEqual(tuple(logits.shape), (1, 3, 32, 16))


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not importable in this environment")
@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
@unittest.skipUnless(NNUNET_RAW_ROOT.is_dir(), "a real image pair is needed to exercise the prepare() closure")
@unittest.skipUnless(_trained_segformer_available(), "trained SegFormer checkpoints are unavailable")
class ResolveTrainedSegformerLesionModelTests(unittest.TestCase):
    """Dispatch all three real trained SegFormer checkpoints on a real WBBS image pair.

    Unlike the synthetic case above, this runs at the models' real training resolution
    (1024 x 512 for the concatenated pair, 1024 x 256 per view), so a config-driven resize or
    view-split mistake shows up as a wrong shape rather than passing at a toy size.
    """

    DATASET_NAME = "Dataset260_BS80KLesionBoneMT"

    def _pair(self) -> tuple[Path, Path]:
        dataset_root = NNUNET_RAW_ROOT / self.DATASET_NAME
        case_id = _first_test_case(self.DATASET_NAME)
        return (
            dataset_root / "imagesTr" / f"{case_id}_0000.png",
            dataset_root / "imagesTr" / f"{case_id}_0001.png",
        )

    def test_resolves_and_forwards_both_trained_models(self) -> None:
        anterior_path, posterior_path = self._pair()
        for model_name in TRAINED_SEGFORMER_NAMES:
            for view in ("anterior", "posterior"):
                with self.subTest(model=model_name, view=view):
                    resolved = resolve_lesion_model(
                        "segformer", model_name, view=view, lesion_target="malignant", device=torch.device("cpu")
                    )
                    self.assertEqual(resolved.backend, "segformer")
                    with torch.no_grad():
                        image = resolved.prepare(anterior_path, posterior_path)
                        self.assertEqual(tuple(image.shape), (1, 3, 1024, 512))
                        logits = resolved.adapter.forward(image)
                        self.assertEqual(tuple(logits.shape), (1, 3, 1024, 256))
                        probabilities = resolved.adapter.probabilities(logits)
                    self.assertTrue(torch.allclose(probabilities.sum(dim=1), torch.ones(1, 1024, 256), atol=1e-5))

    def test_dispatched_model_matches_direct_construction(self) -> None:
        from wbbs_lguq.integrations.segformer_wbbs import (
            WBBSSegFormerLesionAdapter,
            get_segformer_model_spec,
            load_wbbs_segformer_model,
        )

        anterior_path, posterior_path = self._pair()
        resolved = resolve_lesion_model(
            "segformer", "segformer_multihead", view="anterior", lesion_target="malignant", device=torch.device("cpu")
        )
        with torch.no_grad():
            logits_via_backend = resolved.adapter.forward(resolved.prepare(anterior_path, posterior_path))

        spec = get_segformer_model_spec("segformer_multihead")
        direct_model = load_wbbs_segformer_model(spec, repository_root=SEGFORMER_REPO, device=torch.device("cpu"))
        direct_model.eval()
        direct_adapter = WBBSSegFormerLesionAdapter(
            direct_model, task_mode=spec.task_mode, view="anterior", lesion_target="malignant"
        )
        with torch.no_grad():
            logits_direct = direct_adapter.forward(resolved.prepare(anterior_path, posterior_path))

        self.assertTrue(torch.allclose(logits_via_backend, logits_direct))

    def test_unknown_segformer_model_name_raises(self) -> None:
        with self.assertRaises(KeyError):
            resolve_lesion_model(
                "segformer", "not_a_model", view="anterior", lesion_target="malignant", device=torch.device("cpu")
            )


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not importable in this environment")
@unittest.skipUnless(SEGFORMER_REPO.is_dir(), "repositories/segformer_multitask checkout is unavailable")
@unittest.skipUnless(NNUNET_RAW_ROOT.is_dir(), "a real image pair is needed to exercise the prepare() closure")
@unittest.skipUnless(_trained_segformer_available(), "trained SegFormer checkpoints are unavailable")
class ResolveTrainedSegformerBoneModelTests(unittest.TestCase):
    """Dispatch the bone head of both multi-task SegFormer runs on a real WBBS image pair."""

    DATASET_NAME = "Dataset260_BS80KLesionBoneMT"
    BONE_CLASS_COUNT = 13

    def _pair(self) -> tuple[Path, Path]:
        dataset_root = NNUNET_RAW_ROOT / self.DATASET_NAME
        case_id = _first_test_case(self.DATASET_NAME)
        return (
            dataset_root / "imagesTr" / f"{case_id}_0000.png",
            dataset_root / "imagesTr" / f"{case_id}_0001.png",
        )

    def test_keeps_all_bone_classes_and_splits_by_width(self) -> None:
        anterior_path, posterior_path = self._pair()
        for model_name in BONE_CAPABLE_SEGFORMER_NAMES:
            for view in ("anterior", "posterior"):
                with self.subTest(model=model_name, view=view):
                    resolved = resolve_bone_model(
                        "segformer", model_name, view=view, bone_label=4, device=torch.device("cpu")
                    )
                    with torch.no_grad():
                        image = resolved.prepare(anterior_path, posterior_path)
                        self.assertEqual(tuple(image.shape), (1, 3, 1024, 512))
                        logits = resolved.adapter.forward(image)
                        probabilities = resolved.adapter.probabilities(logits)
                    # All 13 classes survive: local gradient UQ scores connected components per bone class.
                    self.assertEqual(tuple(logits.shape), (1, self.BONE_CLASS_COUNT, 1024, 256))
                    self.assertEqual(resolved.adapter.positive_class_index, 4)
                    self.assertTrue(
                        torch.allclose(probabilities.sum(dim=1), torch.ones(1, 1024, 256), atol=1e-5)
                    )

    def test_views_are_distinct_and_not_swapped(self) -> None:
        """The width slice must line up with the same-named ground-truth view, not the other one."""

        import numpy as np
        from PIL import Image

        dataset_root = NNUNET_RAW_ROOT / self.DATASET_NAME
        case_id = _first_test_case(self.DATASET_NAME)
        anterior_path, posterior_path = self._pair()
        truth = {
            "anterior": np.asarray(Image.open(dataset_root / "labelsTr" / "bone" / f"{case_id}_0000.png").convert("L")),
            "posterior": np.asarray(Image.open(dataset_root / "labelsTr" / "bone" / f"{case_id}_0001.png").convert("L")),
        }

        for model_name in BONE_CAPABLE_SEGFORMER_NAMES:
            for view in ("anterior", "posterior"):
                other = "posterior" if view == "anterior" else "anterior"
                with self.subTest(model=model_name, view=view):
                    resolved = resolve_bone_model(
                        "segformer", model_name, view=view, bone_label=1, device=torch.device("cpu")
                    )
                    with torch.no_grad():
                        prediction = resolved.adapter.forward(
                            resolved.prepare(anterior_path, posterior_path)
                        ).argmax(dim=1)[0].numpy()
                    self.assertGreater(
                        float((prediction == truth[view]).mean()),
                        float((prediction == truth[other]).mean()),
                        f"{model_name}/{view}: width slice agrees more with the {other} ground truth",
                    )

    def test_bone_label_bounds_are_enforced(self) -> None:
        for bone_label in (0, 13, -1):
            with self.subTest(bone_label=bone_label):
                with self.assertRaises(ValueError):
                    resolve_bone_model(
                        "segformer", "segformer_multihead", view="anterior", bone_label=bone_label, device=torch.device("cpu")
                    )


if __name__ == "__main__":
    unittest.main()
