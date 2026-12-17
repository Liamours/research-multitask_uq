"""Tests for the shared location, model-registry, and record-reading modules.

These three replaced code that had been copied across scripts: 112 hardcoded absolute paths, three
separate model name lists, and three separate readers of the same record files.
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from wbbs_lguq import paths, registry
from wbbs_lguq.viz import records


class WorkspaceResolutionTests(unittest.TestCase):
    def test_default_workspace_holds_the_repository_markers(self):
        for marker in paths._WORKSPACE_MARKERS:
            self.assertTrue((paths.WORKSPACE / marker).exists(),
                            f"{marker} missing from the resolved workspace {paths.WORKSPACE}")

    def test_roots_are_all_inside_the_workspace_except_the_external_data(self):
        internal = [paths.WEIGHTS, paths.ANALYSES, paths.INFERENCES, paths.LOGS, paths.CONTEXT,
                    paths.DRAFT, paths.REPO, paths.FIGURES, paths.WBBS_FILTERING, paths.EVALUATIONS,
                    paths.VISUALIZATIONS]
        for root in internal:
            self.assertEqual(paths.WORKSPACE, root.parents[len(root.parents)
                                                           - len(paths.WORKSPACE.parents) - 1])

    def test_no_internal_root_is_missing(self):
        self.assertEqual([], paths.verify())

    def test_override_rejects_a_directory_without_the_markers(self):
        with TemporaryDirectory() as empty:
            with mock.patch.dict(os.environ, {"WBBS_WORKSPACE": empty}):
                with self.assertRaises(RuntimeError) as raised:
                    paths._resolve_workspace()
        self.assertIn("missing", str(raised.exception))

    def test_override_is_honoured_when_the_markers_are_present(self):
        with TemporaryDirectory() as stand_in:
            root = Path(stand_in)
            (root / "CLAUDE.md").write_text("", encoding="utf-8")
            (root / "repo").mkdir()
            with mock.patch.dict(os.environ, {"WBBS_WORKSPACE": stand_in}):
                self.assertEqual(root.resolve(), paths._resolve_workspace())


class RegistryTests(unittest.TestCase):
    def test_holds_the_nine_trained_models(self):
        # 18 entries: nnunet_late/segformer_late/nnunet_early/segformer_early are aliases for
        # already-registered checkpoints; nnunet_earlymid/nnunet_mid/segformer_mid/nnunetcbam_earlymid/
        # nnunetcbam_mid are genuinely new checkpoints (no older name to alias). Added for the
        # late/early/earlymid/mid fission-point naming (2026-08-29, extended 2026-09-02/2026-09-10 as
        # each model's training finished).
        self.assertEqual(18, len(registry.MODELS))
        self.assertEqual(12, len(list(registry.by_backend("nnunet"))))
        self.assertEqual(6, len(list(registry.by_backend("segformer"))))

    def test_a_bare_name_is_ambiguous_across_backends_but_a_slug_is_not(self):
        # Both backends carry a single-task model, which is why nothing keys on the name alone.
        single_task = list(registry.by_architecture("single-task"))
        self.assertEqual(3, len(single_task))
        self.assertEqual(len(single_task), len({entry.slug for entry in single_task}))
        self.assertEqual("segformer_single", registry.get("segformer", "segformer_single").slug)
        self.assertEqual("nnunet_single", registry.get("nnunet", "nnunet_single").slug)

    def test_every_slug_is_unique(self):
        self.assertEqual(len(registry.MODELS), len({entry.slug for entry in registry.MODELS}))

    def test_unknown_model_names_the_known_ones(self):
        with self.assertRaises(KeyError) as raised:
            registry.get("nnunet", "a9_invented")
        self.assertIn("nnunet_single", str(raised.exception))

    def test_only_the_bone_capable_models_declare_a_bone_head(self):
        without = {entry.name for entry in registry.MODELS if not entry.has_bone_head}
        self.assertEqual({"nnunet_single", "nnunetcbam_single", "segformer_single"}, without)

    def test_matches_the_figure_style_prose_names(self):
        # figure_style imports matplotlib, which the SegFormer environment does not carry. Skip
        # rather than error there, matching how the other cross-environment tests behave.
        try:
            from wbbs_lguq.viz.figure_style import PROSE_NAMES
        except ModuleNotFoundError as missing:
            self.skipTest(f"figure_style needs {missing.name}, absent in this environment")
        self.assertEqual({entry.key: entry.prose for entry in registry.MODELS}, dict(PROSE_NAMES))


class RecordReadingTests(unittest.TestCase):
    """Reads a synthetic record tree, so the test does not depend on run output being present."""

    def setUp(self):
        self._temporary = TemporaryDirectory()
        root = Path(self._temporary.name)
        self.addCleanup(self._temporary.cleanup)
        patch = mock.patch.object(records, "WBBS_FILTERING", root)
        patch.start()
        self.addCleanup(patch.stop)
        self.root = root

    def _write(self, split: str, regions: list[dict]) -> None:
        directory = self.root / "model_x" / "methods" / split / "anterior" / "malignant"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "records.jsonl").write_text(
            json.dumps({"case_id": "c1", "regions": regions}) + "\n", encoding="utf-8")

    @staticmethod
    def _region(score: float, overlap: int, area: int = 10) -> dict:
        return {"lguq": score, "mean_feature": [0.1, 0.2], "area": area,
                "ground_truth_overlap_pixels": overlap}

    def test_missing_file_returns_none(self):
        self.assertIsNone(records.load_regions("model_x", "test", "anterior", "malignant"))

    def test_regions_without_a_score_or_feature_are_skipped(self):
        self._write("test", [self._region(1.0, 5), {"lguq": 2.0}, {"mean_feature": [0.0, 0.0]}])
        loaded = records.load_regions("model_x", "test", "anterior", "malignant")
        self.assertEqual(1, loaded["scores"].size)

    def test_a_file_with_no_scorable_region_returns_none_like_a_missing_file(self):
        self._write("test", [{"lguq": 2.0}])
        self.assertIsNone(records.load_regions("model_x", "test", "anterior", "malignant"))

    def test_overlap_of_zero_pixels_is_a_false_positive(self):
        self._write("test", [self._region(1.0, 0), self._region(2.0, 3)])
        loaded = records.load_regions("model_x", "test", "anterior", "malignant")
        np.testing.assert_array_equal(np.array([False, True]), loaded["is_true_positive"])

    def test_areas_are_read_as_integers(self):
        self._write("test", [self._region(1.0, 1, area=42)])
        loaded = records.load_regions("model_x", "test", "anterior", "malignant")
        self.assertEqual(np.int64, loaded["areas"].dtype)
        self.assertEqual(42, loaded["areas"][0])

    def test_reference_percentile_uses_validation_true_positives_only(self):
        self._write("val", [self._region(float(s), 1) for s in range(1, 11)]
                    + [self._region(1000.0, 0)])
        self.assertAlmostEqual(float(np.percentile(np.arange(1.0, 11.0), 95)),
                               records.reference_p95("model_x", "anterior", "malignant"))

    def test_reference_percentile_is_none_below_the_minimum_region_count(self):
        self._write("val", [self._region(1.0, 1), self._region(2.0, 1)])
        self.assertIsNone(records.reference_p95("model_x", "anterior", "malignant"))

    def test_min_pixels_threshold_uses_the_smallest_validation_true_positive_area(self):
        self._write("val", [self._region(float(s), 1, area=a)
                            for s, a in enumerate([10, 3, 7, 20, 15])]
                    + [self._region(99.0, 0, area=1)])  # false positive, smaller than every TP
        self.assertEqual(3, records.fit_min_pixels_threshold("model_x", "anterior", "malignant"))

    def test_min_pixels_threshold_is_none_below_the_minimum_region_count(self):
        self._write("val", [self._region(1.0, 1, area=5), self._region(2.0, 1, area=8)])
        self.assertIsNone(records.fit_min_pixels_threshold("model_x", "anterior", "malignant"))

    def test_stored_percentile_reads_the_filtering_calibration_file(self):
        directory = self.root / "model_x" / "lguq" / "val" / "anterior" / "malignant"
        directory.mkdir(parents=True)
        (directory / "calibration.json").write_text(json.dumps({"reference_p95": 7.5}),
                                                    encoding="utf-8")
        self.assertEqual(7.5, records.stored_reference_p95("model_x", "anterior", "malignant"))

    def test_stored_percentile_raises_rather_than_returning_none(self):
        with self.assertRaises(FileNotFoundError):
            records.stored_reference_p95("model_x", "anterior", "malignant")


if __name__ == "__main__":
    unittest.main()
