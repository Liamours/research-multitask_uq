import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.postprocess.cleanup import clean_lesion_prediction_folder, remove_small_components


class RemoveSmallComponentsTests(unittest.TestCase):
    def test_drops_components_below_the_threshold(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[1:4, 1:4] = 1  # 9 px, kept
        mask[7, 7] = 1  # 1 px, dropped
        cleaned = remove_small_components(mask, min_pixels=5)
        self.assertEqual(int(cleaned.sum()), 9)
        self.assertTrue((cleaned[1:4, 1:4] == 1).all())
        self.assertEqual(cleaned[7, 7], 0)

    def test_keeps_every_component_at_or_above_the_threshold(self) -> None:
        """Multiple real, separate lesions must all survive - not just the largest one."""
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0:2, 0:2] = 2  # 4 px
        mask[5:9, 5:9] = 2  # 16 px
        cleaned = remove_small_components(mask, min_pixels=4)
        self.assertEqual(int((cleaned == 2).sum()), 20)

    def test_min_pixels_at_or_below_one_is_a_no_op(self) -> None:
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[2, 2] = 1
        self.assertTrue(np.array_equal(remove_small_components(mask, min_pixels=1), mask))
        self.assertTrue(np.array_equal(remove_small_components(mask, min_pixels=0), mask))

    def test_does_not_mutate_the_input(self) -> None:
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[0, 0] = 1
        original = mask.copy()
        remove_small_components(mask, min_pixels=5)
        self.assertTrue(np.array_equal(mask, original))

    def test_target_labels_restricts_which_labels_are_cleaned(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0, 0] = 1  # 1 px, label 1
        mask[5, 5] = 2  # 1 px, label 2
        cleaned = remove_small_components(mask, min_pixels=2, target_labels=[2])
        self.assertEqual(cleaned[0, 0], 1)  # label 1 untouched
        self.assertEqual(cleaned[5, 5], 0)  # label 2 cleaned

    def test_diagonal_pixels_are_not_connected(self) -> None:
        """4-connectivity, matching the flood fill's N/S/E/W neighbor check."""
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1, 1] = 1
        mask[2, 2] = 1
        cleaned = remove_small_components(mask, min_pixels=2)
        self.assertEqual(int(cleaned.sum()), 0)


class CleanLesionPredictionFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.source = self.root / "source"
        self.destination = self.root / "destination"

    def _write(self, view: str, case_id: str, mask: np.ndarray) -> None:
        directory = self.source / view
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8), mode="L").save(directory / f"{case_id}.png")

    def test_applies_each_labels_own_threshold(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0, 0] = 1          # benign, 1 px
        mask[5:8, 5:8] = 2      # malignant, 9 px
        self._write("anterior", "c1", mask)
        written = clean_lesion_prediction_folder(
            self.source, self.destination, thresholds={("anterior", 1): 2, ("anterior", 2): 2})
        self.assertEqual(1, written)
        cleaned = np.asarray(Image.open(self.destination / "anterior" / "c1.png"))
        self.assertEqual(0, cleaned[0, 0])             # benign speck removed
        self.assertTrue((cleaned[5:8, 5:8] == 2).all())  # malignant block kept

    def test_a_missing_threshold_leaves_that_label_untouched_not_zeroed(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0, 0] = 1  # benign, 1 px - no threshold supplied for it below
        self._write("anterior", "c1", mask)
        clean_lesion_prediction_folder(self.source, self.destination, thresholds={})
        cleaned = np.asarray(Image.open(self.destination / "anterior" / "c1.png"))
        self.assertEqual(1, cleaned[0, 0])

    def test_preserves_the_view_case_id_layout_and_counts_files(self) -> None:
        self._write("anterior", "c1", np.zeros((4, 4), dtype=np.uint8))
        self._write("posterior", "c1", np.zeros((4, 4), dtype=np.uint8))
        self._write("posterior", "c2", np.zeros((4, 4), dtype=np.uint8))
        written = clean_lesion_prediction_folder(self.source, self.destination, thresholds={})
        self.assertEqual(3, written)
        self.assertTrue((self.destination / "anterior" / "c1.png").is_file())
        self.assertTrue((self.destination / "posterior" / "c1.png").is_file())
        self.assertTrue((self.destination / "posterior" / "c2.png").is_file())


if __name__ == "__main__":
    unittest.main()
