"""The SciPy-free labeller must be interchangeable with the reference implementation.

Region identifiers produced here index into records already stored by this
project, so both the count and the raster ordering of the identifiers have to
match ``connected_components_2d`` exactly, not merely partition the mask the
same way.
"""

import unittest
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wbbs_lguq.evaluation.labeling import label_components, label_components_tensor, region_slices
from wbbs_lguq.postprocess.regions import connected_components_2d


class LabelEquivalenceTests(unittest.TestCase):
    def assert_matches_reference(self, mask: torch.Tensor, connectivity: int) -> None:
        reference = connected_components_2d(mask, connectivity=connectivity)
        labels, count = label_components(mask, connectivity=connectivity)
        self.assertEqual(count, len(reference))
        self.assertEqual(int((labels > 0).sum()), int(mask.sum()))
        for region in reference:
            values = np.unique(labels[region.mask.numpy()])
            self.assertEqual(values.size, 1)
            self.assertEqual(int(values[0]), region.region_id)

    def test_matches_reference_on_random_masks(self):
        generator = torch.Generator().manual_seed(2026)
        for trial in range(40):
            for connectivity in (4, 8):
                density = 0.2 + 0.6 * (trial % 5) / 5.0
                mask = torch.rand((16, 12), generator=generator) < density
                with self.subTest(trial=trial, connectivity=connectivity):
                    self.assert_matches_reference(mask, connectivity)

    def test_matches_reference_on_sparse_masks(self):
        generator = torch.Generator().manual_seed(7)
        for trial in range(20):
            mask = torch.rand((64, 32), generator=generator) < 0.02
            with self.subTest(trial=trial):
                self.assert_matches_reference(mask, 8)

    def test_four_and_eight_connectivity_differ_on_a_diagonal(self):
        mask = torch.zeros((3, 3), dtype=torch.bool)
        mask[0, 0] = True
        mask[1, 1] = True
        self.assertEqual(label_components(mask, connectivity=8)[1], 1)
        self.assertEqual(label_components(mask, connectivity=4)[1], 2)

    def test_identifiers_follow_raster_order_of_first_pixel(self):
        mask = torch.zeros((4, 6), dtype=torch.bool)
        mask[0, 4] = True  # first in raster order
        mask[2, 0] = True
        mask[3, 3] = True
        labels, count = label_components(mask, connectivity=8)
        self.assertEqual(count, 3)
        self.assertEqual(int(labels[0, 4]), 1)
        self.assertEqual(int(labels[2, 0]), 2)
        self.assertEqual(int(labels[3, 3]), 3)

    def test_u_shape_merges_through_a_late_connection(self):
        # Two arms that only become one component at the bottom row, which
        # exercises the union-find merge rather than the first-touch label.
        mask = torch.zeros((4, 5), dtype=torch.bool)
        mask[0:4, 0] = True
        mask[0:4, 4] = True
        mask[3, 0:5] = True
        self.assert_matches_reference(mask, 8)
        self.assertEqual(label_components(mask, connectivity=8)[1], 1)

    def test_empty_mask_yields_no_components(self):
        labels, count = label_components(torch.zeros((5, 5), dtype=torch.bool))
        self.assertEqual(count, 0)
        self.assertEqual(int(labels.sum()), 0)

    def test_full_mask_is_one_component(self):
        self.assertEqual(label_components(torch.ones((6, 6), dtype=torch.bool))[1], 1)

    def test_accepts_numpy_and_tensor_input(self):
        mask = torch.zeros((3, 4), dtype=torch.bool)
        mask[1, 1:3] = True
        from_tensor, count_tensor = label_components(mask)
        from_numpy, count_numpy = label_components(mask.numpy())
        self.assertEqual(count_tensor, count_numpy)
        self.assertTrue(np.array_equal(from_tensor, from_numpy))
        tensor_labels, _ = label_components_tensor(mask)
        self.assertIsInstance(tensor_labels, torch.Tensor)

    def test_rejects_bad_rank_and_connectivity(self):
        with self.assertRaises(ValueError):
            label_components(torch.zeros((2, 2, 2), dtype=torch.bool))
        with self.assertRaises(ValueError):
            label_components(torch.zeros((2, 2), dtype=torch.bool), connectivity=6)

    def test_region_slices_select_each_component(self):
        mask = torch.zeros((3, 7), dtype=torch.bool)
        mask[1, 0:2] = True
        mask[1, 4:7] = True
        labels, count = label_components(mask)
        slices = region_slices(labels, count)
        self.assertEqual([int(selector.sum()) for selector in slices], [2, 3])


if __name__ == "__main__":
    unittest.main()
