"""Mirroring a paired-view image must keep each view in its own half.

The two backends pair anterior and posterior differently. nnU-Net stacks them in
the channel axis, so flipping the width axis mirrors both views in place. This
project's SegFormer models concatenate them along width, where the same flip
swaps the views instead: the mirrored posterior lands in the anterior half and
the adapter, which slices by width, then scores the wrong anatomy. That produced
below-chance test-time-augmentation scores on SegFormer.
"""

import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT / "src",):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from wbbs_lguq.evaluation.scoring_run import _augmentations, mirror_paired_views


class ChannelPairedTests(unittest.TestCase):
    """nnU-Net layout: views live in channels, width holds one view."""

    def test_width_flip_mirrors_every_channel(self):
        image = torch.arange(2 * 1 * 4, dtype=torch.float32).reshape(1, 2, 1, 4)
        mirrored = mirror_paired_views(image, views_along_width=False)
        self.assertTrue(torch.equal(mirrored, torch.flip(image, dims=[-1])))
        # Each channel is reversed independently and stays in its channel.
        self.assertTrue(torch.equal(mirrored[0, 0, 0], torch.tensor([3.0, 2.0, 1.0, 0.0])))
        self.assertTrue(torch.equal(mirrored[0, 1, 0], torch.tensor([7.0, 6.0, 5.0, 4.0])))

    def test_mirroring_twice_is_the_identity(self):
        image = torch.randn(1, 2, 3, 6)
        twice = mirror_paired_views(mirror_paired_views(image, False), False)
        self.assertTrue(torch.allclose(twice, image))


class WidthPairedTests(unittest.TestCase):
    """SegFormer layout: the two views are concatenated along width."""

    def setUp(self):
        # Left half is view A, right half is view B, values chosen so a swap is
        # unmistakable.
        self.image = torch.tensor([[[[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]]]])

    def test_each_view_is_mirrored_inside_its_own_half(self):
        mirrored = mirror_paired_views(self.image, views_along_width=True)
        self.assertTrue(
            torch.equal(mirrored, torch.tensor([[[[3.0, 2.0, 1.0, 30.0, 20.0, 10.0]]]]))
        )

    def test_naive_width_flip_would_swap_the_views(self):
        naive = torch.flip(self.image, dims=[-1])
        self.assertTrue(torch.equal(naive, torch.tensor([[[[30.0, 20.0, 10.0, 3.0, 2.0, 1.0]]]])))
        # The left half of the naive flip holds view B, which is the defect.
        self.assertTrue(torch.equal(naive[..., :3], torch.tensor([[[[30.0, 20.0, 10.0]]]])))
        self.assertFalse(torch.equal(naive[..., :3], mirror_paired_views(self.image, True)[..., :3]))

    def test_left_half_stays_derived_from_the_left_half(self):
        mirrored = mirror_paired_views(self.image, views_along_width=True)
        self.assertEqual(set(mirrored[..., :3].flatten().tolist()), {1.0, 2.0, 3.0})
        self.assertEqual(set(mirrored[..., 3:].flatten().tolist()), {10.0, 20.0, 30.0})

    def test_mirroring_twice_is_the_identity(self):
        image = torch.randn(1, 3, 4, 8)
        twice = mirror_paired_views(mirror_paired_views(image, True), True)
        self.assertTrue(torch.allclose(twice, image))

    def test_odd_width_is_rejected(self):
        with self.assertRaises(ValueError):
            mirror_paired_views(torch.zeros(1, 1, 1, 5), views_along_width=True)


class AugmentationTests(unittest.TestCase):
    def test_mirrored_samples_use_the_layout_aware_mirror(self):
        image = torch.tensor([[[[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]]]])
        generator = torch.Generator().manual_seed(0)
        samples = _augmentations(image, 2, generator, views_along_width=True)
        self.assertEqual(len(samples), 2)
        self.assertFalse(samples[0][1])
        self.assertTrue(samples[1][1])
        self.assertTrue(
            torch.equal(samples[1][0], torch.tensor([[[[3.0, 2.0, 1.0, 30.0, 20.0, 10.0]]]]))
        )

    def test_first_sample_is_always_the_clean_image(self):
        image = torch.randn(1, 3, 4, 8)
        samples = _augmentations(image, 6, torch.Generator().manual_seed(0), views_along_width=True)
        self.assertTrue(torch.equal(samples[0][0], image))
        self.assertFalse(samples[0][1])

    def test_alternating_samples_are_mirrored(self):
        image = torch.randn(1, 3, 4, 8)
        samples = _augmentations(image, 8, torch.Generator().manual_seed(0), views_along_width=True)
        self.assertEqual([flag for _, flag in samples], [False, True, False, True, False, True, False, True])

    def test_noise_is_applied_from_the_third_sample_onward(self):
        image = torch.randn(1, 3, 4, 8)
        samples = _augmentations(image, 4, torch.Generator().manual_seed(0), views_along_width=False)
        # Sample 1 is a pure mirror, so it must equal the mirror exactly.
        self.assertTrue(torch.allclose(samples[1][0], torch.flip(image, dims=[-1])))
        # Samples 2 and 3 carry noise and must not.
        self.assertFalse(torch.allclose(samples[2][0], image))
        self.assertFalse(torch.allclose(samples[3][0], torch.flip(image, dims=[-1])))


if __name__ == "__main__":
    unittest.main()
