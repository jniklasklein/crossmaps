import unittest
from segment_overlay import mask_consensus_ids, measured_segment_display
import numpy as np
from segment_overlay import dense_display_ids, id_color, render_overlay


class OverlayTests(unittest.TestCase):
    def test_mask_fill_preserves_seeds_and_multiple_owners(self):
        seeds = np.zeros((12, 16), dtype=np.int32)
        seeds[6, 3], seeds[6, 12] = 101, 202
        before = seeds.copy()
        mask = np.ones_like(seeds, dtype=bool)
        dense = dense_display_ids(seeds, [mask], radius=0)
        np.testing.assert_array_equal(seeds, before)
        self.assertEqual(set(np.unique(dense)), {101, 202})
        self.assertEqual(dense[6, 3], 101)
        self.assertEqual(dense[6, 12], 202)

    def test_small_mask_boundaries_win_without_leaking(self):
        seeds = np.zeros((12, 16), dtype=np.int32)
        seeds[6, 3], seeds[6, 12] = 1, 2
        small = np.zeros_like(seeds, dtype=bool)
        small[:, :5] = True
        large = np.ones_like(seeds, dtype=bool)
        dense = dense_display_ids(seeds, [large, small], radius=0)
        self.assertTrue(np.all(dense[small] == 1))
        self.assertTrue(np.all(small[:, :5]))

    def test_no_masks_only_expand_current_seeds_locally(self):
        seeds = np.zeros((30, 30), dtype=np.int32)
        seeds[15, 15] = 1
        dense = dense_display_ids(seeds, [], radius=3)
        self.assertEqual(dense[15, 18], 1)
        self.assertEqual(dense[15, 20], 0)
        self.assertEqual(dense[0, 0], 0)

    def test_unseeded_small_mask_is_not_colored_by_parent_or_dilation(self):
        seeds = np.zeros((12, 16), dtype=np.int32)
        seeds[6, 5] = 1
        small = np.zeros_like(seeds, dtype=bool)
        small[:, :5] = True
        large = np.ones_like(seeds, dtype=bool)
        dense = dense_display_ids(seeds, [large, small], radius=4)
        self.assertTrue(np.all(dense[small] == 0))
        self.assertTrue(np.all(dense[~small] == 1))

    def test_unseeded_mask_is_gray_not_invented_id(self):
        seeds = np.zeros((10, 10), dtype=np.int32)
        mask = np.ones_like(seeds, dtype=bool)
        dense = dense_display_ids(seeds, [mask])
        self.assertFalse(np.any(dense))
        out = render_overlay(dense, [mask], None, id_color)
        self.assertTrue(np.all(out == out[:, :, :1]))
        self.assertGreater(int(out[0, 0, 0]), 100)

    def test_palette_and_default_blending_are_bright_on_black(self):
        ids = np.arange(1, 101).reshape(10, 10)
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        out = render_overlay(ids, [], rgb, id_color)
        self.assertTrue(np.all(out.max(axis=2) >= 198))
        self.assertTrue(np.all(rgb == 0))


def test_missing_boundary_cannot_transfer_a_neighbor_to_the_dominant_segment():
    shape=(48,48)
    left=np.zeros(shape,bool);left[:,:24]=True
    right=~left;full=np.ones(shape,bool)
    seeds=np.zeros(shape,np.int32)
    seeds[2::4,2:24:4]=11;seeds[2::4,26::4]=22
    split=[dict(mask=i,display_owner=s,segments=[s],reason='depth_consensus') for i,s in enumerate((11,22))]
    merged=[dict(mask=0,display_owner=11,segments=[11,22],reason='multiple_supported_owners',display_provisional=True)]
    previous,_=mask_consensus_ids(shape,[left,right],split,dominant=True)
    old,_=mask_consensus_ids(shape,[full],merged,dominant=True)
    new,unknown=measured_segment_display(shape,[full],merged,seeds,2)
    assert np.count_nonzero((old!=previous)&(seeds>0))==72
    assert np.array_equal(new[seeds>0],seeds[seeds>0])
    assert (unknown==(new==0)).all()
    # An unowned inner silhouette never borrows its enclosing surface.
    child=np.zeros(shape,bool);child[14:26,14:26]=True
    actual,_=measured_segment_display(shape,[full,child],merged,seeds,2)
    assert np.array_equal(actual[child],seeds[child])


def test_raw_observations_win_over_pure_mask_guess_but_retired_seeds_are_hidden():
    shape=(8,8);mask=np.ones(shape,bool);seeds=np.zeros(shape,np.int32);seeds[1,2]=3;seeds[6,7]=4
    raw=[dict(mask=0,display_owner=1,segments=[1],reason='depth_consensus')]
    out,_=measured_segment_display(shape,[mask],raw,seeds,0,map_id=lambda s:None if s==4 else s)
    assert out[1,2]==3 and out[6,7]==1 and out[0,0]==1


if __name__ == '__main__':
    unittest.main()
