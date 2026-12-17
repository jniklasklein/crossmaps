"""Outdoor adapter invariants without access to the private replay data."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from full_data import file_hash
from paired_prepare import CAMERA_FLU
import scene_outdoor27 as adapter


class Outdoor(unittest.TestCase):
    def test_pixel_claims_require_depth_and_are_unique(self):
        x, y = np.indices((4, 4))
        p = np.c_[x.ravel(), y.ravel(), np.ones(x.size)]
        depth = np.ones((5, 5))
        depth[1, 1] = .3  # occluded
        depth[2, 2] = 4.  # free
        depth[3, 3] = 0.  # missing
        groups = [p*1.03, p, -p, p+20]
        result = adapter._visible(groups, np.eye(4), np.eye(3), depth)
        self.assertEqual(list(result), [1])
        self.assertEqual(result[1].shape, (13, 3))
        self.assertEqual(len(np.unique(result[1], axis=0)), 13)

    def test_unreleased_clips_do_not_contribute(self):
        x, y = np.indices((4, 4))
        p = np.c_[x.ravel(), y.ravel(), np.ones(x.size)]
        c = dict(camera=np.eye(4), K=np.eye(3), index=4)
        part = dict(owners=[(0, 0)], support=[(1, 4)])
        ids = [[(1, 0), (4, 0)]]
        codes = np.eye(3, 768)
        args = (c, np.ones((5, 5)), part, ids, {(1, 0):0, (4, 0):1, (5, 0):2},
                [p, p, p], codes)
        patch_a, = adapter._surfaces(*args)
        self.assertGreater(patch_a['clip'][0], 0.)
        self.assertGreater(patch_a['clip'][1], 0.)
        codes[2, :] = 50.
        patch_b, = adapter._surfaces(*args)
        np.testing.assert_array_equal(patch_a['clip'], patch_b['clip'])
        part['support'][0] = (1, 4, 5)
        ids[0].append((5, 0))
        with self.assertRaisesRegex(ValueError, 'Unreleased'):
            adapter._surfaces(*args)

    def test_extrinsic_round_trip_and_missing_reference(self):
        with patch.dict(os.environ, CROSSMAPS_OUTDOOR_LABELS='unused'), patch(
                'kimera_score.reference',
                return_value=SimpleNamespace(at=lambda t:np.eye(4) if not t else None)):
            result = adapter.reference('outdoor', [
                dict(id=str(i), robot_id=adapter.ORDER[0], stamp_ns=i) for i in [0, 1]],
                dict(adapter=file_hash(Path(adapter.__file__))))
        self.assertEqual(list(result), ['0'])
        np.testing.assert_allclose(result['0'] @ CAMERA_FLU, np.eye(4), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
