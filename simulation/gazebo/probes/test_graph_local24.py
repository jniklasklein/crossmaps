"""Deployment-free checks for E24 local reconstruction."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from graph_local24 import CAMERA_FLU, corrected, schedules


class LocalRebuild(unittest.TestCase):
    def setUp(self):
        body = np.repeat(np.eye(4)[None], 4, axis=0)
        body[:, :3, 3] = [[12, 4, 1], [22.2, 4, 1], [23.9, 4, 1], [23.9, 4, 1]]
        body[:, :3, :3] = Rotation.from_euler('z', [0., .2, 1., 2.]).as_matrix()
        self.body = body
        self.cam = body @ np.linalg.inv(CAMERA_FLU)
        self.stamps = [0, 1_000_000_000, 2_000_000_000, 53_000_000_000]

    def test_scales_body_not_camera(self):
        before = self.cam.copy()
        after = corrected(self.cam, .9)
        np.testing.assert_array_equal(self.cam, before)
        body = after @ CAMERA_FLU
        expect = self.body[:, :3, 3]*.9 + self.body[0, :3, 3]*.1
        np.testing.assert_allclose(body[:, :3, 3], expect, atol=1e-12)
        np.testing.assert_array_equal(after[:, :3, :3], before[:, :3, :3])
        np.testing.assert_array_equal(after[0], before[0])
        np.testing.assert_allclose(after[-1, :3, 3]-after[-2, :3, 3],
                                   before[-1, :3, 3]-before[-2, :3, 3], atol=1e-12)

    def test_noop(self):
        np.testing.assert_array_equal(corrected(self.cam, 1.), self.cam)

    def test_reject_invalid(self):
        for s in [.749, 1.251, np.nan]:
            with self.assertRaises(ValueError):
                corrected(self.cam, s)
        self.cam[2, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            corrected(self.cam, .9)

    def test_natural_resamples_preserving_time_threshold(self):
        record = dict(centres=[dict(index=i) for i in [0, 1, 3]])
        plans = schedules(record, self.stamps, self.cam, corrected(self.cam, .9))
        self.assertEqual(plans['fixed'], {0, 1, 3})
        self.assertEqual(plans['natural'], {0, 2, 3})
        record['centres'].pop()
        with self.assertRaises(ValueError):
            schedules(record, self.stamps, self.cam, corrected(self.cam, .9))


if __name__ == '__main__':
    unittest.main()
