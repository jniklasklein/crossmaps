import unittest
from unittest.mock import patch

import numpy as np

from s3e_resolution import coverage, full_resolution, paired
from test_s3e_stereo import calibrated


class ResolutionTests(unittest.TestCase):
    def test_depth_caps(self):
        samples = np.array([0., .14, 3., 8., 127.], np.float32)
        self.assertEqual(coverage(samples, 8), dict(valid=.8, in_range=.2))
        self.assertEqual(coverage(samples, None), dict(valid=.8, in_range=.6))

    def test_same_rays_and_disparity_scale(self):
        half = calibrated()
        k = np.array([[800., 0, 511.5], [0, 800., 255.5], [0, 0, 1.]])
        p = np.column_stack((k, [-360., 0., 0.]))
        with patch("s3e_resolution.Stereo", return_value=calibrated()), \
                patch("s3e_resolution.cv.FileStorage") as storage:
            storage.return_value.getNode.return_value.mat.side_effect = (
                k, np.zeros(5), k, np.zeros(5), np.eye(3), p)
            full = full_resolution("test.yaml")
        for a,b in zip(half.maps, full.maps):
            for m, n in zip(a,b):
                np.testing.assert_array_equal(m, n[::2,::2])
        self.assertEqual(full.matcher.getNumDisparities(), 2*half.disparities)
        self.assertEqual(full.bf, 2*half.bf)
        left = np.random.default_rng(42).integers(256, size=(512, 1024, 3), dtype=np.uint8)
        right = np.roll(left, -72, axis=1)
        _, depth, _ = full.compute(left, right)
        self.assertAlmostEqual(np.median(depth[depth>0]), 4., delta=.04)

    def test_same_pairs(self):
        old = [dict(pair=['a','b'], ok=True), dict(pair=['b','c'], ok=False, reason='miss')]
        now = {('a','b'):dict(ok=False, reason='miss'), ('b','c'):dict(ok=True)}
        delta = paired(old, now)
        self.assertEqual(delta['lost'], [('a','b')])
        self.assertEqual(delta['gained'], [('b','c')])
        with self.assertRaises(ValueError):
            paired(old[::-1], now)


if __name__ == '__main__':
    unittest.main()
