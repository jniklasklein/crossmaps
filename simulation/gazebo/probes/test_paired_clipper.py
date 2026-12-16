import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from paired_clipper import METHODS, _fit, solve


class ClipperTests(unittest.TestCase):
    def setUp(self):
        self.src = 10 * np.random.default_rng(42).normal(size=(12, 3))

    def test_bad_centres_and_modes(self):
        with self.assertRaises(ValueError):
            solve(self.src, self.src, 'roman')
        with self.assertRaises(ValueError):
            solve(self.src, self.src[:, :2])
        with self.assertRaises(ValueError):
            solve(self.src, self.src * np.nan)

    def test_too_few_centres(self):
        for n in range(3):
            pose, pairs = solve(self.src[:n], self.src)
            self.assertIsNone(pose)
            self.assertEqual(pairs.shape, (0, 2))

    def test_remove_roll_pitch_preserves_3d_fitted_translation(self):
        rotation = Rotation.from_euler('ZYX', [.6, .2, -.1]).as_matrix()
        dst = self.src @ rotation.T + [4., 1., -3.]
        estimated = _fit(dst, self.src)
        np.testing.assert_allclose(estimated[:3, 3], [4., 1., -3.], atol=1e-10)
        np.testing.assert_allclose(estimated[:3, :3], Rotation.from_euler('z', .6).as_matrix(),
                                   atol=1e-10)

    def test_upside_down_rejected(self):
        self.assertIsNone(_fit(self.src * [1, -1, -1], self.src))

    @unittest.skipUnless(importlib.util.find_spec('clipperpy'), 'requires MIT CLIPPER')
    def test_real_solver_source_to_target_permutation_and_seed(self):
        rotation = Rotation.from_euler('z', 1.).as_matrix()
        permutation = np.arange(len(self.src))[::-1]
        dst = self.src[permutation] @ rotation.T + [1., 2., 3.]
        for method in METHODS:
            with self.subTest(method=method):
                T, pairs = solve(dst, self.src, method)
                self.assertEqual(len(pairs), len(dst))
                np.testing.assert_array_equal(permutation[pairs[:, 0]], pairs[:, 1])
                np.testing.assert_allclose(T[:3, :3], rotation, atol=1e-10)
                np.testing.assert_allclose(T[:3, 3], [1., 2., 3.], atol=1e-10)
                repeat, matches = solve(dst, self.src, method)
                np.testing.assert_array_equal(matches, pairs)
                np.testing.assert_allclose(repeat, T)

    @unittest.skipUnless(importlib.util.find_spec('clipperpy'), 'requires MIT CLIPPER')
    def test_no_consistent_pairs(self):
        for method in METHODS:
            self.assertIsNone(solve(self.src, np.zeros_like(self.src), method)[0])
