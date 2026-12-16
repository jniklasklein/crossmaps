import importlib.util
import itertools
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from full_roman import METHODS, prepare, shape, solve


BOX = np.array(list(itertools.product((-2., 2.), (-1., 1.), (-.5, .5))))


class RomanInputs(unittest.TestCase):
    def test_pca_and_oriented_volume(self):
        rotation = Rotation.from_euler('ZYX', [.6, .2, -.1]).as_matrix()
        for points in (BOX, BOX @ rotation.T + [4., 7., 8.]):
            np.testing.assert_allclose(shape(points), [.75, 3/16, 1/16, 8.])

    def test_filter_reports_missing_and_degenerate_evidence(self):
        obj = dict(centre=np.zeros(3), points=BOX, embedding=[4., 3.])
        a = prepare([dict(obj, points=BOX[:4]), dict(obj, points=BOX * [1, 0, 1]),
                     obj, dict(obj, shape=None), dict(obj, points=BOX * [.5, 1., 2.])])
        self.assertEqual(a.discarded, 4)
        self.assertEqual(a.reasons, dict(too_few_points=1, rank_deficient=1,
                                         missing_shape=1, degenerate_ratios=1))
        np.testing.assert_array_equal(a.indices, [2])
        np.testing.assert_allclose(a.features[0, 7:], [.8, .6])
        self.assertIs(prepare(a), a)
        pose, pairs = solve(a, a)
        self.assertIsNone(pose)
        self.assertEqual(pairs.shape, (0, 2))

    def test_wire_shape_equivalence(self):
        obj = dict(centre=np.zeros(3), points=BOX, embedding=[4., 3.])
        a = prepare([obj])
        b = prepare([dict(centre=obj['centre'], shape=shape(BOX), embedding=obj['embedding'])])
        np.testing.assert_allclose(a.features, b.features)

    def test_invalid_inputs(self):
        obj = dict(centre=np.zeros(3), points=BOX, embedding=[4., 3.])
        for malformed in (dict(centre=np.ones(4)), dict(points=BOX * np.nan),
                          dict(shape=[0., 1., 2., 3.]), dict(embedding=[0., 0.]),
                          dict(embedding=[1., 2., 3.])):
            with self.assertRaises(ValueError):
                prepare([obj, dict(obj, **malformed)])
        with self.assertRaises(ValueError):
            solve([obj]*3, [dict(obj, embedding=[1.])]*3)
        with self.assertRaises(ValueError):
            solve([], [], 'unknown')


@unittest.skipUnless(importlib.util.find_spec('clipperpy'), 'requires MIT CLIPPER')
class RomanNative(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        centres = 7 * rng.normal(size=(10, 3))
        self.rotation = Rotation.from_euler('z', 1.1).as_matrix()
        self.offset = np.array([4., 1., -3.])
        self.src = [dict(centre=c, points=BOX+c, embedding=v)
                    for c, v in zip(centres, np.eye(10, 768))]
        self.dst = [dict(centre=row['centre'] @ self.rotation.T + self.offset,
                         points=row['points'] @ self.rotation.T + self.offset,
                         embedding=row['embedding']) for row in reversed(self.src)]

    def test_permutation_original_indices_and_determinism(self):
        bad = dict(self.src[0], points=[])
        for method in METHODS:
            with self.subTest(method=method):
                a, b = [bad] + self.dst, self.src + [bad]
                pose, pairs = solve(a, b, method)
                self.assertEqual(len(pairs), 10)
                np.testing.assert_array_equal(pairs[:, 0], 10 - pairs[:, 1])
                np.testing.assert_allclose(pose[:3, :3], self.rotation, atol=1e-10)
                np.testing.assert_allclose(pose[:3, 3], self.offset, atol=1e-10)
                repeat, matches = solve(prepare(a), prepare(b), method)
                np.testing.assert_array_equal(matches, pairs)
                np.testing.assert_allclose(repeat, pose)

    def test_semantically_unrelated_objects_not_accepted(self):
        unrelated = [dict(obj, embedding=np.roll(obj['embedding'], 10)) for obj in self.src]
        for method in METHODS:
            pose, pairs = solve(self.dst, unrelated, method)
            self.assertIsNone(pose)
            self.assertEqual(pairs.shape, (0, 2))
