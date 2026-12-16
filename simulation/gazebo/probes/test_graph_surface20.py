import unittest

import numpy as np

from graph_surface20 import Surface, assess, cells, decide, placements, rays


def cloud(xy, z0=0.):
    return np.c_[np.repeat(xy, 4, axis=0), np.tile([0., .1, .2, .3], len(xy)) + z0]


def surface(xy, clear=(), centres=(), z0=0.):
    return Surface(cloud(np.array(xy).reshape(-1, 2), z0),
                   np.array(clear).reshape(-1, 2), centres)


class TestSurface(unittest.TestCase):
    def test_ray_trimming_and_unknown(self):
        points = np.array([[1., 0, .1], [4., 0, -.1], [5., 0, 0],
                           [6., 0, .2], [7., 0, 1.], [8., 0, 1.]])
        xy, views = rays(points, np.zeros(6, int), np.zeros((1, 3)))
        np.testing.assert_array_equal(views, 0)
        self.assertAlmostEqual(xy[-1, 0], 3.3)  # third farthest 4 m; 60 cm trim
        obs = surface([], clear=xy)
        ids = cells(np.array([[2., 0], [3.8, 0], [30., 0], [-32., 0]]))
        np.testing.assert_array_equal(obs.conflict[ids], [True, False, False, False])
        np.testing.assert_array_equal(obs.hit[ids], False)
        with self.assertRaises(ValueError):
            rays(points, np.arange(6)[::-1], np.zeros((6, 3)))

    def test_buffer_omits_tracks_and_masks_free(self):
        xy = [[0., 0.], [8., 0.], [7., 0.]]
        obs = surface(xy, [[0., 0.]], [[0., 0.]])
        self.assertEqual(len(obs.xy), 2)
        self.assertFalse(obs.conflict[cells(np.array(xy))[0]])

    def test_unknown_sparse_and_ground(self):
        for obs in (surface([]), surface([[2., 2.]]), surface([[2., 2.]], z0=-.6)):
            result = assess(obs, obs, np.eye(4))
            self.assertFalse(result['flags'])
            np.testing.assert_array_equal(result['conflicts'], 0)

    def test_rotation_and_no_equal_height_requirement(self):
        xy = np.array([[-8, -9], [3, 5], [7, 7], [5, -12], [0, -8],
                       [9, 0], [-2, 1], [-7, -4], [-8, 8], [12, 4]]) + .1
        T = np.eye(4)
        T[:2, :2] = [[0., -1.], [1., 0.]]
        T[:2, 3] = [.8, -.4]
        target = surface(xy @ T[:2, :2].T + T[:2, 3], z0=.9)
        source = surface(xy)
        result = assess(target, source, T)
        self.assertTrue(result['flags'])
        self.assertEqual(result['score'], 10)
        self.assertFalse(assess(source, target, T)['flags'])
        self.assertTrue(assess(source, target, np.linalg.inv(T))['flags'])

    def test_many_hits_on_one_wall_not_enough(self):
        xy = np.c_[np.arange(-10., 10., .2), np.ones(100)]
        obs = surface(xy)
        result = assess(obs, obs, np.eye(4))
        self.assertFalse(result['flags'])
        self.assertAlmostEqual(result['score'], 20.)

    def test_rival_rotation_pivots_at_overlap_midpoint(self):
        T = np.eye(4)
        T[:2, 3] = [3., 6.]
        R, t = placements(T)
        point = -.5 * T[:2, 3]
        np.testing.assert_allclose(R[-4:] @ point + t[-4:], np.tile(-point, (4, 1)))

    def test_contrast_and_cleared_space_both_matter(self):
        hits = np.array([[10., 9.], [10., 9.]])
        conflict = np.zeros_like(hits)
        self.assertEqual(decide(hits, conflict, True), (10., 9., True, False))
        conflict[0, 1] = 3.
        self.assertEqual(decide(hits, conflict, True), (10., 6., True, True))
        conflict[1, 0] = 4.
        self.assertEqual(decide(hits, conflict, True), (6., 6., False, False))


if __name__ == '__main__':
    unittest.main()
