"""Known synthetic shifts, ambiguous support and orientation conventions."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import dense_ground as ground
import dense_spacing as spacing
import dense_upright as up


class GroundTests(unittest.TestCase):
    def test_spacing_uses_distance_to_all_prior_tiles(self):
        frames = [dict(id=i, T_local_camera=spacing.patch([x, 0.]))
                  for i, x in enumerate([0., 4.99, 5., 1., 10.])]
        with patch.object(spacing.graph, 'sidewalk', return_value={'ok': True}):
            self.assertEqual([i for i, _ in spacing.spaced(frames)], [0, 2, 4])

    def test_disjoint_votes_only_change_translation(self):
        frame = spacing.patch([1., -2.])
        frame[:3, :3] = Rotation.from_euler('z', 90., degrees=True).as_matrix()
        G = spacing.patch([-.1, .06])
        camera = np.linalg.inv(frame) @ G @ frame
        np.testing.assert_allclose(camera[:2, 3], [.06, .1])
        np.testing.assert_allclose(camera[:3, :3], np.eye(3), atol=1e-8)

    def test_receiver_sign_and_scale(self):
        a = np.random.default_rng(42).integers(-50, 51, (2 * ground.HALF,) * 2, dtype=np.int8)
        b = np.roll(a, (3, -5), axis=(0, 1))
        field = ground.correlation(a, b, np.eye(4))
        pose, stats = ground.register(field, np.eye(4))
        self.assertTrue(stats['ok'])
        np.testing.assert_allclose(pose[:2, 3], [-.10, .06])

    def test_consensus(self):
        def field(x):
            f = np.zeros((2 * ground.SEARCH + 1,) * 2)
            f[ground.SEARCH, ground.SEARCH + x] = 1.
            return f

        votes = [field(3), field(-8), field(3)]
        np.testing.assert_allclose(ground.consensus(votes), [.06, 0.])
        for flat in (np.zeros((29, 29)), np.full((29, 29), np.nan)):
            np.testing.assert_allclose(ground.consensus(votes[:2] + [flat]), 0.)
            self.assertFalse(ground.register(flat, np.eye(4))[1]['ok'])

    def test_shortest_tilt_and_bound(self):
        normal = up.T_DEPTH_COLOR[:3, :3].T @ [0., -1., 0.]
        frames = [{'T_local_camera': np.eye(4)}] * 15
        for angle in (6., 20.):
            tilt = Rotation.from_euler('x', angle, degrees=True).apply(normal)
            with patch.object(up.graph, 'sidewalk', return_value={'up': tilt}):
                if angle > 10:
                    with self.assertRaises(ValueError):
                        up.nominal_mount(frames)
                else:
                    mount = up.nominal_mount(frames)
                    np.testing.assert_allclose(mount[:3, :3] @ tilt, normal, atol=1e-8)
                    np.testing.assert_array_equal(mount[:3, 3], 0.)
