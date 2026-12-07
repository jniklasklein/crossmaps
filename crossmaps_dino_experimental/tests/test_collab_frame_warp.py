import unittest

import numpy as np

from collab_frame_warp import warp_labels


class FrameWarpTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[6, 0, 3], [0, 6, 2], [0, 0, 1]], float)
        self.T = np.eye(4)
        self.z = np.full((5, 7), 2., np.float32)
        self.labels = np.arange(35, dtype=np.int32).reshape(5, 7)

    def warp(self, **kw):
        args = dict(prev_labels=self.labels, prev_depth=self.z, prev_K=self.K,
                    prev_T=self.T, depth=self.z, K=self.K, T=self.T)
        return warp_labels(**(args | kw))

    def test_identity_preserves_sparse_and_large_ids_and_never_mutates_input(self):
        ids = self.labels.copy()
        ids[1] = -1
        ids[2, 1] = 2 ** 30
        expected = np.maximum(ids, 0)
        out = self.warp(prev_labels=ids)
        self.assertEqual(out.dtype, np.int32)
        np.testing.assert_array_equal(out, expected)
        out[:] = 0
        self.assertEqual(ids[2, 1], 2 ** 30)

    def test_moving_current_camera_right_shifts_labels_left(self):
        T = np.eye(4)
        T[0, 3] = 1. / 3  # fx=6, z=2m: exactly one source pixel
        expected = np.zeros_like(self.labels)
        expected[:, :-1] = self.labels[:, 1:]
        np.testing.assert_array_equal(self.warp(T=T), expected)
        basis = np.array([[0, -1, 0, 100], [1, 0, 0, 200],
                          [0, 0, 1, 300], [0, 0, 0, 1]], float)
        np.testing.assert_array_equal(self.warp(prev_T=basis, T=basis @ T), expected)

    def test_rotation_and_different_rasters(self):
        # 90-degree optical roll in a larger target crop, rotated about (0,0).
        src = np.array([[1, 2, 3], [4, 5, 6]])
        K = np.eye(3)
        K[1, 2] = 2
        T = np.array([[0,-1,0,0], [1,0,0,0], [0,0,1,0], [0,0,0,1]])
        out = self.warp(prev_labels=src, prev_depth=np.full(src.shape, 2.),
                        prev_K=np.eye(3), K=K, T=T, depth=np.full((3, 4), 2.))
        np.testing.assert_array_equal(out, [[3,6,0,0], [2,5,0,0], [1,4,0,0]])

    def test_skew_and_axial_not_range(self):
        K = np.array([[6., .6, 3.], [0., 4., 1.], [0., 0., 1.]])
        np.testing.assert_array_equal(self.warp(prev_K=K, K=K), self.labels)
        T = np.eye(4)
        T[2, 3] = 1.
        ids = np.zeros_like(self.labels)
        ids[2, 4] = 9  # projected x doubles around cx on approach
        out = self.warp(prev_labels=ids, T=T, depth=np.full_like(self.z, 1.))
        self.assertEqual(out[2, 5], 9)
        self.assertEqual(np.count_nonzero(out), 1)
        T[2, 3] = 2.1
        self.assertFalse(self.warp(T=T).any())  # all behind the new camera

    def test_invalid_depth_occlusion_and_newly_revealed_region_abstain(self):
        src, dst = self.z.copy(), self.z.copy()
        src[1, :3] = [np.nan, 0, -1]
        dst[2, :6] = [np.inf, np.nan, 0, -1, 1.5, 2.5]
        expected = self.labels.copy()
        expected[1, :3] = 0
        expected[2, :6] = 0
        np.testing.assert_array_equal(self.warp(prev_depth=src, depth=dst), expected)

    def test_depth_tolerance_can_be_zero_or_range_dependent(self):
        dst = self.z.copy()
        dst[1, :4] = [2.019, 2.03, np.inf, np.nan]
        exact = self.warp(depth=dst, depth_atol_m=0., depth_rtol=0.)
        self.assertFalse(exact[1, :4].any())
        relative = self.warp(depth=dst, depth_atol_m=0., depth_rtol=.01)
        np.testing.assert_array_equal(relative[1, :4], [self.labels[1, 0], 0, 0, 0])

    def test_collisions_test_nearest_surface_even_when_unlabelled_or_excluded(self):
        narrow = np.diag([0.1, 1., 1.])  # three source pixels share target pixel 0
        def proj(z, ids, target_z, **kw):
            return self.warp(prev_K=np.eye(3), K=narrow, prev_depth=np.array([z]),
                             prev_labels=np.array([ids]), depth=np.array([[target_z]]),
                             **kw).item()
        self.assertEqual(proj([2., 1.5, 3.], [7, 42, 4], 1.5), 42)
        self.assertEqual(proj([2., 1.5, 3.], [7, 42, 4], 2.), 0)
        self.assertEqual(proj([2., 1.99, 3.], [7, 0, 4], 2.), 0)
        self.assertEqual(proj([2., 1.99, 3.], [7, 42, 4], 2.,
                              prev_static=np.array([[True,False,True]])), 0)
        self.assertEqual(proj([2., 2., 2.], [7, 7, 8], 2.), 0)
        self.assertEqual(proj([2., 2., 2.], [7, 7, 7], 2.), 7)

    def test_stride_does_not_spread_labels_and_current_static_veto(self):
        expected = np.zeros_like(self.labels)
        expected[::2, ::2] = self.labels[::2, ::2]
        static = np.ones_like(self.z, dtype=bool)
        static[2] = False
        expected[2] = 0
        np.testing.assert_array_equal(self.warp(stride=2, static=static), expected)

    def test_invalid_geometry_and_parameters_fail_closed(self):
        for kwargs in ({"prev_K": self.T}, {"T": np.diag([-1,1,1,1])},
                       {"prev_static": np.ones((1,1), bool)},
                       {"static": np.ones(self.z.shape, int)}, {"stride": 0},
                       {"stride": 1.5}, {"depth_rtol": -1}, {"depth_atol_m": np.nan},
                       {"prev_labels": np.full(self.z.shape, 2**31, np.uint32)},
                       {"prev_labels": self.labels[:, :-1]}, {"depth": self.z[:0]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.warp(**kwargs)


if __name__ == "__main__":
    unittest.main()
