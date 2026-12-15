import unittest

import numpy as np

from terminal_active_witness import Witness


def frame():
    return dict(rgb=np.random.default_rng(16).integers(50, 180, (120, 160, 3), dtype=np.uint8),
                depth=np.full((120, 160), 2., np.float32),
                K=np.array([[160., 0, 80], [0, 160., 60], [0, 0, 1]]))


class ActiveWitnessTests(unittest.TestCase):
    def test_only_requested_views_contribute_and_pose_direction_matters(self):
        a, b = frame(), frame()
        # A 20 cm displacement at depth 2 m and focal length 160 = 16 pixels.
        pose = np.eye(4)
        pose[0, 3] = .2
        b['rgb'][:, 16:] = a['rgb'][:, :-16]
        b['depth'][:, :16] = 0.
        w = Witness([a, None, b])
        self.assertTrue(w.assess(0, 2, pose))
        self.assertFalse(w.assess(0, 2, np.eye(4)))
        self.assertTrue(w.assess(2, 0, np.linalg.inv(pose)))
        self.assertEqual(set(w.samples), {0, 2})

    def test_center_alone_or_uniform_wall_cannot_pass(self):
        for width in (160, 40):
            with self.subTest(width=width):
                a = frame()
                a['rgb'][:, :width] = 120
                a['rgb'][:, -width:] = 120
                result = Witness([a, a]).measure(0, 1, np.eye(4))
                self.assertEqual(result['forward']['agreeing'], 1200)
                self.assertFalse(result['ok'])

    def test_unknown_or_sparse_depth_never_votes(self):
        for missing in (0., np.nan, np.inf, 9.):
            with self.subTest(missing=missing):
                a, b = frame(), frame()
                b['depth'][:] = missing
                b['depth'][42:78, 70:90] = 2.
                result = Witness([a, b]).measure(0, 1, np.eye(4))
                self.assertFalse(result['ok'])
                self.assertEqual(result['forward']['conflicting_tiles'], 0)

    def test_empty_space_is_not_occlusion(self):
        a, b = frame(), frame()
        # The nearer patch hides the background going forward. But it would
        # be in front of measured depth in the reverse direction.
        b['depth'][40:60, 60:80] = 1.
        result = Witness([a, b]).measure(0, 1, np.eye(4))
        self.assertTrue(result['forward']['ok'])
        self.assertGreater(result['reverse']['conflicting_tiles'], 0)
        self.assertFalse(result['ok'])

    def test_one_coloured_region_can_disprove_broad_agreement(self):
        a, b = frame(), frame()
        b['rgb'][40:60, 60:80] = 0
        result = Witness([a, b]).measure(0, 1, np.eye(4))
        self.assertGreater(result['forward']['agreeing'], 1100)
        self.assertGreater(result['forward']['conflicting_tiles'], 0)
        self.assertFalse(result['ok'])

    def test_bad_request_is_not_a_witness(self):
        w = Witness([frame(), frame()])
        with self.assertRaises(ValueError):
            w.assess(0, 0, np.eye(4))
        with self.assertRaises(ValueError):
            w.assess(0, 1, np.full((4, 4), np.nan))


if __name__ == '__main__':
    unittest.main()
