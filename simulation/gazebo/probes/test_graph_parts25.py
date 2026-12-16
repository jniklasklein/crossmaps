import unittest
from unittest.mock import patch

import numpy as np

from graph_parts25 import clusters, landmarks, lineage, snapshot
import mv_roman_landmarks as e13
from paired_prepare import CAMERA_FLU


def row(frame, x, y=0., ordinal=0, height=1.):
    return [frame, ordinal, x, y, .35, height, 50.]


class TestCausalParts(unittest.TestCase):
    def setUp(self):
        self.body = np.tile(np.eye(4), (7, 1, 1))
        self.body[:, 0, 3] = np.arange(7) * .5
        self.cam = self.body @ np.linalg.inv(CAMERA_FLU)
        self.clock = np.array([0, 25, 50, 75, 100, 150, 150], dtype=np.int64)*10**9
        self.rows = np.array([row(i, 4+.05*i) for i in range(7)])
        self.points = np.array([[8., 1., 1.], [8., 2., 1.], [8., 3., 1.], [8., 4., 1.]])
        self.frames = np.array([2, 4, 5, 6])

    def release(self, k):
        return snapshot(k, self.clock, self.cam, self.rows, lineage(self.rows),
                        self.points, self.frames)

    def test_equal_release_time_never_admits_future_capture(self):
        snap = self.release(5)
        self.assertEqual(snap['near']['support'], [(4, 5)])
        self.assertEqual(snap['wide']['support'], [tuple(range(6))])
        np.testing.assert_array_equal(snap['near']['index'], [4, 5])
        np.testing.assert_array_equal(snap['wide']['index'], [2, 4, 5])
        self.assertEqual(snap['near']['owners'], [(0, 0)])
        # Prefix track owner is retained for reuse detection only.
        self.assertAlmostEqual(snap['near']['nodes'][0, 0], np.mean([4.2, 4.25])-2.5)

    def test_suffix_replacement_cannot_change_release(self):
        before = self.release(4)
        self.rows[5:, 2:6] += 3.
        self.points[2:] -= 7.
        self.cam[5:, :, 3] += 2.
        after = self.release(4)
        for tag in ('near', 'wide'):
            for field in ('nodes', 'ids', 'index', 'xyz', 'owners', 'support'):
                np.testing.assert_array_equal(before[tag][field], after[tag][field])

    def test_later_support_cannot_create_an_earlier_landmark(self):
        self.rows[:, 5] = .8
        self.rows[6, 5] = 1.2
        self.assertEqual(self.release(5)['wide']['nodes'].shape, (0, 5))
        self.assertEqual(self.release(6)['wide']['nodes'].shape, (1, 5))

    def test_nearest_anchor_and_texture_exclusion(self):
        self.cam[:, 2, 3] += np.arange(7)*.03
        self.rows[:, 2] = .99 + self.cam[0, 0, 3]
        self.points[0, :2] = self.rows[0, 2:4]
        wide = self.release(5)['wide']
        self.assertAlmostEqual(wide['nodes'][0, 2],
                               self.cam[2, 2, 3] - (self.cam[5] @ CAMERA_FLU)[2, 3])
        np.testing.assert_array_equal(wide['ids'], [1, 2])

    def test_detection_assignment_and_summary_equal_e13_prefix(self):
        rows = np.array([row(0, 2.), row(0, 2.2, ordinal=1), row(1, 2.1),
                         row(3, 5.), row(6, 5.2)])
        observations = [[(r[2:4], r[4], r[5], r[6], np.zeros(3)) for r in rows if r[0] == i]
                        for i in range(len(self.cam))]
        with patch.object(e13, 'detect', side_effect=observations):
            reference = e13.clusters([dict(T_local_camera=p) for p in self.cam])
        parts = landmarks(rows, lineage(rows), self.cam, np.eye(4), 15.)
        for node, ids, expected in zip(parts['nodes'], parts['support'], reference, strict=True):
            np.testing.assert_allclose(node[:2], expected['xy'])
            np.testing.assert_allclose(node[3:], [expected['width'], expected['height']])
            np.testing.assert_array_equal(ids, expected['ids'])

    def test_gap_and_same_frame_exclusion(self):
        rows = np.array([row(0, 2.), row(0, 2., ordinal=1), row(4, 2.), row(9, 2.)])
        self.assertEqual(clusters(rows), [[0, 2], [1], [3]])

    def test_empty_observations(self):
        self.rows = np.empty((0, 7))
        self.frames = np.empty(0, int)
        self.points = np.empty((0, 3))
        part = self.release(1)['near']
        self.assertEqual(part['nodes'].shape, (0, 5))
        self.assertEqual(part['xyz'].shape, (0, 3))
        self.assertFalse(part['owners'])


if __name__ == '__main__':
    unittest.main()
