import math
import unittest
from unittest.mock import Mock
import numpy as np

from collab_pose_audit import capture_chain, anchor_comparison


def pose(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])


class CaptureChainTests(unittest.TestCase):
    def test_same_stamp_direction_and_nontrivial_camera_mount(self):
        stamp = 123456789
        M, O, mount = pose(.7,.2,.3), pose(1.,-2.,-.4), pose(.06,0,.1)
        def lookup(target, source, at):
            self.assertEqual(at, stamp)
            return {('map','odom'):M, ('odom','body'):O}[(target, source)]
        audit = capture_chain(stamp, 'body', M@O@np.linalg.inv(mount), mount, lookup)
        self.assertEqual(audit['status'], 'available')
        np.testing.assert_allclose(audit['T_map_odom'], M)
        absent = capture_chain(stamp, 'body', np.eye(4), mount, lookup)
        self.assertEqual(absent['status'], 'chain_mismatch')
        self.assertNotIn('T_map_odom', absent)
        self.assertIsNone(anchor_comparison(audit, absent))

    def test_missing_link_and_zero_time_do_not_fetch_latest_or_fabricate_pose(self):
        fail = Mock(side_effect=ValueError("TF unavailable"))
        for stamp, mount, reason in [(100, None, 'body_extrinsic_unavailable'), (0,np.eye(4),'invalid_capture_stamp')]:
            self.assertEqual(capture_chain(stamp,'body',np.eye(4),mount,fail)['status'], reason)
        fail.assert_not_called()
        self.assertEqual(capture_chain(100,'body',np.eye(4),np.eye(4),fail)['status'], 'chain_unavailable')
