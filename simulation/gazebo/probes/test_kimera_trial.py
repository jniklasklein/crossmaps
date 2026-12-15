import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import kimera_trial as trial
from kimera_score import NOMINAL, lidar_offset, measure, reference, variants


class TransferTests(unittest.TestCase):
    def test_external_frame_replaces_instead_of_stacking_mounts(self):
        color_lidar = np.linalg.inv(NOMINAL @ lidar_offset())
        np.testing.assert_allclose(color_lidar[:3, 3], [.0410363, -.109472, -.0644936])
        rot = Rotation.from_quat([-.50795, .522909, -.489745, -.478229])
        np.testing.assert_allclose(color_lidar[:3, :3], rot.as_matrix())

    def test_sensor_reference_in_wxyz_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'poses.csv'
            path.write_text('#timestamp_kf,x,y,z,qw,qx,qy,qz\n'
                            '1000000000,1,0,0,1,0,0,0\n'
                            '1100000000,2,0,0,1,0,0,0\n')
            ref = reference(path)
            np.testing.assert_array_equal(ref.at(1050000000)[:3, :3], np.eye(3))
            self.assertAlmostEqual(ref.at(1050000000)[0, 3], 1.5)
            self.assertIsNone(ref.at(1200000000))

    def test_right_correction_and_unknowns(self):
        x, a, b = [np.eye(4) for _ in range(3)]
        x[2, 3] = .08
        b[:3, :3] = Rotation.from_euler('y', 180, degrees=True).as_matrix()
        estimates = [dict(ids=['a', 'b'], T=np.linalg.inv(b @ x) @ a @ x),
                     dict(ids=['b', 'c'], T=np.eye(4))]
        scores = variants(estimates, dict(a=a, b=b, c=None), x)
        self.assertEqual(scores['motion']['unknown'], 1)
        self.assertEqual(scores['motion']['passed'], 1)
        self.assertEqual(scores['original']['passed'], 0)
        self.assertIsNone(measure([], {})['rmse'])

    def test_no_layout_no_pose(self):
        with patch.object(trial.graph, 'summarize', return_value=dict(objects=[], anchors={})):
            r = trial.landmark([], [])
            self.assertEqual(r['reason'], 'layout gate')
            self.assertFalse(r['rows'])
            self.assertEqual(trial.landmark([], [], 1)['bytes'], 0)

    def test_wire_roundtrip(self):
        tile = np.arange(600, dtype=np.int16).astype(np.int8).reshape(20, 30)
        pose = np.eye(4)
        image, restored, size = trial.send(tile, pose)
        np.testing.assert_array_equal(image, tile)
        np.testing.assert_array_equal(restored, pose)
        self.assertGreater(size, 4)
