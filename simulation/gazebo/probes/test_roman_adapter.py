import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from scipy.spatial.transform import Rotation
except ModuleNotFoundError as e:
    if e.name != 'scipy':
        raise
    raise unittest.SkipTest('ROMAN adapter requires optional scipy') from e

from roman_adapter import (T_DEPTH_COLOR, Trajectory, local_origin, metres, read_reference,
                           register, sample, stamp)


class RomanAdapter(unittest.TestCase):
    def test_header_and_synchronized_sampling(self):
        start = 1_665_777_910_000_000_000
        self.assertEqual(stamp(struct.pack('<III', 17, 1665777910, 321)), start + 321)
        # Nanosecond differences at a large epoch must survive; no GT input.
        vio = Trajectory([(start + i, [0, 0, i], [0, 0, 0, 1]) for i in [1, 4, 9]], 3)
        rgb = [start + i for i in range(11)]
        depth = [t for t in reversed(rgb) if t != start + 2]
        selected, counts = sample(rgb, depth, vio, 3)
        self.assertEqual(selected, [start + i for i in (1, 4, 9)])
        self.assertEqual(counts['covered'], 4)
        self.assertIsNone(vio.at(start + 6))
        self.assertIsNone(vio.at(start))
        self.assertIsNone(vio.at(start + 10))
        with self.assertRaises(ValueError):
            sample(rgb, depth, vio, 5)

    def test_csv_quaternion_order_and_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gt.csv'
            path.write_text('#timestamp_kf,x,y,z,qx,qy,qz,qw\n'
                            '100,1,2,3,1,0,0,0\n200,3,4,5,0,0,0,1\n')
            ref = read_reference(path)
        np.testing.assert_allclose(ref.at(100)[:3, :3], np.eye(3))
        np.testing.assert_allclose(ref.at(150)[:3, 3], [2, 3, 4])
        np.testing.assert_allclose(ref.at(150)[:3, 0], [0, 1, 0], atol=1e-10)
        self.assertIsNone(ref.at(201))

    def test_depth_units_invalid_padding_and_endianness(self):
        raw = np.array([[544, 1000, 99], [0, 65535, 99]], '>u2')
        msg = SimpleNamespace(encoding='16UC1', is_bigendian=1, step=6,
                              height=2, width=2, data=raw.tobytes())
        np.testing.assert_allclose(metres(msg), [[.544, 1], [0, 0]])
        msg.encoding = '32FC1'
        with self.assertRaises(ValueError):
            metres(msg)

    def test_rgb_registration_extrinsic_direction_and_occlusion(self):
        K = np.diag([20., 20., 1.])
        extrinsic = np.eye(4)
        extrinsic[0, 3] = .1
        # Both depth pixels project to RGB x=0: 1 - 2/2 and 2 - 2/1.
        z = register(np.array([[0, 2, 1.]]), K, extrinsic, K, (1, 3))
        np.testing.assert_array_equal(z, [[1, 0, 0]])
        z = register(np.zeros((1, 3)), K, extrinsic, K, (1, 3))
        np.testing.assert_array_equal(z, [[0, 0, 0]])

    def test_rig_rotation_and_optical_z(self):
        depth = np.zeros((10, 10), np.float32)
        depth[5, 5] = 2.
        K = np.array([[80., 0, 5], [0, 80., 5], [0, 0, 1.]])
        target = np.linalg.inv(T_DEPTH_COLOR) @ [0., 0., 2., 1.]
        column, row, _ = np.rint(K @ target[:3] / target[2]).astype(int)
        result = register(depth, K, T_DEPTH_COLOR, K, depth.shape)
        self.assertAlmostEqual(result[row, column], target[2], places=6)
        self.assertEqual(np.count_nonzero(result), 1)

    def test_local_origin_does_not_change_relative_motion(self):
        first = np.eye(4)
        first[:3, :3] = Rotation.from_euler('xz', [-1.6, .7]).as_matrix()
        first[:3, 3] = [234, 489, 3]
        second = np.eye(4)
        second[:3, 3] = [233, 478, 2]
        local = local_origin(first, .4)
        np.testing.assert_allclose((local @ first)[:3, 3], [0, 0, .4], atol=1e-10)
        self.assertAlmostEqual((local @ first)[1, 2], 0)
        np.testing.assert_allclose(np.linalg.inv(local @ first) @ (local @ second),
                                   np.linalg.inv(first) @ second, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
