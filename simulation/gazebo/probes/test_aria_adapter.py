import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import aria_adapter as aria


class AriaAdapterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_depth_scale_zero_and_native_resolution(self):
        image = np.zeros((512, 512, 3), np.uint8)
        depth = np.zeros((512, 512), np.uint16)
        depth[0, 1:3] = [13107, 65535]
        self.assertTrue(cv2.imwrite(str(self.root / 'frame000001.jpg'), image))
        target = self.root / 'depth000001.png'
        self.assertTrue(cv2.imwrite(str(target), depth))
        _, observed = aria.read_pair(self.root, 1)
        np.testing.assert_array_equal(observed[0, :3], [0., 2., 10.])
        self.assertEqual(observed.dtype, np.float32)
        self.assertTrue(cv2.imwrite(str(target), depth.astype(np.uint8)))
        with self.assertRaises(ValueError):
            aria.read_pair(self.root, 1)

    def test_reference_is_row_major_camera_to_world_and_must_be_rigid(self):
        T = np.eye(4)
        T[:3, :3] = aria.R_LEVEL_CAMERA
        T[:3, 3] = [1., 2., 3.]
        path = self.root / 'traj.txt'
        with patch.object(aria, 'FRAMES', 1):
            np.savetxt(path, T.reshape(1, 16))
            np.testing.assert_equal(aria.load_reference(path)[0], T)
            for bad in [T.T, T @ np.diag([-1, 1, 1, 1]), np.full_like(T, np.nan)]:
                np.savetxt(path, bad.reshape(1, 16))
                with self.assertRaises(ValueError):
                    aria.load_reference(path)

    def test_visual_only_captures_interleave_and_preserve_resets(self):
        # No traj.txt. Featureless frames deliberately force a new motion epoch.
        pair = np.full((512, 512, 3), [1, 2, 3], np.uint8), np.ones((512, 512), np.float32)
        with patch.object(aria, 'FRAMES', 3), patch.object(aria, 'STRIDE', 2), \
                patch.object(aria, 'read_pair', return_value=pair):
            reports = [aria.process(self.root, self.root, j) for j in range(3)]
        self.assertEqual([len(a['resets']) for a in reports], [2, 2, 2])
        self.assertEqual(len(list(self.root.glob('*.npz'))), 6)
        order = []
        for i in [0, 2]:
            for robot in aria.ROBOTS:
                with np.load(self.root / f'{robot}_{i:05d}.npz', allow_pickle=False) as data:
                    self.assertNotIn('T_world_camera', data.files)
                    self.assertEqual(int(data['epoch']), i)
                    self.assertEqual(int(data['block']), i)
                    self.assertEqual(str(data['robot']), robot)
                    np.testing.assert_array_equal(data['rgb'][0, 0], [3, 2, 1])
                    np.testing.assert_array_equal(data['T_local_camera'][:3, 3], [0., 0., 1.4])
                    order.append(int(data['index']))
        self.assertEqual(order, sorted(set(order)))


if __name__ == '__main__':
    unittest.main()
