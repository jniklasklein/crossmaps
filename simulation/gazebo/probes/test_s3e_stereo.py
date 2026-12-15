import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from s3e_stereo import Stereo, consistent_depth


def calibrated(baseline_mm=360):
    """Synthetic parallel S3E rig with a nontrivial IMU rotation."""
    K = np.array([[800., 0, 511.5], [0, 800., 255.5], [0, 0, 1.]])
    Tic = np.array([[0., 0, 1, .1], [-1, 0, 0, .2], [0, -1, 0, .3], [0, 0, 0, 1]])
    values = {"LEFT.K": K, "RIGHT.K": K, "LEFT.D": np.zeros(5), "RIGHT.D": np.zeros(5),
              "RIGHT.R": np.eye(3), "RIGHT.P": np.column_stack((K, [-baseline_mm, 0., 0.])),
              "Tic": Tic, "LEFT.width": 1024, "LEFT.height": 512}
    with patch("s3e_stereo.cv.FileStorage") as storage:
        def node(key):
            return SimpleNamespace(mat=lambda: values[key], real=lambda: values[key])
        storage.return_value.getNode.side_effect = node
        return Stereo("test.yaml")


class StereoTests(unittest.TestCase):
    def test_metric_projection(self):
        stereo = calibrated()
        self.assertAlmostEqual(stereo.baseline_m, .36)
        self.assertAlmostEqual(stereo.bf, .36 * stereo.K[0, 0])
        np.testing.assert_array_equal(stereo.R_imu_cam @ [0, 0, 1], [1, 0, 0])
        np.testing.assert_allclose(stereo.t_imu_cam, [.1, .2, .3])
        left = np.random.default_rng(42).integers(256, size=(512, 1024, 3), dtype=np.uint8)
        right = np.roll(left, -72, axis=1)
        right[:, -72:] = 0
        image, depth, stats = stereo.compute(left, right)
        self.assertEqual(image.shape, (256, 512, 3))
        self.assertEqual(depth.dtype, np.float32)
        self.assertGreater(stats["within_5m_frac"], .8)
        self.assertAlmostEqual(np.median(depth[depth > 0]), 800*.36/72, delta=.04)
        check = stereo.epipolar_error(left, right)
        self.assertGreater(check["matches"], 10)
        self.assertLess(check["median_abs_y_px"], 0.2)

    def test_no_match_is_unknown(self):
        camera = calibrated()
        black = np.zeros((512, 1024, 3), dtype=np.uint8)
        _, depth, stats = camera.compute(black, black)
        self.assertFalse(depth.any())
        self.assertEqual(stats["consistent_frac"], 0.0)
        self.assertIsNone(camera.epipolar_error(black, black)["median_abs_y_px"])

    def test_consistency_and_occlusion(self):
        # Out-of-image, zero disparity, occlusion, correct, one-pixel error, missing.
        dl = np.array([[3, 0, 2, 2, 2, 2]], dtype=np.float32)
        dr = np.array([[4, 2, 3, -1, 0, 0]], dtype=np.float32)
        depth, stats = consistent_depth(dl, dr, 12.)
        np.testing.assert_array_equal(depth, [[0, 0, 0, 6, 6, 0]])
        self.assertEqual(stats["within_8m_frac"], 2/6)
        self.assertEqual(stats["within_5m_frac"], 0)

    def test_wrong_units_and_input_size(self):
        with self.assertRaises(ValueError):
            calibrated(.36)
        with self.assertRaises(ValueError):
            calibrated().rectify(*(np.zeros((20, 20, 3), np.uint8) for _ in range(2)))


if __name__ == "__main__":
    unittest.main()
