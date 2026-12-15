import json
import unittest

import cv2
import numpy as np

from s3e_motion import Motion, _gyro


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[380., 0., 160.], [0., 380., 120.], [0., 0., 1.]])
        self.R = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
        self.T = np.eye(4)
        self.T[:3, :3] = self.R
        self.motion = Motion(self.K, self.R)
        gray = np.random.default_rng(42).integers(0, 256, (240, 320), np.uint8)
        self.image = cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), .8), cv2.COLOR_GRAY2BGR)
        self.z = np.full(gray.shape, 3.8, np.float32)

    @staticmethod
    def imu(yaw_rate=0):
        samples = np.zeros((10, 7))
        samples[:, 0] = np.arange(10)*.01 + .005
        samples[:, 3] = yaw_rate
        return samples

    def test_pnp_inversion_and_camera_axes(self):
        # A camera translating right by 4 cm shifts the image four pixels left.
        pose, epoch, diag = self.motion.step(0., self.image, self.z, [])
        self.assertEqual((epoch, diag['status']), (0, 'start'))
        np.testing.assert_array_equal(pose, self.T)
        for k in (1, 2):
            pose, epoch, diag = self.motion.step(
                .1*k, np.roll(self.image, -4*k, axis=1), self.z, [])
            self.assertFalse(diag['gyro_used'])
            self.assertEqual((epoch, diag['status']), (0, 'tracked'))
            np.testing.assert_allclose(pose[:3, 3], [0., -.04*k, 0.], atol=.002)
            json.dumps(diag, allow_nan=False)

    def test_gyro_prediction_and_orientation(self):
        turn = cv2.Rodrigues(np.array([0., 0., .05]))[0]
        optical = self.R.T @ turn @ self.R
        imu = self.imu(.5)
        np.testing.assert_allclose(_gyro(imu, 0., .1, self.R), optical, atol=1e-10)
        image = cv2.warpPerspective(
            self.image, self.K @ optical.T @ np.linalg.inv(self.K), (320, 240))
        self.motion.step(0., self.image, self.z, [])
        pose, epoch, diag = self.motion.step(.1, image, self.z, imu)
        self.assertTrue(diag['gyro_used'])
        self.assertEqual(epoch, 0)
        self.assertLess(diag['gyro_error_deg'], .2)
        np.testing.assert_allclose(pose[:3, :3], turn @ self.R, atol=.003)

    def test_reset_on_contradiction_or_loss(self):
        self.motion.step(0., self.image, self.z, [])
        pose, epoch, diag = self.motion.step(.1, self.image, self.z, self.imu(1.))
        self.assertEqual((epoch, diag['status']), (1, 'reset'))
        np.testing.assert_array_equal(pose, self.T)
        _, epoch, diag = self.motion.step(1., self.image, self.z * 0, [])
        self.assertEqual((epoch, diag['reason']), (2, 'discontinuity'))
        _, epoch, diag = self.motion.step(1.1, self.image, self.z, [])
        self.assertEqual((epoch, diag['reason']), (3, 'no_corners_with_depth'))
        _, epoch, diag = self.motion.step(1.2, self.image, self.z, [])
        self.assertEqual((epoch, diag['status']), (3, 'tracked'))

    def test_timestamp_bounds(self):
        imu = self.imu(.1)
        for samples in (imu[::-1], imu[:-4], imu[4:], imu + .1):
            self.assertIsNone(_gyro(samples, 0., .1, self.R))

    def test_dark_texture_tracks_without_changing_mapping_input(self):
        source = self.image // 16
        reference = source.copy()
        self.motion.step(0., source, self.z, [])
        np.testing.assert_array_equal(source, reference)
        destination = np.roll(source, -8, axis=1)
        pose, epoch, diag = self.motion.step(.1, destination, self.z, self.imu())
        self.assertEqual((epoch, diag['status']), (0, 'tracked'))
        np.testing.assert_allclose(pose[:3, 3], [0., -.08, 0.], atol=.004)


if __name__ == '__main__':
    unittest.main()
