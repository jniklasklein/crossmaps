"""Known RealSense optical + wheel controls. No reference labels."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kimera_motion import T_BODY_DEPTH, T_DEPTH_COLOR, poses


def sensors(duration=6., bias=(0., 0., 0.), speed=0., yaw=0.):
    # Local X forward, Y left, Z up; in body optical axes up is close to -Y.
    axes = T_BODY_DEPTH[:3, :3]
    imu_t = np.arange(0., duration + .001, .005)
    wheel_t = np.arange(0., duration + .001, .02)
    imu = np.zeros((len(imu_t), 7))
    odom = np.zeros((len(wheel_t), 10))
    imu[:, 0], odom[:, 0] = imu_t * 1e9, wheel_t * 1e9
    odom[:, 7] = 1.
    odom[:, 8:] = speed, yaw
    imu[:, 1:4] = -yaw * axes[:, 1] + np.asarray(bias)
    imu[:, 4:] = -9.81 * axes[:, 1] - speed * yaw * axes[:, 0]
    return np.arange(duration + 1) * 1e9, odom, imu


class MotionTest(unittest.TestCase):
    def test_bias_and_camera_axes(self):
        bias = [.004, -.003, .001]
        s, wheel, imu = sensors(bias=bias)
        poses_out, diag = poses(s, wheel, imu)
        np.testing.assert_allclose(diag['gyro_bias_rad_s'], bias, atol=1e-10)
        np.testing.assert_allclose(poses_out, np.repeat(poses_out[:1], len(s), 0), atol=1e-10)
        np.testing.assert_allclose(poses_out[0, :3, 3], [0., 0., .4], atol=1e-10)
        np.testing.assert_allclose(poses_out[:, 2, :3], np.tile(-T_DEPTH_COLOR[1, :3], (len(s), 1)),
                                   atol=1e-8)
        self.assertGreater(poses_out[0, 0, 2], .99)
        self.assertAlmostEqual(poses_out[0, 1, 2], 0.)

    def test_reverse_has_negative_x_and_ignores_initial_world_position(self):
        s, wheel, imu = sensors(speed=-.7)
        wheel[:, 1:4] = 1000.
        T, diag = poses(s[3:], wheel, imu)
        self.assertAlmostEqual(T[0, 0, 3], 0.)
        self.assertAlmostEqual(T[-1, 0, 3], -2.1, places=4)
        self.assertEqual(diag['stationary_samples'], 0)

    def test_turn_uses_gyro_not_wheel_yaw(self):
        s, wheel, imu = sensors(yaw=np.pi/12, speed=1.)
        wheel[:, 9] *= -1.
        T, info = poses(s, wheel, imu)
        self.assertAlmostEqual(info['imu_heading_change_rad'], np.pi/2, places=6)
        self.assertAlmostEqual(info['wheel_heading_change_rad'], -np.pi/2, places=6)
        turn = Rotation.from_matrix(T[-1, :3, :3] @ T[0, :3, :3].T)
        np.testing.assert_allclose(turn.as_rotvec(), [0., 0., np.pi/2], atol=2e-6)
        np.testing.assert_allclose(T[-1, :2, 3], [12/np.pi]*2, atol=.07)

    def test_subclip_reuses_stationary_prefix(self):
        s, wheel, imu = sensors(bias=[.002, -.003, .004])
        imu[imu[:, 0] >= 2.5e9, 1:4] -= .4 * T_BODY_DEPTH[:3, 1]
        wheel[wheel[:, 0] >= 2.5e9, 9] = .4
        T, info = poses(s[3:], wheel, imu)
        self.assertGreater(info['stationary_samples'], 0)
        np.testing.assert_allclose(T[0, :3, 3], [0., 0., .4], atol=1e-10)
        self.assertAlmostEqual(Rotation.from_matrix(T[-1, :3, :3] @ T[0, :3, :3].T).magnitude(),
                               .4 * 3, places=6)

    def test_wheel_twist_delay_from_local_distance(self):
        s, wheel, imu = sensors()
        t = wheel[:, 0] * 1e-9
        wheel[:, 1] = .25 * t**2
        wheel[:, 8] = .5 * (t - .1)
        imu[:, 4:] += .5 * T_BODY_DEPTH[:3, 2]
        T, diag = poses(s[:-1], wheel, imu)
        self.assertAlmostEqual(diag['wheel_twist_delay_s'], .1)
        self.assertAlmostEqual(T[-1, 0, 3], 6.25, places=3)
        wheel[:, 8] = .5 * t
        _, diag = poses(s[:-1], wheel, imu)
        self.assertEqual(diag['wheel_twist_delay_s'], 0.)

    def test_time_and_acceleration_guards(self):
        s, wheel, imu = sensors()
        _, info = poses(s, wheel, imu[6:])
        self.assertAlmostEqual(info['endpoint_clamp_s'], .03)
        with self.assertRaises(ValueError):
            poses(s, wheel, imu[20:])
        with self.assertRaises(ValueError):
            poses(s, np.vstack([wheel[:50], wheel[100:]]), imu)
        with self.assertRaises(ValueError):
            poses(s[::-1], wheel, imu)
        imu[:, 4:] = 0.
        with self.assertRaises(ValueError):
            poses(s, wheel, imu)


if __name__ == '__main__':
    unittest.main()
