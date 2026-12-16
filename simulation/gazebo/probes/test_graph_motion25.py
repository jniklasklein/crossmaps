"""Small unlabelled fixtures for causal local motion and calibration."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from graph_motion25 import (CAMERA_FLU, MAX_DELAY, apply_scale, incremental_scales, nominal,
                            past_bias)


class MotionRelease(unittest.TestCase):
    def setUp(self):
        times = np.arange(501)*10_000_000 + 1_665_000_000_000_000_000
        self.stamps = times[1:495:16]+4_500_000
        self.imu = np.zeros((len(times), 7))
        self.imu[:, 0] = times
        self.imu[:, 2] = .003
        self.imu[:, 5] = -9.81
        self.wheel = np.zeros((len(times[::2]), 10))
        self.wheel[:, 0] = times[::2]
        self.wheel[:, 7] = 1.
        self.wheel[100:, 1] = np.arange(len(self.wheel)-100)*.01
        self.wheel[100:, 8] = .5

    def test_exact_truncation(self):
        all_rows = nominal(self.stamps, self.wheel, self.imu)
        for k in (3, 10, 25):
            cutoff = int(all_rows['release_ns'][k-1])
            rows = nominal(self.stamps[:k], self.wheel[self.wheel[:, 0] <= cutoff],
                           self.imu[self.imu[:, 0] <= cutoff])
            for key, x in rows.items():
                np.testing.assert_array_equal(x, all_rows[key][:k])
        delay = all_rows['release_ns'] - self.stamps
        self.assertTrue(np.all((delay >= 0) & (delay <= MAX_DELAY)))

    def test_wheel_world_pose_is_not_used(self):
        ref = nominal(self.stamps, self.wheel, self.imu)
        wheel = self.wheel.copy()
        rotation = Rotation.from_euler('z', 1.)
        wheel[:, 1:4] = rotation.apply(wheel[:, 1:4]) + [3., 4., 0.]
        wheel[:, 4:8] = rotation.as_quat()
        other = nominal(self.stamps, wheel, self.imu)
        np.testing.assert_allclose(ref['raw_camera'], other['raw_camera'], atol=1e-10)

    def test_future_measurements_do_not_influence_released_poses(self):
        baseline = nominal(self.stamps, self.wheel, self.imu)
        cutoff = int(baseline['release_ns'][13])
        self.imu[self.imu[:, 0] > cutoff, 2] += .2
        self.wheel[self.wheel[:, 0] > cutoff, 1] += .4
        changed = nominal(self.stamps, self.wheel, self.imu)
        for key in baseline:
            np.testing.assert_array_equal(baseline[key][:14], changed[key][:14])
        self.assertFalse(np.allclose(baseline['raw_camera'][-1], changed['raw_camera'][-1]))

    def test_wheel_bracket_includes_imu_right_edge(self):
        idx = 20
        s = self.stamps[idx]
        imu_time = self.imu[np.searchsorted(self.imu[:, 0], s), 0]
        wheel_time = self.wheel[np.searchsorted(self.wheel[:, 0], imu_time), 0]
        pose = nominal(self.stamps, self.wheel, self.imu)
        self.assertGreaterEqual(pose['release_ns'][idx], wheel_time)
        earlier = nominal(self.stamps, self.wheel[self.wheel[:, 0] < wheel_time], self.imu)
        self.assertEqual(len(earlier['t_ns']), idx)

    def test_bias_qualification_not_retroactive(self):
        t = np.arange(501)/100.
        bias = past_bias(t, self.imu[:, 1:4], self.imu[:, 4:7], np.zeros(501), np.zeros(501))
        np.testing.assert_array_equal(bias[:100], 0.)
        np.testing.assert_allclose(bias[100:, 1], .003)

    def test_votes_apply_only_to_later_travel(self):
        rows = [(i, i+1, .9) for i in range(10)]
        scales = incremental_scales(15, rows, [])
        np.testing.assert_array_equal(scales[:11], 1.)
        np.testing.assert_allclose(scales[11:], .95)
        both = incremental_scales(15, rows, rows)
        np.testing.assert_allclose(both[11:], .9)
        np.testing.assert_array_equal(incremental_scales(10, rows[:9], rows[:9]), both[:10])

    def test_increment_only_and_unchanged_lever_arm(self):
        bodies = np.stack([np.eye(4)]*5)
        bodies[:, 0, 3] = [3., 4., 5., 5., 6.]
        bodies[:, :3, :3] = Rotation.from_euler('z', [0., .2, .4, .9, .8]).as_matrix()
        raw = bodies @ np.linalg.inv(CAMERA_FLU)
        moved, shift = apply_scale(raw, np.array([1., 1., .9, .95, .8]))
        np.testing.assert_allclose((moved @ CAMERA_FLU)[:, 0, 3], [3., 4., 4.9, 4.9, 5.7])
        np.testing.assert_array_equal(raw[:, :3, :3], moved[:, :3, :3])
        np.testing.assert_allclose(shift[:, 0], [0., 0., -.1, -.1, -.3])

    def test_missing_sensor_fails(self):
        with self.assertRaises(ValueError):
            nominal(self.stamps, np.delete(self.wheel, np.arange(60, 90), axis=0), self.imu)


if __name__ == '__main__':
    unittest.main()
