import math
import unittest

import numpy as np

from terminal_drift import XY_SIGMA_M, YAW_SIGMA_RAD, _motion, _track, drift


def frame(x=0., yaw=0., rover="a"):
    c, s = math.cos(yaw), math.sin(yaw)
    camera = np.array([[s, 0, c, x], [-c, 0, s, 0.],
                       [0, -1, 0, .1], [0, 0, 0, 1.]])
    return dict(robot_id=rover, T_local_camera=camera, surfaces=[])


def poses(frames):
    return np.stack([f["T_local_camera"] for f in frames])


class Drift(unittest.TestCase):
    def test_baseline_and_replay_do_not_mutate_inputs(self):
        source = [frame(), frame(1.), frame(2., .9)]
        before = poses(source)
        clean = drift(source, 7, scale=0.)
        np.testing.assert_array_equal(poses(clean), before)
        noisy = drift(source, 7)
        for f, g in zip(source, noisy):
            self.assertIsNot(g, f)
            self.assertIs(g["surfaces"], f["surfaces"])
            self.assertEqual(set(f), set(g))
        np.testing.assert_array_equal(poses(source), before)
        np.testing.assert_array_equal(poses(noisy)[0], before[0])
        np.testing.assert_array_equal(poses(noisy)[:, 2:], before[:, 2:])
        np.testing.assert_allclose(np.linalg.det(poses(noisy)), 1.)
        with self.assertRaises(ValueError):
            drift(source, 7, scale=-1.)

    def test_streams_are_local_and_stationary_duplicates_add_no_noise(self):
        a = [frame(), frame(1.), frame(10., .4)]
        b = [dict(f, robot_id="b") for f in a]
        solo = poses(drift(a, 2))
        fleet = poses(drift([a[0], b[0], a[1], a[1], b[1], a[2], b[2]], 2))
        np.testing.assert_array_equal(solo, fleet[[0, 2, 5]])
        np.testing.assert_array_equal(fleet[2], fleet[3])
        self.assertFalse(np.array_equal(solo, fleet[[1, 4, 6]]))
        self.assertFalse(np.array_equal(solo, poses(drift(a, 3))))

    def test_turn_wrap_and_jump_scale(self):
        plus, minus = poses([frame(yaw=math.pi-.05), frame(yaw=-math.pi+.05)])
        self.assertAlmostEqual(sum(_motion(plus, minus)), .1)
        def offset(f, scale=1.):
            moved = poses(drift([frame(), f], 9, scale))[-1]
            true = f["T_local_camera"]
            rotation = moved[:3, :3] @ true[:3, :3].T
            return np.r_[moved[:2, 3]-true[:2, 3], math.atan2(rotation[1, 0], rotation[0, 0])]
        step = offset(frame(1.))
        np.testing.assert_allclose(offset(frame(yaw=1.)), step)
        np.testing.assert_allclose(offset(frame(81.)), 9 * step)
        np.testing.assert_allclose(offset(frame(1.), 2.), 2 * step)

    def test_first_anchor_calibration_cancels_map_gauge(self):
        truth = poses([frame(), frame(1.), frame(2.)])
        local = truth.copy()
        local[-1] = frame(2.1, yaw=.2)["T_local_camera"]
        gauge = np.array([[0, -1, 0, 4.], [1, 0, 0, 1.],
                          [0, 0, 1., 0], [0, 0, 0, 1.]])
        data = _track(gauge @ local, truth)
        self.assertAlmostEqual(data["exposure"], 3.)
        self.assertAlmostEqual(data["xy_sse_m2"], .01)
        self.assertAlmostEqual(data["yaw_sse_rad2"], .04)

    def test_diffusion_matches_expected_second_moments(self):
        source = [frame(), frame(1.), frame(10., .7)]
        rows = [_track(poses(drift(source, seed)), poses(source)) for seed in range(512)]
        exposure = sum(r["exposure"] for r in rows)
        xy = sum(r["xy_sse_m2"] for r in rows)
        yaw = sum(r["yaw_sse_rad2"] for r in rows)
        self.assertAlmostEqual(xy / (2 * exposure * XY_SIGMA_M**2), 1., delta=.2)
        self.assertAlmostEqual(yaw / (exposure * YAW_SIGMA_RAD**2), 1., delta=.2)
