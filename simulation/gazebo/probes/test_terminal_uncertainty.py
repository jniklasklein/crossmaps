import math
import unittest

import numpy as np

from terminal_drift import XY_SIGMA_M, YAW_SIGMA_RAD
from terminal_uncertainty import BASE_M, CHI2_95_3, check, cumulative_cost, residuals


def step(x=0., z=0., yaw=0.):
    """Horizontal translation in optical camera coordinates."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, -s, x], [0, 1, 0, 0.],
                     [s, 0, c, z], [0, 0, 0, 1.]])


class Uncertainty(unittest.TestCase):
    def test_motion_cost_tracks_each_rover_in_receipt_order(self):
        def frame(robot, x, yaw):
            c, s = math.cos(yaw), math.sin(yaw)
            pose = np.array([[s, 0, c, x], [-c, 0, s, 0.],
                             [0, -1, 0, .1], [0, 0, 0, 1.]])
            return dict(robot_id=robot, T_local_camera=pose)
        frames = [frame("a", 0., 3.), frame("b", 50., 0.), frame("a", 1., -3.),
                  frame("b", 50., 0.), frame("b", 60., .2), frame("a", 6., -3.)]
        np.testing.assert_allclose(cumulative_cost(frames),
                                   [0., 0., 1.+2*math.pi-6., 0., 10.2, 2*math.pi])

    def test_no_motion_is_legacy_ball_in_batched_loops(self):
        loops = np.stack([[step(x), step()] for x in (.12, .20, .09, .40)])
        loops = loops.reshape(2, 2, 2, 4, 4)
        d, a, n = residuals(loops, np.zeros((2, 2)))
        np.testing.assert_allclose(d, [[.12, .20], [.09, .40]])
        np.testing.assert_allclose(n, (d / BASE_M)**2)
        np.testing.assert_array_equal(a, np.zeros((2, 2)))
        np.testing.assert_array_equal(check(loops, np.zeros((2, 2))),
                                      [[True, False], [True, False]])

    def test_shared_heading_rotates_baseline_not_radial_or_vertical(self):
        # A long measured displacement after considerable prior motion. A yaw
        # residual changes lateral alignment much more than radial alignment.
        costs = [[100., 101.], [0., 0.]]
        lateral = [step(25.), step(-25., .3)]
        radial = [step(25.), step(-24.7)]
        vertical = [step(25.), step(-25.)]
        vertical[1][1, 3] = .19
        self.assertTrue(check(lateral, costs))
        self.assertFalse(check(radial, costs))
        self.assertFalse(check(vertical, costs))
        self.assertFalse(check(lateral, [[0., 1.], [0., 0.]]))
        np.testing.assert_allclose(residuals(vertical, costs)[2], (.19 / BASE_M)**2)

    def test_large_covariance_does_not_remove_hard_limits(self):
        costs = [[150., 151.], [0., 0.]]
        chain = [step(50.), step(-50., .6)]
        np.testing.assert_array_equal(check(chain, costs, cap_m=np.array([.50, 2.])),
                                      [False, True])
        chain = [step(), step()]
        c, s = math.cos(.13), math.sin(.13)
        chain[1][1:3, 1:3] = [[c, -s], [s, c]]  # pitch, no yaw
        self.assertFalse(check(chain, costs))

    def test_forward_and_reverse_jacobians_against_finite_differences(self):
        # Two independent trajectories; second traversed backwards in time.
        first = [step(1., 3., .2), step(15., 9., -.5), step(.6, 2., .8)]
        end = step(.23, .17, .01)
        chain = first + [np.linalg.inv(np.linalg.multi_dot(first)) @ end]
        costs = [(0., 0.), (60., 100.), (0., 0.), (30., 5.)]
        cov = np.eye(3) * BASE_M**2 / CHI2_95_3
        eps = 1e-6
        for i in (1, 3):
            a, b = costs[i]
            cov += np.diag([1., 0., 1.]) * XY_SIGMA_M**2 * abs(b-a)
            for left, right, variance in [(1, 1, min(a, b)), (a>b, b>a, abs(b-a))]:
                def endpoint(t):
                    modified = list(chain)
                    modified[i] = step(yaw=-left*t) @ chain[i] @ step(yaw=right*t)
                    return np.linalg.multi_dot(modified)[:3, 3]
                jac = (endpoint(eps)-endpoint(-eps)) / (2*eps)
                cov += variance * YAW_SIGMA_RAD**2 * np.outer(jac, jac)
        delta = end[:3, 3]
        score = delta @ np.linalg.inv(cov) @ delta / CHI2_95_3
        d, a, n = residuals(chain, costs)
        self.assertAlmostEqual(d, np.linalg.norm(delta))
        self.assertAlmostEqual(a, .01)
        self.assertAlmostEqual(n, score)

    def test_reexpressing_loop_with_its_gravity_is_invariant(self):
        steps = np.array([step(30., 1., .2), step(-29., 1., -.2)])
        costs = [[40., 70.], [0., 0.]]
        basis = np.eye(4)
        basis[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        np.testing.assert_allclose(residuals(steps, costs),
                                   residuals(basis @ steps @ basis.T, costs, up=(0, 0, -1)))
        with self.assertRaises(ValueError):
            residuals(steps, [[0., -1.], [0., 0.]])
