"""Motion-only checks: frame direction, identifiability and transfer isolation."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import kimera_handeye as he


def route(n=40, scale=1., seed=42):
    rng = np.random.default_rng(seed)
    P = np.tile(np.eye(4), (n, 1, 1))
    P[:, :3, 3] = np.cumsum(rng.normal(size=(n, 3)), axis=0)
    P[:, :3, :3] = Rotation.from_rotvec(.4 * rng.normal(size=(n, 3))).as_matrix()
    X = he.transform(np.array([.03, -.06, .02, .10, -.05, .07]))
    W = he.transform(np.array([.6, -.2, 1., 5., -20., 10.]))
    Q = W @ P @ X
    Q[:, :3, 3] /= scale
    return P, Q, X


class TestHandEye(unittest.TestCase):
    def test_right_correction_and_world_gauge(self):
        ref, vio, expected = route()
        _, a, b = he.motions(ref, vio)
        p, jac = he.fit(a, b)
        np.testing.assert_allclose(he.transform(p), expected, atol=1e-8)
        self.assertEqual(he.observability(jac)['numerical_rank'], 6)
        self.assertLess(he.score(p, a, b)['translation_m'], 1e-8)

    def test_free_scale_is_nuisance_only(self):
        ref, vio, expected = route(scale=1.031)
        _, a, b = he.motions(ref, vio)
        p, _ = he.fit(a, b, scale=True)
        self.assertAlmostEqual(np.exp(p[6]), 1.031, places=7)
        np.testing.assert_allclose(he.transform(p), expected, atol=1e-8)

    def test_vertical_lever_arm_unobservable_on_planar_motion(self):
        ref, _, _ = route()
        ref[:, :3, :3] = Rotation.from_euler('y', np.arange(len(ref))*.1).as_matrix()
        ref[:, 1, 3] = 0.
        _, a, b = he.motions(ref, ref)
        _, jac = he.fit(a, b)
        info = he.observability(jac)
        self.assertEqual(info['numerical_rank'], 5)
        self.assertAlmostEqual(abs(info['weakest_direction'][4]), 1.)
        self.assertLess(info['conditional_sensitivity'][4], 1e-8)

    def test_no_turns_no_translation_calibration(self):
        ref, _, _ = route()
        ref[:, :3, :3] = np.eye(3)
        _, a, b = he.motions(ref, ref)
        _, jac = he.fit(a, b)
        self.assertEqual(he.observability(jac)['numerical_rank'], 3)
        _, active = he.freeze([he.audit(({}, ref, ref))])
        self.assertFalse(any(active[3:]))

    def test_transfer_never_uses_target_for_fit(self):
        ref, vio, X = route()
        source = he.audit((dict(robot='first'), ref, vio))
        good = he.transfer(source, (dict(robot='second'), ref, vio))
        bad = he.transfer(source, (dict(robot='third'), ref, ref))
        np.testing.assert_allclose(good['estimate'], bad['estimate'])
        self.assertLess(good['fitted']['translation_m'], 1e-7)
        self.assertGreater(bad['fitted']['translation_m'], .01)
        p, active = he.freeze([source])
        self.assertTrue(all(active))
        np.testing.assert_allclose(he.transform(p), X, atol=1e-7)

    def test_freeze_disagreement_and_weak_excitation(self):
        ref, vio, _ = route()
        left = he.audit(({}, ref, vio))
        right = he.audit(({}, ref, vio))
        right['rigid']['estimate'][0] *= -1
        left['free_scale']['delete_block_sd'][3] = 10.
        right['rigid']['observations']['conditional_sensitivity'][5] = 0.
        p, active = he.freeze([left, right])
        self.assertEqual(active, [False, True, True, False, True, False])
        np.testing.assert_array_equal(p[[0, 3, 5]], np.zeros(3))

    def test_malformed_stream(self):
        ref, vio, _ = route()
        with self.assertRaises(ValueError):
            he.motions(ref, vio[:-1])
        vio[0, :3, :3] *= -1
        with self.assertRaises(ValueError):
            he.motions(ref, vio)


if __name__ == '__main__':
    unittest.main()
