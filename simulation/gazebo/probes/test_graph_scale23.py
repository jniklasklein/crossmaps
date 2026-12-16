import unittest

import numpy as np

from graph_scale23 import estimate, estimate_step, rescale
from graph_bearing23 import ray_step
from graph_temporal23 import suffix


class TestScale(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[4., 2., 1.], [5., 2., 1.], [6., 3., 1.]])
        self.d = np.array([2., 0., 0.])
        self.y = self.x + .1*self.d

    def test_reverse_motion(self):
        self.assertAlmostEqual(estimate_step(self.x, self.y, self.d), .9)
        self.assertAlmostEqual(estimate_step(self.y, self.x, -self.d), .9)
        self.assertIsNone(estimate_step(self.x[:2], self.y[:2], self.d))
        self.assertIsNone(estimate_step(self.x, self.y + [0., .3, 0.], self.d))

    def test_far_ray_immune_to_depth(self):
        zero = np.zeros(3)
        self.assertAlmostEqual(ray_step(self.x*1.3, self.y, self.d, zero, self.d), .9)
        self.assertAlmostEqual(ray_step(self.x, self.d+(self.y-self.d)*.9, self.d,
                                        zero, self.d, near=False), .9)

    def test_unobservable_forward_travel(self):
        x = np.arange(4., 7.)[:, None]*self.d
        self.assertIsNone(ray_step(x, x, self.d, np.zeros(3), self.d))

    def test_fallback(self):
        self.assertEqual(estimate([(1, 2, .8)]*9)['scale'], 1.)
        self.assertAlmostEqual(estimate([(1, 2, .8)]*10)['scale'], .8)

    def test_motion_not_mutated(self):
        run = dict(xyz=self.x.copy(), indices=[0, 2], level=np.stack([np.eye(4)]*2))
        result = rescale(run, .9)
        np.testing.assert_array_equal(run['xyz'], self.x)
        np.testing.assert_allclose(result['xyz'][0], self.x[0])
        np.testing.assert_allclose(result['level'][1, :3, 3], self.x[0]+.9*(self.x[2]-self.x[0]))
        np.testing.assert_array_equal(run['level'][:, :3, 3], 0.)

    def test_suffix_excludes_prefix_and_keeps_true_stride(self):
        t = np.arange(21)
        x = np.stack([t, t**2, t%2], axis=1)
        idx = np.delete(t, 6)
        run = dict(t=t, xyz=x, indices=t)
        result = suffix(run, (idx, .9*x[idx], len(t)), {'a': .9})
        self.assertEqual(result['pairs'], 5)
        self.assertEqual(result['nodes'], 15)
        self.assertAlmostEqual(result['errors']['a']['length_sse'], 0.)
