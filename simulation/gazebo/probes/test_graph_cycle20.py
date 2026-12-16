"""Synthetic tests for graph-cycle support, scheduling and paired counting."""
from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np

from graph_cycle20 import cycle_errors, links, schedules, scheduled_hits, score


def pose(x=0., y=0., yaw=0.):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.]])


class Cycles(unittest.TestCase):
    def setUp(self):
        self.views = {k: dict(T_local_camera=pose(x))
                      for k, x in zip('abcdef', (100, 103, 110, 113, 120, 123))}
        self.trial = SimpleNamespace(_distinct_views=lambda a, b: True)
        self.pair = [('a', 'b'), ('c', 'd')]
        self.first = (set(range(5)), set(range(5)))
        self.last = (set(range(5, 10)), set(range(5, 10)))

    def check(self, M, N, tracks=None, pair=None):
        pair = pair or self.pair
        transforms = {}
        for (u, v), A in zip(pair, (M, N)):
            transforms[u, v] = (np.linalg.inv(self.views[v]['T_local_camera']) @ A
                                @ self.views[u]['T_local_camera'])
        return links(transforms, dict(zip(pair, (self.first, tracks or self.last))),
                     self.views, self.trial)

    def test_origin_can_accept_two_divergent_fits(self):
        edges = self.check(pose(), pose(yaw=.1))
        self.assertTrue(edges['origin', 'disjoint'])
        self.assertFalse(edges['local', 'disjoint'])

    def test_local_gate_ignores_map_origin_shift(self):
        pivot = pose(105.)
        N = pivot @ pose(yaw=.4) @ np.linalg.inv(pivot)
        edges = self.check(pose(), N)
        self.assertFalse(edges['origin', 'disjoint'])
        self.assertTrue(edges['local', 'disjoint'])
        self.assertTrue(self.check(pose(), pose(.179))['local', 'disjoint'])
        self.assertFalse(self.check(pose(), pose(.181))['local', 'disjoint'])

    def test_symmetric_endpoints_and_yaw(self):
        query = np.stack([pose(x)[:, 3] for x in (0., 1.)])
        target = np.stack([pose(x)[:, 3] for x in (0., 100.)])
        M, N = pose(), pose(yaw=1.)
        self.assertGreater(cycle_errors(M, N, query, target)[1], .18)
        self.assertAlmostEqual(cycle_errors(M, N, query, target)[1],
                               cycle_errors(np.linalg.inv(M), np.linalg.inv(N), target, query)[1])
        self.assertFalse(self.check(pose(), pose(yaw=7.1))['origin', 'reuse'])

    def test_ownership_differs_from_view_diversity(self):
        repeated = self.check(pose(), pose(), self.first)
        self.assertTrue(repeated['local', 'reuse'])
        self.assertFalse(repeated['local', 'fresh'])
        overlap = self.check(pose(), pose(), (set(range(4, 9)), self.last[1]))
        self.assertTrue(overlap['local', 'fresh'])
        self.assertFalse(overlap['local', 'disjoint'])
        shared = self.check(pose(), pose(), pair=[('a', 'b'), ('a', 'd')])
        self.assertFalse(any(shared.values()))
        self.trial._distinct_views = lambda a, b: False
        self.assertFalse(any(self.check(pose(), pose()).values()))

    def test_cycle_priority_still_requires_both_requests(self):
        ab, cd = self.pair
        af = ('a', 'f')
        other = ('c', 'b')
        order = [('a', 'd'), af, ('c', 'f'), other]
        edges = {frozenset(self.pair)}
        plans = schedules(order, {ab: 1., af: 2., cd: 3., other: 2.}, edges)
        self.assertEqual(order, plans['fixed'])
        self.assertEqual([af, cd], plans['score'][1::2])
        self.assertEqual([ab, cd], plans['paired'][1::2])
        self.assertEqual([], list(scheduled_hits(plans['score'], edges)))
        self.assertEqual([(ab, cd)], list(scheduled_hits(plans['paired'], edges)))
        self.assertEqual([af, other], schedules(order, {ab: 1., af: 1.}, set())['score'][1::2])

    def test_first_is_chronological_not_best(self):
        a, b, c = self.pair + [('e', 'f')]
        edges = {frozenset((a, c)), frozenset((b, c)), frozenset((a, b))}
        self.assertEqual([(a, b), (a, c), (b, c)], list(scheduled_hits([a, b, c], edges)))

    def test_direction_and_double_counting(self):
        ab, cd, ef = self.pair + [('e', 'f')]
        class Eval:
            known = set('abcdef')
            @staticmethod
            def judge(target, source, T, camera):
                # Correct iff q -> t. Both first decisions should pass.
                return dict(ok=target > source and camera and T[0, 3] < 2,
                            m=abs(T[0, 3]), deg=0., distance=8.)
        empty = (200, 0, {}, [])
        good = (200, 0, {ab: pose(), cd: pose(), ef: pose(3.)}, [(ab, cd), (cd, ef)])
        base = dict.fromkeys(permutations('uvwxyz', 2), empty)
        arms = dict.fromkeys(('e18', 'e19', 'e19_request'), base)
        arms['new'] = dict(base)
        arms['new']['u', 'v'] = arms['new']['v', 'u'] = good
        result = score({'global': arms}, Eval())['global']['new']
        self.assertEqual(result['first_correct'], 2)
        self.assertEqual(result['first_none'], 28)
        self.assertEqual(result['all_wrong'], 2)
        self.assertEqual(result['new_vs_e18'], 1)
        self.assertEqual(result['distinct_correct'], 1)
        self.assertEqual(result['new_vs_e18_pairs'], [['u', 'v']])
        self.assertEqual(result['failed_first']['directed_fits'], 0)
        self.assertEqual(result['failed_all']['m'], [3., 3.])


if __name__ == '__main__':
    unittest.main()
