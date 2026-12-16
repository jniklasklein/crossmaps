"""Synthetic no-leakage and independence checks for retroactive verification."""
from types import SimpleNamespace
import unittest

import numpy as np

from collab_retrieval_exchange import _GlobalIndex
from graph_retro22 import confirm, exposures, held_out, relative, schedules, score_new, texture_pool


def pose(x=0.):
    p = np.eye(4)
    p[0, 3] = x
    return p


class RetroTests(unittest.TestCase):
    def setUp(self):
        self.trial = SimpleNamespace(_distinct_views=lambda a, b: True)
        self.plan = {('A', 'B'): [('a', 'c'), ('b', 'd')]}
        self.views = {k: dict(T_local_camera=pose(x)) for k, x in zip('abcd', (0., 4., 1., 5.))}
        self.pool = {('a', 'c'): (pose(1.), ({1, 2}, {3, 4}), False),
                     ('b', 'd'): (pose(1.), ({3, 4}, {1, 2}), True)}

    def test_equal_budgets_exclude_old_checks_in_either_direction(self):
        groups = {'A': ['a', 'b'], 'B': ['c', 'd']}
        desc = {name: _GlobalIndex() for name in groups}
        for key in 'abcd':
            desc['A' if key in 'ab' else 'B'].add(dict(
                id=key, global_descriptor=[1., key in 'bd'], feature_space_id='test'))
        old = {frozenset(('c', 'a'))}
        prior = dict(a=pose(), b=pose(10), c=pose(9), d=pose(19))
        plans = schedules(groups, prior, desc, old, (1, 2))
        self.assertEqual(plans['pgo_1']['A', 'B'], [('b', 'c')])
        self.assertEqual(plans['dino_1']['A', 'B'], [('b', 'd')])
        for key, plan in plans.items():
            pairs = plan['A', 'B']
            self.assertNotIn(('a', 'c'), pairs)
            self.assertEqual(len(set(pairs)), 3 if key == 'exhaustive' else int(key[-1]))
        for name in ('dino', 'random'):
            alt = schedules(groups, {k: pose() for k in prior}, desc, old, (1, 2))
            self.assertEqual(plans[name+'_2'], alt[name+'_2'])

    def test_requires_two_new_fits_and_independent_captures(self):
        events, n, reused = confirm(self.plan, self.pool, self.views, self.trial)
        self.assertEqual((len(events), n, reused), (1, 2, 1))
        single = {('A', 'B'): [('a', 'c')]}
        self.assertFalse(confirm(single, self.pool, self.views, self.trial)[0])
        self.assertFalse(confirm(self.plan, self.pool, self.views, self.trial, strict=True)[0])
        unchanged = SimpleNamespace(_distinct_views=lambda a, b: False)
        self.assertFalse(confirm(self.plan, self.pool, self.views, unchanged)[0])
        for pose2, caps in [(pose(1.), ({2, 5, 6}, {1, 2})), (pose(2.), ({6, 9}, {1, 2}))]:
            self.pool['b', 'd'] = pose2, caps, False
            self.assertFalse(confirm(self.plan, self.pool, self.views, self.trial)[0])

    def test_exposure_history_tracks_owners_not_request_direction(self):
        centres = {k: dict(name='A' if k in 'ab' else 'B', index=100+i, level_camera=pose())
                   for i, k in enumerate('abcd')}
        bank = SimpleNamespace(keys=[('a', 'c'), ('b', 'd')], centres=centres)
        event = (1, 1, 0, ('B', 'A'), ('c', 'a'), ('d', 'b'))
        rows = {0: (pose(), ({1, 2}, {3, 4})), 1: (pose(), ({5, 6}, {7, 8}))}
        used = exposures(bank, [event], rows)
        self.assertEqual(used, {'A': {1, 2, 5, 6, 100, 101}, 'B': {3, 4, 7, 8, 102, 103}})
        rows[1] = pose(10.01), ({5, 6}, {7, 8})
        pool = texture_pool(bank, rows, {'A': {3}, 'B': {1}})
        self.assertEqual(list(pool), [('a', 'c')])
        self.assertFalse(pool['a', 'c'][2])
        self.assertTrue(texture_pool(bank, rows, {'A': {1}, 'B': set()})['a', 'c'][2])

    def test_holdout_is_the_complement_of_any_budgeted_check(self):
        eligible = [('a', 'c'), ('b', 'd'), ('c', 'b'), ('a', 'd')]
        plans = {'pgo_1': self.plan, 'exhaustive': {('A', 'B'): eligible}}
        tests = held_out(eligible, {frozenset(('b', 'c'))}, plans)
        self.assertEqual(tests, [('a', 'd')])
        self.assertIsNone(relative({}, [], {})['rmse_m'])
        self.assertEqual(relative(dict(a=pose(), d=pose(2)), tests,
                                  dict(a=pose(10), d=pose(12)))['rmse_m'], 0.)

    def test_proof_and_edge_counts_have_different_denominators(self):
        events, *_ = confirm(self.plan, self.pool, self.views, self.trial)
        known = {k: v['T_local_camera'] for k, v in self.views.items()}
        edges = [('a', 'c', pose(1), 1), ('b', 'd', pose(3), 1)]
        out = score_new(known, edges, events, set())
        self.assertEqual(out['edges'], dict(correct=1, wrong=1, unknown=0))
        self.assertEqual(out['proofs'], dict(correct=0, wrong=1, unknown=0))
        self.assertEqual(out['added_drive_pairs'], {'A+B': 'wrong'})
        del known['d']
        out = score_new(known, edges, events, {frozenset(('A', 'B'))})
        self.assertEqual(out['proofs']['unknown'], 1)
        self.assertEqual(out['added_drive_pairs'], {})


if __name__ == '__main__':
    unittest.main()
