"""Direction, graph conditioning, and shortlist invariants for E22."""
import unittest

import numpy as np

from collab_retrieval_exchange import _GlobalIndex
from graph_request22 import allocate, resistance


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.motion = {'A': {'ids': list('abc')}, 'B': {'ids': list('def')}}
        self.edges = [('a', 'd', np.eye(4), 1)]

    def test_queries_do_not_act_as_edges(self):
        # A chain has one unit loop resistance plus 0.01 per odometry hop.
        pairs = [('b', 'd'), ('c', 'f'), ('f', 'c')]
        values = resistance(self.motion, self.edges, pairs)
        np.testing.assert_allclose(list(values.values()), [1.01, 1.04, 1.04])
        single = resistance(self.motion, self.edges, [('c', 'f')])
        self.assertAlmostEqual(single['c', 'f'], values['c', 'f'])

    def test_equal_budgets_from_the_same_nearest_unrequested_pool(self):
        prior = {}
        descriptors = {key: _GlobalIndex() for key in self.motion}
        for side, run in self.motion.items():
            for key, x in zip(run['ids'], (0, 10, 30) if side == 'A' else (0, 11, 33)):
                prior[key] = np.eye(4)
                prior[key][0, 3] = x
                descriptors[side].add(dict(id=key, global_descriptor=[1., key in 'bc'],
                                           feature_space_id='test'))
        old = {frozenset(('d', 'a'))}
        plans = allocate(self.motion, self.edges, prior, descriptors, old, (1, 2))
        pair = ('A', 'B')
        self.assertEqual(plans['pgo_1'][pair], [('b', 'e')])
        self.assertEqual(plans['resistance_1'][pair], [('c', 'f')])
        for policy in ('pgo', 'dino', 'random', 'resistance'):
            for n in (1, 2):
                requested = set(plans[f'{policy}_{n}'][pair])
                self.assertEqual(len(requested), n)
                nearest = [('b', 'e'), ('c', 'f'), ('b', 'd'), ('a', 'e')]
                self.assertTrue(requested <= set(nearest[:2*n]))


if __name__ == '__main__':
    unittest.main()
