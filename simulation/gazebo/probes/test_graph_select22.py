"""Synthetic tests for the E22 selector. No Kimera data or labels."""
from collections import Counter
import unittest

import numpy as np

from graph_select22 import (POLICIES, audit, decompose, discount, kernel, rank,
                            seed_tree, supports, update)


def toy():
    motion = {'A': {'ids': ['a', 'b']}, 'B': {'ids': ['c', 'd']}}
    edges = [('a', 'c', None, 0), ('b', 'd', None, 0), ('b', 'c', None, 1)]
    centres = {}
    for drive, row in motion.items():
        for i, key in enumerate(row['ids']):
            body = np.eye(4)
            body[0, 3] = i
            centres[key] = dict(body=body, name=drive)
    return motion, edges, centres


class Tests(unittest.TestCase):
    def test_seed_walk_restarts_in_proof_order(self):
        owners = dict(a='A', b='B', c='C')
        edges = [('b', 'c'), ('a', 'b'), ('a', 'c')]
        self.assertEqual(seed_tree(owners, edges, 'ABC'), [1, 0])
        with self.assertRaises(ValueError):
            seed_tree(owners, edges[:1], 'ABC')

    def test_resistance_update_matches_fresh_solve(self):
        motion, edges, _ = toy()
        K = kernel(motion, edges, [0])
        # Far pair spans two .01-variance odometry factors and the seed.
        np.testing.assert_allclose(np.diag(K), [1., 1.02, 1.01])
        np.testing.assert_allclose(update(K, 1), kernel(motion, edges, [0, 1]))

    def test_evidence_namespaces(self):
        a, b = ('A', 'track', 1), ('B', 'track', 1)
        c = ('A', 'capture', 1)
        self.assertEqual(discount([(a,), (b,), (c,)], Counter([a, a, c])),
                         (1/3+1+1/2)/3)

    def test_duplicated_reverse_proof_no_extra_credit(self):
        _, edges, _ = toy()
        events = [(1, 0, 0, None, 'ac', 'bd'), (2, 0, 1, None, 'db', 'ca'),
                  (1, 1, 0, None, 'ac', 'bc')]
        self.assertEqual(supports(edges, events), [1, 1, 1])

    def test_discount_changes_choice_without_changing_budget(self):
        motion, edges, centres = toy()
        K = kernel(motion, edges, [0])
        tokens = [[('repeat',)], [('repeat',)], [('novel',)]]
        for policy in POLICIES:
            order = rank(policy, edges, [0], tokens, [1, 2, 1], K, centres, 2)
            self.assertEqual(order, [0, 2 if 'independence' in policy else 1])
        np.testing.assert_allclose(np.diag(K), [1., 1.02, 1.01])

    def test_missing_pairs_and_reuse_reported(self):
        _, edges, _ = toy()
        ids = [[(('A', 'capture', 1),)]] * 3
        owners = dict(a='A', b='A', c='B', d='B', e='C')
        report = audit([0, 1], edges, ['layout']*3, ids, owners)
        self.assertEqual(report['withheld_pairs'], ['A+C', 'B+C'])
        self.assertEqual(report['unique'], {'capture': 1})
        self.assertEqual(report['uses'], {'capture': 2})

    def test_per_drive_uses_joint_fit(self):
        x = np.eye(3)
        # A separate fit per drive would erase both translations.
        matches = {n: (np.arange(3), x, 3) for n in ('a', 'b')}
        values = {'a': x + [1., 0, 0], 'b': x - [1., 0, 0]}
        self.assertEqual(decompose(values, matches), {'a': 1., 'b': 1.})


if __name__ == '__main__':
    unittest.main()
