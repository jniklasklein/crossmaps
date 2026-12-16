import unittest

import numpy as np

from graph_oracle22 import oracle, spread


class TestDiagnostic(unittest.TestCase):
    def test_exact_direction_and_unknown_preserved(self):
        a, b = np.eye(4), np.eye(4)
        a[:2, :2] = [[0, -1], [1, 0]]
        b[0, 3] = 2.
        prev = [('a', 'b', np.eye(4), 1), ('b', 'c', a, 0)]
        result = oracle(prev, dict(a=a, b=b))
        np.testing.assert_allclose(result[0][2][:3, 3], [0, -2, 0])
        self.assertEqual(result[0][3], 1)
        self.assertIs(result[1][2], a)
        np.testing.assert_array_equal(prev[0][2], np.eye(4))

    def test_maximum_reduction_not_merely_longest_gap(self):
        owners = dict(a='A', b='A', c='A', d='A', e='B')
        arcs = dict(a=0., b=7., c=7.1, d=10., e=0.)
        rows = [('d', 'e'), ('b', 'e')]
        self.assertEqual(spread(rows, owners, arcs, 1, initial=[('a', 'e')]), [('b', 'e')])

    def test_quota_and_exhaustion(self):
        owners = dict(a='A', b='B', c='C')
        arcs = dict(a=0., b=0., c=0.)
        rows = [('a', 'b'), ('c', 'a')]
        for seed in [None, 42]:
            self.assertEqual(spread(rows, owners, arcs, 1, quotas={('A', 'C'): 1}, seed=seed),
                             [('c', 'a')])
        with self.assertRaises(ValueError):
            spread(rows, owners, arcs, 2, quotas={('A', 'B'): 2})
        with self.assertRaises(ValueError):
            spread(rows, owners, arcs, 3)
