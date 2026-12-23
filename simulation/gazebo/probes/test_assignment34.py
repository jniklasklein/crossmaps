"""Only part assignment changes. In particular, never count a sibling twice."""
from itertools import permutations
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import collab_assignment34 as model
from test_independent33 import camera, peer, IDENTITY


class AssignmentTests(TestCase):
    def test_partial_assignment_matches_brute_force(self):
        rng = np.random.default_rng(42)
        for n, m in [(1, 3), (3, 5), (5, 3), (4, 4)]:
            for _ in range(10):
                w = rng.random((n,m))
                w[w < .6] = 0
                x = w if n <= m else w.T
                optimum = max(sum(x[k,j] for k,j in enumerate(p))
                              for p in permutations(range(max(n,m)), min(n,m)))
                i, j = np.nonzero(w)
                result = model._solve(i, j, w[i,j], None, None, False)
                self.assertEqual(len(set(i[result])), len(result))
                self.assertEqual(len(set(j[result])), len(result))
                self.assertAlmostEqual(w[i[result], j[result]].sum(), optimum)

    def test_greedy_trap_and_abstention(self):
        # Greedy takes 0.90 + 0.10; exact partial matching takes 0.85 + 0.82.
        a = SimpleNamespace(scale=np.ones(3))
        i, j = np.array([0,0,1,1,2]), np.array([0,1,0,1,2])
        affinity = np.array([.85,.90,.10,.82,.089])
        result = model._select(a,None,i,j,affinity,'HG')
        self.assertEqual(list(result), [0,3])

    def test_distance_context_changes_a_choice_but_siblings_cannot(self):
        # Only one of the alternatives is 1 m from the matched anchor.
        a = SimpleNamespace(owners=np.arange(2), distances=np.array([[0,1],[1,0]]))
        b = SimpleNamespace(owners=np.arange(3), distances=np.array(
            [[0, .7, 1], [.7, 0, .3], [1, .3, 0]]))
        i, j = np.array([0,1,1]), np.arange(3)
        scores = np.array([.93,.75,.70])
        def solve(graph):
            return list(model._solve(i,j,scores,a,b,graph))
        self.assertEqual(solve(False), [0,1])
        self.assertEqual(solve(True), [0,2])
        a.owners[1] = 0
        self.assertEqual(solve(True), [0,1])

    def test_expanded_requires_mutual_preference_after_compact(self):
        a = SimpleNamespace(scale=np.array([.5, 1., .5, .5]))
        b = SimpleNamespace()
        i, j = np.array([0,1,2,2,3]), np.array([0,0,1,2,1])
        weights = np.array([.9,.7,.6,.7,.4])
        for method in ('HG','GC'):
            self.assertEqual(list(model._select(a,b,i,j,weights,method)), [1,3])

    def test_identical_assignments_preserve_control_vote_and_geometry(self):
        a = model.query(camera(labels=[None,1,1,4])).objects
        b = peer(camera(labels=[1,2,3,3])).objects
        old = model.correspond(a,b,IDENTITY,'N')
        for method in ('HG','GC'):
            new = model.correspond(a,b,IDENTITY,method)
            self.assertEqual(old.pairs, new.pairs)
            np.testing.assert_array_equal(old.agreement, new.agreement)
            self.assertEqual(old.score, new.score)
            self.assertEqual(model.correspond(None,b,IDENTITY,method).score, 0.)
            self.assertEqual(model.rerank(None,[('first',0,None),('later',1,None)],None,method),
                             'first')
        with self.assertRaises(ValueError):
            model.correspond(a,b,IDENTITY,'other')
