"""Sparse cycles must not assume which pairs actually met."""
from itertools import product
import unittest

import numpy as np

from terminal_cycle import ANGLE, LIMIT, Edge, agrees, triangles
from terminal_sparse_cycles import support, supports
from test_terminal_cycle import fleet, pose


def certificate(i,j,x=0.,theta=0.):
    return Edge(i,j,(),pose(x,theta=theta))


def square_closes(edges):
    for k in range(4):
        a,b,c,d = edges[k:]+edges[:k]
        if not agrees(np.linalg.inv(d.T), c.T @ (b.T @ a.T)):
            return False
    return True


class SparseTests(unittest.TestCase):
    def test_graph_is_observed_per_subset(self):
        edges = fleet(4)
        # AB=0 AC=1 AD=2 BC=3 BD=4 CD=5
        subsets = {'empty':[], 'tree':[0,3,5], 'tail':[0,1,3,5],
                   'square':[0,3,5,2], 'diamond':[0,1,2,3,5], 'full':range(6)}
        actual = supports(edges,subsets)
        for name,ids in subsets.items():
            trial = support([edges[i] for i in ids])
            self.assertEqual(actual[name],{k:{ids[i] for i in v} for k,v in trial.items()})
            witnessed = {'empty':[], 'tree':[], 'tail':[0,1,3]}.get(name,ids)
            self.assertEqual(actual[name]['joint'],set(witnessed))
            self.assertEqual(actual[name]['cycle'],set(witnessed))
            self.assertEqual(actual[name]['triangle'],set() if name=='square' else set(witnessed))

    def test_thresholds_and_origins(self):
        ring = [certificate(i,(i+1)%4) for i in range(4)]
        ring[0] = certificate(0,1,LIMIT)
        self.assertEqual(support(ring)['cycle'],set(range(4)))
        ring[0] = certificate(0,1,LIMIT+.00001)
        self.assertFalse(support(ring)['cycle'])
        for delta in (-.00001,.00001):
            ring[0] = certificate(0,1,theta=ANGLE+delta)
            self.assertEqual(bool(support(ring)['cycle']),delta<0)
        ring[0] = certificate(0,1,10)
        ring[3] = Edge(3,0,(),np.linalg.inv(pose(10,theta=.04)))
        self.assertTrue(agrees(np.linalg.inv(ring[3].T),ring[0].T))
        self.assertFalse(support(ring)['cycle'])  # lever arm at other origins

    def test_joint_checks_square_even_when_all_triangles_close(self):
        edges = [certificate(i,(i+1)%4,.06) for i in range(4)]
        edges.extend([certificate(0,2),certificate(1,3)])
        self.assertEqual(len(list(triangles(edges))),4)
        arms = support(edges)
        self.assertEqual(arms['triangle'],set(range(6)))
        self.assertEqual(arms['cycle'],arms['triangle'])
        self.assertFalse(arms['joint'])  # 24 cm around outer cycle

    def test_single_choice_on_shared_link(self):
        # ABC needs AC=-.10; ACD needs AC=.25. The outside square closes
        # at .15 m; adjacent triangles each close within .10 m individually.
        edges = [certificate(0,1),certificate(1,2),certificate(2,3),
                 certificate(3,0,-.15),certificate(0,2,-.10),certificate(0,2,.25)]
        arms = support(edges)
        self.assertEqual(arms['triangle'],set(range(6)))
        self.assertTrue(square_closes(edges[:4]))
        self.assertFalse(arms['joint'])
        edges.append(certificate(0,2,.1))
        self.assertEqual(support(edges)['joint'],{0,1,2,3,6})

    def test_bad_bridge_and_bad_chord(self):
        edges = [certificate(i,(i+1)%4) for i in range(4)]
        edges.extend([certificate(0,2,5.),certificate(2,3,6.)])
        parts = supports(edges,{'tail':[0,1,4,5], 'ring':range(4), 'chord':range(5)})
        self.assertFalse(parts['tail']['joint'])
        self.assertEqual(parts['ring']['joint'],set(range(4)))
        self.assertEqual(parts['chord']['cycle'],set(range(4)))
        self.assertFalse(parts['chord']['joint'])
        edges.append(certificate(0,2))
        # ABC can close and the bad CD bridge cannot be confirmed.
        self.assertEqual(supports(edges,{'tail':[0,1,4,5,6]})['tail']['joint'],{0,1,6})
        # The bad chord has a good alternative; coverage recovers.
        self.assertEqual(support(edges)['joint'],{0,1,2,3,6})

    def test_each_witness_need_not_be_the_same_world(self):
        edges = [certificate(0,1),certificate(1,2),certificate(2,0),
                 certificate(0,1,10.),certificate(1,2,-10.)]
        self.assertEqual(support(edges)['joint'],set(range(5)))

    def test_duplicate_triggers_and_large_subset_masks(self):
        edges = fleet(4)*11
        queries = {k:set(range(k%7,len(edges),7)) for k in range(185)}
        for k,r in supports(edges,queries).items():
            self.assertEqual(r['joint'],queries[k])
            self.assertEqual(r['triangle'],queries[k])

    def test_visit_evidence_survives_duplicate_trigger(self):
        edges = fleet(3)  # AB, CA (reverse), BC
        edges.append(Edge(0,1,(12,1,2,3),edges[0].T))
        visits = list(range(13))
        visits[0] = visits[5]  # A reused a visit in the first AB fit and CA
        visits[1] = visits[4]  # B and C may use the same local cluster label
        subsets = {'old':[0,1,2], 'new':[1,2,3], 'both':range(4)}
        actual = supports(edges,subsets,visits)
        expected = supports(edges,subsets)
        for key in subsets:
            ids = actual[key].pop('apart')
            self.assertEqual(ids,set() if key=='old' else {1,2,3})
            self.assertEqual(actual[key],expected[key])

    def test_separated_square_includes_wraparound(self):
        edges = fleet(4)
        ring = [edges[i] for i in (0,3,5,2)]  # AB, BC, CD, AD
        visits = [i//4 for i in range(24)]
        self.assertEqual(support(ring,visits)['apart'],set(range(4)))
        visits[10] = visits[0]  # AD second source shares a visit with AB
        arms = support(ring,visits)
        self.assertFalse(arms['apart'])
        self.assertEqual(arms['joint'],set(range(4)))
        self.assertEqual(arms['cycle'],set(range(4)))

    def test_brute_force_triangle_and_square_agreement(self):
        rng = np.random.default_rng(42)
        edges = [certificate(i,(i+1)%4,rng.normal(0,.15),rng.normal(0,.08))
                 for i in range(4) for _ in range(6)]
        accepted = set()
        for ids in product(*(range(6*j,6*j+6) for j in range(4))):
            if square_closes([edges[i] for i in ids]):
                accepted.update(ids)
        self.assertEqual(support(edges)['cycle'],accepted)
        edges.extend([certificate(0,2),certificate(3,1)])
        self.assertEqual(support(edges)['triangle'],{i for t in triangles(edges) for i in t})

    def test_invalid_fleet_or_subset(self):
        with self.assertRaises(ValueError):
            support(fleet(4)+[certificate(4,0)])
        with self.assertRaises(ValueError):
            support([certificate(1,1)])
        with self.assertRaises(ValueError):
            supports(fleet(4),{'malformed':[-1]})
        with self.assertRaises(ValueError):
            support(fleet(3),visits=[1,2])
