"""Rotation, origin, independence and fleet controls for the cycle probe."""
from itertools import combinations
import unittest

import numpy as np

from terminal_cycle import CERT, Edge, decide, score, triangles


def pose(x=0.,y=0.,theta=0.):
    c,s = np.cos(theta),np.sin(theta)
    return np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,0.],[0.,0.,0.,1.]])


def fleet(n):
    origins = [pose(4,-2,1.3),pose(-1,-3,-.4),pose(0,7,.35),pose(2,2,2.4)]
    result = []
    for i,(a,b) in enumerate(combinations(range(n),2)):
        if i%2:
            a,b = b,a
        result.append(Edge(a,b,tuple(range(4*i,4*i+4)),np.linalg.inv(origins[b]) @ origins[a]))
    return result


class CycleTests(unittest.TestCase):
    def test_reverse_direction_and_wire(self):
        edges = fleet(3)
        copies = [Edge.decode(e.packet()) for e in edges]
        self.assertEqual(len(edges[0].packet()),CERT.size)
        self.assertEqual(list(triangles(copies)),[(0,2,1)])
        for old,new in zip(edges,copies):
            self.assertEqual(old.frames,new.frames)
            self.assertTrue(np.array_equal(old.T,new.T))
        copies[1].T = np.linalg.inv(copies[1].T)
        self.assertEqual(list(triangles(copies)),[])

    def test_origin_specific_lever_arm(self):
        edges = [Edge(0,1,(1,2,3,4),pose(10)),
                 Edge(1,2,(5,6,7,8),pose()),
                 Edge(0,2,(9,10,11,12),pose(10,theta=.04))]
        # At A, translation agrees exactly, rotation differs by just 2.3°.
        # At B the same rotation produces a 40cm discrepancy.
        self.assertEqual(list(triangles(edges)),[])

    def test_same_camera_reuse(self):
        edges = fleet(3)
        edges[1].frames = (1,9,10,12)
        arms,d = decide(edges,3)
        self.assertEqual(arms['all'],{0,1,2})
        self.assertEqual(arms['disjoint_any'],set())
        self.assertEqual(d['disjoint_triangles'],0)

    def test_count_robots_not_repeated_compatible_cycles(self):
        edges = fleet(3)
        arms,d = decide(edges+edges,4)
        self.assertEqual(d['triangles'],8)
        self.assertEqual(len(arms['any']),6)
        self.assertEqual(arms['all'],set())
        arms,d = decide(fleet(4),4)
        self.assertEqual(d['triangles'],4)
        self.assertEqual(len(arms['disjoint_all_unambiguous']),6)

    def test_competing_consistent_but_wrong_world(self):
        true = fleet(3)
        rival = [Edge(e.source,e.target,e.frames,pose()) for e in true]
        arms,_ = decide(true+rival,3)
        self.assertEqual(arms['all_unambiguous'],set())
        row = score(arms['all'],true+rival,[2,2,2,0,0,0])
        self.assertEqual(row['correct'],3)
        self.assertEqual(row['wrong'],3)
        self.assertEqual(len(row['both']),3)
        self.assertFalse(row['correct_only'])
