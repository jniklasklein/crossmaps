import copy
import unittest

import numpy as np

from challenge_cache import freeze, thaw
from challenge_fallback import isolated, triples
from challenge_joint import closes, joint
from challenge_replay import score, revise
from terminal_cycle import Edge
from test_s3e_replay import view


def pose(x=0.):
    T = np.eye(4)
    T[0,3] = x
    return T


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.rooms = {'rover_a','rover_b','rover_c'}
        self.edges = [Edge(1,0,(1,0,2,0),pose()),  # a single reused A image
                      Edge(2,1,(4,3,6,5),pose()),
                      Edge(0,2,(8,7,10,9),pose())]
        self.frames = [view(i,'rover_'+r,0) for i,r in enumerate('abbbcbccaca')]
        self.poses = {tuple(e.frames[q:q+2]):pose() for e in self.edges for q in (0,2)}

    def select(self, ids=(0,1,2), edges=None, material=lambda p:False, positive=lambda p:True):
        return joint(self.frames,self.poses,edges or self.edges,
                     {p:i for i,p in enumerate(self.poses)},ids,self.rooms,positive,material)

    def test_direct_evidence_on_every_leg_only(self):
        first, picks, stats = self.select()
        self.assertEqual(picks,first)
        self.assertEqual(set(picks),{(0,1),(1,2),(0,2)})
        self.assertEqual(stats['witness'],dict(distinct=11,checks=8,worst_m=0.,worst_deg=0.))
        self.assertFalse(self.select(ids=(1,2))[1])
        self.assertFalse(self.select(material=lambda p:p==(1,0))[1])
        self.assertFalse(self.select(positive=lambda p:p==(4,3))[1])
        self.rooms.remove('rover_b')
        self.assertFalse(self.select()[1])

    def test_closure_requires_both_fits_and_their_combinations(self):
        # Each isolated change is inside the limit. Together they fail it.
        self.poses[1,0] = pose(.11)
        self.assertTrue(self.select()[1])
        self.poses[4,3] = pose(.11)
        first, robust, _ = self.select()
        self.assertTrue(first)
        self.assertFalse(robust)

    def test_canonical_inversion(self):
        for p in self.poses:
            self.poses[p] = pose(.2 if p[0] > 6 else -.1)
        self.assertTrue(self.select()[1])

    def test_distinct_captures_between_legs_and_within_strong_sides(self):
        for replacement in [(4,1,6,5),(4,3,6,3)]:
            e = self.edges.copy()
            e[1] = Edge(2,1,replacement,pose())
            for p in (replacement[:2],replacement[2:]):
                self.poses[p] = pose()
            self.assertFalse(self.select(edges=e)[1])

    def test_rotated_lever_arm(self):
        T = pose()
        a = np.radians(4.)
        T[:2,:2] = [[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
        origins = [np.zeros((2,3)) for _ in range(3)]
        self.assertTrue(closes([T,pose(),pose()],origins))
        origins[-1][1,0] = 3.
        self.assertFalse(closes([T,pose(),pose()],origins))
        self.assertFalse(closes([pose(.181),pose(),pose()],origins))

    def test_eligibility_and_mutual_pairs(self):
        self.assertEqual(isolated([0,1,0,3],list('abab')),{'a'})
        pairs = [(1,0),(3,2),(5,4)]
        order = dict(zip(pairs,range(3)))
        edges = [Edge(0,1,pairs[i]+pairs[j],pose()) for i,j in [(0,1),(0,2),(1,2)]]
        self.assertEqual(list(triples(edges,[0,1,2],order)),[tuple(pairs)])
        self.assertFalse(list(triples(edges,[0,1],order)))
        with self.assertRaises(ValueError):
            list(triples(edges,[0],{pairs[0]:2,pairs[1]:1}))

    def test_protect_direct_and_depth(self):
        pairs = list(self.poses)[:2]
        records = [(pairs[0]+pairs[1],pose(),['scene','depth'])]
        veto = {p:dict(scene=True,pair=True) for p in pairs}
        r,audit = revise(self.frames,records,self.poses,veto)
        self.assertEqual(r[0][-1],['scene','depth'])
        self.assertFalse(audit['local_checks'])

    def test_hash_binding_even_when_no_fits(self):
        order = {(1,0):0}
        bank = freeze(self.frames,{(1,0):dict(ok=False)},order)
        self.assertEqual(thaw(self.frames,bank)[0],order)
        self.frames[0]['depth'][0,0] = 5
        with self.assertRaises(ValueError):
            thaw(self.frames,bank)

    def test_missing_is_not_success(self):
        picks = dict(picks={'robust':[dict(pairs=[[1,0],[2,0]])]})
        packet = dict(order=list('abc'),results=dict(full=dict(original=picks,revised=copy.deepcopy(picks))))
        bank = dict(poses=[((1,0),pose()),((2,0),pose())])
        for x,expected in [(0.,'unscored'),(1.,'wrong')]:
            score(packet,bank,dict(a=pose(),b=pose(x),c=None))
            self.assertEqual(picks['picks']['robust'][0]['outcome'],expected)


if __name__ == '__main__':
    unittest.main()
