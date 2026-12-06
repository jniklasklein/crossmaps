import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from shadow_unassigned import candidate


class ShadowUnassigned(unittest.TestCase):
    @staticmethod
    def views():
        rng=np.random.default_rng(177)
        points=rng.uniform(-.2,.2,size=(80,3))
        v=[]
        for i in range(3):
            T=np.eye(4); T[0,3]=i*.18
            v.append(dict(stamp=i,pose=T,thumb=rng.standard_normal((8,8)),points=points.copy(),dino=np.eye(3)[0]))
        return v

    def test_compact_stable_object_from_independent_views(self):
        self.assertTrue(candidate(self.views()))

    def test_duplicate_views_and_planar_patches_do_not_pass(self):
        v=self.views()
        self.assertFalse(candidate([v[0]]*3))
        for x in v: x['points'][:,2]=0
        self.assertFalse(candidate(v))

    def test_one_bad_member_prevents_three_way_consensus(self):
        v=self.views(); v[2]['dino']=np.eye(3)[1]
        self.assertFalse(candidate(v))
        v=self.views(); v[2]['points']+=.8
        self.assertFalse(candidate(v))


if __name__=='__main__':
    unittest.main()
