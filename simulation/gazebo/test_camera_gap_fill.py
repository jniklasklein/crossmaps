from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from probe_camera_gap_fill import bracketing


class GapFillControls(unittest.TestCase):
    def setUp(self):
        self.seed=np.zeros((41,41),np.int32)
        self.bgr=np.full((41,41,3),100,np.uint8)
        self.depth=np.ones((41,41),np.float32)

    def render(self,other=None,axes=1):
        blocked=self.seed!=0
        if other is not None:blocked|=other
        out=bracketing(self.seed,blocked,self.bgr,self.depth,min_axes=axes)
        self.assertTrue(np.array_equal(out[self.seed>0],self.seed[self.seed>0]))
        return out

    def test_brackets_same_id_and_never_extrapolates(self):
        self.seed[20,[16,24]]=7
        richer=self.render()
        self.assertEqual(richer[20,20],7)
        self.assertEqual(richer[20,25],0)
        self.assertEqual(self.render(axes=2)[20,20],0)
        self.seed[[16,24],20]=7
        self.assertEqual(self.render(axes=2)[20,20],7)

    def test_competing_owners_and_raw_edges_veto(self):
        self.seed[20,[16,24]]=7
        self.seed[20,19]=3
        self.assertEqual(self.render()[20,20],0)
        self.seed[20,19]=0
        blocked=np.zeros_like(self.seed,bool);blocked[20,20]=True
        self.assertEqual(self.render(blocked)[20,20],0)
        self.bgr[20,19]=[20,200,30]
        self.assertEqual(self.render()[20,20],0)
        self.bgr[:]=100;self.depth[20,19]=1.4
        self.assertEqual(self.render()[20,20],0)
        self.depth[20,19]=np.nan
        self.assertEqual(self.render()[20,20],0)

    def test_crossing_interpolants_abstain(self):
        self.seed[20,[13,27]]=7;self.seed[[13,27],20]=9
        self.assertEqual(self.render()[20,20],0)
