import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from score_view_continuity import MeasuredViewMemory
from collab_mask_tracks import _Patch


def patch_at(x,appearance):
    yy,xx=np.mgrid[:6,:6]
    p=np.ascontiguousarray(np.column_stack((xx.ravel()*.01+x,yy.ravel()*.01,np.ones(36))),np.float32)
    return _Patch(p,p,p.mean(0),.08,np.array(appearance,np.float32),None,np.full(3,80.),1.)


class ViewContinuity(unittest.TestCase):
    def test_two_measured_views_can_bridge_appearance_change_but_not_neighbor(self):
        t=MeasuredViewMemory()
        first,second,last,now=[patch_at(0,d) for d in ([1,0],[0,1],[0,1],[0,1])]
        t.tracks[1]=(first,last,3,1)
        self.assertEqual(t._agreement(1,now),0)
        t.views[1]=[(last,np.eye(4))]
        self.assertEqual(t._agreement(1,now),0)  # same observation is not a second witness
        t.views[1]=[(second,np.eye(4))]
        self.assertGreater(t._agreement(1,now),.81)
        self.assertEqual(t._agreement(1,patch_at(.09,[0,1])),0)
