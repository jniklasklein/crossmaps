import sys,unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from grade_peer_patch_opportunity import named,oracle,overlap


class PeerOpportunityTests(unittest.TestCase):
    def test_projected_sample_must_have_depth_coverage_and_consistent_label(self):
        depth=np.ones((12,12));K=np.array([[4,0,4],[0,4,4],[0,0,1]])
        labels=np.full((6,6),2); labels[:,3:]=3
        pts=np.array([[0,0,1],[.25,0,1],[0,0,1.3],[100,0,1],[0,0,-1.]])
        self.assertEqual(list(oracle(pts,K,depth,labels,2,own=False)),[2,-1,-1,-1,-1])
        depth[4,4]=.65
        self.assertEqual(oracle(pts[:1],K,depth,labels,2,own=False)[0],-1)

    def test_gap_between_same_label_and_owned_patch_is_preserved(self):
        self.assertIsNone(named(np.array([2,2,2,2,2,-1,-1])))
        self.assertIsNone(named(np.array([2,2,2,2,2,3,3,3,3,3])))
        self.assertEqual(named(np.array([2]*8+[3,-1])),2)
        self.assertFalse(overlap(5,12));self.assertFalse(overlap(7,40));self.assertTrue(overlap(10,40))
