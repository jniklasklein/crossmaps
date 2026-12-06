from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from replay_boundary_consensus import counts, membership, ratios


class BoundaryScoringTests(unittest.TestCase):
    def test_abstention_not_relabelling_and_void(self):
        # Incoming local-only and ambiguous IDs must not be credited to either
        # class. A painted void point isn't good or bad.
        labels=np.array([1,1,-1,2,1,2])
        pred=np.array([1,1,1,1,-13,0])
        lookup=np.array([0,1])
        self.assertEqual(counts(pred,labels,lookup)[1].tolist(),[2,3,3])
        self.assertEqual(counts(pred,labels,lookup)[2].tolist(),[0,0,2])
        pred[3]=0
        self.assertEqual(ratios(counts(pred,labels,lookup)[1])['iou'],.666667)
        self.assertEqual(counts(pred,labels,lookup)[2].tolist(),[0,0,2])

    def test_membership_not_credited_for_old_or_mixed_parent(self):
        e={'state':'accepted','active':True,'alignment_valid':True,'compatible_current':True,'members':['a','b']}
        snap={'global_entities':[{'id':'g','members':[{'id':'a'},{'id':'b'}]},
                                 {'id':'h','members':[{'id':'c'}]}],
              'entity_links':[e,dict(e,compatible_current=False,members=['a','c'])]}
        self.assertEqual(membership(snap),{'a':'g','b':'g'})
        snap['entity_links'][1]['compatible_current']=True
        with self.assertRaises(ValueError):membership(snap)


if __name__=='__main__':unittest.main()
