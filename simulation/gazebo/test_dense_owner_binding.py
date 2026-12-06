import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from shadow_dense_owner_binding import candidate_votes,projected


class DenseOwnerBinding(unittest.TestCase):
    def test_current_measured_footprint_not_an_overlapping_box(self):
        m=np.zeros((30,32),bool);m[8:18,10:20]=1
        yy,xx=np.where(m);good=(yy*32+xx)[::3]
        votes,rivals=candidate_votes(m,{'good':good,'neighbor':good+11})
        self.assertEqual([v[1] for v in votes],['good']);self.assertEqual(rivals,{'good'})
        # A broad owner containing the dense pixels but mostly living outside
        # cannot become the owner of this dense object.
        votes,_=candidate_votes(m,{'merged':np.flatnonzero(np.ones_like(m))})
        self.assertFalse(votes)
        votes,rivals=candidate_votes(m,{'good':good,'part-rival':good[::2]})
        self.assertEqual(rivals,{'good','part-rival'})

    def test_occluded_owner_points_do_not_vote(self):
        K=np.array([[40,0,0],[0,40,0],[0,0,1.]])
        xy=np.mgrid[:4,:4].reshape(2,-1).T*4
        p=np.column_stack((xy/40,np.ones(len(xy))))
        frame=dict(id='capture',session_id='session',robot_id='A',K=K,depth=np.ones((40,40)),
                   surfaces=[dict(entity_id='old',local_id='s',points_camera=p)])
        self.assertEqual(len(projected(frame,{})),1)
        self.assertFalse(projected(dict(frame,depth=frame['depth']*.5),{}))
