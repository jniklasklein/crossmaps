import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collab_view_evidence import attach_view_evidence, patch_evidence


class RecentGraphDepthTest(unittest.TestCase):
    def setUp(self):
        k=np.array([[40.,0,16],[0,40.,16],[0,0,1]])
        self.a=dict(id='a',robot_id='a',session_id='s',stamp_ns=1,K=k,depth=np.full((32,32),2.),
                    calibration_id='c',T_local_camera=np.eye(4))
        self.b=dict(self.a,id='b',stamp_ns=1_000_000_001)
        self.p=np.array([[(x-16)/20,(y-16)/20,2.] for x in range(7,25,4) for y in range(8,26,4)])

    def test_depth_order_not_an_identity_or_removal(self):
        for z,state in ((1.2,'nearer_surface'),(2,'compatible_depth'),(2.6,'farther_surface'),
                        (0,'inconclusive'),(np.nan,'inconclusive')):
            b=dict(self.b,depth=np.full((32,32),z))
            result=patch_evidence(self.a,b,self.p)
            self.assertEqual(result['state'],state)
            self.assertEqual(sum(result[k] for k in ('nearer','farther','consistent','unknown','outside_or_duplicate')),result['rays'])

    def test_old_session_edge_pixels_and_repeated_rays_abstain(self):
        for attrs in [dict(session_id='s2'),dict(robot_id='b'),dict(stamp_ns=90_000_000_000),dict(calibration_id=None)]:
            self.assertIsNone(patch_evidence(self.a,dict(self.b,**attrs),self.p))
        b=dict(self.b,depth=self.b['depth'].copy())
        b['depth'][::2,::2]=np.nan
        self.assertEqual(patch_evidence(self.a,b,self.p)['state'],'inconclusive')
        self.assertIsNone(patch_evidence(self.a,self.b,np.repeat(self.p[:1],40,axis=0)))
        self.assertIsNone(patch_evidence(dict(self.a,depth=self.a['depth']+1),self.b,self.p))

    def test_graph_preserves_identity_and_ignores_outside_sessions(self):
        self.a['surfaces']=[dict(entity_id='8',points_camera=self.p)]
        self.b['surfaces']=[]
        n=dict(id='mine',members=[dict(robot_id='a',session_id='s',local_id='8')])
        g=dict(nodes=[n],edges=[],captures=[{'robot_id':'a','id':i['id']} for i in (self.a,self.b)])
        attach_view_evidence(g,[self.a,self.b,dict(self.a,id='stale',session_id='old',stamp_ns=8_000_000_001)])
        self.assertEqual(n['view_evidence'],[dict(patch_evidence(self.a,self.b,self.p),robot_id='a',session_id='s',
                                                 reference_capture='a',checked_capture='b')])
        self.assertEqual((g['edges'],n['id']),([], 'mine'))
        attach_view_evidence(g,[])
        self.assertNotIn('view_evidence',n)
