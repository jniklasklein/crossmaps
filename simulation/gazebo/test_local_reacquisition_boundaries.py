import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'crossmaps_dino_experimental'))
sys.path.insert(0,str(Path(__file__).parent/'probes'))
from diagnose_local_handoffs import disjoint_episodes,named
from replay_local_reacquisition_boundaries import WitnessClipped
from shadow_local_reobservation import predict


class LocalHandoffTests(unittest.TestCase):
    def test_strict_grading_does_not_count_one_lucky_mask_or_skip_unknowns(self):
        self.assertIsNone(named(['pot']))
        self.assertIsNone(named(['pot','pot',None]))
        self.assertEqual(named(['can','can','can','can',None]),'can')
        self.assertTrue(disjoint_episodes([1,3],[4,6]))
        self.assertFalse(disjoint_episodes([1,5],[2,4]))
        self.assertFalse(disjoint_episodes([1,5],[5,7]))

    def test_continuation_does_not_own_adjacent_same_color_and_depth(self):
        step=2;K=np.array([[100.,0.,16.],[0.,100.,16.],[0.,0.,1.]])
        yy,xx=np.mgrid[4:12,4:12]
        pts=np.column_stack(((xx.ravel()*step-16)/100,(yy.ravel()*step-16)/100,np.ones(xx.size))).astype(np.float32)
        bgr=np.full((32,32,3),127,np.uint8);d=np.array([1.,0.],np.float32)
        patch3d=SimpleNamespace(p=pts,color=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)[0,0].astype(float),dino=d,
                                radius=.2,mid=np.median(pts,axis=0))
        tr=WitnessClipped();orig=(patch3d,patch3d,2_000_000_000,1_000_000_000)
        tr.tracks={7:orig}
        kw=dict(stamp_ns=3_000_000_000,T_local_camera=np.eye(4),K=K,depth=np.ones((32,32),np.float32),
                bgr=bgr,dense='fixture',existing_surfaces=[])
        # Joined proposal: mostly the original 8x8 patch, plus a strip of
        # identical color and depth extending >4 cm beyond either witness.
        yy,xx=np.mgrid[4:12,4:15];flat=yy.ravel()*16+xx.ravel()
        with patch('collab_patch_reacquisition.candidates',return_value=[flat]), \
                patch('collab_patch_reacquisition.capture_dino',return_value=d), \
                patch('replay_local_reacquisition_boundaries.capture_dino',return_value=d) as pool:
            surfaces,overlays=tr.reacquire(kw,([],[]))
        self.assertEqual(len(overlays),1)
        label,mask=overlays[0];self.assertEqual(label,'mask:part:7')
        self.assertTrue(mask[8:24,8:24].all())
        self.assertFalse(mask[:,26:].any())
        self.assertEqual(surfaces[0]['support_points'],int(mask.sum()))
        self.assertLess(float(surfaces[0]['points_camera'][:,0].max()),.10)
        self.assertEqual(pool.call_count,1)
        self.assertIs(tr.tracks[7],orig)
        # The appearance of a strip must not rescue a remeasured core that
        # fails its own appearance check after trimming.
        with patch('collab_patch_reacquisition.candidates',return_value=[flat]), \
                patch('collab_patch_reacquisition.capture_dino',return_value=d), \
                patch('replay_local_reacquisition_boundaries.capture_dino',return_value=-d):
            self.assertEqual(tr.reacquire(kw,([],[])),([],[]))

    def test_shadow_handoff_needs_two_prior_direct_witnesses_and_no_tie(self):
        y,x=np.mgrid[-.08:.081:.02,-.08:.081:.02]
        pts=np.column_stack((x.ravel(),y.ravel(),np.ones(x.size))).astype(np.float32)
        def frame(i,owners,robot='a'):
            ss=[dict(local_id=str(j),entity_id=u,quality=.9,points_camera=pts,
                     dino=np.asarray([1.,0.]),clip=None) for j,u in enumerate(owners)]
            return dict(id=str(i),robot_id=robot,session_id='session',feature_space_id='feature',
                        stamp_ns=i*10**9,T_local_camera=np.eye(4),surfaces=ss,
                        K=np.array([[100.,0.,16.],[0.,100.,16.],[0.,0.,1.]]),
                        rgb=np.ones((32,32,3),np.uint8),depth=np.ones((32,32),np.float32))
        early=[frame(1,['7']),frame(2,['7'])]
        cur=frame(3,[None])
        self.assertEqual([x[1:4] for x in predict(early+[cur])[0]],[('3','0','7')])
        self.assertFalse(predict([cur])[0]);self.assertFalse(predict(early[:1]+[cur])[0])
        self.assertFalse(predict(early+[frame(3,[None],robot='b')])[0])
        self.assertFalse(predict([frame(1,['7','8']),frame(2,['7','8']),cur])[0])
        self.assertFalse(predict(early+[frame(3,[None,'other'])])[0])
