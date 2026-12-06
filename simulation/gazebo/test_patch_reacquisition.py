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
from collab_patch_reacquisition import visible, mutual_support,ReacquiringCompactPartTracks


class ReacquisitionTest(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[100.,0.,16.],[0.,100.,16.],[0.,0.,1.]])
        xy=np.indices((7,7)).reshape(2,-1).T
        self.p=np.column_stack(((xy-3)/100,np.ones(len(xy)))).astype(np.float32)
        self.z=np.ones((32,32),np.float32)

    def test_depth_disagrees_empty_or_foreground_occluded(self):
        self.assertIsNotNone(visible(self.p,np.eye(4),self.K,self.z,1))
        self.assertIsNone(visible(self.p,np.eye(4),self.K,self.z*.4,1))
        self.assertIsNone(visible(self.p,np.eye(4),self.K,self.z*2.,1))
        self.assertIsNone(visible(self.p*0,np.eye(4),self.K,self.z,1))

    def test_same_mask_must_explain_original_and_latest_witnesses(self):
        pose=np.eye(4);vis=visible(self.p,pose,self.K,self.z,1)
        around=np.zeros_like(self.z,dtype=bool);around.ravel()[vis]=True
        prior=SimpleNamespace(p=self.p,radius=.12)
        self.assertIsNotNone(mutual_support(self.p,around,prior,prior,vis,vis))
        self.assertIsNone(mutual_support(self.p,around,prior,prior,vis,vis+10))
        # Covering both projections in the 2-D mask is not sufficient: most
        # actual fresh 3-D points on this candidate are on an adjacent object.
        rival=self.p+np.array([.095,0,0],dtype=np.float32)
        self.assertIsNone(mutual_support(rival,around,prior,prior,vis,vis))

    def test_live_reacquisition_only_draws_current_pixels_without_advancing_history(self):
        step=2
        yy,xx=np.mgrid[4:12,4:12];yy=yy.ravel();xx=xx.ravel()
        pts=np.column_stack(((xx*step-16)/100,(yy*step-16)/100,np.ones(len(xx)))).astype(np.float32)
        bgr=np.full((32,32,3),127,np.uint8);lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
        d=np.array([1,0],np.float32);local=SimpleNamespace(p=pts,color=lab[0,0].astype(float),dino=d,
                                                            radius=.2,mid=np.median(pts,axis=0))
        tr=ReacquiringCompactPartTracks(); track=(local,local,2_000_000_000,1_000_000_000)
        tr.tracks={7:track}
        z=self.z.copy();z[11,11]=.3;bgr[15,15]=0
        kw=dict(stamp_ns=3_000_000_000,T_local_camera=np.eye(4),K=self.K,depth=z,bgr=bgr,
                dense='test',existing_surfaces=[])
        with patch('collab_patch_reacquisition.candidates',return_value=[yy*16+xx]), \
             patch('collab_patch_reacquisition.capture_dino',return_value=d):
            surfaces,overlays=tr.reacquire(kw,([],[]))
            self.assertEqual(len(surfaces),1)
            eid,mask=overlays[0]
            self.assertEqual(eid,surfaces[0]['entity_id']);self.assertEqual(eid,'mask:part:7')
            self.assertEqual(mask.sum(),surfaces[0]['support_points'])
            self.assertFalse(mask[11,11] or mask[15,15] or mask[0,0])
            self.assertIs(tr.tracks[7],track)
            tr.tracks[8]=track
            self.assertEqual(tr.reacquire(kw,([],[])),([],[]))  # tied neighboring owner
            tr.tracks={7:(local,local,2_000_000_000,2_000_000_000)}
            self.assertEqual(tr.reacquire(kw,([],[])),([],[]))  # never confirms first sighting

    def test_cross_turn_shadow_needs_changed_later_view_and_refuses_rivals(self):
        from shadow_cross_turn_parts import propose
        def frame(i,eid):
            return dict(stamp_ns=i*1_000_000_000,source_id='s',seq=i,surfaces=[dict(entity_id=eid)])
        frames=[frame(i,'mask:part:1') for i in (1,2)]+[frame(i,'mask:part:2') for i in (5,6)]
        def measured(f,s):
            return (f,None,np.zeros(3),None,None)
        with patch('shadow_cross_turn_parts.obs',side_effect=measured),patch('shadow_cross_turn_parts.capture_score',return_value=.9):
            self.assertEqual(len(propose(frames,lambda a,b:True)[0]),1)
            self.assertEqual(propose(frames,lambda a,b:not (a['seq']>=5 and b['seq']>=5))[0],[])
            rival=[frame(i,'mask:part:3') for i in (1,2)]
            self.assertEqual(propose(frames+rival,lambda a,b:True)[0],[])
