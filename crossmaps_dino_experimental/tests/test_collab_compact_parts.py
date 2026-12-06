import unittest
from unittest.mock import patch
import numpy as np
from collab_compact_parts import CompactPartTracks,compact_support
from collab_contact_regions import candidates


def fixture():
    h,w=120,240
    rgb=np.full((h,w,3),80,np.uint8);z=np.full((h,w),2.5,np.float32)
    for x,color in ((60,[10,75,160]),(84,[150,55,60])):
        rgb[49:75,x:x+24]=color;z[49:75,x:x+24]=1.2
    K=np.array([[205,0,120],[0,205,60],[0,0,1.]])
    dense=dict(features=np.ones((12,24,4),np.float32),meta=dict(orig_w=w,orig_h=h,scale_x=1.,
        scale_y=1.,offset_x=0.,offset_y=0.,patch_size=10))
    return dict(bgr=rgb,depth=z,K=K,T_local_camera=np.eye(4),dense=dense,existing_surfaces=[])

class CompactParts(unittest.TestCase):
    def test_small_partial_mask_continues_an_owner_but_cannot_birth_its_neighbor(self):
        t=CompactPartTracks(small_continuation=True);args=fixture()
        y,x=np.mgrid[:6,:6];p=np.column_stack((x.ravel()*.01,y.ravel()*.01,np.ones(36))).astype(np.float32)
        m=np.zeros(args['depth'].shape,bool);m[45:51,60:66]=True
        row=lambda pts,span:(m,1,pts,span,np.full(3,80.),1.)
        with patch('collab_compact_parts.capture_dino',return_value=np.array([1.,0.],np.float32)), patch(
                'collab_compact_parts.regions',return_value=[row(p,.08)]):
            t.observe(stamp_ns=1,**args)
        for offset,expect in ((.2,[]),(0.,['mask:part:1'])):
            with patch('collab_compact_parts.capture_dino',return_value=np.array([1.,0.],np.float32)), patch(
                    'collab_compact_parts.regions',side_effect=[[],[row(p+[offset,0,0],.065)]]):
                ss,_=t.observe(stamp_ns=1_000_000_001 if offset else 2_000_000_001,**args)
            self.assertEqual([s['entity_id'] for s in ss],expect)
            self.assertEqual(t.next_id,1)

    def test_multiscale_silhouettes_only_return_observed_interiors(self):
        args=fixture();rgb,z=args['bgr'],args['depth']
        proposed=candidates(rgb,z,2)
        self.assertGreaterEqual(len(proposed),2);self.assertLessEqual(len(proposed),96)
        for p in proposed:
            self.assertTrue(np.all(z[::2,::2].ravel()[p]==np.float32(1.2)))
        self.assertEqual(candidates(rgb,np.ones_like(z),2),[])

    def test_adjacent_distinct_objects_need_repeat_and_own_silhouettes(self):
        tr=CompactPartTracks();args=fixture()
        self.assertEqual(tr.observe(stamp_ns=1,**args),([],[]))
        ss,ms=tr.observe(stamp_ns=1_000_000_001,**args)
        self.assertEqual(len(ss),2);self.assertEqual(len({s['entity_id'] for s in ss}),2)
        self.assertFalse(np.any(ms[0][1]&ms[1][1]))
        for _,m in ms:self.assertTrue(np.all(args['depth'][m]==np.float32(1.2)))
        self.assertEqual(tr.observe(stamp_ns=1_000_000_001,**args),([],[]))
        for s in ss:self.assertLessEqual(len(compact_support(s['points_camera'])),96)

    def test_paint_without_depth_boundary_and_missing_descriptor_abstain(self):
        for setting in ('flat','no_dino'):
            args=fixture();t=CompactPartTracks()
            if setting=='flat':args['depth'][:]=1.2
            else:args['dense']=None
            for time in (1,1_000_000_000):
                self.assertEqual(t.observe(stamp_ns=time,**args),([],[]))

    def test_budget_and_discontinuity_do_not_reuse_old_ids(self):
        t=CompactPartTracks(max_tracks=1,limit=1);args=fixture();ids=[]
        for time in (1,1_000_000_000,41_000_000_000,42_000_000_000):
            ss,_=t.observe(stamp_ns=time,**args)
            if ss:ids.append(ss[0]['entity_id'])
        self.assertEqual(len(ids),2);self.assertNotEqual(*ids)
