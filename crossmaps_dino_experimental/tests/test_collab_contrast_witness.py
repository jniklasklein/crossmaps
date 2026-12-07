import sys,unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collab_contrast_witness import ContrastWitnesses,_depth_gap,lift_pixels
from collab_config import validate_config
from collab_shared_projection import _footprint_palette


class ContrastTest(unittest.TestCase):
    def scene(self,seq,x=0,mode='separate',calibration='c'):
        h,w=96,144;f=120.;step=1
        z=np.full((h,w),1.8,np.float32);mask=[]
        shift=round(-x*f)
        for u in (42,68):
            m=np.zeros((h,w),bool);m[38:54,u+shift:u+shift+17]=True;z[m]=1.;mask.append(m)
        if mode=='solo':mask=mask[:1]
        if mode=='union':mask=[mask[0]|mask[1]]
        if mode=='merged':
            m=np.zeros_like(z,bool);m[38:54,42+shift:85+shift]=True;z[m]=1.;mask=[m]
        k=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
        pose=np.eye(4);pose[0,3]=x
        return dict(stamp=seq*300000000,depth=z,K=k,pose=pose,masks=mask,step=step,calibration=calibration,
                    dense=dict(features=np.ones((h//8,w//8,4),np.float32),meta=dict(orig_h=h,orig_w=w,
                    scale_x=1.,scale_y=1.,offset_x=0,offset_y=0,patch_size=8)))

    def test_two_independent_captures_confirm_separate_measured_parts(self):
        t=ContrastWitnesses()
        self.assertEqual(t.observe(**self.scene(1)),([],[]))
        self.assertEqual(t.observe(**self.scene(2)),([],[]))
        e,m=t.observe(**self.scene(3,.033,mode='union'))
        self.assertEqual(len(e),2);self.assertEqual(len(set(x['entity_id'] for x in e)),2)
        self.assertFalse((m[0][1]&m[1][1]).any());self.assertEqual([x['entity_id'] for x in e],[x[0] for x in m])
        self.assertTrue(all(np.allclose(x['points_camera'][:,2],1.) for x in e))
        self.assertEqual(t.observe(**self.scene(4,.05,'solo')),([],[]))
        self.assertEqual(t.observe(**self.scene(5,.05,'merged')),([],[]))
        repeated,_=t.observe(**self.scene(6,.05,'separate'))
        self.assertEqual({x['entity_id'] for x in e},{x['entity_id'] for x in repeated})

    def test_reset_never_reuses_ids_and_ignores_out_of_order(self):
        t=ContrastWitnesses()
        t.observe(**self.scene(1));old,_=t.observe(**self.scene(2,.033))
        self.assertTrue(old)
        self.assertEqual(t.observe(**self.scene(1,.05)),([],[]))
        self.assertEqual(t.observe(**self.scene(3,0,calibration='new')),([],[]))
        new,_=t.observe(**self.scene(4,.033,calibration='new'))
        self.assertTrue(new);self.assertFalse({x['entity_id'] for x in old}&{x['entity_id'] for x in new})

    def test_gap_requires_measured_opening_not_holes_or_paint(self):
        z=np.ones((12,12),np.float32);a,b=(1,3,1.),(9,3,1.)
        self.assertFalse(_depth_gap(a,b,z))
        z[3,4:7]=np.nan;self.assertFalse(_depth_gap(a,b,z))
        z[3,4:7]=2.;self.assertTrue(_depth_gap(a,b,z))

    def test_depth_lift_cannot_claim_occluder_and_config_defaults_off(self):
        d=np.ones((5,5),np.float32);d[1,1]=.5
        m=lift_pixels([('a',np.ones((3,3),bool))],d,2)[0][1];self.assertFalse(m[1,1])
        self.assertEqual(m.sum(),24);self.assertFalse(validate_config({})['perception']['contrast_witnesses'])
        with self.assertRaises(ValueError):validate_config({'perception':{'contrast_witnesses':1}})

    def test_histogram_and_sparse_fallback_match_signed_palette_reference(self):
        rng=np.random.default_rng(2026)
        for values in ([0],[-1,0,1,-2,7,-4,121],[-2147483648,2147483647,-1,0,8],
                       [-2147483648,-2147483647,-2147483643]):
            raw=rng.choice(np.array(values,np.int32),(40,53))
            names,out=_footprint_palette(raw);expected=sorted({x if x>0 else -x-1 for x in values if x>0 or x< -1})
            self.assertEqual(list(map(int,names)),expected)
            for value in values:
                num=expected.index(value)+1 if value>0 else -expected.index(-value-1)-2 if value< -1 else value
                self.assertTrue(np.all(out[raw==value]==num))
