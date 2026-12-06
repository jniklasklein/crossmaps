import unittest
import numpy as np

from collab_mask_tracks import SourceMaskTracks


def view(x=0,owner=False,second=False):
    h,w=96,144
    bgr=np.full((h,w,3),128,np.uint8);z=np.full((h,w),2.,np.float32)
    m=np.zeros((h,w),bool);m[24:66,29+x:66+x]=True
    z[m]=1;bgr[m]=[60,110,180];masks=[m];d=[np.array([1.,0.],np.float32)]
    if second:
        other=np.zeros_like(m);other[26:66,68+x:101+x]=True
        z[other]=1;bgr[other]=[60,115,179];masks.append(other);d.append(d[0])
    K=np.array([[150.,0,72.],[0,150.,48.],[0,0,1.]])
    existing=[]
    if owner:
        yy,xx=np.where(m[::3,::3]);p=np.column_stack([(xx*3-72)/150.,(yy*3-48)/150.,np.ones(len(xx))])
        existing=[dict(local_id='12',entity_id='5',points_camera=p,quality=.9)]
    return dict(bgr=bgr,depth=z,K=K,T_local_camera=np.eye(4),masks=masks,dino=d,clip=d,
                quality=[.94]*len(masks),existing_surfaces=existing)


class MaskTrackTests(unittest.TestCase):
    def test_birth_repeat_id_and_only_native_depth_pixels(self):
        tr=SourceMaskTracks();f=view()
        self.assertEqual(tr.observe(stamp_ns=1_000_000_000,**f),([],[]))
        f['depth'][30:35,40:45]=0
        ss,mm=tr.observe(stamp_ns=2_000_000_000,**f)
        self.assertEqual(len(ss),1);self.assertEqual(ss[0]['local_id'],'maskseg:1')
        self.assertEqual(mm[0][0],'mask:1'); self.assertTrue(np.all(f['depth'][mm[0][1]]==1))
        self.assertFalse(np.any(mm[0][1]&~f['masks'][0]))
        self.assertEqual(tr.observe(stamp_ns=2_000_000_000,**f),([],[]))

    def test_direct_owner_and_missing_dino_or_floor_veto(self):
        for kind in ('owner','invalid','flat','same_rgb_two_depths'):
            tr=SourceMaskTracks(); f=view(owner=kind=='owner')
            if kind=='invalid':f['dino']=[np.zeros(3)]
            if kind=='flat':f['depth'][:]=1
            if kind=='same_rgb_two_depths':f['depth'][24:45,29:66]=.50
            for t in (1,2):self.assertEqual(tr.observe(stamp_ns=t*10**9,**f),([],[]))

    def test_touching_neighbors_are_not_unioned_and_clear_does_not_recycle_ids(self):
        tr=SourceMaskTracks(); f=view(second=True)
        tr.observe(stamp_ns=1*10**9,**f);a,m=tr.observe(stamp_ns=2*10**9,**f)
        self.assertEqual(len(a),2)
        self.assertFalse(np.any(m[0][1]&m[1][1]));self.assertNotEqual(m[0][0],m[1][0])
        f['T_local_camera'][0,3]=3
        self.assertEqual(tr.observe(stamp_ns=3*10**9,**f),([],[]))
        b,_=tr.observe(stamp_ns=4*10**9,**f)
        self.assertTrue({s['entity_id'] for s in a}.isdisjoint(s['entity_id'] for s in b))

    def test_below_threshold_appearance_and_missing_depth_abstain(self):
        for bad in ('quality','depth','embedding'):
            tr=SourceMaskTracks(); f=view()
            if bad=='quality': f['quality']=[.29]
            if bad=='depth': f['depth'][:]=np.nan
            if bad=='embedding': f['dino']=[None]
            for t in (1,2):
                self.assertEqual(tr.observe(stamp_ns=t*10**9,**f),([],[]))
