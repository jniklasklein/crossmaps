import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from dense_registration_gate import gate_prepared, _reproject


def patch(fid,robot):
    shape=np.array([160,120]);yy,xx=np.mgrid[16:105:14,16:145:16]
    uv=np.stack([xx.ravel(),yy.ravel()],axis=1);z=np.full(len(uv),1.5)
    K=np.array([[150.,0,80],[0,150,60],[0,0,1.]])
    xyz=np.column_stack([(uv[:,0]-80)*z/150,(uv[:,1]-60)*z/150,z])
    return dict(id=fid,robot=robot,K=K,shape=shape,uv=uv,xyz=xyz,
                colors=np.full((len(uv),3),85.,np.float32),probes=xyz.copy(),
                dense_depth=np.full((30,40),1.5,np.float32),dense_bgr=np.full((30,40,3),85,np.uint8))


class TestRegistration(unittest.TestCase):
    def test_abstains_for_wrong_transform_and_repeated_positions(self):
        pairs=[];poses={}
        for i,delta in enumerate([0,.5,1.]):
            a=patch(f'a{i}','a');b=patch(f'b{i}','b');ix=np.arange(len(a['uv']));pairs.append((a,b,ix,ix))
            for f in (a,b):
                pose=np.eye(4);pose[0,3]=delta;poses[f['id']]=pose
        self.assertTrue(gate_prepared(pairs,poses)['healthy'])
        for _,b,_,_ in pairs:poses[b['id']][0,3]+=.4
        self.assertFalse(gate_prepared(pairs,poses)['healthy'])
        self.assertFalse(gate_prepared(pairs,{k:np.eye(4) for k in poses})['healthy'])
        self.assertFalse(gate_prepared([],poses)['healthy'])

    def test_photometric_disagreement_is_not_certified_by_geometry(self):
        a=patch('a','a');b=patch('b','b');b['dense_bgr'][:]=240
        agreement,count=_reproject(a,b,np.eye(4),np.eye(4))
        self.assertGreater(count,28);self.assertEqual(agreement,0.)

    def test_second_rover_alone_can_supply_baseline(self):
        poses={};pairs=[]
        for i,travel in enumerate((0.,.18,.36)):
            a=patch(f'parked{i}','a');b=patch(f'moving{i}','b')
            # Same planar world points, seen from B after translation.
            b['xyz'][:,0]-=travel
            b['uv'][:,0]-=int(travel*150/1.5)
            inside=b['uv'][:,0]>0
            ix=np.flatnonzero(inside)
            poses[a['id']]=np.eye(4);poses[b['id']]=np.eye(4)
            poses[b['id']][0,3]=travel
            pairs.append((a,b,ix,ix))
        report=gate_prepared(pairs,poses)
        self.assertTrue(report['healthy']);self.assertAlmostEqual(report['support_baseline_m'],.36)


if __name__=='__main__':unittest.main()
