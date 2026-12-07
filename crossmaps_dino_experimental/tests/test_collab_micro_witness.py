import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collab_micro_witness import View, MicroBank, compare, independent, packet


class MicroWitnessTests(unittest.TestCase):
    def frame(self, i=0, **kwargs):
        x=np.linspace(-.08,.08,16)
        p=np.stack([x,x*.25,x*0+1.],axis=1)
        f=dict(robot_id='a',session_id='a0',feature_space_id='d',calibration_id='k',
               T_local_camera=np.eye(4),stamp_ns=i*400_000_000,seq=i,depth=np.ones((40,60)),
               K=np.array([[40,0,30],[0,40,20],[0,0,1.]]))
        f.update(kwargs)
        row=dict(entity_id='e',quality=.8,points_camera=p,dino=np.array([0.,1.]))
        f['surfaces']=[row]
        return f,row

    def test_depth_checked_and_independent_exposures_only(self):
        b=MicroBank();f,row=self.frame();v=packet(row,f,'s',np.eye(4))
        self.assertIsNotNone(v); f['depth'][:]=2.
        self.assertIsNone(packet(row,f,'s',np.eye(4)))
        for i in range(6):
            f,row=self.frame(i)
            if i>=4:f['T_local_camera'][0,3]=.08
            b.add(f,'s',np.eye(4))
        self.assertEqual(len(next(iter(b.views.values()))),2)
        self.assertGreater(b.nbytes(),0)
        f,_=self.frame(7,session_id='replacement');b.add(f,'s',np.eye(4))
        self.assertEqual(len(next(iter(b.views.values()))),1)

    def test_mutual_margin_pose_invalidation_and_no_label_crossing(self):
        a,b=MicroBank(),MicroBank()
        for i in range(2):
            for name,bank in [('a',a),('b',b)]:
                f,row=self.frame(i,robot_id=name)
                f['T_local_camera'][0,3]=i*.09
                bank.add(f,name,np.eye(4))
        t={k:np.eye(4) for k in ('a','b')}
        self.assertEqual(len(compare(a,b,t)),1)
        self.assertFalse(compare(a,b,{'a':np.eye(4)}))
        k=next(iter(b.views));b.views[(*k[:-1],'other')]=b.views[k]
        self.assertFalse(compare(a,b,t))
