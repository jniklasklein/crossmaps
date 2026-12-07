import unittest
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collab_witness_slots import WitnessSlots, compact_sites


def frame(i, **k):
    return dict(dict(seq=i,robot_id='a',session_id='a0',feature_space_id='d',calibration_id='k',
                     T_local_camera=np.eye(4),stamp_ns=i*300_000_000,sites={},
                     K=np.array([[40,0,20],[0,40,20],[0,0,1.]]),depth=np.ones((40,60))),**k)


class WitnessSlotTests(unittest.TestCase):
    def test_sites_require_finite_independently_described_measured_extent(self):
        x=np.linspace(0,.15,18)
        p=np.stack([x,x*0,x*0+1.],axis=1)
        row=dict(dino=np.array([1.,0.]),quality=.8,points_camera=p)
        self.assertEqual(len(compact_sites(frame(0,surfaces=[row,row]))),1)
        self.assertFalse(compact_sites(frame(0,surfaces=[dict(row,dino=None),dict(row,points_camera=p[:3])])))
        self.assertFalse(compact_sites(frame(0,surfaces=[row],depth=np.ones((40,60))*.5)))
        self.assertEqual(list(compact_sites(frame(0,surfaces=[row,dict(row,points_camera=p+[.19,0,0])])).values()),[2,2])

    @patch('collab_witness_slots.compact_sites',lambda f:f['sites'])
    def test_one_capture_per_grant_no_clone_and_equal_score_keeps_original(self):
        s=WitnessSlots()
        self.assertIsNone(s.step(frame(0,sites={'bad':2})))
        self.assertEqual(s.step(frame(1),True)['seq'],1)
        self.assertIsNone(s.step(frame(2,sites={'a':2})))
        self.assertEqual(s.step(frame(3),True)['seq'],2)
        self.assertEqual(s.step(frame(4),True)['seq'],4)
        s.step(frame(5,sites={'a':2}))
        self.assertEqual(s.step(frame(6,sites={'a':2}),True)['seq'],6)

    @patch('collab_witness_slots.compact_sites',lambda f:f['sites'])
    def test_time_pose_gap_scope_contradiction_and_storage_guards(self):
        far=np.eye(4);far[0,3]=.25
        def replay(**k):
            s=WitnessSlots();s.step(frame(0),True);s.step(frame(1,sites={'x':2}))
            self.assertEqual(s.step(frame(2,**k),True)['seq'],2)
        for item in ({'T_local_camera':far},{'stamp_ns':2_000_000_000},{'session_id':'b'},{'calibration_id':'new'}):
            replay(**item)
        s=WitnessSlots();s.step(frame(0),True);s.step(frame(1,sites={'a':2}))
        self.assertIsNone(s.step(frame(2,integration_allowed=False)))
        self.assertEqual(s.step(frame(3),True)['seq'],3)
        s.step(frame(4,sites={'z':2}))
        self.assertEqual(s.step(frame(5),True,allow_replacement=lambda a,b:False)['seq'],5)
        with self.assertRaises(ValueError):s.step(frame(5))
