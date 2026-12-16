"""Cross-drive identity, evidence ordering and combining verified alternatives."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from full_control import compare
from full_data import covered_times
from full_fusion import camera_pose, first_support, route
from full_fusion_score import tally
from full_runner import EXPECTED, sealed
from full_semantic import extent


def T(x):
    pose = np.eye(4)
    pose[0,3] = x
    return pose


class Distinct:
    def _distinct_views(self, a, b):
        return a['id'] != b['id']


class DriveTests(unittest.TestCase):
    def test_require_complete(self):
        size,t,_ = EXPECTED['thoth']
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/'manifest.json'
            m = dict(owner='thoth',t0=t,bag_bytes=size,bag_sha256='1'*64,
                     hz=6,samples=6,blocks=[dict(frames=6)])
            f.write_text(json.dumps(m))
            self.assertEqual(len(sealed(f,'thoth')),64)
            for change in (dict(owner='hathor'),dict(bag_bytes=size-1),dict(samples=7)):
                f.write_text(json.dumps(dict(m,**change)))
                with self.assertRaises(ValueError):
                    sealed(f,'thoth')

    def test_no_sensor_extrapolation(self):
        times = [[i] for i in range(7)]
        self.assertEqual(covered_times(range(7),np.array(times[1:]),np.array(times[:5])),(1,5))
        with self.assertRaises(ValueError):
            covered_times([0,2,1], None, None)
        self.assertEqual(extent([[1,-149]]),320)
        self.assertEqual(extent([[-250,0]]),560)

    def test_control_and_order(self):
        a,b = ({'level_camera':T(t)} for t in (3.,-4.))
        np.testing.assert_allclose(camera_pose(a,b,T(8)),T(1))
        with self.assertRaises(ValueError):
            compare(dict(pilot=True,cohort=1),dict(pilot=True,cohort=2))

    def test_support_uses_two_distinct_agreeing_views(self):
        bank = {k:dict(id=k,T_local_camera=T(i)) for i,k in enumerate('abc')}
        keys = [('a','b'),('c','b')]
        fits = {keys[0]:T(2),keys[1]:T(4)}
        self.assertIsNone(first_support(keys[:1],fits,bank,Distinct()))
        self.assertEqual(first_support(keys,fits,bank,Distinct())['step'],2)
        fits[keys[1]] = T(6)
        self.assertIsNone(first_support(keys,fits,bank,Distinct()))

    def test_visual_priority_and_dense_veto(self):
        views = {k:[dict(id=k,T_local_camera=T(0))] for k in ('a','b')}
        order = dict(global_=[['a','b']])
        lane = dict(query='a',peer='b',order=order,verified=[
                    dict(keys=['a','b'],camera=T(4),veto=False,extra=0)])
        layout = {('a','b'):(T(2),T(3),'dense')}
        with patch('full_fusion.MajorityHistory') as h:
            row = route(lane,views,layout,Distinct())
            self.assertEqual(row['fits'][0]['source'],'visual')
            h.return_value.assess.assert_not_called()
            h.return_value.assess.return_value = dict(veto=True,extra=2)
            result = route(dict(lane,verified=[]),views,layout,Distinct())
            np.testing.assert_allclose(result['fits'][0]['refined'],T(3))
            self.assertTrue(result['fits'][0]['veto'])
        class Eval:
            known = {'a':True,'b':True}
            targets = {'a':['b']}
            def judge(self, a, b, pose, camera):
                return dict(ok=(a,b)==('b','a') and camera and pose[0,3]==3)
        self.assertEqual(tally(Eval(),result,'global_','layout')['wrong'],1)
        self.assertEqual(tally(Eval(),result,'global_','refined')['recovered'],1)
        self.assertEqual(tally(Eval(),result,'global_','context')['recovered'],0)
