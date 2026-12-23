import unittest

import numpy as np

from maze_context_depth import Depth
from maze_context_validation import arms


def frame(session, offset=0., z=3.):
    pose = np.eye(4)
    pose[0,3] = offset
    return dict(source_id=session,T_local_camera=pose,depth=np.full((240,400),z,np.float32),
                K=np.array([[200.,0.,200.],[0.,200.,120.],[0.,0.,1.]]))


class DepthTests(unittest.TestCase):
    def test_separate_views_required_and_no_future(self):
        frames = [frame('b'),frame('a',z=1.),frame('a',z=1.),frame('a',.41,z=1.)]
        depth = Depth(frames)
        self.assertEqual(depth.bank(2,2),[2])
        self.assertFalse(depth.check(2,0,np.eye(4))['veto'])
        self.assertTrue(depth.check(3,0,frames[3]['T_local_camera'])['veto'])

    def test_unknown_does_not_count_as_free_space(self):
        for unknown in [np.nan,0.,np.inf]:
            frames = [frame('b',z=unknown),frame('a',z=1.),frame('a',.41,z=1.)]
            self.assertFalse(Depth(frames).check(2,0,frames[2]['T_local_camera'])['veto'])

    def test_admission_and_depth_are_separate_controls(self):
        a,b = (6,2),(7,3)
        ok = dict(veto=False,pair_veto=False,pair_tested=1,supported=True,abstain=False)
        rows = {a:ok,b:dict(ok,supported=False,abstain=True)}
        report = arms(rows,{a:dict(veto=False),b:dict(veto=True)},set(),[(a,b)])
        self.assertEqual(report['majority']['promotions']['both_wrong'],1)
        self.assertEqual(report['conditional']['promotions']['both_wrong'],0)
        self.assertEqual(report['union']['promotions']['both_wrong'],0)
        with self.assertRaises(ValueError):
            arms(rows,{},set(),[(a,b)])
