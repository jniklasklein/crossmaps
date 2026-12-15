import json
import unittest
from unittest.mock import patch

import numpy as np
from challenge_history import RobustHistory, ev


def pose(z=0.):
    T = np.eye(4)
    T[2,3] = z
    return T


def frame(name, z=0., parts=False):
    """Textured relief with three spaced compact measurements at Z=2 m."""
    zmap = np.full((240,320),2.,np.float32)
    zmap[::12, :] += .3
    zmap[100:140] = 2.
    x,y = np.mgrid[-.08:.08:10j, -.08:.08:10j]
    points = np.column_stack((x.ravel(),y.ravel(),np.full(x.size,2.)))
    patches = [dict(points_camera=points+[u, 0., 0.],quality=.9,entity_id='e'+str(k))
               for k,u in enumerate([-.6,0.,.6])] if parts else []
    return dict(id=name,robot_id=name[0],source_id=name[0]+'session',
                rgb=np.random.default_rng(42).integers(0,256,(240,320,3),np.uint8),
                depth=zmap,
                K=np.array([[200.,0.,160.],[0.,200.,120.],[0.,0.,1.]]),
                T_local_camera=pose(z),surfaces=patches)


def frames():
    return [frame('a1',.10,True),frame('b1',0.,True),frame('b2'),frame('a2')]


class ChallengeTests(unittest.TestCase):
    def test_motion_challenge_only_removes_negative_vote(self):
        f = frames()
        seed = pose()
        self.assertTrue(ev.MajorityHistory(f).assess('a2','b2',seed)['veto'])
        hist = RobustHistory(f+[frame('a3'),frame('b3')])
        result = hist.assess('a2','b2',seed)
        self.assertFalse(result['veto'])
        self.assertTrue(result['abstain'])
        self.assertFalse(result['supported'])
        self.assertEqual(result['challenges'][0]['reason'],'motion_sensitive')
        self.assertEqual(hist.local_checks,{('a2','a1'),('b2','b1')})
        json.dumps(result,allow_nan=False)
        with patch.object(ev.geometry,'verify_rgbd',side_effect=AssertionError('cache miss')):
            self.assertEqual(hist.assess('a2','b2',seed),result)
        np.testing.assert_array_equal(seed,pose())
        np.testing.assert_array_equal(f[0]['T_local_camera'],pose(.1))

    def test_direct_veto_is_final(self):
        hist = RobustHistory(frames())
        result = hist.assess('a1','b1',pose(.10))
        self.assertTrue(result['veto'])
        self.assertTrue(result['pair_veto'])
        self.assertEqual(result['challenges'],[])
        self.assertEqual(hist.local_checks,set())

    def test_second_propagated_veto_still_blocks(self):
        f = [frame('a0',.12,True),frame('b0',0.,True),*frames()]
        f[0]['rgb'][:] = 0  # one local trajectory cannot be remeasured
        result = RobustHistory(f).assess('a2','b2',pose())
        self.assertTrue(result['veto'])
        self.assertEqual([x['withdrawn'] for x in result['challenges']],[True,False])

    def test_unavailable_or_inconsistent_local_verification(self):
        for fit in (dict(ok=False),dict(ok=True,T_target_source=pose(.6))):
            hist = RobustHistory(frames())
            with patch.object(ev.geometry,'verify_rgbd',return_value=fit):
                result = hist.assess('a2','b2',pose())
            self.assertTrue(result['veto'])
            self.assertEqual(result['challenges'][0]['reason'],'no_complete_local_check')

    def test_appearance_conflict_not_challenged(self):
        conflict = dict(free=2,appearance=3)
        hist = RobustHistory(frames())
        with patch('challenge_history.pair_check',return_value=conflict):
            result = hist.assess('a2','b2',pose())
        self.assertTrue(result['veto'])
        self.assertEqual(result['challenges'][0]['reason'],'appearance_conflict')
        self.assertEqual(hist.local_checks,set())

    def test_motion_change_needs_positive_dense_evidence_both_ways(self):
        f = frames()
        for row in f:
            row['depth'][:] = 2.
        result = RobustHistory(f).assess('a2','b2',pose())
        self.assertTrue(result['veto'])
        audit, = result['challenges']
        self.assertFalse(audit['alternate']['veto'])
        self.assertEqual(audit['reason'],'insufficient_depth_improvement')
        self.assertEqual([item['ok'] for item in audit['depth']],[False,True])

    def test_motion_chain_stays_within_session_and_inverts_direction(self):
        f = [frame('a0'),frame('b0'),frame('a1'),frame('a2')]
        hist = RobustHistory(f)
        audit = dict(local_checks=[])
        edges = [dict(ok=True,T_target_source=pose(z)) for z in (.03,.04)]
        with patch.object(ev.geometry,'verify_rgbd',side_effect=edges):
            for start,end,expected in [('a2','a0',.07),('a0','a2',-.07)]:
                transform,ok = hist._motion(start,end,audit)
                self.assertTrue(ok)
                np.testing.assert_allclose(transform, pose(expected))
        f[2]['source_id'] = 'reset'
        hist = RobustHistory(f)
        self.assertFalse(hist._motion('a2','a0',audit)[1])
        self.assertEqual(hist.local_checks,set())
