"""Protocol invariants independent of access to the actual six drives."""
import unittest

import numpy as np

from graph_assess25 import judge, stats
from graph_centres25 import schedule
from graph_current25 import current
from graph_match25 import check_parts
from graph_stream25 import CHANNELS, combine, proofs, replay
from paired_prepare import ORDER


def pose(x=0., y=0.):
    T = np.eye(4)
    T[:2,3] = [x,y]
    return T


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.frames, self.views, self.rows = {}, {}, []
        for i in range(3):
            q, t = f'q{i}', f't{i}'
            for k, key in enumerate((q,t)):
                T = pose(i)
                self.frames[key] = dict(name=ORDER[k], elapsed_ns=2*i+1-k,
                                        level=T, level_camera=pose())
                self.views[key] = dict(T_local_camera=T, _view_thumbnail=np.full((2,2), float(i)))
            self.rows.append(dict(dict.fromkeys(CHANNELS), keys=[q,t],
                                  texture=dict(T=pose(2), support=[[2*i,2*i+1]]*2)))

    def test_prefix_positions_never_updated(self):
        events = proofs(self.rows, self.frames, self.views)
        self.assertEqual(len(events), 3)
        complete = replay(self.rows, events, self.frames)
        self.assertEqual(len(complete['factors']),3)
        self.assertEqual(complete['factors'][0]['at'],3)
        self.assertTrue(all(x['T'] is None for x in complete['samples'] if x['at']<3))
        np.testing.assert_allclose(complete['samples'][2]['T'],pose(2),atol=1e-8)
        prefix = {k:v for k,v in self.frames.items() if v['elapsed_ns']<5}
        earlier = replay(self.rows[:2], events[:1], prefix)
        for a,b in zip(earlier['samples'],complete['samples']):
            np.testing.assert_array_equal(a['T'],b['T'])

    def test_no_proof_without_new_support(self):
        self.rows[1]['texture']['support'][0] = [1,2,3]
        self.assertFalse(proofs(self.rows[:2],self.frames,self.views))

    def test_range_threshold_is_inclusive(self):
        for d, n in [(10.,1),(10.01,0)]:
            for r in self.rows:
                r['texture']['T'] = pose(d)
            self.assertEqual(len(proofs(self.rows[:2],self.frames,self.views)), n)

    def test_no_evidence_crosses_channels(self):
        row = self.rows[0]
        row['graph'], row['texture'] = row['texture'], None
        self.assertFalse(proofs(self.rows[:2],self.frames,self.views))

    def test_future_factor_fails(self):
        events = proofs(self.rows, self.frames, self.views)
        events[0]['at'] = 1
        with self.assertRaisesRegex(ValueError,'Unreleased factor'):
            replay(self.rows,events,self.frames)

    def test_no_live_score_for_disconnected_group(self):
        pred = replay(self.rows, [], self.frames)
        self.assertEqual(len(pred['components']), 2)
        self.assertTrue(all(x['T'] is None for x in pred['samples']))

    def test_visual_camera_offset(self):
        self.frames['t0']['level_camera'] = pose(.4)
        self.frames['q0']['level_camera'] = pose(.2)
        row = combine(self.rows, {('q0','t0'):pose(1.)},self.frames)[0]
        np.testing.assert_allclose(row['rgbd']['T'],pose(-1.2))

    def test_future_support_fails(self):
        group = dict(nodes=[1], support=[[2,10]], owners=[(2,0)])
        with self.assertRaisesRegex(ValueError,'Unreleased evidence'):
            check_parts(dict(index=9),dict(near=group))

    def test_timestamp_schedule_and_brackets(self):
        t = np.array([3,5,7])
        T = np.stack([pose(x) for x in (0.,10.,10.1)])
        self.assertEqual(list(schedule(t,t+1,t-2,T)),[0,2])
        with self.assertRaises(ValueError):
            schedule(t,t-1,t-4,T)

    def test_missing_reference_is_neither_success_nor_failure(self):
        known = dict(a=pose(), b=pose())
        results = stats([judge(known,('a',k),pose()) for k in ('b','c')])
        self.assertEqual((results['correct'],results['false'],results['unknown']),(1,0,1))

    def test_latest_pose_skips_future_and_expired_peer_captures(self):
        run = dict(elapsed=np.array([0,5,20]), t=np.array([100,105,120]),
                   body=np.stack([pose(), pose(3), pose(100)]))
        frames = dict(b=dict(elapsed_ns=0,name='B',index=0,level=pose()))
        for at,expected in [(5,3.), (19,3.), (500_000_021,None)]:
            frames['a'] = dict(elapsed_ns=at)
            sample = dict(keys=['a','b'],at=at,T=pose())
            actual = current(dict(B=run),frames,[sample])[0]
            if expected is None:
                self.assertIsNone(actual['T'])
            else:
                np.testing.assert_array_equal(actual['T'],pose(expected))
