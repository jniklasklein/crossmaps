"""Protocol invariants without access to recordings or reference poses."""
import unittest
from unittest.mock import patch

import numpy as np

import consolidation_replay32 as replay
import consolidation_score32 as score


class ConsolidationProtocolTest(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(id=k,robot_id='a') for k in ('q','r','s')]
        self.order = [('q','b',['u','v']),('r','b',['w','v','u']),
                      ('s','b',['z','v','u','w'])]
        # First slot for s is blocked. u and v were both complete at q;
        # the active scorer swaps v (cache-only) for u, with no wire cost.
        self.pred = dict(queries=[['q','b',['u','v']],['r','b',['w','v']],['s','b',['u']]],
                         fits=[dict(q='q',t='u'),dict(q='q',t='v')])

    def test_virtual_baseline_uses_nominal_slot_not_paid_order(self):
        rows = replay.baseline(self.frames,self.order,self.pred)
        self.assertEqual(rows[-1],['s','b',['v']])
        self.assertEqual(self.pred['queries'][-1][-1],['u'])

    def test_incomplete_cached_swap_rejected(self):
        self.pred['fits'].pop()
        with self.assertRaisesRegex(ValueError,'not fully paid'):
            replay.baseline(self.frames,self.order,self.pred)

    def test_relabel_only(self):
        p = dict(points_camera=np.zeros((1,3)),entity_id='one')
        frame = dict(surfaces=[p])
        out = dict(surfaces=[dict(p,entity_id='two')])
        with patch.object(replay.con,'apply',return_value=out):
            self.assertIs(replay.relabel(frame,{},'O'),out)
            out['surfaces'][0]['points_camera'] = np.ones((1,3))
            with self.assertRaisesRegex(ValueError,'changed source'):
                replay.relabel(frame,{},'O')

    def test_guard_prefix_and_same_wire_treatment_pair(self):
        # One paid check in each direction cannot support a four-view proof.
        frames = [dict(id=k,robot_id=k,arrival_s=0.) for k in ('a','b')]
        queries = [['a','b',['b']],['b','a',['a']]]
        p = dict(queries=queries,stats={},rows=[],proofs=[],fits=[],poses=dict(a=0,b=0),
                 components=[['a'],['b']],bytes=4,wire=dict(directory=4))
        score.validate(frames,p,p,queries,queries)
        for wrong in [dict(p,wire=dict(directory=5),bytes=5),
                      dict(p,queries=[['a','b',[]],queries[1]])]:
            with self.assertRaises(ValueError):
                score.validate(frames,p,wrong,queries,queries)
        frames[1]['arrival_s'] = 1.
        with self.assertRaises(ValueError):
            score.validate(frames,p,p,queries,queries)

    def test_differing_charges_can_change_number_of_affordable_checks(self):
        more = dict(queries=[*self.pred['queries'][:2],['s','b',['z','u']]])
        counts = score.changes(self.pred,more,{('q','b')},{('q','b'),('s','b')})
        self.assertEqual(counts,dict(both=1,gained=1,lost=0,different=1,changed_count=1))

    def test_signed_changes_on_shared_fits(self):
        def trial(swapped,veto):
            return dict(queries=[['q','b',['u','w' if swapped else 'v']]],
                        fits=[dict(q='q',t='u',T=None,context=dict(veto=veto))])
        a,b = trial(False,True),trial(True,False)
        row = score.mechanisms(a,b,a['queries'],a['queries'],lambda *_:'wrong')
        self.assertEqual((row['cache_changes'],row['different_same_cache_choice']),(0,1))
        self.assertEqual(row['released_wrong'],1)
        row = score.mechanisms(b,a,b['queries'],a['queries'],lambda *_:'wrong')
        self.assertEqual((row['cache_changes'],row['different_same_cache_choice']),(1,0))
        self.assertEqual(row['withheld_wrong'],1)
