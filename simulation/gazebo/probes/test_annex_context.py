"""Paired replay validates the raw grid and only withholds existing checks."""
import unittest
from unittest.mock import Mock

import numpy as np

from annex_context import assess_fits, digest, first_delta, parse_cache, withheld


class ContextReplayTests(unittest.TestCase):
    def test_tamper_inputs_and_pair_mismatch_fail_closed(self):
        rows = [['A','B',dict(ok=True,T_target_source=np.eye(4).tolist())]]
        payload = dict(identity={'seed':42},rows=rows,sha256=digest(rows))
        pairs = {('A','B')}
        with self.assertRaises(ValueError):
            parse_cache(payload,{},pairs)
        with self.assertRaises(ValueError):
            parse_cache(payload,payload['identity'],{('B','A')})
        payload['sha256']='bad'
        with self.assertRaises(ValueError):
            parse_cache(payload,payload['identity'],pairs)
        payload['sha256']=digest(rows)
        grid = parse_cache(payload,payload['identity'],pairs)
        np.testing.assert_array_equal(grid['A','B']['T_target_source'],np.eye(4))

    def test_blind_assessment_and_two_withholding_rules(self):
        data = {k:dict(depth=np.full((2,2),i),K=np.eye(3),surfaces=[],
                       rgb=np.full((2,2,3),i,dtype=np.uint8),feature_space_id='features',
                       block=0,secret='do not read') for i,k in enumerate('abcd')}
        T = np.eye(4)
        T[0,3] = .2
        raw = {('a','b'):dict(ok=True,T_target_source=T),
               ('a','c'):dict(ok=True,T_target_source=T),
               ('a','d'):dict(ok=False)}
        assess = Mock(side_effect=[dict(veto=False,node_veto=True),
                                   dict(veto=True,node_veto=False)])
        decisions,timing = assess_fits(data,raw,assess)
        self.assertEqual(timing['fits'],2)
        self.assertEqual(assess.call_count,2)
        q,t,pose = assess.call_args_list[0].args
        self.assertEqual(set(q),{'rgb','depth','K','surfaces','feature_space_id'})
        self.assertIs(q['rgb'],data['a']['rgb'])
        self.assertEqual(q['feature_space_id'],'features')
        self.assertEqual(set(t),set(q))
        self.assertIs(q['depth'],data['a']['depth'])
        self.assertIs(t['depth'],data['b']['depth'])
        np.testing.assert_array_equal(pose,T)
        for key,expected in [('veto',[True,False,False]),('node_veto',[False,True,False])]:
            self.assertEqual([x['ok'] for x in withheld(raw,decisions,key).values()],expected)
        self.assertEqual([x['ok'] for x in raw.values()],[True,True,False])

    def test_time_to_first_correct_or_missing(self):
        row = dict(raw=dict(events=[dict(correct=True,at_check=3)]),
                   filtered=dict(events=[dict(correct=False,at_check=1),dict(correct=True,at_check=7)]),
                   true_fits=4,vetoed_true=1,false_fits=3,vetoed_false=2)
        first_delta(row)
        self.assertEqual(row['first_true_delta'],4)
        self.assertEqual(row['retained_false_fits'],1)
        self.assertEqual(row['retained_true_fits'],3)
        row['filtered']['events'] = []
        first_delta(row)
        self.assertIsNone(row['first_true_after'])
        self.assertIsNone(row['first_true_delta'])
