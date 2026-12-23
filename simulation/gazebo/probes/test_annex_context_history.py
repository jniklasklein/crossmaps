"""Causality, field isolation, monotone withholding and prior replay checks."""
import unittest

import numpy as np

from annex_context_history import MajorityHistory, compare, decisions
from annex_material import counts


def frame(key,block=0):
    return dict(id=key,robot_id=key[0],source_id=key[0]+'session',block=block,
                rgb=np.ones((20,20,3),np.uint8),depth=np.ones((20,20)),K=np.eye(3),
                T_local_camera=np.eye(4),surfaces=[],feature_space_id='native',
                room=10,stamp_ns=42,global_descriptor='excluded')


class HistoryTests(unittest.TestCase):
    def test_only_earlier_query_and_own_archive(self):
        seen = []
        class Spy(MajorityHistory):
            def _neighborhood(self,key,end):
                group = super()._neighborhood(key,end)
                seen.append((key,[x for x,_ in group]))
                for f in self.views.values():
                    self_test.assertEqual(set(f),{'id','robot_id','source_id','T_local_camera',
                                                  'rgb','depth','K','surfaces','feature_space_id'})
                return group
        self_test = self
        q = [frame('a1'),frame('a2')]
        t = [frame('b1'),frame('b2',1),frame('b3')]
        raw = {p:dict(ok=True,T_target_source=np.eye(4)) for p in (('a1','b1'),('a2','b2'))}
        raw['a2','b3'] = dict(ok=False)
        audits,timing = decisions(q,t,raw,Spy)
        self.assertEqual(timing['fits'],2)
        self.assertEqual(seen,[('a1',['a1']),('b1',['b1','b3']),('a2',['a1','a2']),('b2',['b2'])])
        self.assertNotIn('b3',audits['a2'])
        self.assertTrue(audits['a1']['b1']['abstain'])
        with self.assertRaisesRegex(ValueError,'one A'):
            decisions([frame('a1'),frame('a2',1)],t,raw)

    def test_no_relaxing_direct_veto(self):
        class Invalid:
            def __init__(self,views):
                pass
            def assess(self,*args):
                return dict(pair_veto=True,veto=False,abstain=False)
        with self.assertRaisesRegex(ValueError,'Invalid history'):
            decisions([frame('a')],[frame('b')],{('a','b'):dict(ok=True,T_target_source=np.eye(4))},Invalid)

    def test_only_new_veto_counts_as_change(self):
        raw = {('a',t):dict(ok=True) for t in 'bcd'}
        correct = {('a','b')}
        audits = {'a':{t:dict(pair_veto=False,veto=t=='d',abstain=t=='b') for t in 'bcd'}}
        ref = dict(diagnostics={'a':{t:dict(veto=False) for t in 'bcd'}},
                   treatments=dict(graph=dict(unique_totals=dict(union=counts(raw,raw,raw,correct)))))
        result = compare({},{},raw,audits,correct,ref)
        self.assertEqual(result['changed'],[('a','d')])
        self.assertEqual(result['unchanged'],2)
        self.assertEqual(result['abstained_true'],1)
        self.assertEqual(result['lost_true_fits'],0)
        self.assertEqual(result['further_false_fits_blocked'],1)
        ref['diagnostics']['a']['d']['veto'] = True
        with self.assertRaisesRegex(ValueError,'Different direct'):
            compare({},{},raw,audits,correct,ref)
