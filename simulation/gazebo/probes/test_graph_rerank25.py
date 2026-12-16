"""The receipt clock must change eligibility, never the fit of a fixed pair."""
import copy
import unittest

import numpy as np

from graph_rerank25 import events_for_drive, fill, prefixes, validated_outcomes
from graph_search25 import search


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.names = ('a', 'b')
        self.vectors = {'a0':[1, 0], 'b0':[1, 0], 'a1':[0, 1], 'b1':[1, 0]}
        self.sensor = [(1,'a','a0'), (2,'b','b0'), (4,'a','a1'), (6,'b','b1')]
        self.events = [(3,'a','a0'), (2,'b','b0'), (4,'a','a1'), (6,'b','b1')]
        self.old = search(self.sensor, self.vectors, self.names)
        self.old.update(sources={}, dino_sha256='features')
        self.result = search(self.events, self.vectors, self.names)
        self.complete = fill(self.old, {}, lambda pairs: [
            np.eye(4) if pair[0] != 'b1' else None for pair in pairs])
        self.complete.update(blind_sha256='archive', verifier={})

    def test_receipt_schedule(self):
        index = dict(name='a', stamps=[10, 20, 30],
                     centres=[dict(t=10,index=0,key='a0'), dict(t=30,index=2,key='a1')])
        clock = dict(t_ns=np.array([10,20,30]), elapsed_ns=np.array([3,4,6]))
        self.assertEqual(events_for_drive('a',index,clock), [self.events[0],(6,'a','a1')])
        with self.assertRaises(ValueError):
            events_for_drive('a',index,dict(clock,elapsed_ns=np.array([3,3,4])))
        with self.assertRaises(ValueError):
            events_for_drive('a',index,dict(clock,elapsed_ns=np.array([4,3,5])))
        with self.assertRaises(ValueError):
            events_for_drive('a',index,dict(clock,t_ns=np.array([10,21,30])))

    def test_reversed_pair_rechecked_no_future_prefix(self):
        outcomes = validated_outcomes(self.old, self.complete, 'archive', {})
        checked = []
        def verify(pairs):
            checked.extend(pairs)
            return [None for _ in pairs]
        received = fill(self.result, outcomes, verify)
        self.assertEqual(checked, [('a0','b0')])
        self.assertEqual(received['reasons'], {'verified': 1, 'rejected': 3})
        self.assertEqual(received['reused_checks'], 3)
        self.assertEqual(received['dropped_checks'], 1)
        self.assertEqual(self.result['verified_status'], 'not_run')
        self.assertEqual(self.old['links'][0]['verified'], [])
        self.assertEqual(len(prefixes(self.events, self.vectors, self.result, self.names)), 3)
        future = copy.deepcopy(self.result)
        future['requests'][0]['keys'][1] = 'b1'
        with self.assertRaises(ValueError):
            prefixes(self.events, self.vectors, future, self.names)

    def test_reject_incomplete_or_corrupted_archive(self):
        for bad in [dict(self.complete, checks=1), dict(self.complete, verified_status='not_run'),
                    dict(self.complete, verifier={'mode':'wrong'})]:
            with self.assertRaises(ValueError):
                validated_outcomes(self.old, bad, 'archive', {})
        self.complete['links'][0]['verified'][0]['camera'][0,0] = -1
        with self.assertRaises(ValueError):
            validated_outcomes(self.old, self.complete, 'archive', {})
        with self.assertRaises(ValueError):
            fill(self.result, {}, lambda pairs: [])


if __name__ == '__main__':
    unittest.main()
