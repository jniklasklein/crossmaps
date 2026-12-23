"""H48 read-only reconstruction and attribution, without recordings."""
from collections import Counter, defaultdict
import unittest
from unittest.mock import Mock, patch

import numpy as np

import assignment_funnel35 as f


class FunnelTest(unittest.TestCase):
    def test_unpaid_anchor_with_cached_alternative(self):
        wallet = f.old.replay.protocol.Wallet(True)
        wallet.seen.update((k,part) for k in ('b','c') for part in ('geometry','context'))
        self.assertFalse(f.affordable(wallet,'a',(300,400)))
        self.assertEqual(wallet.stats,Counter())
        self.assertNotIn(('a','geometry'),wallet.seen)
        history = Mock()
        history.predict.return_value = np.eye(4)
        row = f.trace_query(list('abc'),wallet,history,{'q':dict(T_local_camera=np.eye(4))},
                            dict.fromkeys('abc',(300,400)),{},['q','peer',['c']],['q','peer',['b']])
        self.assertEqual(row['reachable'],{'b','c'})
        self.assertEqual(row['paid'],{'c'})
        self.assertEqual(row['affordable'],{'b','c'})
        self.assertEqual(f.loss(row,{'a'},set(),set(),set()),'no_credit')
        self.assertEqual(f.loss(row,{'b'},set(),set(),set()),'ranked_out')

    def test_correct_other_camera_does_not_verify_overlap(self):
        row = dict.fromkeys(f.STAGES,{'a','b','c'})
        row.update(q='q',anchor={'a'},paid={'a','b'},reason='ranked')
        outcomes = {('q','a'):'failed',('q','b'):'correct'}
        sets = {'N':dict(kept={('q','b')},confirmed=set())}
        out = defaultdict(Counter)
        f.accumulate(out,row,outcomes,sets,{'a'})
        self.assertEqual(out['measured']['available'],2)
        self.assertEqual(out['overlap_loss'],dict(no_correct_fit=1))
        self.assertEqual(out['native_loss'],dict(not_confirmed=1))
        self.assertEqual(out['queries']['paid_correct_without_overlap'],1)
        self.assertEqual(out['paid_grades'],dict(failed=1,correct=1))
        row['paid'].add('c')
        with self.assertRaisesRegex(ValueError,'Missing paid'):
            f.accumulate(out,row,outcomes,sets,{'a'})

    def test_proof_requires_two_correct_measurements(self):
        pred = dict(rows=[('q','a',0),('r','b',0),('s','c',0)],
                    proofs=[dict(earlier=0,now=1),dict(earlier=1,now=2)])
        grades = {('q','a'):'correct',('r','b'):'correct',('s','c'):'wrong'}
        counts = f.proofs(pred,grades)
        self.assertEqual(counts['confirmed_now'],{('r','b')})
        self.assertEqual(counts['confirmed'],{('q','a'),('r','b')})

    def test_overlap_requires_both_directions(self):
        with patch.object(f.old.layout,'_coverage',side_effect=[.25,.25,.40,.24]):
            self.assertTrue(f.overlap(None,None,np.eye(4)))
            self.assertFalse(f.overlap(None,None,np.eye(4)))
