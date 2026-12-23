"""Protocol tests independent of archived input paths and labels."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import correspondence_replay31 as replay
import correspondence_score31 as score
import correspondence_switch31 as slots


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.ranked = list(zip(('first','incomplete','runner','extra'), [.9,.8,.7,.6]))
        self.wallet = SimpleNamespace(seen={('runner','context'),('extra','context')},stats=Counter())
        self.prior = SimpleNamespace(predict=lambda pose: pose)
        self.service = SimpleNamespace(data={'q':{'T_local_camera':np.eye(4)}}, features=lambda k:k)

    def choose(self):
        return replay.challenge('first','runner',self.ranked,self.wallet,self.prior,'q',
                                self.service,lambda k:'own:'+k)

    def test_only_complete_peers_are_visible_to_scorer(self):
        with patch.object(replay.corr,'rerank',return_value='extra') as fn:
            self.assertEqual(self.choose(),'extra')
            self.assertEqual(fn.call_args.args[:2],('own:q',[('runner',.7,'runner'),('extra',.6,'extra')]))
            self.assertEqual(self.wallet.stats,{'eligible':1,'placed':1,'swaps':1})
            fn.return_value='incomplete'
            with self.assertRaises(ValueError):
                self.choose()

    def test_history_and_competition_required(self):
        with patch.object(replay.corr,'rerank',side_effect=AssertionError):
            self.prior.predict=lambda _: None
            self.assertEqual(self.choose(),'runner')
            self.wallet.seen.remove(('runner','context'))
            self.assertEqual(self.choose(),'runner')
            self.assertEqual(self.wallet.stats,{'eligible':1})

    def test_cache_cannot_contradict_earlier_measurement(self):
        p = dict(fits=[], queries=[['q','peer',['t']]])
        q = dict(p,fits=[dict(q='q',t='t',T=np.eye(4).tolist(),context={'veto':True})])
        self.assertEqual(replay.measurements({'G':q}),{('q','t'):np.eye(4).tolist()})
        with self.assertRaises(ValueError):
            replay.measurements({'G':p,'J':q})

    def test_added_false_proof_cannot_cancel_removed_one(self):
        def decisions(ids):
            return dict(rows=[(q,q.upper(),0) for q in ids],proofs=[dict(earlier=0,now=1)])
        change=score.proof_delta(decisions('ab'),decisions('ac'),lambda q,t,T:'wrong')
        self.assertEqual((change['added_wrong'],change['removed_wrong']),(1,1))
        self.assertEqual(sum(change.values()),2)

    def test_paid_order_does_not_invent_first_hit(self):
        prefix = [('first','correct')]
        def attempts(last):
            return [('q','peer',p+[last]) for p in ([],prefix)]
        counts = slots.compare(attempts(('runner','miss')), attempts(('extra','correct')))
        summary = slots.summarize(counts)
        self.assertEqual(summary['gained'],2)
        self.assertEqual(summary['gained_with_correct_first'],1)
        self.assertEqual(counts['unpaid','miss','correct'],1)
