"""E33 protocol checks without recordings or reference poses."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import independent_replay33 as replay
import independent_score33 as score


class IndependentReplayTest(unittest.TestCase):
    def setUp(self):
        self.wallet = SimpleNamespace(stats=Counter(),seen={
            ('first','context'),('unpaid','geometry'),('runner','context'),('extra','context')})
        self.ranked = [('first',1.),('unpaid',.9),('runner',.8),('extra',.7)]
        self.frame = dict(id='q',T_local_camera='pose')
        self.history = SimpleNamespace(predict=lambda pose:pose)
        self.remote = Mock(side_effect=lambda k:'packet:'+k)

    def challenge(self):
        return replay.challenge('first','runner',self.ranked,self.wallet,self.history,self.frame,
                                lambda k:'frame:'+k,self.remote)

    def test_only_complete_nonanchor_packets_are_decoded(self):
        with patch.object(replay.independent,'rerank',return_value='extra') as rank:
            self.assertEqual(self.challenge(),'extra')
            rank.assert_called_once_with('frame:q',[('runner',.8,'packet:runner'),
                                                    ('extra',.7,'packet:extra')],'pose')
            self.assertEqual(self.wallet.stats,dict(eligible=1,placed=1,swaps=1))
            rank.return_value = 'unpaid'
            with self.assertRaisesRegex(ValueError,'Unavailable'):
                self.challenge()

    def test_no_read_before_placement_or_without_competition(self):
        self.history.predict = lambda _:None
        self.assertEqual(self.challenge(),'runner')
        self.wallet.seen.remove(('runner','context'))
        self.assertEqual(self.challenge(),'runner')
        self.remote.assert_not_called()
        self.assertEqual(self.wallet.stats,dict(eligible=1))

    def test_shared_fit_cannot_change_context_or_charges(self):
        row = dict(q='q',t='t',T=1,context=dict(veto=False))
        p = dict(fits=[row],wire=dict(directory=1))
        score.validate(p,p,[],[])
        for bad in (dict(p,wire=dict(directory=2)),
                    dict(p,fits=[dict(row,context=dict(veto=True))])):
            with self.assertRaises(ValueError):
                score.validate(p,bad,[],[])
        with self.assertRaises(ValueError):
            score.validate(p,p,[],[['q','y',['t']]])

    def test_gains_exclude_already_correct_first_checks(self):
        def pred(target):
            queries = [['q','y',[target]],['r','y',['first',target]],['s','y',[]]]
            fits = [dict(q=q,t=t,T=t,context=dict(veto=False))
                    for q,_,targets in queries for t in targets]
            return dict(queries=queries,fits=fits)
        def classify(q,t,T):
            return 'wrong' if t=='runner' else 'correct'
        rows = score.decisions(pred('runner'),pred('extra'),classify)
        self.assertEqual([(r['check'],r['first'],r['effect']) for r in rows],
                         [(1,'unpaid','gained'),(3,'correct','unchanged')])
        self.assertEqual(score.decisions(pred('extra'),pred('runner'),classify)[0]['effect'],'lost')

    def test_aggregate_false_proof_parity_cannot_hide_a_changed_pair(self):
        def pred(t):
            return dict(rows=[('q','a',0),('r',t,0)],proofs=[dict(earlier=0,now=1)])
        delta = score.prior.proof_delta(pred('b'),pred('c'),lambda *_:'wrong')
        self.assertEqual((delta['added_wrong'],delta['removed_wrong']),(1,1))
