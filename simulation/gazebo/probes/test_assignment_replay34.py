"""E34 paid-prefix and paired-score tests, without recordings."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import assignment_replay34 as replay
import assignment_score34 as score


class AssignmentReplayTest(unittest.TestCase):
    def test_equal_totals_do_not_buy_a_different_packet(self):
        wallet = dict(remaining=0,payload={'geometry':77},seen={('t','geometry')})
        group = {a:SimpleNamespace(**wallet) for a in score.ARMS}
        replay.check_prefix(group)
        for field,value in (('seen',{('s','geometry')}), ('payload',{'context':77}),
                            ('remaining',-1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'prefix'):
                other = SimpleNamespace(**{**wallet,field:value})
                replay.check_prefix(dict(group,GD=other))

    def test_each_method_only_sees_first_twelve_complete_nonanchors(self):
        targets = ['anchor','partial',*range(13)]
        ranked = [(k,1-i*.01) for i,k in enumerate(targets)]
        frame = dict(id='q',T_local_camera='pose')
        history = SimpleNamespace(predict=lambda _: 'placement')
        for method in replay.METHODS:
            seen = {(k,'geometry' if k=='partial' else 'context') for k in targets}
            wallet = SimpleNamespace(seen=seen,stats=Counter())
            remote = Mock(side_effect=lambda k:k)
            args = method,'anchor',0,ranked,wallet,history,frame,str,remote
            with patch.object(replay.assignment,'rerank',return_value=11) as rank:
                self.assertEqual(replay.challenge(*args),11)
                self.assertEqual(wallet.stats,dict(eligible=1,placed=1,swaps=1))
                self.assertEqual([x.args[0] for x in remote.call_args_list],list(range(12)))
                rank.assert_called_once_with('q',[(k,s,k) for k,s in ranked[2:14]],'placement',method)
                rank.return_value = 12
                with self.assertRaisesRegex(ValueError,'Unavailable'):
                    replay.challenge(*args)

    def test_missing_placement_does_not_decode_competitors(self):
        wallet = SimpleNamespace(stats=Counter(),seen={('r','context'),('s','context')})
        rank = [('r',1.),('s',.9)]
        history = SimpleNamespace(predict=lambda _:None)
        decode = Mock()
        frame = dict(id='q',T_local_camera=None)
        self.assertEqual(replay.challenge('GC','a','r',rank,wallet,history,frame,decode,decode),'r')
        decode.assert_not_called()
        self.assertEqual(wallet.stats,dict(eligible=1))

    def test_compare_graph_and_hungarian_even_at_equal_hit_and_proof_counts(self):
        def pred(t,u):
            rows = [('q',t,0),('r',u,0)]
            fits = [dict(q=q,t=k,T=T,context=dict(veto=False)) for q,k,T in rows]
            return dict(rows=rows,queries=[[q,'peer',[k]] for q,k,_ in rows],
                        fits=fits,proofs=[dict(earlier=0,now=1)])
        left,right = pred('ok1','bad1'),pred('bad2','ok2')
        preds = {a:right if a in ('GC','GD') else left for a in score.ARMS}
        hits = {a:{('r' if p is right else 'q','peer')} for a,p in preds.items()}

        def classify(q,t,T):
            return 'correct' if t.startswith('ok') else 'wrong'

        report = score.paired(preds,hits,left['queries'],classify)
        for key in ('HG-GC','HD-GD'):
            changes = report['changes'][key]
            self.assertEqual((changes['gained'],changes['lost'],changes['both']),(1,1,0))
            delta = report['proof_delta'][key]
            self.assertEqual((delta['added_wrong'],delta['removed_wrong']),(1,1))
            self.assertEqual([r['effect'] for r in report['decisions'][key]],['lost','gained'])
        preds['GD'],hits['GD'] = left,hits['N']
        with self.assertRaisesRegex(ValueError,'Deferral'):
            score.paired(preds,hits,left['queries'],classify)
