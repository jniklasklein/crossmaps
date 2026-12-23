import unittest
from unittest.mock import Mock, patch

import numpy as np

from maze_context_history import decisions, promoted, summarize


def frame(name,robot):
    return dict(id=name,robot_id=robot,source_id=robot+'-session',
                T_world_camera=np.eye(4),T_local_camera=np.eye(4),label=777,
                rgb=np.ones((8,8,3),np.uint8),depth=np.ones((8,8)),K=np.eye(3),
                surfaces=[],feature_space_id='features')


def decision(veto=False,pair=False,abstain=False):
    return dict(pair_veto=pair,veto=veto,abstain=abstain,extra=np.int64(1))


class MazeHistoryTests(unittest.TestCase):
    def test_receipt_order_only_local_data_and_only_verified_checks(self):
        frames = [frame('z','B'),frame('x','B'),frame('a','A')]
        T = np.eye(4)
        T[1,3] = 2.
        grid = {('a','z'):dict(ok=True,T_target_source=T), ('a','x'):dict(ok=False)}
        mock = Mock()
        mock.return_value.assess.return_value = decision()
        rows,_ = decisions(frames,grid,mock)
        views, = mock.call_args.args
        self.assertEqual([v['id'] for v in views],list('zxa'))
        for view in views:
            self.assertEqual(set(view),{'id','robot_id','source_id','T_local_camera',
                                         'rgb','depth','K','surfaces','feature_space_id'})
        self.assertEqual(mock.return_value.assess.call_count,1)
        q,t,pose = mock.return_value.assess.call_args.args
        self.assertEqual((q,t),('a','z'))
        np.testing.assert_array_equal(pose,T)
        self.assertEqual(list(rows),[('a','z')])
        self.assertIs(type(rows[q,t]['extra']),int)

    def test_measurement_mutation_and_missing_decision_fail_closed(self):
        frames = [frame('a','B'),frame('b','A')]
        grid = {('b','a'):dict(ok=True,T_target_source=np.eye(4))}
        mock = Mock()
        mock.return_value.assess.return_value = dict(veto=True)
        with self.assertRaisesRegex(ValueError,'boolean'):
            decisions(frames,grid,mock)
        def mutate(q,t,pose):
            pose[0,3] = 2.
            return decision()
        mock.return_value.assess.side_effect = mutate
        with self.assertRaisesRegex(ValueError,'measurement'):
            decisions(frames,grid,mock)
        np.testing.assert_array_equal(grid['b','a']['T_target_source'],np.eye(4))

    @patch('maze_context_history.load')
    @patch('maze_context_history.episodes')
    def test_ledger_retains_only_native_cold_starts(self,episodes,load):
        load.return_value = ([],{},dict(order=list('abcde')),{})
        episodes.return_value = [(('d','a'),('e','b'),True,None),
                                 (('d','a'),('e','c'),False,None)]
        entry = promoted('20261130-133838-55392',None)
        self.assertEqual(entry['cases'],2)
        self.assertEqual(entry['promoted'],[[[3,0],[4,1]]])

    def test_pair_loss_and_promotion_loss_are_different(self):
        t1,t2,t3 = ('a','b'),('a','c'),('d','c')
        f1,f2,f3 = ('a','e'),('d','e'),('d','g')
        rows = {t1:decision(veto=True,pair=True),t2:decision(),t3:decision(abstain=True),
                f1:decision(),f2:decision(veto=True),f3:decision(abstain=True)}
        active = [(t1,t3),(t2,t3),(f1,f2),(f1,f3),(f1,t2)]
        stats = summarize(rows,{t1,t2,t3},active)
        self.assertEqual(stats['raw']['promotions'],dict(both_correct=2,both_wrong=2,mixed=1))
        self.assertEqual(stats['pair']['promotions'],dict(both_correct=1,both_wrong=2,mixed=1))
        self.assertEqual(stats['history']['promotions'],dict(both_correct=1,both_wrong=1,mixed=1))
        self.assertEqual(stats['history_strict']['promotions'],dict(both_correct=0,both_wrong=0,mixed=1))
        self.assertEqual(stats['pair']['lost_true_queries'],0)
        self.assertEqual(stats['pair']['removed_correct'],1)
        self.assertEqual(stats['history']['blocked_false'],1)
        self.assertEqual(stats['history_strict']['lost_true_queries'],1)
        self.assertEqual(stats['history_strict']['false_queries'],1)

    def test_missing_ledger_is_not_zero_and_stale_entries_rejected(self):
        pair = ('a','b')
        rows = {pair:decision()}
        self.assertIsNone(summarize(rows,set())['raw']['promotions'])
        for episode in [(pair,pair), (pair,('a','c'))]:
            with self.assertRaises(ValueError):
                summarize(rows,set(),[episode])
