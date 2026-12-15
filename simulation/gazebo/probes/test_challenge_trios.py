import unittest

import challenge_aliases as aliases
import challenge_trios as trios
from test_challenge_aliases import grid
from test_s3e_replay import view


class TestTrios(unittest.TestCase):
    def test_visit_combinations_and_per_peer_schedule(self):
        frames = [view(i,'rover_'+r,x) for i,(r,x) in enumerate(
            [('a',0),('b',0),('a',.1),('c',0),('a',.2),('d',0),('a',8),('b',.2)])]
        raw = grid(frames)
        baseline = {bank[p]['key'] for _,_,bank,order in aliases.cases(frames,raw) for p in order}
        result = list(trios.cases(frames,raw))
        self.assertEqual(len(result),7)  # two A visits × BC, BD, CD; plus BCD
        self.assertEqual(len({n for n,*_ in result}),len(result))
        for _,views,bank,order in result:
            self.assertEqual(len({v['robot_id'] for v in views}),3)
            self.assertEqual(len(set(aliases.e9.sparse.clusters(views))),3)
            self.assertEqual(bank,grid(views))
            self.assertEqual(list(order.values()),list(range(len(order))))
            self.assertEqual({bank[p]['key'] for p in order},
                             baseline & {row['key'] for row in bank.values()})
        name,views,_,_ = result[0]
        self.assertEqual(name,'trio-000-001-003')
        self.assertEqual([v['id'] for v in views],['0','1','2','3','4','7'])
        raw.pop((3,1))
        with self.assertRaises(KeyError):
            list(trios.cases(frames,raw))

    def test_triangle_requires_scheduled_success_on_every_undirected_side(self):
        frames = [view(i,'rover_'+robot,0) for i,robot in enumerate('abcab')]
        bank = grid(frames)
        order = {(1,0):0,(2,0):1,(3,1):2,(4,2):3}
        for p in [(1,0),(2,0),(3,1),(2,1)]:  # AB, AC, BA; CB unscheduled
            bank[p]['ok'] = True
        self.assertFalse(trios.potential(frames,bank,order))
        bank[4,2]['ok'] = True
        self.assertTrue(trios.potential(frames,bank,order))
