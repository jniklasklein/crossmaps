import unittest

from test_terminal_eval import fixture
from terminal_budget import Window, queries, select, verify_split


class WindowTest(unittest.TestCase):
    def test_require_two_views_to_reserve_but_keep_existing_assets(self):
        rows = [('x','single',.99),('x','dual',.9),('y','dual',.8),('x','cached',.5)]
        def bid(reuse,distinct):
            return select(rows,{'cached'},lambda a,b:distinct,1,reuse)
        self.assertEqual(bid(True,True),[('x','dual'),('y','dual'),('x','cached')])
        self.assertEqual(bid(True,False),[('x','cached')])
        self.assertEqual(bid(False,True),[('x','single'),('x','cached')])

    def test_deadline_and_cached_matches(self):
        frames,grid = fixture()
        exchange = Window(frames,'split',500_000,*verify_split(frames,grid))
        result = exchange.play(queries(frames),lambda a,b:a!=b,1,True)
        self.assertEqual(result['images'],1)
        self.assertEqual(result['scheduled'],2)
        self.assertTrue(all(time>10 for time in exchange.checks.values()))
        self.assertEqual(sum(result['by_kind'].values()),result['total_bytes'])
