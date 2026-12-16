"""Regression tests for the synchronised cold-start causal search protocol."""
import unittest

from graph_search25 import search


class OnlineSearchTests(unittest.TestCase):
    def setUp(self):
        self.events = [(1, 'a', 'a1'), (2, 'b', 'b1'), (2, 'a', 'a2'),
                       (3, 'b', 'b2'), (4, 'b', 'b3'), (5, 'a', 'a3')]
        self.vec = dict(a1=[1, 0], a2=[0, 1], a3=[1, 0],
                        b1=[1, 1], b2=[1, 0], b3=[1, 0])

    def test_release_ties_no_backfill(self):
        result = search(self.events, self.vec, ('a','b'))
        orders = {(r['query'],r['peer']): r['order']['global'] for r in result['links']}
        self.assertEqual(orders['a','b'], [['a2','b1'], ['a3','b2'], ['a3','b3']])
        self.assertEqual(orders['b','a'][:2], [['b1','a1'], ['b1','a2']])
        self.assertEqual(result['requests'][0]['elapsed_ns'], 2)
        self.assertEqual(result, search(self.events[::-1], self.vec, ('a','b')))

    def test_future_cannot_change_existing_prefix(self):
        for cutoff in range(1,6):
            prefix = [e for e in self.events if e[0] <= cutoff]
            visible = {k: self.vec[k] for _,_,k in prefix}
            result = search(prefix, visible, ('a','b'))
            full = search(self.events, self.vec, ('a','b'))
            self.assertEqual(result['requests'], [r for r in full['requests']
                                                   if r['elapsed_ns'] <= cutoff])

    def test_per_peer_top_two_with_fp16_ties(self):
        events = [(1, 'c', 'c1'), (2, 'b', 'b1'), (2, 'b', 'b2'),
                  (2, 'b', 'b3'), (3, 'a', 'a1')]
        vectors = dict(c1=[1,0], b1=[1,1.0001], b2=[1,1], b3=[1,1], a1=[1,0])
        result = search(events, vectors, ('a','b','c'))
        a_requests = [r for r in result['requests'] if r['query']=='a']
        self.assertEqual([(r['keys'][1],r['rank']) for r in a_requests],
                         [('b1',1), ('b2',2), ('c1',1)])
        self.assertEqual(result['verified_status'], 'not_run')

    def test_missing_duplicate_or_negative(self):
        with self.assertRaises(ValueError):
            search(self.events*2, self.vec, ('a','b'))
        with self.assertRaises(ValueError):
            search([(-1,'a','a1')], self.vec, ('a','b'))
        with self.assertRaises(KeyError):
            search(self.events, {}, ('a','b'))


if __name__ == '__main__':
    unittest.main()
