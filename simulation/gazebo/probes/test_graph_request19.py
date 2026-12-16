"""Request-budget and tie-breaking checks for the E19 graph control."""
import unittest

from graph_request19 import rerank


class GraphRequests(unittest.TestCase):
    def setUp(self):
        self.order = [('b', 'x'), ('b', 'y'), ('a', 'y'), ('a', 'z')]

    def test_no_proposals_or_only_first_leave_schedule_unchanged(self):
        self.assertEqual(rerank(self.order, {}), self.order)
        self.assertEqual(rerank(self.order, {('b', 'x'): 7}), self.order)
        self.assertEqual(rerank([], {}), [])

    def test_swaps_keep_query_times_and_distinct_requests(self):
        scores = {('a', 'y'): 10, ('a', 'w'): 3, ('a', 'z'): 2,
                  ('b', 'x'): 9, ('b', 'w'): 0}
        before = list(self.order)
        result = rerank(self.order, scores)
        self.assertEqual(self.order, before)
        # Reusing a target for different queries is legitimate.
        self.assertEqual(result, [('b', 'x'), ('b', 'w'), ('a', 'y'), ('a', 'w')])
        self.assertEqual(len(set(result)), len(before))

    def test_ties_keep_second_then_use_stable_target(self):
        scores = {('a', 'm'): 2, ('a', 'z'): 2, ('b', 'm'): 2, ('b', 'n'): 2}
        for choices in (scores, dict(reversed(list(scores.items())))):
            self.assertEqual(rerank(self.order, choices)[1::2], [('b', 'm'), ('a', 'z')])

    def test_reject_bad_slots_and_bad_scores(self):
        for order in (self.order[:-1], self.order + self.order,
                      [('a', 'x'), ('b', 'y')], [('a', 'x'), ('a', 'x')]):
            with self.assertRaises(ValueError):
                rerank(order, {})
        for bad in ({('c', 'x'): 1}, {('a', 'x'): float('nan')}, {('a', 'x'): float('inf')}):
            with self.assertRaises(ValueError):
                rerank(self.order, bad)


if __name__ == '__main__':
    unittest.main()
