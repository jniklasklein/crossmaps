"""E17 checks with synthetic centre pairs; no sensors, weights or labels needed."""
from io import BytesIO
from itertools import permutations
import json
import unittest

import numpy as np

from full_score import Evaluation, ORDER


def pose(x):
    p = np.eye(4)
    p[0, 3] = x
    return p


class FullScoreTests(unittest.TestCase):
    def setUp(self):
        ev = self.ev = Evaluation.__new__(Evaluation)
        ev.known = {'a': pose(0), 'b': pose(4), 'c': pose(7)}
        ev.inputs = {name: name for name in ORDER}
        ev.centres = {key: dict(level_camera=pose(0)) for key in ev.known}
        ev.pairs = [('a', 'unknown'), ('a', 'b'), ('a', 'c')]
        ev.rows = {k: i for i, k in enumerate(ev.pairs)}
        ev.ids = [['a', 'b'], ['a', 'c']]
        ev.allowed = [(1, 0, 1), (2, 0, 2)]
        ev.dist = np.array([[np.nan, 4., 7.], [4., np.nan, np.nan], [7., np.nan, np.nan]])

    def bank(self, **overrides):
        out = BytesIO()
        payload = dict(inputs=json.dumps(self.ev.inputs), keys=self.ev.pairs,
                       archives=json.dumps({n: 1 for n in ORDER}),
                       roman=np.stack([pose(2), pose(4.5), np.full((4, 4), np.nan)]),
                       roman_n=[9, 5, 0])
        payload.update(overrides)
        np.savez(out, **payload)
        out.seek(0)
        return self.ev.objects(out, ['roman'])

    def test_unknown_rows_not_misses_and_abstention_not_excluded(self):
        fits, recognition, _ = self.bank()
        scores = fits['roman']
        self.assertEqual((scores['correct'], scores['strict'], scores['missed']), (1, 0, 1))
        self.assertEqual(scores['bins']['all']['rate'], .5)
        self.assertIsNone(scores['bins']['macro'])
        self.assertEqual(recognition['roman']['queries'], 3)
        self.assertEqual(recognition['roman']['zero_top'], 1)

    def test_mismatch_and_invalid_output_fail_closed(self):
        for invalid in [dict(keys=self.ev.pairs[::-1]), dict(roman_n=[0, 5, 0]),
                        dict(inputs='{}'), dict(roman=np.stack([pose(1), pose(4), np.eye(4)]))]:
            with self.assertRaises(ValueError):
                self.bank(**invalid)

    def test_first_promotion_uses_source_to_target_and_only_admitted_prefix(self):
        links = [dict(query=a, peer=b, verified=[], order={'global': []},
                      events={'global_raw': None, 'global_context': None})
                 for a, b in permutations(ORDER, 2)]
        first = links[0]
        first['order']['global'] = [['b', 'a'], ['unknown', 'a']]
        first['verified'] = [dict(keys=['b', 'a'], camera=pose(4), veto=True),
                             dict(keys=['unknown', 'a'], camera=pose(4), veto=False)]
        first['events'] = {'global_raw': [1, [['b', 'a']]],
                           'global_context': [2, [['unknown', 'a']]]}
        result = self.ev.decisions(dict(links=links))
        self.assertEqual(result['global_raw']['correct'], 1)
        self.assertEqual(result['global_context']['unknown'], 1)
        for event in ([1, [['b', 'a']]], [1, [['unknown', 'a']]]):
            first['events']['global_context'] = event
            with self.assertRaises(ValueError):
                self.ev.decisions(dict(links=links))
