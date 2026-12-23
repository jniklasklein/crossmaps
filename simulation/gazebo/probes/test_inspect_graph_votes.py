"""Fixture-free checks for E30 vote attribution."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from inspect_graph_votes import extract


def surface(x, part, owner, z=2.):
    u, v = np.mgrid[-2:3, -2:3].reshape(2, -1) * .02
    points = np.column_stack((u+x, v, np.full_like(u, z)))
    return dict(local_id=part, entity_id=owner, points_camera=points)


def view(*parts):
    return dict(surfaces=parts, K=np.array([[100, 0, 90], [0, 100, 60], [0, 0, 1]]),
                depth=np.full((120, 180), 2., np.float32),
                rgb=np.full((120, 180, 3), 110, np.uint8))


class VoteTests(unittest.TestCase):
    def test_true_support_in_each_camera_and_distance_agreement(self):
        first = surface(-.5, 5, 'entity:agent_a:3')
        # A partial and a fully occluded surface should not shift the handle mapping.
        first['points_camera'] = np.vstack((first['points_camera'], [.4, .4, 1.]))
        a = view(surface(0., 1, 'entity:agent_a:1', 1.), first, surface(.5, 7, 'part:3'))
        b = view(surface(1., 9, 'entity:agent_b:2'), surface(.02, 4, 'entity:agent_b:3'))
        T = np.eye(4)
        T[0, 3] = .5
        data = extract(a, b, T)
        json.dumps(data, allow_nan=False)
        self.assertEqual(len(data['pairs']), 2)
        pair, = [p for p in data['pairs'] if p['sides'][0]['part'] == '5']
        left, right = pair['sides']
        self.assertEqual(left['owner'], 'entity:agent_a:3')
        self.assertEqual(right['part'], '4')
        self.assertEqual(len(left['points']), 25)
        np.testing.assert_allclose(left['center'], [-.5, 0., 2.])
        np.testing.assert_allclose(right['center'], [.02, 0., 2.])
        np.testing.assert_allclose(left['uv'][12], [65/180, .5])
        np.testing.assert_allclose(right['uv'][12], [91/180, .5])
        self.assertEqual(pair['appearance'], 1.)
        self.assertGreater(pair['coverage'], .9)
        edge, = data['edges']
        self.assertEqual((edge['a'], edge['b']), (0, 1))
        self.assertAlmostEqual(edge['da'], 1.)
        self.assertAlmostEqual(edge['db'], .98)
        self.assertAlmostEqual(edge['agreement'], 1/(1+(.02/.12)**2))
        s, t = [p['affinity'] for p in data['pairs']]
        self.assertAlmostEqual(edge['weight'], 2*s*t*edge['agreement'])
        self.assertAlmostEqual(data['score'], 1-math.exp(-(.45*max(s, t)+math.sqrt(edge['weight']))/2.5))

    def test_one_vote_per_owner_and_no_spread_credit_for_adjacent_parts(self):
        a = view(surface(-.5, 1, 'entity:3'), surface(.5, 2, 'entity:3'),
                 surface(-.38, 3, 'part:3'))
        b = view(surface(-.5, 4, 'entity:8'), surface(.53, 5, 'entity:9'),
                 surface(-.38, 6, 'entity:10'))
        data = extract(a, b, np.eye(4))
        self.assertEqual([p['sides'][0]['part'] for p in data['pairs']], ['1', '3'])
        self.assertEqual(data['edges'], [])
        self.assertGreater(data['score'], 0.)
        self.assertEqual(len(extract(b, a, np.eye(4))['pairs']), 2)

    def test_strong_color_conflict_drops_otherwise_coincident_pair(self):
        a = view(surface(0., 1, 'entity:1'))
        b = view(surface(0., 2, 'entity:2'))
        self.assertEqual(len(extract(a, b, np.eye(4))['pairs']), 1)
        b['rgb'][:] = [240, 8, 8]
        self.assertEqual(extract(a, b, np.eye(4)), dict(score=0., pairs=[], edges=[]))

    def test_missing_unsupported_or_far_landmarks(self):
        a = view(surface(-.5, 1, 'entity:1'))
        for b in (view(), view(surface(-.5, 2, 'entity:2', 1.)), view(surface(.5, 2, 'entity:2'))):
            self.assertEqual(extract(a, b, np.eye(4)), dict(score=0., pairs=[], edges=[]))

    def test_refuse_drift_from_sealed_scorer(self):
        a = view(surface(0., 1, 'entity:1'))
        with patch('collab_landmarks30.consistency', return_value=.99):
            with self.assertRaisesRegex(ValueError, 'score'):
                extract(a, a, np.eye(4))


if __name__ == '__main__':
    unittest.main()
