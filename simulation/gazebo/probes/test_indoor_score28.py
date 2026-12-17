import json
import unittest

import numpy as np

from indoor_score28 import _propagate, _rmse, score_scene


def pose(x=0., y=0., z=0.):
    a = np.eye(4)
    a[:3, 3] = x, y, z
    return a


class IndoorScoring(unittest.TestCase):
    def setUp(self):
        self.local = {r: np.array([pose(i/10., (i % 3)/12.) for i in range(13)]) for r in 'abc'}
        self.gt = {r: pose(0, j, 0) @ self.local[r] for j, r in enumerate(self.local)}
        self.frames = [dict(id=f'{r}{i}', robot_id=r, index=i, arrival_s=i/10.)
                       for i in (0, 5, 10) for r in 'abc']
        self.pred = dict(fits=[], queries=[], rows=[], proofs=[], bytes=128, wire={'geometry': 128},
                         poses={f['id']: self.gt[f['robot_id']][f['index']] for f in self.frames},
                         components=[['a', 'b', 'c']])
        for i in (0, 5, 10):
            for a, b in ('ab', 'bc'):
                q, t = f'{a}{i}', f'{b}{i}'
                T = np.linalg.inv(self.gt[b][i]) @ self.gt[a][i]
                self.pred['fits'].append(dict(q=q, t=t, T=T, context=None))
                self.pred['rows'].append([q, t, T])
                self.pred['queries'].append([q, b, [t]])
        self.pred['proofs'] = [dict(earlier=0, now=2), dict(earlier=3, now=5)]
        self.preds = {k: self.pred for k in 'ABCDER'}

    def report(self):
        result = score_scene(self.preds, self.frames, self.local, self.gt)
        json.dumps(result, allow_nan=False)
        return result['arms']['C']

    def test_rigid_alignment_not_scale_or_reflection(self):
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        y = x[:, [1, 0, 2]]*[1, -1, 1] + [4, 5, 6]
        self.assertAlmostEqual(_rmse(x, y), 0.)
        self.assertGreater(_rmse(x, x*2), .1)
        self.assertGreater(_rmse(x, x*[-1, 1, 1]), .1)

    def test_latest_correction_never_interpolates(self):
        local = self.local['a']
        turn = pose(1.)
        turn[:2, :2] = [[0, -1], [1, 0]]
        out = _propagate(local, {3: turn @ local[3], 8: pose(5.) @ local[8]})
        self.assertTrue(np.isnan(out[:3]).all())
        np.testing.assert_allclose(out[3:8], turn @ local[3:8], atol=1e-8)
        np.testing.assert_allclose(out[8:], pose(5.) @ local[8:], atol=1e-8)

    def test_team_gauge_cannot_hide_cross_robot_offset(self):
        for i in (0, 5, 10):
            self.pred['poses'][f'a{i}'] = pose(3.) @ self.local['a'][i]
        row = self.report()
        self.assertAlmostEqual(row['full']['mean_agent_m'], 0.)
        self.assertGreater(row['full']['team_m'], .5)
        self.assertEqual(row['full']['scored'], 39)
        self.assertEqual(row['stride5']['scored'], 9)

    def test_account_direct_and_transitive_links_separately(self):
        row = self.report()
        self.assertEqual(row['bytes'], 128)
        self.assertEqual(row['good_links'], 2)
        self.assertEqual(row['supported_pairs'], 3)
        self.assertEqual(row['supported_team_s'], 1.)
        self.assertEqual(row['first_correct_s'], {'a:b': .5, 'b:c': 1.})
        self.assertAlmostEqual(row['full']['team_m'], 0.)

    def test_wrong_first_is_not_supported(self):
        self.pred['rows'][2][2][0, 3] += .11
        row = self.report()
        self.assertEqual(row['hits'], 5)
        self.assertEqual(row['first_wrong_s'], {'a:b': .5})
        self.assertEqual(row['first']['wrong'], 1)
        self.assertEqual(row['connected_pairs'], 3)
        self.assertEqual(row['supported_pairs'], 1)
        self.assertIsNone(row['supported_team_s'])

    def test_disconnected_team_is_not_scored(self):
        self.pred['proofs'].pop()
        self.pred['components'] = [['a', 'b'], ['c']]
        row = self.report()
        self.assertIsNone(row['full']['team_m'])
        self.assertAlmostEqual(row['full']['mean_agent_m'], 0.)
        self.assertIsNone(row['connected_team_s'])

    def test_missing_first_anchor_prevents_full_ate(self):
        for f in self.frames:
            if f['robot_id'] == 'a':
                f['index'] += 1
        row = self.report()
        self.assertIsNone(row['full']['team_m'])
        self.assertIsNone(row['full']['mean_agent_m'])
        self.assertEqual(row['full']['scored'], 38)

    def test_incomplete_arm_or_trajectory_rejected(self):
        del self.preds['R']
        with self.assertRaises(ValueError):
            self.report()
        self.preds['R'] = self.pred
        self.gt['a'] = self.gt['a'][:-1]
        with self.assertRaises(ValueError):
            self.report()


if __name__ == '__main__':
    unittest.main()
