import json
import unittest

import numpy as np

from scene_backend27 import _factors, solve


def pose(x=0., yaw=0.):
    a = np.deg2rad(yaw)
    out = np.eye(4)
    out[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    out[0, 3] = x
    return out


def frame(name, i, move=True, image=True):
    pixels = np.zeros((48, 64, 3), np.uint8)
    at = 8*i if image else 0
    pixels[:, at:at+6, :] = 160
    return dict(id=name+str(i), robot_id=name, arrival_s=i,
                rgb=pixels, T_local_camera=pose(i if move else 0.))


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.frames = [frame(n, i) for i in range(3) for n in ('p', 'q')]
        self.rows = [(f'q{i}', f'p{i}', pose(3.)) for i in range(3)]

    def test_components_and_transform_direction(self):
        frames = self.frames + [frame('other', 3)]
        result = solve(frames, self.rows)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['components'], [['p', 'q'], ['other']])
        for i in range(3):
            np.testing.assert_allclose(result['poses'][f'p{i}'], pose(i), atol=1e-8)
            np.testing.assert_allclose(result['poses'][f'q{i}'], pose(3+i), atol=1e-8)
        np.testing.assert_array_equal(result['poses']['other3'], pose(3))

    def test_pgo_adjusts_both_local_paths_and_keeps_anchor(self):
        rows = [self.rows[0], ('q1', 'p1', pose(3.1))]
        fitted = solve(self.frames[:4], rows)['poses']
        np.testing.assert_allclose(fitted['p0'], pose(), atol=1e-8)
        p1, q0, q1 = (fitted[k][0][3] for k in ('p1','q0','q1'))
        self.assertTrue(3.04 < q0 < 3.06)
        self.assertTrue(3.04 < q1-p1 < 3.06)
        self.assertLess(p1, 1.)
        self.assertGreater(q1-q0, 1.)

    def test_prefix_and_factor_deduplication(self):
        result = solve(self.frames, self.rows)
        self.assertEqual(len(result['proofs']), 3)
        for i in range(4):
            got = solve(self.frames[:i*2], self.rows[:i])
            self.assertEqual(got['proofs'], [p for p in result['proofs'] if p['now'] < i])
        self.assertEqual(len(_factors(self.rows, result['proofs'])), 3)
        pairs = self.rows[:2] + [('p1', 'q1', pose(-3.)), ('p2', 'q2', pose(-3.))]
        events = solve(self.frames, pairs)['proofs']
        self.assertEqual(events, [dict(earlier=0, now=1), dict(earlier=2, now=3)])
        self.assertEqual(len(_factors(pairs, events)), 3)

    def test_four_captures_same_direction(self):
        for second in [('p1', 'q1', pose(-3.)), ('q1', 'p0', pose(4.))]:
            result = solve(self.frames, self.rows[:1]+[second])
            self.assertEqual(result['proofs'], [])
            self.assertEqual(result['components'], [['p'], ['q']])

    def test_thumbnail_and_motion_must_change_together(self):
        for move, image in ((False, True), (True, False)):
            frames = [frame(n, i, move, image) for i in range(2) for n in ('p', 'q')]
            self.assertEqual(solve(frames, self.rows[:2])['proofs'], [])
        self.frames[2]['rgb'] = self.frames[0]['rgb']
        self.assertEqual(len(solve(self.frames, self.rows[:2])['proofs']), 1)

    def test_maximum_endpoint_error_and_rotation(self):
        # Set both local origins near the sensors to isolate each gate.
        for x, angle, count in ((.17, 0, 1), (.19, 0, 0), (0, 6, 1), (0, 8, 0)):
            rows = [('q0', 'p0', pose()), ('q1', 'p1', pose(x, angle))]
            self.assertEqual(len(solve(self.frames, rows)['proofs']), count)
        # With a longer baseline the same small yaw misses a camera endpoint.
        rows = [('q0', 'p0', pose()), ('q2', 'p2', pose(0, 6))]
        self.assertEqual(solve(self.frames, rows)['proofs'], [])

    def test_no_future_targets_or_reused_rows(self):
        for rows in ([('q0', 'p1', pose())], self.rows[::-1], self.rows[:1]*2,
                     [('q1', 'q0', pose())]):
            with self.assertRaises(ValueError):
                solve(self.frames, rows)


if __name__ == '__main__':
    unittest.main()
