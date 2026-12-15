"""Protocol tests for the separate appearance/geometry measurement arm."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import kimera_direct as k


def frame(owner, seed=2):
    shape = (180, 240)
    return dict(id=owner+'-1', robot_id=owner, stamp_ns=10,
                K=np.array([[160., 0, 120], [0, 160., 90], [0., 0., 1.]]),
                depth=np.full(shape, 2.0013, dtype=np.float32),
                rgb=np.random.default_rng(seed).integers(0, 255, (*shape, 3), dtype=np.uint8),
                T_local_camera=np.eye(4))


class DirectTests(unittest.TestCase):
    def test_strict_verifier_identity_smoke(self):
        result = k.run([frame('a')], [frame('b')], 1_000_000)
        self.assertEqual(len(result['rows']), 1)
        np.testing.assert_allclose(result['rows'][0]['T'], np.eye(4), atol=.005)
        json.dumps(result, allow_nan=False)

    def test_strict_call_and_wire_boundaries(self):
        a, b = frame('left'), frame('right')
        T = np.eye(4)
        T[0, 3] = .2

        def verify(source, target, **kw):
            self.assertIs(target, b)
            self.assertEqual(kw, k.ev.VERIFY)
            self.assertFalse(np.array_equal(source['rgb'], a['rgb']))
            self.assertNotIn('T_local_camera', source)
            np.testing.assert_allclose(source['depth'], 2.001)
            return dict(ok=True, reason='rgbd_verified', T_target_source=T, inliers=21, rmse=.03)

        directory = 4 + k.WORDS * 128 * (2+1)
        full = directory + k.REQUEST + k.HEADER + len(k.encode(a)) + k.REPLY
        with patch.object(k.ev.geometry, 'verify_rgbd', side_effect=verify) as checker:
            result = k.run([a], [b], full)
            self.assertEqual(result['bytes'], full)
            self.assertEqual(result['rows'][0]['ids'], [a['id'], b['id']])
            np.testing.assert_array_equal(result['rows'][0]['T'], T)
            json.dumps(result, allow_nan=False)
            clipped = k.run([a], [b], full-1)
            self.assertEqual(clipped['bytes'], directory + k.REQUEST + k.HEADER)
            self.assertEqual(clipped['attempts'][0]['reason'], 'over_budget')
            self.assertFalse(clipped['rows'])
            self.assertEqual(k.run([a], [b], directory-1)['bytes'], 0)
            checker.assert_called_once()

    def test_pose_and_time_do_not_select(self):
        a, b = frame('left'), frame('right')
        d, c = frame('left', 6), frame('right', 6)
        d['id'], c['id'] = 'another', 'last'
        with patch.object(k.ev.geometry, 'verify_rgbd',
                          return_value=dict(ok=False, reason='rejected')):
            r = k.run([a, d], [c, b], 1_000_000)
            self.assertEqual({tuple(x['indices']) for x in r['attempts']}, {(0, 1), (1, 0)})
            self.assertEqual(r['failures'], {'rejected': 2})
            self.assertFalse(r['rows'])
            a['stamp_ns'] += 3
            a['T_local_camera'] *= np.nan
            b['stamp_ns'] += 2
            self.assertEqual(k.run([a, d], [c, b], 1_000_000), r)

    def test_invalid_or_blank_inputs(self):
        a, b = frame('left'), frame('right')
        with self.assertRaises(ValueError):
            k.run([a], [a], 1000)
        with self.assertRaises(ValueError):
            k.run([a, a], [b], 1000)
        with self.assertRaises(ValueError):
            k.run([a], [b], -1)
        self.assertEqual(k.run([], [b], 1000)['bytes'], 0)
        a['rgb'].fill(0)
        self.assertEqual(k.run([a], [b], 1000)['bytes'], 0)

    def test_unique_and_bounded_shortlist(self):
        pairs = list(k.shortlist(np.eye(100)))
        self.assertEqual(len(pairs), k.LIMIT)
        self.assertEqual(len({i for i, *rest in pairs}), len(pairs))
        scores = np.array([[.9, .8], [.7, .1]])
        self.assertEqual(list(k.shortlist(scores)), [(0, 0, .9, True)])
        self.assertEqual(list(k.shortlist(np.zeros((10, 10)))), [])
