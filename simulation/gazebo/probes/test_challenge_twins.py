import unittest
from unittest.mock import patch

import numpy as np

import challenge_twins as twin
from test_s3e_replay import view


def fit(dx=0., yaw=0.):
    a = np.radians(yaw)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[0, 3] = dx
    return dict(ok=True, T_target_source=m)


class TestHistoricalTwins(unittest.TestCase):
    def setUp(self):
        self.ref = twin.Reference()
        self.ref.update(q=None, t=None)

    def test_scored_direction_and_frozen_thresholds(self):
        self.ref.update(q=fit(1.)['T_target_source'], t=fit(-1.)['T_target_source'])
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(2.099, 4.99)), 'correct')
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(2.101)), 'wrong')
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(2., 5.01)), 'wrong')
        self.assertEqual(twin.grade(self.ref, 't', 'q', fit(2.)), 'wrong')
        with self.assertRaises(ValueError):
            twin.grade(self.ref, 'q', 't', dict(ok=False))

    def test_guard_subtracts_both_uncertainties_and_cannot_pass_a_link(self):
        self.ref.guards['q'] = np.array([-4.5, 0.]), .4
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit()), 'unscored')
        self.ref.guards['t'] = np.array([4.5, 0.]), .5
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(7.99)), 'wrong')
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(8.01)), 'unscored')
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(9.)), 'unscored')

    def test_archived_verdict_requires_the_exact_directed_transform(self):
        self.ref.measured['q', 't'] = np.eye(4), 'correct'
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit()), 'correct')
        self.assertEqual(twin.grade(self.ref, 't', 'q', fit()), 'unscored')
        self.assertEqual(twin.grade(self.ref, 'q', 't', fit(1e-10)), 'unscored')

    def test_cuts_use_both_stamps_and_keep_chronology(self):
        windows = [dict(kind='alias_negative', start_ns=20, end_ns=40),
                   dict(kind='rendezvous', start_ns=10**10, end_ns=10**10+40)]
        inputs = [dict(stamp_ns=s, rgb_stamp_ns=r) for s, r in (
            (20, 19), (20, 20), (40, 40), (40, 41), (5_000_000_041, 40), (10**10, 10**10))]
        rows = dict(twin._slices(inputs, windows))
        self.assertEqual(rows['hold'], inputs[1:3])
        self.assertEqual(rows['turn'], inputs[1:4])
        self.assertEqual(rows['route'], inputs)
        self.assertEqual(rows['gallery'], inputs[-1:])

    def test_cache_is_named_not_indexed_and_preserves_top_two_failures(self):
        inputs = [view(i, 'rover_a' if i < 3 else 'rover_b', 0.) for i in range(4)]
        cache = {}
        def verify(frames, pairs, workers):
            return {(q, t): dict(ok=False, ids=(frames[q]['id'], frames[t]['id']))
                    for q, t in pairs}
        with patch.object(twin.e9, 'verify', side_effect=verify):
            for frames in (inputs, inputs[1:]):
                grid, order = twin._schedule(frames, cache, workers=1)
                self.assertEqual(list(order.values()), [0, 1])
                self.assertEqual(list(grid), list(order))
                for (q, t), row in grid.items():
                    self.assertFalse(row['ok'])
                    self.assertEqual(row['ids'], (frames[q]['id'], frames[t]['id']))
