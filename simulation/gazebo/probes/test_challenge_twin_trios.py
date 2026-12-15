import unittest
from unittest.mock import patch

import numpy as np

import challenge_twin_trios as trios
from test_s3e_replay import view


def stream(start, r, count):
    rows = []
    for i in range(start, start+count):
        f = view(i, r, 0)
        f.update(source_id=f'source-{start}', session_id=f'session-{start}', rgb_stamp_ns=i+1)
        rows.append(f)
    return rows


class TestTwinTrios(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = trios.FLEET[:3]
        self.primary = stream(0, self.a, 2) + stream(2, self.b, 3)
        self.donor = stream(5, self.a, 2) + stream(7, self.b, 1)

    def test_round_robin_without_relabelling_the_original_or_dropping_repeats(self):
        rows = trios._interleave(self.primary, self.donor, self.a)
        self.assertEqual([f['id'] for f in rows], list('0251364'))
        self.assertEqual([f['robot_id'] for f in rows], [self.a, self.b, self.c]*2+[self.b])
        self.assertEqual(self.donor[0]['robot_id'], self.a)
        self.assertEqual(rows[2]['session_id'], self.donor[0]['session_id'])
        self.assertEqual(rows[2]['stamp_ns'], self.donor[0]['stamp_ns'])
        self.assertIs(rows[2]['rgb'], self.donor[0]['rgb'])

    def test_rejects_reuse_or_bad_stream_order(self):
        with self.assertRaises(ValueError):
            trios._interleave(self.primary, self.primary, self.b)
        with self.assertRaises(ValueError):
            trios._interleave(self.primary, self.donor[::-1], self.a)
        self.donor[0]['id'] = self.primary[0]['id']
        with self.assertRaises(ValueError):
            trios._interleave(self.primary, self.donor, self.a)

    def test_repeat_audit_and_no_positive_verdict_transfer(self):
        rows = trios._interleave(self.primary, self.donor, self.a)
        a, b = trios.twin.Reference(), trios.twin.Reference()
        for ref, frames in ((a, self.primary), (b, self.donor)):
            ref.update({f['id']: None for f in frames})
            ref.receipt.update(run=frames[0]['id'], appearance='test', metadata_sha256={})
        a.measured['0', '2'] = np.eye(4), 'correct'
        b.measured['5', '7'] = np.eye(4), 'correct'
        ref = trios._reference(rows, self.a, (a, b), {f['id']: b'x' for f in rows})
        self.assertEqual(ref.receipt['repeat_groups'], [list(range(7))])
        self.assertEqual(set(ref.measured), {('0', '2')})
        self.assertEqual(trios.grade(ref, '5', '2', dict(ok=True, T_target_source=np.eye(4))),
                         'unscored')

    def test_cache_distinguishes_robot_roles_and_keeps_all_scheduled_pairs(self):
        rows = trios._interleave(self.primary, self.donor, self.a)
        measured = {f['id']: b'same' for f in rows}
        cache = {}
        def verify(frames, pairs, workers):
            return {(q, t): (frames[q]['robot_id'], frames[t]['robot_id']) for q, t in pairs}
        with patch.object(trios, 'verify', side_effect=verify) as native:
            grid, order = trios._schedule(rows, measured, cache, workers=1)
            self.assertEqual(list(order), list(grid))
            self.assertEqual(len(order), len(trios.ev.jobs(rows)))
            self.assertGreater(len(grid), len(cache))
            for (q, t), roles in grid.items():
                self.assertEqual(roles, (rows[q]['robot_id'], rows[t]['robot_id']))
            self.assertEqual(trios._schedule(rows, measured, cache, workers=1), (grid, order))
            native.assert_called_once()
