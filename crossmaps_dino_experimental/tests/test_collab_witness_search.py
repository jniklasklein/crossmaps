import unittest
from unittest.mock import patch

import numpy as np

import collab_witness_search as search


def pose(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def frame(fid, robot, x, *, shape=(80, 120)):
    h, w = shape
    return dict(id=fid, source_id=robot+'-session', robot_id=robot, feature_space_id='test',
                rgb=np.full((h, w, 3), 64, np.uint8), depth=np.full((h,w), 2., np.float32),
                K=np.array([[w, 0., w/2], [0., w, h/2], [0., 0., 1.]]),
                T_local_camera=pose(x))


class WitnessPriorityTests(unittest.TestCase):
    def setUp(self):
        self.a = frame('A1', 'A', 2.)
        self.b = frame('B1', 'B', 9.)
        self.rel = pose(7.)

    def rank(self, bank, **kw):
        return search.rank_witnesses(self.a, bank, self.rel, **kw)

    def test_nominates_same_measured_view_in_different_session_coordinates(self):
        missing = dict(self.b, id='missing', depth=np.full_like(self.b['depth'], np.nan))
        color = dict(self.b, id='color', rgb=np.full_like(self.b['rgb'], 195))
        behind = dict(self.b, id='behind', depth=np.full_like(self.b['depth'], 2.5))
        gallery = [color, missing, self.b, behind]
        result = self.rank(gallery)
        self.assertEqual(len(result), 1)
        self.assertIs(result[0][0], self.b)  # no fitted pose/evidence attached
        self.assertAlmostEqual(result[0][1], 1.)
        self.assertFalse(search.rank_witnesses(self.a, [self.b], pose(-7.)))
        self.assertFalse(self.rank(gallery, checked={('A1', 'B1')}))

    def test_abstains_on_invalid_and_ineligible_poses(self):
        for item in (dict(self.b, preview_only=True), dict(self.b, integration_allowed=False),
                     dict(self.b, T_local_camera=np.full((4,4), np.nan)), dict(self.b, K=None),
                     dict(self.b, source_id=self.a['source_id']),
                     dict(self.b, robot_id=self.a['robot_id']), dict(self.b, feature_space_id='other')):
            with self.subTest(item=list(item)):
                self.assertFalse(self.rank([item]))
        for invalid in (None, np.ones((4,4)), np.full((4,4), np.nan)):
            self.assertFalse(search.rank_witnesses(self.a, [self.b], invalid))
        # A new run of B at the very same pose must not corroborate the old run.
        old = dict(self.b, id='old', source_id='old')
        self.assertFalse(self.rank([old, self.b]))
        matched = self.rank([old, self.b], target_source_id='B-session')
        self.assertEqual([f['id'] for f, _ in matched], ['B1'])

    def test_upper_bound_and_independence_from_insertion_order(self):
        bank = [dict(self.b, id=f'B{i:03}') for i in range(search.MAX_TARGETS+30)]
        with patch.object(search, '_sample', wraps=search._sample) as sample:
            matches = self.rank(bank)
        self.assertEqual(len(matches), search.MAX_TARGETS)
        self.assertLessEqual(sample.call_count, 1+search.MAX_TARGETS)
        self.assertEqual([t['id'] for t,_ in matches], [t['id'] for t,_ in self.rank(reversed(bank))])
        with patch.object(search, '_sample', side_effect=AssertionError('scanned oversized gallery')):
            self.assertFalse(self.rank([self.b]*(search.MAX_INDEX+1)))
        thin = frame('thin', 'B', 9., shape=(8, 3500))
        points, _ = search._sample(search._metadata(thin))
        self.assertLessEqual(len(points), search.MAX_SAMPLES)

    def test_measured_overlap_in_both_directions(self):
        partial = dict(self.b, depth=self.b['depth'].copy())
        partial['depth'][:, :100] = np.nan
        # The small valid target patch completely agrees in reverse. It must
        # not be reported as full overlap; unmatched source pixels matter.
        self.assertAlmostEqual(self.rank([partial])[0][1], 1/6, delta=.03)
        partial['depth'][:, :119] = np.nan
        self.assertFalse(self.rank([partial]))
