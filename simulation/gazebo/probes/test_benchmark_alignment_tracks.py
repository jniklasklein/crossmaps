import unittest

import numpy as np

from benchmark_alignment_tracks import Faults, rank, summarize
from collab_object_retrieval import _decode


def frame(fid, ids, robot='A'):
    surfaces = [dict(local_id=track, quality=.9, points_camera=np.tile((x, 0., 1.), (32, 1)),
                     dino=[1., x, .5]) for track, x in ids]
    return dict(id=fid, robot_id=robot, source_id=robot + '-s', feature_space_id='v1', surfaces=surfaces)


def apply(faults, f):
    rows = _decode(faults.apply(summarize([f])[0][1]))[-1]
    return [p.track for p in rows]


class TrackProbeTests(unittest.TestCase):
    def test_merge_is_forward_only_session_local_and_uses_nearest_visible_neighbor(self):
        state = Faults('merge', None)
        self.assertEqual(apply(state, frame('t1', [('b', .15)])), ['s:b'])
        merged = apply(state, frame('t2', [('far', 2.), ('a', .1), ('b', .15)]))
        self.assertEqual(merged, ['s:far', 's:a', 's:a'])
        self.assertEqual(apply(state, frame('t3', [('b', .15)])), ['s:a'])
        self.assertEqual(apply(state, frame('t4', [('b', .15)], 'B')), ['s:b'])

    def test_split_preserves_same_frame_membership_and_paired_dropout(self):
        data = [(str(i//2), i/10) for i in range(24)]
        a = apply(Faults('split', None), frame('t1', data))
        b = apply(Faults('split', None), frame('t2', data))
        self.assertEqual(a[0], a[1])
        self.assertTrue(set(a).isdisjoint(b))
        reduced = apply(Faults('drop', 23), frame('t1', data))
        split = apply(Faults('drop_split', 23), frame('t1', data))
        self.assertGreater(len(reduced), 0)
        self.assertLess(len(reduced), len(data))
        self.assertEqual([x + ':t1' for x in reduced], split)

    def test_future_capture_cannot_change_existing_ranks(self):
        packets = summarize([frame('t1', [('a', .1)]), frame('t2', [('b', .1)], 'B'),
                             frame('t3', [('a', .7), ('c', .1)])])
        for mode in ('clean', 'merge', 'drop_split'):
            full = rank(packets, Faults(mode, 11))
            prefix = rank(packets[:2], Faults(mode, 11))
            for kind, by_frame in prefix.items():
                self.assertEqual(full[kind]['t2'], by_frame['t2'])
