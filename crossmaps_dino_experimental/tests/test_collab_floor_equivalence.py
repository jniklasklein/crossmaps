import unittest
from unittest.mock import patch

import numpy as np

from collab_floor_equivalence import (_Observation, _contact, _measure, _packed, _patches,
                                      _source_pairs, FloorEquivalenceCache, floor_equivalences)
from test_collab_floor_tracks import frame, observe, SourceFloorTracks


def rect(start, stop):
    return _packed(np.array([(x, y) for x in range(start, stop) for y in range(5)]))


A, B, C = rect(-4, 1), rect(3, 8), rect(10, 15)
AB, BC = rect(-4, 8), rect(3, 15)


def observation(i, owner, cells, *, height=0., pieces=None, movement=None, view=None):
    T = np.eye(4)
    T[0, 3] = (i if movement is None else movement) * .2
    thumb = np.full((3, 4), i if view is None else view, dtype=np.float32)
    return _Observation(str(i), i * 100, i * 100, i, owner, T, thumb, height, cells,
                        (cells,) if pieces is None else pieces)


def series():
    return [observation(1, 'floor:11', B), observation(2, 'floor:2', A),
            observation(3, None, AB), observation(4, None, AB)]


class FloorEquivalenceTests(unittest.TestCase):
    def test_requires_two_independent_views_on_earlier_exclusive_raw_footprints(self):
        raw = series()
        e, = _source_pairs('a', 's', raw)
        self.assertEqual(set(e['local_ids']), {'floor:2', 'floor:11'})
        self.assertEqual(e['canonical_local_id'], 'floor:2')
        self.assertEqual([w['seq'] for w in e['witnesses']], [3, 4])
        for w in e['witnesses']:
            self.assertEqual(w['earlier_owner_frames'], {'floor:2': ['2'], 'floor:11': ['1']})
        for subset in (raw[:-1], raw[1:], raw[:1] + raw[2:], raw[2:] + raw[:2]):
            self.assertFalse(_source_pairs('a', 's', subset))
        # Independent IDs/timestamps but the *same* camera appearance or pose don't vote twice.
        for second in (observation(4, None, AB, movement=3), observation(4, None, AB, view=3)):
            self.assertFalse(_source_pairs('a', 's', raw[:3] + [second]))
        duplicate = observation(4, None, AB)
        duplicate.rgb_stamp = raw[2].rgb_stamp
        self.assertFalse(_source_pairs('a', 's', raw[:3] + [duplicate]))

    def test_holes_common_patches_height_and_contaminated_third_owner_abstain(self):
        raw = series()
        for rows in ([observation(i, None, AB, pieces=(A, B)) for i in (3, 4)],
                     [observation(i, None, AB, height=.08) for i in (3, 4)],
                     [observation(i, 'floor:3', AB) for i in (3, 4)]):
            self.assertFalse(_source_pairs('a', 's', raw[:2] + rows))
        self.assertFalse(_source_pairs('a', 's', [observation(1, 'floor:11', AB),
            observation(2, 'floor:2', AB)] + raw[2:]))
        line = _packed(np.array([(x, -2) for x in range(-15, 10)]))
        self.assertIsNone(_contact(line, line))
        # A 15 cm-wide unsampled strip divides two measured components, even if
        # the enclosing bounding box covers both. No dilation / planar completion.
        p = np.array([[x*.075+.01, y*.075+.01, 0.] for x in (*range(-10, -2), *range(0, 8))
                      for y in range(-8, 8)])
        self.assertEqual(len(_patches(p)), 2)

    def test_new_competing_bridge_withdraws_edge_instead_of_union_find_chain(self):
        raw = series() + [observation(5, 'floor:15', C), observation(6, None, BC), observation(7, None, BC)]
        self.assertFalse(_source_pairs('a', 's', raw))
        self.assertEqual(len(_source_pairs('a', 's', raw[:-1])), 1)

    def test_public_api_cannot_mix_sessions_and_rolls_back_on_eviction(self):
        def f(r, session, o):
            return dict(robot_id=r, session_id=session, id=o.fid, stamp_ns=o.stamp, seq=o.seq, obs=o,
                        surfaces=[dict(entity_id=o.owner)] if o.owner else [])
        fs = [f('a', 'one', x) for x in series()]
        with patch('collab_floor_equivalence._measure', lambda f: f['obs']):
            e, = floor_equivalences(reversed(fs))
            self.assertEqual((e['robot_id'], e['session_id']), ('a', 'one'))
            for other in (dict(session_id='two'), dict(robot_id='b')):
                self.assertFalse(floor_equivalences(fs[:-1] + [dict(fs[-1], **other)]))
            self.assertFalse(floor_equivalences(fs[:-1]))
        self.assertEqual([f['surfaces'] for f in fs], [[dict(entity_id='floor:11')], [dict(entity_id='floor:2')], [], []])

    def test_measured_capture_cache_rechecks_raw_support_and_calibration(self):
        cache = FloorEquivalenceCache(limit=1)
        f = frame('a', 1)
        observe(SourceFloorTracks(), f)
        o = cache._get(f)
        self.assertEqual(o.owner, 'floor:1')
        self.assertIs(cache._get(f), o)
        f['T_camera_base'] = np.eye(4)
        self.assertIsNone(cache._get(f))
        f = frame('a', 1)
        observe(SourceFloorTracks(), f)
        f['surfaces'][0]['points_camera'] = np.zeros((30, 3), np.float32)
        self.assertIsNone(cache._get(f))
        f['surfaces'] = []
        self.assertIsNone(_measure(dict(f, pose_quality={'capture_chain': {'base_frame': 'map'}})))
        self.assertIsNotNone(cache._get(f))
        f['depth'] = np.zeros_like(f['depth'])
        self.assertIsNone(cache._get(f))
        cache._get(frame('b', 3))
        self.assertEqual(len(cache._entries), 1)
        cache.clear()
        self.assertFalse(cache._entries)


if __name__ == '__main__':
    unittest.main()
