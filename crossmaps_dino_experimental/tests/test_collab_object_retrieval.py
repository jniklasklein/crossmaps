import unittest

import numpy as np

from collab_object_retrieval import MODES, MAX_ROWS, MAX_VIEWS, ObjectIndex


def patch(name, axis=0, xyz=(0., 0., 2.), owner=None):
    return dict(local_id=name, entity_id=owner, quality=1.,
                points_camera=np.tile(xyz, (32, 1)), dino=np.eye(8)[axis])


def frame(fid, *surfaces, robot='A', space='s'):
    return dict(id=fid, robot_id=robot, source_id=robot + '-session',
                feature_space_id=space, surfaces=surfaces)


class ObjectRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.q, self.peer = ObjectIndex(), ObjectIndex()

    def target(self, fid, *surfaces, **kwargs):
        return self.peer.add(frame(fid, *surfaces, robot='B', **kwargs))

    def rank(self, mode='objects'):
        return self.q.rank('q', self.peer, mode)

    def test_decoded_rank_is_identical_and_does_not_depend_on_maps_images_or_labels(self):
        q = frame('q', patch('s1'), patch('s2', 2, (1., 0., 3.)))
        self.q.add(q)
        wire = self.q.encode('q')
        self.q.add(dict(q, rgb=np.ones((20, 20, 3)), ground_truth='never send',
                        T_local_camera=np.eye(4) * 2, global_descriptor=np.ones(384)))
        self.assertEqual(self.q.encode('q'), wire)
        self.assertNotIn(b'never send', wire)
        self.target('t1', patch('s3'))
        self.target('t2', patch('s4'), patch('s5', 2, (1., 0., 3.)))
        decoded, remote = ObjectIndex(), ObjectIndex()
        self.assertEqual(decoded.add_encoded(wire), 'q')
        for fid in ('t1', 't2'):
            self.assertEqual(remote.add_encoded(self.peer.encode(fid)), fid)
        for mode in MODES:
            self.assertEqual(decoded.rank('q', remote, mode), self.rank(mode))
            self.assertEqual(self.rank(mode)[0][0], 't2')

    def test_missing_or_unusable_support_abstains(self):
        bad = [dict(patch('a'), quality=.299), patch('b', owner='wall:2'),
               patch('c', owner='mask:part:8'), patch('d', owner='floor:3'),
               patch('e', xyz=(0., 0., -3.)), dict(patch('f'), dino=[np.nan]),
               dict(patch('g'), recognition_only=True), dict(patch('h'), dino=None)]
        self.target('peer', patch('t'))
        self.q.add(frame('q', *bad))
        for mode in MODES:
            self.assertEqual(self.rank(mode), [])
        self.q.add(frame('q', patch('a', axis=2)))
        self.assertEqual(self.rank(), [])
        self.q.remove('q')
        self.assertEqual(self.rank(), [])

    def test_feature_dimension_and_source_guards(self):
        self.q.add(frame('q', patch('a')))
        self.target('other-space', patch('b'), space='other')
        self.target('other-shape', dict(patch('b'), dino=[1., 0.]))
        self.assertEqual(self.rank(), [])
        self.assertEqual(self.q.rank('q', self.q, 'objects'), [])
        with self.assertRaises(ValueError):
            self.q.add(dict(frame('q', patch('c')), source_id='new-session'))
        with self.assertRaises(ValueError):
            self.rank('truth')
        self.target('peer', patch('t'))
        self.assertEqual(self.rank()[0][0], 'peer')

    def test_object_vote_uses_available_views_only_and_can_be_retracted(self):
        self.q.add(frame('q', patch('a', 1, owner='mug')))
        self.target('t', patch('b', 0, owner='unrelated-name'))
        self.assertEqual(self.rank(), [])
        self.q.add(frame('q2', patch('c', 0, owner='mug')))
        self.assertEqual(self.rank('segments'), [])
        self.assertEqual(self.rank()[0][0], 't')
        # A local ownership revision must remove the old prototype.
        self.q.add(frame('q2', patch('c', 0, owner='other')))
        self.assertEqual(self.rank(), [])
        self.target('t2', patch('d', 1, owner='unrelated-name'))
        self.assertEqual([fid for fid, _ in self.rank()], ['t2', 't'])
        self.peer.remove('t2')
        self.assertEqual(self.rank(), [])

    def test_unassigned_surfaces_can_use_their_own_track_without_crossing_namespaces(self):
        self.q.add(frame('q', patch('same', 0)))
        self.q.add(frame('q1', patch('another', 1, owner='same')))
        self.target('t', patch('b', 1))
        self.assertEqual(self.rank(), [])
        self.q.add(frame('q2', patch('same', 1)))
        self.assertEqual(self.rank()[0][0], 't')

    def test_duplicate_parts_of_one_object_do_not_outvote_two_landmarks(self):
        self.q.add(frame('q', patch('a', 0), patch('b', 1), patch('c', 2)))
        self.target('split', *[patch(str(i), i, owner='one') for i in range(3)])
        self.target('two', patch('x', 0), patch('y', 1))
        self.assertEqual(self.rank('segments')[0][0], 'split')
        self.assertEqual(self.rank('objects')[0][0], 'two')

    def test_map_wide_repetition_discounts_an_otherwise_tied_fragment(self):
        self.q.add(frame('q', patch('common'), patch('rare', 1)))
        self.target('repeated1', patch('x'))
        self.target('repeated2', patch('y'))
        self.target('unique', patch('z', 1))
        for mode in MODES:
            ranking = self.rank(mode)
            self.assertEqual([k for k, _ in ranking], ['unique', 'repeated1', 'repeated2'])
            self.assertGreater(ranking[0][1], ranking[1][1])
            self.assertEqual(ranking[1][1], ranking[2][1])

    def test_same_track_id_from_other_feature_space_cannot_boost_the_query(self):
        self.q.add(frame('q', patch('s', 0)))
        self.q.add(frame('old', patch('s', 1), space='old-encoder'))
        self.target('t', patch('s', 1))
        self.target('older', patch('s', 0), space='old-encoder')
        for mode in MODES:
            self.assertEqual(self.rank(mode), [])

    def test_clip_only_evidence_is_a_weaker_nomination_and_keeps_wire_parity(self):
        self.q.add(frame('q', dict(patch('s'), clip=[.2, -.3, .1])))
        self.target('only', dict(patch('t'), dino=None, clip=[.2, -.3, .1]))
        self.target('both', dict(patch('u'), clip=[.2, -.3, .1]))
        mirrored = ObjectIndex()
        for fid in ('only', 'both'):
            mirrored.add_encoded(self.peer.encode(fid))
        for mode in MODES:
            scores = dict(self.rank(mode))
            self.assertGreater(scores['both'], scores['only'])
            self.assertGreater(scores['only'], 0.)
            self.assertEqual(self.rank(mode), self.q.rank('q', mirrored, mode))

    def test_graph_prefers_consistent_edges_and_range_ordering_without_world_pose(self):
        # Opposite view: same inter-object distance but reversed depth order.
        self.q.add(frame('q', patch('p'), patch('q', 1, (1., 0., 4.))))
        self.target('a', patch('i'), patch('j', 1, (3., 0., 8.)))
        self.target('b', patch('i', xyz=(1., 0., 4.)), patch('j', 1))
        self.target('c', patch('i'), patch('j', 1, (0., 1., 4.)))
        self.assertEqual(len(set(dict(self.rank()).values())), 1)
        scores = dict(self.rank('graph'))
        self.assertGreater(scores['c'], max(scores['a'], scores['b']))

    def test_bounds_and_malformed_wire_fail_atomically(self):
        self.q.add(frame('q', *[patch(str(i)) for i in range(100)]))
        self.assertEqual(len(self.q._frames['q'][1]), MAX_ROWS)
        for i in range(8):
            self.target(str(i), patch('b', i, owner='one'))
        self.assertEqual(len(self.peer._views('s', 'e:one')), MAX_VIEWS)
        before = self.rank()
        wire = self.peer.encode('0')
        for bad in (b'', wire[:5], wire[:-1], wire + b'trailing', b'CMO0' + wire[4:]):
            with self.assertRaises(ValueError):
                self.peer.add_encoded(bad)
        self.assertEqual(before, self.rank())


if __name__ == '__main__':
    unittest.main()
