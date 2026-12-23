"""E33: discovery is invariant to parent partitions; voting is not."""
from unittest import TestCase

import numpy as np

import collab_correspondence31 as prior
import collab_independent33 as model
from collab_scene_pipeline import pack, unpack
from test_landmarks30 import CENTERS, IDENTITY, camera


def peer(frame):
    return model.describe(unpack(*pack(frame)))


class IndependentTests(TestCase):
    def test_owner_and_missing_track_cannot_break_an_affinity_tie(self):
        centers = np.repeat(CENTERS[:1], 3, axis=0)
        base = camera(centers)
        grouped = camera(centers, [None, 42, 42])
        compact = peer(grouped).objects
        a = model.query(grouped).objects
        first = model.correspond(model.query(base).objects, peer(base).objects, IDENTITY)
        second = model.correspond(a, compact, IDENTITY)
        self.assertEqual([(p.i, p.j) for p in second.pairs], [(0, 0), (1, 1), (2, 2)])
        self.assertEqual([p.affinity for p in first.pairs], [p.affinity for p in second.pairs])
        self.assertAlmostEqual(second.pairs[0].vote, .72 * first.pairs[0].affinity)
        self.assertTrue(all(p.shared for p in second.pairs[1:]))
        self.assertLess(second.score, first.score)

    def test_caps_and_independence_on_both_ends(self):
        a = model.query(camera(labels=[1, 1, None, None])).objects
        b = peer(camera(labels=[None, 7, 7, 8])).objects
        r = model.correspond(a, b, IDENTITY)
        self.assertEqual(len(r.pairs), 4)
        self.assertNotEqual(a.owners[2], a.owners[3])
        self.assertGreater(r.score, 0)
        for obj, attr in ((a, 'i'), (b, 'j')):
            for owner in set(obj.owners):
                ids = [k for k,p in enumerate(r.pairs) if obj.owners[getattr(p,attr)] == owner]
                self.assertFalse(r.agreement[np.ix_(ids,ids)].any())
                votes = [r.pairs[k] for k in ids]
                cap = max(p.affinity * a.scale[p.i] *
                          np.sqrt(a.reliability[p.i]*b.reliability[p.j]) for p in votes)
                self.assertLessEqual(sum(p.vote for p in votes), cap + 1e-12)

    def test_original_unique_owners_exact_score_and_default_choice(self):
        frame = camera()
        q, b = model.query(frame), peer(frame)
        r = model.correspond(q.objects, b.objects, IDENTITY)
        orig = prior.correspond(prior.query(frame).objects,
                                prior.layout.describe(unpack(*pack(frame))).objects, IDENTITY)
        self.assertEqual(r.pairs, orig.pairs)
        self.assertEqual(r.score, orig.score)
        choices = [('red', .95, peer(camera(color=(220,20,20)))), ('same', .94, b)]
        self.assertEqual(model.rerank(q, choices, None), 'red')
        self.assertEqual(model.rerank(q, choices, IDENTITY), 'same')

    def test_compact_first_and_untransmitted_remote_not_used(self):
        frame = camera(CENTERS[:1])
        frame['surfaces'][0]['points_camera'][:, :2] *= .1
        a = model.query(frame).objects
        self.assertLess(a.scale[0], 1.)
        self.assertIsNone(peer(frame).objects)
        self.assertFalse(model.correspond(a, None, IDENTITY).pairs)
        self.assertFalse(model.correspond(None, a, IDENTITY).pairs)
        frame['surfaces'].append(camera(np.array([[0.,0.,1.]]))['surfaces'][0])
        b = peer(frame).objects
        result = model.correspond(model.query(frame).objects, b, IDENTITY)
        self.assertEqual([(p.i,p.j,p.legacy) for p in result.pairs], [(1,0,True)])

    def test_depth_filter_preserves_the_original_row_index_and_tracking_penalty(self):
        frame = camera(labels=['a', 'mask:1', None, 'b'])
        frame['surfaces'][0]['points_camera'][:,2] += .2
        a = model.query(frame).objects
        b = peer(frame).objects
        self.assertEqual([s['local_id'] for s in a.parts], ['2', '3'])
        np.testing.assert_array_equal(a.reliability, [.72, 1.])
        np.testing.assert_array_equal(a.reliability, b.reliability)
        self.assertEqual(len(model.correspond(a, b, IDENTITY).pairs), 2)
