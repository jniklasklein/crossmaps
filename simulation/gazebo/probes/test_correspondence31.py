"""Separate surface pairing, local ownership budgets and packet availability."""
import unittest
import numpy as np

import collab_correspondence31 as corr
from collab_landmarks30 import consistency
from test_landmarks30 import camera, decode, CENTERS, IDENTITY


class CorrespondenceTests(unittest.TestCase):
    def test_exact_compact_parity(self):
        a,b = corr.query(camera()).objects,decode()
        report = corr.correspond(a,b,IDENTITY)
        self.assertEqual(len(report.pairs), 4)
        self.assertTrue(all(p.legacy and not p.shared and p.affinity == p.vote
                            for p in report.pairs))
        self.assertAlmostEqual(report.score, consistency(decode(),b,IDENTITY))

    def test_distinct_parts_share_budget_not_association(self):
        a = corr.query(camera(labels=[1,1,1,2])).objects
        b = decode(labels=[42,56,67,67])
        report = corr.correspond(a,b,IDENTITY)
        pairs = report.pairs
        self.assertEqual(set((p.i,p.j) for p in pairs), {(i,i) for i in range(4)})
        self.assertEqual(sum(p.legacy for p in pairs), 2)
        for owners, attr in [(a.owners, 'i'),(b.owners,'j')]:
            for owner in set(owners):
                selected = [k for k,p in enumerate(pairs) if owners[getattr(p,attr)]==owner]
                total = sum(pairs[k].vote for k in selected)
                self.assertLessEqual(total, max(pairs[k].affinity for k in selected)+1e-12)
                self.assertFalse(report.agreement[np.ix_(selected,selected)].any())

    def test_repeated_identical_part_cannot_create_independent_support(self):
        centers = np.repeat(CENTERS[:1], 3, axis=0)
        a = corr.query(camera(centers,[1,1,1])).objects
        report = corr.correspond(a,decode(centers),IDENTITY)
        self.assertEqual(len(report.pairs),1)
        self.assertAlmostEqual(report.score,consistency(decode(CENTERS[:1]),decode(CENTERS[:1]),IDENTITY))

    def test_query_size_is_soft_while_packet_and_quality_stay_fixed(self):
        f = camera()
        f['surfaces'][0]['points_camera'][:,:2] *= 0.1
        f['surfaces'][1]['quality'] = .49
        f['surfaces'][2]['recognition_only'] = True
        f['surfaces'][3]['entity_id'] = 'floor:1'
        a = corr.query(f).objects
        self.assertEqual(len(a.parts),1)
        self.assertLess(a.scale[0],1.)
        self.assertGreater(a.scale[0],0.)
        # If both see only a noncompact surface the original peer packet
        # contains no landmarks. Local availability never bypasses the wire.
        from collab_scene_pipeline import pack,unpack
        b = corr.layout.describe(unpack(*pack(f)))
        self.assertIsNone(b.objects)
        self.assertFalse(corr.correspond(a,b.objects,IDENTITY).pairs)

    def test_absence_or_colour_mismatch_is_not_a_vote(self):
        self.assertEqual(corr.correspond(None,None,IDENTITY).score,0.)
        a = corr.query(camera()).objects
        self.assertFalse(corr.correspond(a,decode(color=(220,20,20)),IDENTITY).pairs)
