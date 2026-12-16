"""Synthetic controls for E22: no drive files or reference trajectories."""
from collections import Counter
from types import SimpleNamespace as Record
import unittest

import numpy as np

from graph_rivals22 import (ORDERS, choose, competing, held_out, response,
                            schedule, score, separate, supports, verify)


def part(key, x, owner=None):
    return Record(key=key, xyz=np.array([x, 0., 4.]), owner=owner or key,
                  dino=np.array([1., 0.]), clip=np.array([0., 1.]))


def camera(x, code=(1., 0.)):
    return Record(projection=np.array([[100., 0., 320., -100.*x],
                                       [0., 100., 240., 0.],
                                       [0., 0., 1., 0.]]),
                  eye=np.array([x, 0., 0.]), global_code=np.array(code))


class Rivals(unittest.TestCase):
    def setUp(self):
        self.src = [part('a', 0), part('b', 4)]
        self.dst = [part('c', 0), part('d', 4)]
        self.public = {p.key: camera(p.xyz[0]) for p in self.src + self.dst}
        self.private = {p.key: Record(depth=np.full((480, 640), 4.)) for p in self.dst}
        self.allowed = {p.key: [p] for p in self.dst}
        self.views = [['c', 'd'], ['c', 'd']]

    def test_selects_separated_prediction_not_hidden_data(self):
        # A half turn around z sends only the *second* part somewhere new.
        motion = np.diag([-1., -1., 1., 1.])
        self.assertTrue(competing(np.eye(4), motion))
        self.assertFalse(competing(np.eye(4), np.eye(4)))
        for order, expected in zip(ORDERS, ['a', 'a', 'b']):
            plan = schedule(self.src, self.views, [np.eye(4), motion], self.public, order, 1)
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0][0].key, expected)

    def test_fixed_slots_and_owner_collapse(self):
        source = [self.src[0], part('b', 2, 'a'), self.src[1]]
        for order in ORDERS:
            plan = schedule(source, self.views, [np.eye(4)] * 2, self.public, order)
            self.assertEqual(len(plan), 2)
            votes = verify(plan, self.public, self.private, self.allowed, Counter())
            self.assertTrue(all(v is None for v in votes.values()))
        self.assertIsNone(choose(False, False))
        self.assertIsNone(choose(True, True))
        self.assertEqual(choose(False, True), 1)
        self.assertEqual(choose(True, False), 0)

    def test_no_reused_fit_or_cloned_witness(self):
        centres = [{'index': i, 'key': i, 'camera': np.eye(4), 't': i} for i in range(3)]
        tracks = [dict(ids=[0, 1], xy=np.zeros(2), width=1.)]
        self.assertEqual(held_out(centres, centres[0], tracks, {0}), [2])
        self.assertEqual([p.key for p in separate(self.src, tracks, {0})], ['b'])
        self.assertTrue(supports(zip(self.src, self.dst), self.public))
        self.dst[0].owner = self.dst[1].owner
        self.assertFalse(supports(zip(self.src, self.dst), self.public))
        self.dst[0].owner = 'c'
        self.dst[1].key = 'c'
        self.assertFalse(supports(zip(self.src, self.dst), self.public))

    def test_occluded_is_unknown_and_permutation_changes_only_descriptor(self):
        place = self.src[0].xyz
        test = [('c', 320, 240, 4.)]
        self.private['c'].depth[239:242, 319:322] = 2.
        self.assertIsNone(response(place, test, self.private, self.allowed))
        self.private['c'].depth[239:242, 319:322] = 4.
        for k in ('c', 'd'):
            extra = part(k, 10, 'extra')
            extra.dino = np.array([0., 1.])
            self.allowed[k].append(extra)
        motion = np.eye(4)
        motion[0, 3] = 8.
        plan = schedule(self.src, self.views, [motion, np.eye(4)], self.public, 'similar')
        votes = verify(plan, self.public, self.private, self.allowed, Counter())
        self.assertEqual(votes['geometry'], 1)
        self.assertEqual(votes['dino'], 1)
        self.assertEqual(votes['clip_shuffled'], 1)
        self.assertIsNone(votes['dino_shuffled'])

    def test_unknowns_and_hard_negatives_not_dropped(self):
        ev = Record(judge=lambda a, b, T: {'ok': T}, known={'a', 'b', 'c'},
                    routes={'a': 1, 'b': 1, 'c': 2})
        sealed = [([('a', 'c', False), (k, 'c', ok)],
                   {'similar_geometry': 1, 'passive_geometry': None})
                  for k, ok in [('b', True), ('b', False), ('u', True)]]
        results = score(sealed, ev)
        self.assertEqual(results['pool']['partial_or_unknown'], 1)
        self.assertEqual(results['decisions']['similar_geometry']['false_on_neither'], 1)
        self.assertEqual(results['decisions']['similar_geometry']['rescued'], 1)
        self.assertEqual(results['decisions']['passive_geometry']['abstain'], 3)
        self.assertEqual(results['paired']['similar_geometry_vs_passive_geometry']['gained'], 1)


if __name__ == '__main__':
    unittest.main()
