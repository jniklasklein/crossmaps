"""Synthetic tests for the E19 neighbouring upright graph check."""
from types import SimpleNamespace
import unittest

import numpy as np

from graph_neighbours19 import _agree, _edges, _nodes, _unambiguous, select


def centre(name, x, rot, points):
    body = np.diag([rot, rot, 1., 1.])
    body[0,3] = x
    return dict(name=name, body=body,
                objects=[dict(xy=np.asarray(p)*rot,width=.15,height=1.) for p in points])


def example(baseline=40., y=2.):
    points = [(1.,1.), (5.,1.), (4.,1.+y)]
    centres = {key:centre(name, x, orientation, points)
               for key,name,x,orientation in [('a','first',0,1), ('b','second',0,-1),
                                               ('c','first',baseline,1), ('d','second',baseline,-1)]}
    return SimpleNamespace(centres=centres, keys=[('a','b'), ('c','d')],
                           raw=np.stack([np.diag([-1.,-1.,1.,1.])]*2),
                           indices=np.array([0]))


class NeighbourTests(unittest.TestCase):
    def test_reverse_view_confirmation_is_only_for_rejected_entries(self):
        bank = example()
        np.testing.assert_array_equal(select(bank), [True])
        self.assertEqual(bank.raw[0,0,0], -1.)

    def test_graph_support_must_not_reuse_the_same_tracks(self):
        for gap in (5., 30., 71.):
            self.assertFalse(select(example(gap)).any())
        motion = (np.ones(2),np.zeros(2),np.array([0.,40.]),np.array([0.,29.]))
        self.assertEqual(list(_edges(*motion)), [])

    def test_rejects_collinear_and_duplicate_nodes(self):
        self.assertFalse(select(example(y=0.)).any())
        bank = example(y=.1)
        for c in bank.centres.values():
            c['objects'][-1]['xy'] = c['objects'][1]['xy'] + .25
        self.assertIsNone(_nodes(bank.centres['a'],bank.centres['b'],bank.raw[0]))

    def test_wrong_width_cannot_vote(self):
        bank = example()
        bank.centres['c']['objects'][0]['width'] = .6
        self.assertFalse(select(bank).any())

    def test_wrong_drive_cannot_vote(self):
        bank = example()
        bank.centres['c']['name'] = 'another'
        self.assertFalse(select(bank).any())

    def test_rejects_incompatible_independent_support_sharing_a_centre(self):
        pairs = [('a','b'),('a','c'),('d','e')]
        motion = (np.ones(3), np.array([0.,15.,0.]), np.zeros(3), np.zeros(3))
        self.assertEqual(set(_unambiguous(pairs, {0,1,2}, motion)), {2})
        self.assertEqual(set(_unambiguous(pairs, {0,2}, motion)), {0,2})

    def test_agreement_must_hold_at_both_ends_and_in_reverse(self):
        r = np.exp(1j*np.deg2rad([0.,1.]))
        t = np.zeros(2)
        near = np.array([0.,20.])
        far = np.array([0.,40.])
        self.assertTrue(_agree(r,t,near,near,0,1))
        self.assertFalse(_agree(r,t,far,near,0,1))
        self.assertFalse(_agree(r,t,near,far,0,1))


if __name__ == '__main__':
    unittest.main()
