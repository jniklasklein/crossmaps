"""No images or truth lookups: synthetic source-local memories for E29."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from collab_hypotheses29 import Hypothesis, hypotheses, rank
from collab_memory29 import Node, View


LANDMARKS = np.array([[-.8, .1, 2.], [.7, .1, 2.], [0., .9, 2.], [.1, -.6, 2.5]])
EYE = np.eye(6)
K = np.array([[100.,0.,100.],[0.,100.,100.],[0.,0.,1.]])


def translate(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


def memory(positions, descriptors):
    nodes = {str(i): Node(xyz, .04, 1., 1., 3, EYE[[feature]], ())
             for i, (xyz, feature) in enumerate(zip(positions, descriptors))}
    return SimpleNamespace(nodes=nodes, space='test',
                           views={'q': view(*nodes.keys())})


def view(*keys, pose=None, size=1000):
    return View(np.eye(4) if pose is None else pose, tuple(str(k) for k in keys),
                EYE[0], K, 200, 200, size)


class Neighborhood(unittest.TestCase):
    def test_shorter_consensus_keeps_first_match_when_competing_pose_continues(self):
        own = memory(LANDMARKS, range(4))
        peer = memory(np.vstack([LANDMARKS[:3], LANDMARKS+[7.,0.,0.]]),
                      [0,1,2,0,1,2,3])
        modes = hypotheses(own, peer, 'q')
        self.assertEqual(sorted((round(h.T[0,3]),h.support) for h in modes),
                         [(0,3), (7,4)])

    def test_multiview_opposite_heading_and_outlier(self):
        own = memory(LANDMARKS, range(4))
        own.views = {'before':view(0, 1), 'q':view(2, 3)}
        other = LANDMARKS @ np.diag([-1., 1., -1.]) + [3., 0., 4.]
        peer = memory(np.vstack([other, [2., .9, 3.8]]), [0,1,2,3,1])
        peer.views = {'older':view(0, 1), 'opposite':view(2, 3, 4)}
        # The local frames differ by a half turn. No shared ID or single pair
        # of images contains enough correspondences for a 3-point solution.
        peer.nodes = {'other-'+k:v for k,v in peer.nodes.items()}
        peer.views = {fid:view(*('other-'+k for k in v.tracks)) for fid,v in peer.views.items()}
        best = hypotheses(own, peer, 'q')[0]
        self.assertEqual(best.support, 4)
        self.assertAlmostEqual(np.linalg.det(best.T[:3,:3]), 1.)
        np.testing.assert_allclose(LANDMARKS @ best.T[:3,:3].T + best.T[:3,3], other, atol=1e-8)

    def test_collinear_or_collapsed_support_abstains(self):
        line = memory(np.array([[i, 0., 1.] for i in range(4)]), range(4))
        self.assertEqual(hypotheses(line, line, 'q'), [])
        # Fragments closer than 20 cm cannot supply independent anchors.
        macro = memory(LANDMARKS * .05, range(4))
        self.assertEqual(hypotheses(macro, macro, 'q'), [])
        line.nodes = {'0': line.nodes['0']}
        line.views['q'] = view('0','0','0')
        self.assertEqual(hypotheses(line, macro, 'q'), [])

    def test_different_feature_spaces_and_empty_views(self):
        a,b = (memory(LANDMARKS, range(4)) for _ in range(2))
        a.space = 'different'
        self.assertEqual(hypotheses(a,b,'q'), [])
        a.space = b.space
        a.views['q'] = view()
        self.assertEqual(hypotheses(a,b,'q'), [])

    def test_two_modes_preserved(self):
        a = memory(LANDMARKS, range(4))
        b = memory(np.vstack([LANDMARKS, LANDMARKS+[7.,0.,0.]]), [0,1,2,3]*2)
        modes = hypotheses(a,b,'q')
        self.assertEqual(len(modes), 2)
        np.testing.assert_allclose(sorted(h.T[0,3] for h in modes), [0.,7.], atol=1e-8)
        for k in ('4','5','6','7'):
            b.nodes[k] = replace(b.nodes[k], quality=.1)
        self.assertEqual(len(hypotheses(a,b,'q')), 1)

    def test_graph_extends_only_three_metres_from_query_anchors(self):
        a = memory(LANDMARKS, range(4))
        a.views = {'q':view(0), 'earlier':view(1,2,3)}
        b = memory(LANDMARKS, range(4))
        self.assertTrue(hypotheses(a,b,'q'))
        for k in ('1','2','3'):
            for m in (a,b):
                m.nodes[k] = replace(m.nodes[k], xyz=m.nodes[k].xyz+[8.,0.,0.])
        self.assertFalse(hypotheses(a,b,'q'))


class EvidenceSelection(unittest.TestCase):
    def setUp(self):
        self.own = memory(LANDMARKS, range(4))
        self.peer = memory(np.vstack([LANDMARKS, LANDMARKS+[7.,0.,0.]]),
                           [0,1,2,3,0,1,2,4])
        self.peer.views = {'generic':view(0,1), 'detail':view(1,3)}
        self.base = Hypothesis(translate(0.),4,1.)
        self.rival = Hypothesis(translate(7.),3,.9)

    def ask(self, *, active=True, cached=(), exclude=(), poses=None, first_pose=None):
        return rank(self.own, self.peer, 'q',
                    [self.base,self.rival] if poses is None else poses,
                    active=active, cached=set(cached), exclude=set(exclude),
                    first_pose=first_pose)

    def test_ambiguity_favors_measured_difference(self):
        self.assertEqual(self.ask(active=False)[0], 'generic')
        self.assertEqual(self.ask()[0], 'detail')
        # The only rival landmark that differs is now unknown: no reward
        # for absence. Identical spatial hypotheses should not manufacture it.
        del self.peer.nodes['7']
        self.assertEqual(self.ask()[0], 'generic')
        self.assertEqual(self.ask(poses=[self.base]*2)[0], 'generic')

    def test_first_native_fit_is_optional_and_active_only(self):
        self.assertEqual(self.ask(poses=[self.base])[0], 'generic')
        self.assertEqual(self.ask(poses=[self.base], first_pose=self.rival.T)[0], 'detail')
        self.assertEqual(self.ask(active=False, poses=[self.base], first_pose=self.rival.T)[0],
                         'generic')
        self.assertEqual(self.ask(poses=[], first_pose=self.rival.T), [])

    def test_projected_visibility_and_exclusions(self):
        self.peer.views['blind'] = view(0,1,2,3, pose=translate(100.))
        self.assertEqual(self.ask(exclude=['detail']), ['generic'])
        self.assertEqual(self.ask(exclude=['detail','generic']), [])

    def test_cache_size_and_view_redundancy(self):
        self.assertEqual(self.ask(cached=['generic'])[0], 'generic')
        self.peer.views['generic'] = view(0,1, pose=translate(.3))
        self.peer.views['first'] = view(2)
        self.assertEqual(self.ask(exclude=['first'])[0], 'generic')
        self.peer.views['generic'] = view(0,1, size=2000)
        self.peer.views.pop('first')
        self.assertEqual(self.ask(poses=[self.base])[0], 'detail')


if __name__ == '__main__':
    unittest.main()
