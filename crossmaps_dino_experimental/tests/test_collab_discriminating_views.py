import unittest
from unittest.mock import patch

import numpy as np

import collab_discriminating_views as views


def pose(x=0., z=0.):
    p = np.eye(4)
    p[:3, 3] = [x, 0., z]
    return p


def frame(fid, robot, x, depth=2.):
    return dict(id=fid, source_id=robot+'-session', robot_id=robot, feature_space_id='native',
                rgb=np.full((120, 160, 3), 64, np.uint8),
                depth=np.full((120, 160), depth, np.float32),
                K=np.array([[120., 0., 80.], [0., 120., 60.], [0., 0., 1.]]),
                T_local_camera=pose(x))


class DiscriminationTests(unittest.TestCase):
    def setUp(self):
        self.q = frame(0, 'a', 2.)
        self.repeat = frame(1, 'b', 8.)
        self.remote = frame(2, 'b', 23.)
        self.decisive = frame(('b', 3), 'b', 9.)
        self.history = [
            (frame('a1', 'a', 1.), frame('b1', 'b', 8.), pose(7., -.45)),
            (frame('a2', 'a', .7), frame('b2', 'b', 7.7), pose(7.))]
        self.bank = [(self.repeat, .97), (self.remote, .94), (self.decisive, .88)]

    def pick(self, bank=None, history=None, mode='discriminate'):
        return views.select_pair(self.q, self.bank if bank is None else bank,
                                 self.history if history is None else history, mode)

    def test_same_candidates_three_different_policies(self):
        self.assertEqual(self.pick(mode='score'), 1)
        self.assertEqual(self.pick(mode='diverse'), 2)
        self.assertEqual(self.pick(), ('b', 3))
        self.assertEqual(self.pick(history=self.history[::-1]), ('b', 3))
        self.assertEqual(self.pick(history=[]), 1)
        self.assertEqual(self.pick(history=self.history[:1]), 2)
        self.assertIsNone(self.pick([]))
        with self.assertRaises(ValueError):
            self.pick(mode='unknown')

    def test_same_rays_require_positive_measurements_not_missing_support(self):
        a, b, _ = self.history[0]
        # A second pose that leaves the entire field of view must not
        # constitute evidence for the other hypothesis.
        history = [(a, b, pose(-5.)), self.history[1]]
        self.assertIsNone(self.pick(history=history))
        invalid = frame('hole', 'b', 9., np.nan)
        self.assertIsNone(self.pick([(invalid, .95)]))
        # No free-space change on a featureless wall translated laterally.
        self.assertIsNone(self.pick(history=[(a, b, pose(7.5)), self.history[1]]))
        # A similarly small shift is one cluster, not a rival.
        self.assertEqual(self.pick(history=[(a, b, pose(7.07)), self.history[1]]), 2)

    def test_contradiction_can_be_visible_in_reverse(self):
        a, b, _ = self.history[0]
        reverse = [(a, b, pose(7., .45)), self.history[1]]
        self.assertEqual(self.pick(history=reverse), ('b', 3))
        # The source-to-target projection alone sees an occlusion.
        source = views._samples(views._camera(self.q))
        _, free = views._project(source, pose(z=.45), views._camera(self.decisive))
        self.assertFalse(free.any())

    def test_local_patch_or_colour_alone_is_insufficient(self):
        self.decisive['rgb'][:] = 210
        self.assertIsNone(self.pick(self.bank[-1:]))
        self.decisive['rgb'][:40, :40] = 64
        self.assertIsNone(self.pick(self.bank[-1:]))

    def test_invalid_or_mixed_sessions_are_not_used_as_rivals(self):
        a, b, T = self.history[0]
        for bad in [(dict(a, source_id='old'), b, T),
                    (a, dict(b, source_id='old'), T), (a, b, np.zeros((4, 4)))]:
            self.assertEqual(self.pick(history=[bad, self.history[1]]), self.pick(history=self.history[1:]))
        self.assertIsNone(self.pick(self.bank + [(dict(b, source_id='old'), .01)]))
        self.assertIsNone(self.pick([(self.q, 1.)]))
        self.assertIsNone(self.pick([(dict(b, integration_allowed=False), 1.)]))

    def test_bounded_work_and_no_mutation(self):
        candidates = [(dict(self.decisive, id=i), 1.) for i in range(100)]
        for f, _ in candidates:
            f['rgb'].flags.writeable = f['depth'].flags.writeable = False
        with patch.object(views, '_disagreement', wraps=views._disagreement) as measure:
            self.assertEqual(self.pick(candidates), 0)
            self.assertEqual(measure.call_count, views.MAX_TARGETS)

    def test_independent_support_outranks_repeated_copy(self):
        # Repeated verification of an old view cannot outvote two prior
        # different viewpoints for each of the real alternatives.
        poses = [(pose(), pose(), pose(31.))] * 20
        poses += [(pose(x), pose(x + t), pose(t)) for x in (1., 2.) for t in (8., 10.)]
        result = views._rivals(pose(2.), poses)
        np.testing.assert_allclose(result[:, 0, 3], [10., 12.])
