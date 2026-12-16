import unittest

import numpy as np

from graph_scale20 import CAMERA_FLU, match, observations, summarize, vote


XYZ = np.array([[0., 0, 0], [1., 3., 0], [3., 2., 1], [6., 1., 0], [7., 8., 1.]])


class ScaleTests(unittest.TestCase):
    def test_scale_from_apparent_point_translation(self):
        for d in (np.array([2., 0.]), np.array([-1., 2.])):
            for s in (.95, 1., 1.05):
                second = XYZ + np.r_[(1-s)*d, 0.]
                second[-1] += 1
                self.assertAlmostEqual(vote(d, XYZ, second, np.ones(5)), s)
                self.assertAlmostEqual(vote(-d, second, XYZ, np.ones(5)), s)

    def test_reject_weak_constraints(self):
        d = np.array([2., 0.])
        self.assertIsNone(vote(d, XYZ, XYZ+[0, 1, 0], np.ones(5)))
        self.assertIsNone(vote(d, XYZ, XYZ+[0, 0, 1], np.ones(5)))
        self.assertIsNone(vote(d/10, XYZ, XYZ, np.ones(5)))
        self.assertIsNone(vote(d, XYZ/15, XYZ/15, np.ones(5)))

    def test_repeated_descriptors_do_not_vote(self):
        a = np.eye(5)
        b = np.vstack([a, a])
        for x, y in ((a, b), (b, a)):
            self.assertEqual(len(match(x, y)[0]), 0)

    def test_use_body_translation_not_camera_lever_arm(self):
        body = np.eye(4)[None].repeat(2, 0)
        c, s = np.cos(.4), np.sin(.4)
        body[1, :2, :2] = [[c, -s], [s, c]]
        body[1, :2, 3] = [2., .1]
        # Nominal displacement is 10% too long relative to static depth.
        points = np.vstack([XYZ, XYZ+[.20, .01, 0.]])
        rows = list(observations(body @ np.linalg.inv(CAMERA_FLU),
                                 np.array([0, 3_000_000_000]), points,
                                 np.vstack([np.eye(5)]*2), np.repeat([0, 1], 5)))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][3], .9)

    def test_half_split_excludes_straddling_pairs(self):
        votes = [(0., 1., 2., .97), (1., 2., 2., .80), (2., 3., 2., .99)]
        result = summarize(votes, 2.)
        self.assertEqual(result['all']['count'], 3)
        self.assertEqual(result['early']['scale'], .97)
        self.assertEqual(result['late']['scale'], .99)
        self.assertAlmostEqual(result['late']['corrected_median_m'], .04)
        self.assertEqual(summarize([], 2.)['early'], dict(count=0, scale=None))
