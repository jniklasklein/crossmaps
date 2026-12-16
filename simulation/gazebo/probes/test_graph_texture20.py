import unittest

import numpy as np

from graph_texture20 import _Bank, _neighbourhood, assess, matches


XYZ = np.array([[0., 0, 0], [1., 3., 0], [3., 2., 1], [6., 1., 0], [7., 8., 1.]])


def bank(xyz=XYZ, codes=None, frames=None):
    if codes is None:
        codes = np.eye(len(xyz), 128, dtype=np.uint8)
    if frames is None:
        frames = np.arange(len(xyz))
    return _Bank(xyz, codes, frames)


class TextureTests(unittest.TestCase):
    def test_symmetric_seed_check_after_texture_only_fit(self):
        seed = np.eye(4)
        seed[:2, :2] = [[0., -1], [1., 0]]
        seed[:2, 3] = [3., -4.]
        transformed = XYZ @ seed[:3, :3].T + seed[:3, 3]
        for offset, expected in ((0, (True, True)), (.25, (False, True)), (1., (False, False))):
            proposal = seed.copy()
            proposal[0, 3] += offset
            for a, b, pose in ((bank(transformed), bank(), proposal),
                               (bank(), bank(transformed), np.linalg.inv(proposal))):
                result, votes, _ = assess(a, b, pose)
                self.assertEqual(expected, result)
                self.assertEqual(votes, len(XYZ))

    def test_ambiguous_texture_in_either_archive(self):
        duplicated = bank(np.vstack([XYZ, XYZ+[12., 1., 0]]),
                          np.vstack([np.eye(len(XYZ), 128, dtype=np.uint8)]*2))
        for a, b in ((duplicated, bank()), (bank(), duplicated)):
            self.assertEqual(len(matches(a, b)[0]), 0)

    def test_distinct_texture_rival_must_lose_by_more_than_one(self):
        for n in (4, 5):
            a = bank(np.vstack([XYZ, XYZ[:n]+[10., 0, 0]]))
            b = bank(np.vstack([XYZ, XYZ[:n]+[16., 0, 0]]))
            result, count, rival = assess(a, b, np.eye(4))
            self.assertEqual(result, (False, False))
            self.assertEqual(count, 5)
            self.assertGreaterEqual(rival, n)

    def test_unsupported(self):
        for other in (bank(frames=np.zeros(5)), bank(XYZ+[0., 0., 1.]), bank(XYZ[:3])):
            self.assertEqual(assess(other, bank(), np.eye(4))[0], (False, False))
        self.assertEqual(assess(bank(XYZ/4), bank(XYZ/4), np.eye(4))[0], (False, False))

    def test_masks_vertices_and_outside_radius(self):
        points = np.vstack([XYZ, [31., 0., 0.]])
        patches = _neighbourhood(points, np.eye(6), np.arange(6), XYZ[[0, 2]])
        np.testing.assert_array_equal(patches.index, [1, 3, 4])
