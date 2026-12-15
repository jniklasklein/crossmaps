import unittest

import numpy as np

from terminal_active import (Directory, cache_key, cold_start, material_score,
                             paired_score, similarity, unique)


class CameraShape:
    """Remote calibration may include dimensions, but not any RGB-D samples."""
    shape = (96, 128)

    def __getitem__(self, _):
        raise AssertionError('Read pixels before requesting the image')

    def __array__(self, *args, **kwargs):
        raise AssertionError('Decoded an unrequested image')


def translation(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


def view(robot, key, x=0.):
    return dict(robot_id=robot, id=key, T_local_camera=translation(x),
                K=np.array([[128., 0, 64], [0, 128., 48], [0, 0, 1]]),
                rgb=CameraShape(), depth=CameraShape())


class TestRequestSummaries(unittest.TestCase):
    def test_distance_ratio_at_boundary_and_without_alternative(self):
        self.assertTrue(unique(.875, .75))
        self.assertFalse(unique(.8749, .75))
        self.assertFalse(unique(1., 1.))
        self.assertFalse(unique(1., None))

    def test_nearest_view_average_balances_unequal_visits(self):
        scores = similarity([[1, 0], [0, 2], [3, 0]])
        # A to B: (1 + 0)/2; B to A: 1.
        self.assertAlmostEqual(paired_score(scores, [0, 1], [2]), .75)
        self.assertAlmostEqual(paired_score(scores, [2], [0, 1]), .75)
        for invalid in ([0, 0], [np.nan, 1]):
            with self.assertRaises(ValueError):
                similarity([[1, 0], invalid])

    def test_colour_contributes_only_when_both_views_have_chroma(self):
        frames = [dict(rgb=np.full((16, 16, 3), bgr, dtype=np.uint8))
                  for bgr in ((0, 0, 255), (0, 0, 255), (0, 255, 0), (90, 90, 90))]
        dino = np.full((4, 4), .75)
        material = material_score(frames, dino)
        self.assertAlmostEqual(material[0, 1], .875)
        self.assertAlmostEqual(material[0, 2], .375)
        np.testing.assert_array_equal(material[3], dino[3])
        np.testing.assert_array_equal(material[:, 3], dino[:, 3])

    def test_rivals_ignore_omitted_areas_and_other_rovers(self):
        frames = [view(r, str(i)) for i, r in enumerate('ABBAC')]
        scores = np.eye(5)
        scores[0, 1:] = [.9, .6, .97, .99]
        directory = Directory(frames, list(range(5)), scores, scores)
        area = (0, 1)
        self.assertEqual(directory.rivals(area, {0, 1, 4})[0], (.9, None))
        self.assertEqual(directory.rivals(area, {0, 1, 2, 4})[0], (.9, .6))
        self.assertEqual(directory.rivals(area, {0, 1, 2, 3, 4})[0], (.9, .97))

    def test_cold_cache_is_per_requester_and_remote_area(self):
        robots = 'BBBAAC'
        visits = [0, 0, 2, 3, 3, 5]
        # Arrival order, not dictionary order, determines the first download.
        order = {(4, 0): 2, (3, 1): 0, (4, 1): 1, (4, 2): 3, (5, 0): 4, (5, 1): 5}
        kept = cold_start(order, robots, visits)
        self.assertEqual(kept, {(3, 1): 0, (4, 1): 1, (4, 2): 3, (5, 0): 4})
        self.assertEqual({cache_key(robots, pair) for pair in kept},
                         {('A', 1), ('A', 2), ('C', 0)})


class TestRequestChoice(unittest.TestCase):
    def setUp(self):
        # B's four images are hidden behind CameraShape. Only A's new local
        # view has any usable depth. The last A observation is withheld.
        self.frames = [view('B', 'seed'), view('B', 'near', .2),
                       view('B', 'wide', .8), view('B', 'static', .1),
                       view('A', 'original'), view('A', 'new', .8),
                       view('A', 'omitted', .9)]
        self.frames[5]['depth'] = np.full(CameraShape.shape, 2., np.float32)
        self.scores = np.eye(7)
        self.scores[5, 1:4] = [.98, .94, 1.]
        self.seeds = [((4, 0), np.eye(4))]
        self.order = {(4, 0): 0}
        self.allowed = set(range(6))

    def choose(self, cold=()):
        directory = Directory(self.frames, [0]*4+[4]*3, self.scores, self.scores)
        return directory.choose(self.seeds, self.order, self.allowed, cold, [])

    def test_one_request_each_same_pool_without_remote_pixel_access(self):
        picks = self.choose()
        self.assertEqual(set(picks), {'active', 'passive'})
        self.assertEqual(picks['passive'][:2], ((4, 0), (5, 1)))
        self.assertEqual(picks['active'][:2], ((4, 0), (5, 2)))
        np.testing.assert_allclose(picks['active'][2], np.eye(4))
        np.testing.assert_allclose(picks['passive'][2], translation(.6))

    def test_decline_if_used_cached_or_withheld(self):
        self.order[(5, 1)] = 1
        self.assertEqual(self.choose({('A', 2)}), {})
        self.assertEqual(self.choose({('C', 2)})['active'][1], (5, 2))
        self.allowed.remove(2)
        self.assertEqual(self.choose(), {})

    def test_no_new_baseline_on_requesting_rover(self):
        self.frames[5]['T_local_camera'] = translation(.1)
        self.assertEqual(self.choose(), {})

    def test_rival_penalizes_a_repeated_view_only_in_active_ranking(self):
        # A second location on B looks like the wide candidate. Its image
        # descriptor is available, but its camera samples are off limits.
        self.frames[6] = view('B', 'rival')
        self.scores[5, 1:3] = [.94, .98]
        self.scores[1, 6], self.scores[2, 6] = .7, .99
        directory = Directory(self.frames, [0]*4+[4]*2+[6], self.scores, self.scores)
        picks = directory.choose(self.seeds, self.order, set(range(7)), (), [6])
        self.assertEqual(picks['passive'][1], (5, 2))
        self.assertEqual(picks['active'][1], (5, 1))

    def test_remote_view_must_predate_local_capture(self):
        frames = [view('B', 'seed'), view('A', 'original'),
                  view('A', 'new', .5), view('B', 'later', .5)]
        directory = Directory(frames, [0, 1, 1, 0], np.eye(4), np.eye(4))
        self.assertEqual(directory.choose([((1, 0), np.eye(4))], {(1, 0): 0},
                                          set(range(4)), (), []), {})


if __name__ == '__main__':
    unittest.main()
