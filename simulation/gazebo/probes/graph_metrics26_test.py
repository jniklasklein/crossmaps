"""Protocol tests. Run: python graph_metrics26_test.py"""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from graph_metrics26 import ablations, arm_stats, audit_rows, closure_ranks, complement, load_mat, reach
from paired_metrics import grade


def fixture():
    poses = {}
    for key, x in zip('abc', [0., 1., 70.]):
        poses[key] = np.eye(4)
        poses[key][0, 3] = x
    pairs = list(combinations(poses, 2))
    return SimpleNamespace(
        ids=[0], truth={0: poses['b']}, pairs=pairs, rows={p: i for i, p in enumerate(pairs)},
        known=poses, index={k: i for i, k in enumerate(poses)},
        cross=np.array([[0, 1, 2], [0, 0, 1], [1, 2, 2]]),
        judge=lambda a, b, T: grade(np.linalg.inv(poses[a]) @ poses[b], T),
        dist=np.array([[np.nan, 1, 70], [1, np.nan, 69], [70, 69, np.nan]]))


class Tests(unittest.TestCase):
    def test_rank_and_support_use_canonical_direction(self):
        ev = fixture()
        scores = reach(ev, (np.array([2, 1, 1]), np.array([2, 1, 1, 1])),
                       dict(cascade=['ok']), np.array([120.]))
        self.assertEqual(scores['1']['eligible'], 0)
        self.assertEqual(scores['2']['requests'], 4)
        self.assertEqual(scores['2']['pairs'], 3)
        self.assertEqual(scores['2']['cascade_by_heading']['opposite'], 1)
        T = np.full((3, 4, 4), np.nan)
        T[0] = ev.known['b']
        mats = {'near': (np.array([4, 0, 0]), T)}
        ordered = dict(keys=['a', 'b'], result=dict(T=ev.known['b'], count=4))
        reverse = dict(keys=['b', 'a'], result=None)
        self.assertEqual(audit_rows(ev.pairs, mats, [ordered, reverse], {'near':'result'}), 1)
        ordered['result']['count'] = 5
        with self.assertRaises(ValueError):
            audit_rows(ev.pairs, mats, [ordered, reverse], {'near':'result'})

    def test_prefix_retrieval_never_backfills(self):
        events = [(0, 'a', 'q'), (0, 'b', 'k'), (1, 'b', 'future')]
        features = dict(q=[1., 0.], k=[0., 1.], future=[1., 0.])
        first = list(closure_ranks(events[:2], features, ['a', 'b']))
        final = list(closure_ranks(events, features, ['a', 'b']))
        self.assertEqual(first, [('q', 'k', 1), ('k', 'q', 1)])
        self.assertEqual(final, first + [('future', 'q', 1)])

    def test_priority_and_strong_subset(self):
        mats = {}
        for i, (name, counts) in enumerate([('texture', [6, 8, 0, 0]), ('local', [12, 4, 5, 0]),
                                            ('graph', [12, 4, 6, 7])]):
            T = np.stack([np.eye(4)]*4)
            T[:, 0, 3] = i
            T[np.asarray(counts) == 0] = np.nan
            mats[name] = np.asarray(counts), T
        arms = ablations(mats)
        np.testing.assert_array_equal(arms['cascade'][0], [6, 8, 5, 7])
        np.testing.assert_array_equal(arms['cascade'][1][:, 0, 3], [0, 0, 1, 2])
        np.testing.assert_array_equal(arms['strong'][0], [0, 8, 0, 0])
        self.assertTrue(np.isnan(arms['strong'][1][0]).all())

    def test_validation(self):
        with TemporaryDirectory() as d:
            f = Path(d)/'rows.npz'
            keys = np.asarray([('q', 'k')])
            count, T = np.array([4]), np.eye(4)[None]
            np.savez(f, keys=keys, count=count, T=T)
            load_mat(f, keys)
            with self.assertRaises(ValueError):
                load_mat(f, keys[:, ::-1])
            T[:, 0, 0] = -1.
            np.savez(f, keys=keys, count=count, T=T)
            with self.assertRaises(ValueError):
                load_mat(f, keys)

    def test_pr_is_not_pose_success(self):
        ev = fixture()
        T = np.full((3, 4, 4), np.nan)
        T[0], T[1] = ev.known['c'], ev.known['c']
        score, outcomes = arm_stats(ev, (np.array([4, 8, 0]), T), [True], False)
        self.assertEqual(outcomes, ['distance'])
        self.assertEqual(score['place']['auc'], 1.)
        self.assertEqual(score['top']['poses'], 0)
        self.assertEqual(score['all_gallery_top']['places'], 1)
        self.assertEqual(score['heading']['all']['passed'], 0)
        self.assertIsNone(score['heading']['macro'])
        T[:2] = np.nan
        score, outcomes = arm_stats(ev, (np.zeros(3), T), [True], False)
        self.assertEqual(outcomes, ['miss'])
        self.assertEqual(score['heading']['all']['total'], 1)
        self.assertEqual(score['top']['positive'], 0)

    def test_complement_does_not_count_wrong_poses(self):
        c = complement(['ok', 'distance', 'rotation', 'ok'], ['miss', 'ok', 'both', 'ok'],
                       np.array([5, 75, 135, 120]), np.array([False, True, True, False]))
        self.assertEqual(c['all'], dict(left_only=1, right_only=1, both=1, neither=1))
        self.assertEqual(c['opposite']['both'], 1)
        self.assertEqual(c['cross']['both'], 1)
        self.assertEqual(c['requested']['neither'], 1)


if __name__ == '__main__':
    unittest.main()
