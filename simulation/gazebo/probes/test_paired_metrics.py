"""E16 unit fixtures. Run this file with --compare-roman for upstream parity.

The optional parity check needs the official mit-acl/roman checkout at
a05975e01b954d5a619e179d7df6416ca7a502c6 on PYTHONPATH with its dependencies.
It uses no sensor data, unpickling, registration solver or learned weights.
"""
import json
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from paired_metrics import eligible, grade, gravity, heading_bins, place_auc


def pose(x=0., y=0., z=0., yaw=0., pitch=0., roll=0.):
    p = np.eye(4)
    p[:3, :3] = Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()
    p[:3, 3] = [x, y, z]
    return p


K = np.array([[480., 0, 320.], [0., 480., 240.], [0., 0., 1.]])


class PairedMetricsTests(unittest.TestCase):
    def test_gravity_preserves_origin_and_zyx_yaw(self):
        x = pose(1, 2, 3, 96, 25, -5)
        expected = pose(1, 2, 3, 96)
        original = x.copy()
        np.testing.assert_allclose(gravity(x), expected, atol=1e-14)
        np.testing.assert_array_equal(x, original)

    def test_frusta_are_not_a_heading_cut(self):
        self.assertTrue(eligible(pose(9, yaw=180), K, K))
        self.assertFalse(eligible(pose(-9, yaw=180), K, K))
        self.assertTrue(eligible(pose(yaw=180), K, K))  # shared apex
        self.assertTrue(eligible(pose(8, z=6), K, K))
        self.assertFalse(eligible(pose(8, z=6.01), K, K))
        narrow = K.copy()
        narrow[0, 0] = 3200.
        self.assertFalse(eligible(pose(y=6), narrow, narrow))
        self.assertTrue(eligible(pose(y=6), narrow, K))

    def test_registration_direction_and_misses(self):
        truth = pose(5, -2, 1, 51)
        self.assertTrue(grade(truth, truth)['ok'])
        self.assertFalse(grade(truth, np.linalg.inv(truth))['ok'])
        self.assertTrue(grade(pose(1, yaw=5), pose())['ok'])
        self.assertFalse(grade(pose(z=1.01), pose())['ok'])
        self.assertFalse(grade(pose(), pose(roll=-6))['ok'])
        rows = [grade(truth, truth), grade(truth, None), grade(truth, np.full((4, 4), np.nan))]
        self.assertEqual(heading_bins(rows)['all']['rate'], 1/3)
        self.assertIsNone(heading_bins(rows)['macro'])
        json.dumps(rows, allow_nan=False)

    def test_macro_is_not_micro_and_bins_include_both_edges(self):
        rows = [dict(yaw=a, ok=a == 60) for a in [60., 120., 150., 170.]]
        result = heading_bins(rows)
        self.assertEqual(result['all']['rate'], .25)
        self.assertEqual(result['cross']['rate'], .5)
        self.assertEqual(result['macro'], .5)

    def test_zero_top_and_first_tie(self):
        d = np.array([[np.nan, np.nan, 3., 37.], [np.nan, np.nan, 37., 3.],
                      [3., 37., np.nan, np.nan], [37., 3., np.nan, np.nan]])
        s = place_auc(d, np.zeros_like(d))
        self.assertEqual(s['queries'], 4)
        self.assertEqual(s['zero_top'], 4)
        self.assertEqual(s['mixed_ties'], 4)
        self.assertEqual(s['auc'], .25)
        self.assertIsNone(s['positive_only_auc'])
        self.assertEqual(s['sweep'][0]['correct'], 2)
        self.assertEqual(s['sweep'][-1]['min_assoc'], 20)
        json.dumps(s, allow_nan=False)

    def test_remove_unmatched_rows_and_columns_before_top_selection(self):
        d = np.array([[np.nan, 9., 10.], [9., np.nan, 38.], [10., 38., np.nan]])
        c = np.array([[0, 4, 100], [4, 0, 100], [100, 100, 0]])
        s = place_auc(d, c)
        self.assertEqual(s['queries'], 2)
        self.assertEqual(s['auc'], 1.)
        self.assertEqual(s['sweep'][5]['accepted'], 0)
        self.assertIsNone(place_auc(d+1, c)['auc'])

    def test_order_and_strict_overlap(self):
        d = np.array([[np.nan, 30., 9.], [30., np.nan, 9.], [9., 9., np.nan]])
        s = place_auc(d, np.ones_like(d))
        self.assertEqual(s['sweep'][0]['correct'], 1)
        s = place_auc(d[::-1, ::-1], np.ones_like(d))
        self.assertEqual(s['sweep'][0]['correct'], 3)
        with self.assertRaises(ValueError):
            place_auc(d, np.triu(np.ones_like(d)))


def compare_roman():
    """Compare with the public evaluator's own polygon, bin and PR operations."""
    from roman.align.evaluate import EvalParams, SubmapAlignEvaluator

    rng = np.random.default_rng(16)
    names = ['a', 'b', 'c']
    params = EvalParams(robot_names=names, rm_non_camera_overlap=True)
    evaluator = SubmapAlignEvaluator(params)
    cameras = [SimpleNamespace(width=640, height=480, K=k)
               for k in (K, np.array([[602., 0., 312.], [0., 605., 238.], [0., 0., 1.]]))]
    for _ in range(1000):
        T = pose(*rng.uniform(-7., 7., 2), yaw=rng.uniform(-180., 180.))
        expected = evaluator._camera_views_overlap(T, *cameras)
        assert eligible(T, cameras[0].K, cameras[1].K) == expected

    # Include coincident heading boundaries, failed solves and errors on either side.
    yaw = np.array([0., 60., 90., 120., 131., 180., 20.])
    xyz = np.array([.3, .04, 1.1, 1., 0., .3, np.nan])
    rot = np.array([6., .2, 0., 5., 8., 4., np.nan])
    evaluator.results = {'stub': SimpleNamespace(
        robots_nearby_mat=np.zeros_like(yaw), submap_yaw_diff_mat=yaw,
        clipper_dist_mat=xyz, clipper_angle_mat=rot)}
    ours = heading_bins([dict(yaw=a, ok=d <= 1. and r <= 5.) for a, d, r in zip(yaw, xyz, rot)])
    for key, lo, hi in [('same', 0, 60), ('cross', 60, 120), ('opposite', 120, 180), ('all', 0, 180)]:
        expected = evaluator.evaluate_align_success_rate(lo, hi)['stub']
        np.testing.assert_allclose(ours[key]['rate'], expected)

    streams = [slice(0, 5), slice(5, 12), slice(12, 21)]
    for i in range(100):
        evaluator = SubmapAlignEvaluator(params)
        evaluator.results['stub'] = None
        jobs = evaluator.separate_pairs_results['stub'] = {}
        d = np.full((21, 21), np.nan)
        c = np.zeros_like(d)
        for u, v in [(0, 1), (0, 2), (1, 2)]:
            a, b = streams[u], streams[v]
            dc = rng.integers(0, 60, size=d[a, b].shape)
            dc[0, 0] = 0
            cc = rng.integers(0, 1 + (i % 25), size=dc.shape)
            d[a, b], d[b, a] = dc, dc.T
            c[a, b], c[b, a] = cc, cc.T
            # Original radius-15 submaps represent far distances by NaN.
            jobs[names[u], names[v]] = SimpleNamespace(
                robots_nearby_mat=np.where(dc < 30, dc, np.nan), clipper_num_associations=cc)
        expected = evaluator.evaluate_place_recognition_sweep()['stub'].get_auc()
        np.testing.assert_allclose(place_auc(d, c)['auc'], expected, atol=1e-14)
    print('Matched ROMAN: 1000 FoV tests, 4 heading groups, 100 three-run PR sweeps.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--compare-roman']:
        compare_roman()
    else:
        unittest.main()
