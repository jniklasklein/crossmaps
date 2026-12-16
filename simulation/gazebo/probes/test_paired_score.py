"""Protocol invariants independent of the six-drive outcome."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from paired_images import pnp, essential
from paired_objects import register, local_objects
from paired_prepare import centres
from paired_score import centre_prediction, audit
from summarize_paired import recall


class PairedTests(unittest.TestCase):
    def test_spacing_is_chord_with_strict_time_limit(self):
        T = np.repeat(np.eye(4)[None], 5, axis=0)
        T[:, 0, 3] = [0, 10, 0, 10.1, 10.1]
        self.assertEqual(centres(np.array([0, 30, 50, 51, 102])*10**9, T), [0, 3, 4])
        with self.assertRaises(ValueError):
            centres([2, 1], T[:2])

    def test_submap_edges_and_time(self):
        def track(x, i):
            return dict(ids=[i], width=.2, height=1., xy=np.array([x, 0]))
        tracks = [track(15, 0), track(0, 1), track(.5, 0), track(1, 2)]
        hits = local_objects(np.eye(4), tracks, [0, 1, 2], 0, 0)
        self.assertEqual(len(hits), 1)
        np.testing.assert_array_equal(hits[0]['xy'], [.5, 0])
        self.assertFalse(any(f['T'] is not None for f in register(hits, [])[0].values()))

    def test_camera_order_and_oracle_scale(self):
        T, a, b = [np.eye(4) for _ in range(3)]
        T[:3, 3] = [4, -2, 1]
        a[:3, 3] = [.1, -.2, .5]
        b[:3, :3] = Rotation.from_euler('y', 1.).as_matrix()
        C = np.linalg.inv(a) @ T @ b
        np.testing.assert_allclose(centre_prediction(C, a, b), T, atol=1e-8)
        C[:3, 3] /= np.linalg.norm(C[:3, 3])
        np.testing.assert_allclose(centre_prediction(C, a, b, T), T, atol=1e-8)
        self.assertIsNone(centre_prediction(None, a, b, T))

    def test_absolute_pnp_and_direction(self):
        cv2.setRNGSeed(2026)
        rng = np.random.default_rng(16)
        src = rng.integers(100, 370, size=(100, 2)).astype(float)
        z = rng.uniform(2, 5, len(src))
        depth = np.zeros((480, 640))
        depth[tuple(src[:, ::-1].astype(int).T)] = z
        K = np.array([[400., 0, 320.], [0, 400., 240.], [0, 0, 1.]])
        dst = src.copy()
        dst[:, 0] += 200./z
        T = pnp(src, dst, depth, K, K)
        np.testing.assert_allclose(T[:3, 3], [.5, 0, 0], atol=1e-4)
        self.assertIsNone(pnp(src, dst, depth*0., K, K))
        np.testing.assert_allclose(essential(src, dst, K, K)[:3, 3], [1, 0, 0], atol=.01)
        self.assertIsNone(essential(src[:3], dst[:3], K, K))

    def test_denominator_and_budget_fail_closed(self):
        row = dict(keys=['i', 'j'], fits={'a': {'T': None}})
        cohort = dict(runs={k: dict(sha256=k) for k in ('x', 'y')})
        pred = dict(inputs={'x': 'x', 'y': 'y'}, rows=[row],
                    traffic=[dict(runs=['x', 'y'], archive=100, bytes=356)])
        def check():
            return audit(pred, cohort, {('i', 'j')}, ['a'])
        self.assertIn(('i', 'j'), check())
        for wrong in ([], [row, row]):
            pred['rows'] = wrong
            with self.assertRaises(ValueError):
                check()
        pred['rows'] = [row]
        pred['traffic'][0]['bytes'] = 22_528_922
        with self.assertRaises(ValueError):
            check()

    def test_discovery_misses_and_unlabelled_distractors(self):
        runs = {k: dict(sha256=k, centres=[dict(key=k+'_0')]) for k in ('a', 'b', 'c')}
        cohort = dict(runs=runs, selected=[dict(keys=['a_0', 'b_0'])])
        hits = {key: {m: top for m in ['global', 'segments', 'objects', 'graph']}
                for key, top in [('a_0', ['c_0', 'b_0']), ('b_0', []), ('c_0', [])]}
        ret = dict(hits=hits, inputs={k: k for k in runs})
        fits = {k: {'rows': [dict(keys=['b_0', 'a_0'], ok=k != 'clipper')]}
                for k in ('layout', 'clipper', 'sg_direction')}
        result = recall(cohort, ret, fits)
        self.assertEqual(result['queries'], 2)
        self.assertEqual(result['scores']['global']['hits'], [0, 1, 1])
        self.assertEqual(result['scores']['global']['correct_pose_in_first5'],
                         dict(layout=1, clipper=0))
        hits['a_0']['graph'] = ['a_0']
        with self.assertRaises(ValueError):
            recall(cohort, ret, fits)
